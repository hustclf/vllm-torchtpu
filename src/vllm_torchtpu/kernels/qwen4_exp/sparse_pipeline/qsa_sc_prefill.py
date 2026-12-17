# SPDX-License-Identifier: Apache-2.0
"""TP8 attention on gathered FP8 blocks, followed by a local BF16 projection."""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .cache import key_component, page_size

_ROWS = 128
_DEPTH = 8


def _acc(rows, mxu):
    return jax.empty_ref(
        jax.ShapeDtypeStruct((rows, 256), jnp.float32),
        memory_space=pltpu.ACC(mxu),
    )


def _words(kv):
    # Each 4-token FP8 group occupies two consecutive rows of 128 words.
    # Keep the native linear order for a single contiguous 4 MiB DMA.
    return kv.bitcast(jnp.uint32).reshape((kv.shape[0], 2, 1024, 128))


def qsa(
    query,
    gate,
    gathered,
    table,
    pool,
    weight,
    *,
    start_position,
    main_slot,
    k_scale,
    v_scale,
):
    """Run a single aligned TP8 chunk with the selected full groups in SC order.

    The partial group comes from the main cache.
    """
    tokens = len(query)
    page = page_size(pool)
    runtime = not isinstance(start_position, int)
    static_start = 0 if runtime else start_position
    if (
        tokens == 0
        or tokens % _ROWS
        or static_start < 0
        or static_start % _ROWS
        or query.shape != (tokens, 3, 256)
        or gate.shape != query.shape
        or weight.shape != (768, 2560)
        or any(x.dtype != jnp.bfloat16 for x in (query, gate, weight))
        or gathered.shape != (tokens, 2, 512, 4, 256)
        or gathered.dtype != pool.dtype
        or table.shape[0] != 1
        or table.shape[1] < pl.cdiv(static_start + tokens, page)
    ):
        raise ValueError("Expected aligned TP8 BF16 prefill with SC FP8 K/V planes")
    component = key_component(main_slot)
    full = static_start >= 2048
    metadata = table.reshape(-1)
    if runtime:
        metadata = jnp.concatenate((metadata, start_position.reshape(1)))
    scale = math.log2(math.e) / 16 * k_scale
    chunks = tokens // _ROWS
    depth = _DEPTH
    groups = _ROWS // 4

    def kernel(
        pages, queries, gates, kv, cache, w, out, ring, window, heads, q_buf, g_buf, sem
    ):
        block = pl.program_id(0)
        past = pages[table.shape[1]] if runtime else static_start
        offset = past + block * _ROWS

        def tail_dma(b, side):
            pos = past + b * _ROWS
            addr = pages[pos // page] * page + pos % page // 4
            addr += (component + side) * (page // 4)
            return pltpu.make_async_copy(
                cache.at[pl.ds(addr, _ROWS // 4)],
                window.at[b % 2, side],
                sem.at[depth + b % 2],
            )

        words = _words(kv)

        def fetch(i):
            slot = i % depth
            return pltpu.make_async_copy(
                words.at[pl.ds(i * 4, 4)], ring.at[slot], sem.at[slot]
            )

        # The sequential grid carries outstanding copies across 128-row
        # boundaries. Prime once and replace each four-query slot after PV.
        @pl.when(block == 0)
        def prime():
            for side in range(2):
                tail_dma(block, side).start()

            @pl.loop(0, depth)
            def load(i):
                fetch(i).start()

        # Issue both small tail reads one block early. Otherwise they queue
        # behind the outstanding 4 MiB gathers at every block boundary.
        @pl.when(block + 1 < chunks)
        def prefetch_tail():
            for side in range(2):
                tail_dma(block + 1, side).start()

        def refill(group):
            @pl.when(group + depth < tokens // 4)
            def advance():
                fetch(group + depth).start()

        q_buf[...] = queries[...].transpose(1, 0, 2)
        g_buf[...] = gates[...].transpose(1, 0, 2)
        for side in range(2):
            tail_dma(block, side).wait()

        banks = [[[_acc(16, m) for _ in range(8)] for m in range(2)] for _ in range(2)]
        results = [[_acc(16, m) for m in range(2)] for _ in range(2)]
        proj = [[_acc(_ROWS, m) for m in range(2)] for _ in range(2)]

        def launch(t, bank):
            i = t * 2 + bank
            qk = banks[bank]
            slot = (block * groups + t) % depth

            # One query per MXU. Both RHS paths push FP8 directly from
            # the gathered planes, with the transpose only on the QK path.
            def push(tile, value):
                # Even and odd rows are the low and high channel halves.
                # Load them with stride 2, avoiding a per-token transpose.
                for m in range(2):
                    rhs = jnp.concatenate(
                        [
                            ring[
                                slot,
                                bank * 2 + m,
                                int(value),
                                pl.ds(tile * 128 + half, 64, 2),
                            ]
                            for half in range(2)
                        ],
                        axis=1,
                    )
                    pltpu.matmul_push_rhs(
                        pltpu.bitcast(rhs, pool.dtype), tile % 2, m, transpose=not value
                    )

            q = [q_buf[i * 2 + m] for m in range(2)]
            padded = [jnp.pad(x, ((0, 13), (0, 0))) for x in q]
            push(0, False)
            for t in range(8):
                if t < 7:
                    push(t + 1, False)
                for m in range(2):
                    pltpu.matmul_acc_lhs(qk[m][t], padded[m], load_staged_rhs=t % 2)

            return q, push

        def softmax_pv(t, bank, stage):
            i = t * 2 + bank
            q, push = stage
            qk = banks[bank]
            pv = results[bank]
            # Four consecutive queries have exactly 1, 2, 3, 0 tail rows.
            key, value = (window[block % 2, s, t].astype(jnp.float32) for s in range(2))
            probs, extra, mass = [], [], []
            for m in range(2):
                n = offset + i * 2 + m + 1
                r = (bank * 2 + m + 1) % 4
                tail = None
                if r:
                    dots = key[:r, None] * q[m][None].astype(jnp.float32)
                    tail = jnp.sum(dots, axis=-1, keepdims=True) * scale
                logits = (
                    jnp.concatenate([pltpu.matmul_pop(a)[:3] for a in qk[m]], axis=1)
                    * scale
                )
                if not full:
                    logits = jnp.where(
                        jnp.arange(2048)[None, :] < n - r, logits, -jnp.inf
                    )
                high = jnp.max(logits, axis=1, keepdims=True)
                if tail is not None:
                    high = jnp.maximum(high, jnp.max(tail, axis=0))
                p = jnp.exp2(logits - high)
                probs.append(jnp.pad(p.astype(jnp.bfloat16), ((0, 13), (0, 0))))
                z = jnp.sum(p, axis=1, keepdims=True)
                if tail is not None:
                    pt = jnp.exp2(tail - high[None])
                    z = z + jnp.sum(pt, axis=0)
                    v = value[:r, None]
                    extra.append(
                        jnp.sum(pt.astype(jnp.bfloat16).astype(jnp.float32) * v, axis=0)
                    )
                else:
                    extra.append(0.0)
                mass.append(z)

            push(0, True)
            for t in range(8):
                if t < 7:
                    push(t + 1, True)
                for m in range(2):
                    pltpu.matmul_acc_lhs(
                        pv[m], probs[m][:, pl.ds(t * 256, 256)], load_staged_rhs=t % 2
                    )

            return extra, mass

        def finish(t, bank, data):
            i = t * 2 + bank
            pv = results[bank]
            extra, mass = data
            for m in range(2):
                g = g_buf[i * 2 + m].astype(jnp.float32)
                y = (pltpu.matmul_pop(pv[m])[:3] + extra[m]) * (v_scale / mass[m])
                heads[i * 2 + m] = y.astype(jnp.bfloat16) * jax.nn.sigmoid(g).astype(
                    jnp.bfloat16
                )

        @pl.loop(0, groups)
        def attend(t):
            group = block * groups + t
            fetch(group).wait()
            # Queue QK on both banks before popping any scores. Issue the
            # second PV before retiring the first and release KV immediately.
            first = launch(t, 0)
            second = launch(t, 1)
            a = softmax_pv(t, 0, first)
            b = softmax_pv(t, 1, second)
            refill(group)
            finish(t, 0, a)
            finish(t, 1, b)

        # The TP8 projection fits in VMEM for the whole grid. It takes
        # three 256-wide products for each pair of output panels. Alternate
        # accumulators so the next pair starts before the previous pop.
        def project(panel):
            def push(h):
                for m in range(2):
                    rhs = w[pl.ds(h * 256, 256), pl.ds(panel * 512 + m * 256, 256)]
                    pltpu.matmul_push_rhs(rhs, h % 2, m)

            push(0)
            for h in range(3):
                if h < 2:
                    push(h + 1)
                lhs = heads[:, h, :]
                for m in range(2):
                    pltpu.matmul_acc_lhs(proj[panel % 2][m], lhs, load_staged_rhs=h % 2)

        def store(panel):
            for m in range(2):
                out[:, pl.ds(panel * 512 + m * 256, 256)] = pltpu.matmul_pop(
                    proj[panel % 2][m]
                ).astype(jnp.bfloat16)

        project(0)
        for panel in range(1, 5):
            project(panel)
            store(panel - 1)
        store(4)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    head = pl.BlockSpec((3, _ROWS, 256), lambda b, *_: (0, b, 0))
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(chunks,),
            in_specs=[
                head,
                head,
                hbm,
                hbm,
                pl.BlockSpec(weight.shape, lambda *_: (0, 0)),
            ],
            out_specs=pl.BlockSpec((_ROWS, 2560), lambda b, *_: (b, 0)),
            scratch_shapes=[
                pltpu.VMEM((depth, 4, 2, 1024, 128), jnp.uint32),
                pltpu.VMEM((2, 2, _ROWS // 4, 4, 256), pool.dtype),
                pltpu.VMEM((_ROWS, 3, 256), jnp.bfloat16),
                pltpu.VMEM((_ROWS, 3, 256), jnp.bfloat16),
                pltpu.VMEM((_ROWS, 3, 256), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((depth + 2,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=63 * 1024**2
        ),
        out_shape=jax.ShapeDtypeStruct((tokens, 2560), jnp.bfloat16),
        name="qsa_tp8_sc_prefill",
    )(
        metadata,
        query.transpose(1, 0, 2),
        gate.transpose(1, 0, 2),
        gathered,
        pool.reshape(-1, 4, 256),
        weight,
    )
