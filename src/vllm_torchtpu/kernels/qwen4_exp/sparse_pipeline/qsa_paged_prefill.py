# SPDX-License-Identifier: Apache-2.0
"""Aligned TP8 prefill over paged KV with a resident output projection."""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from . import qsa_sc_prefill
from .cache import key_component, page_size
from .projection import project_tile

_ROWS = 128


def _attend(
    q, g, key, value, valid, tail, remainder, scale, v_scale, *, return_lse=False
):
    """Keep the incomplete group off the MXU and out of its 2048-row tile."""
    nh = q.shape[0]
    query = jnp.pad(q, ((0, 16 - nh), (0, 0)))
    scores = jnp.dot(query, key.T, preferred_element_type=jnp.float32)
    # Only live query rows need VPU work, leaving MXU padding out of softmax.
    scores = scores[:nh] * scale
    if valid is not None:
        scores = jnp.where(valid[None, :], scores, -1.0e30)
    # Uncommitted FP8 bytes may be NaNs, including the fourth row. Mask
    # before multiplying, since a zero probability alone cannot clear a NaN.
    live = jnp.arange(4)[:, None, None] < remainder
    tk, tv = tail
    tail_k = jnp.where(live, tk[:, None, :], 0).astype(jnp.float32)
    tail_v = jnp.where(live, tv[:, None, :], 0).astype(jnp.float32)
    dots = jnp.sum(q.astype(jnp.float32)[None, :, :] * tail_k, axis=2, keepdims=True)
    dots = jnp.where(live, dots * scale, -1.0e30)
    high = jnp.maximum(jnp.max(scores, axis=1, keepdims=True), jnp.max(dots, axis=0))
    prob = jnp.exp2(scores - high)
    acc = jnp.dot(
        jnp.pad(prob.astype(jnp.bfloat16), ((0, 16 - nh), (0, 0))),
        value,
        preferred_element_type=jnp.float32,
    )[:nh]
    p = jnp.exp2(dots - high[None, :, :])
    acc += jnp.sum(p.astype(jnp.bfloat16).astype(jnp.float32) * tail_v, axis=0)
    mass = jnp.sum(prob, axis=1, keepdims=True) + jnp.sum(p, axis=0)
    if return_lse:
        safe_mass = jnp.maximum(mass, 1e-30)
        inv_mass = jnp.where(mass > 0, v_scale / safe_mass, 0.0)
        y = acc * inv_mass
        lse = jnp.where(
            mass[:, 0] > 0,
            (high[:, 0] + jnp.log2(safe_mass[:, 0])) * math.log(2.0),
            -jnp.inf,
        )
        return y, lse
    y = acc * (v_scale / mass)
    return y.astype(jnp.bfloat16) * jax.nn.sigmoid(g.astype(jnp.float32)).astype(
        jnp.bfloat16
    )


def qsa(
    query,
    gate,
    gathered,
    lengths,
    table,
    pool,
    *,
    start_position,
    o_proj_weight,
    output_scale=None,
    main_slot=-1,
    k_scale=1.0,
    v_scale=1.0,
):
    """One contiguous query chunk. The single page table stays in SMEM.

    SC supplies packed groups except when its operand limit requires TC
    page reads. In both cases prefetch subsequent rows during attention and
    project a full block of gated heads without writing them to HBM.
    """
    tokens = len(query)
    page = page_size(pool)
    runtime = not isinstance(start_position, int)
    static_start = 0 if runtime else start_position
    component = key_component(main_slot)
    direct = gathered.ndim == 2
    if query.shape != (tokens, 3, 256) or gate.shape != query.shape:
        raise ValueError("TP8 QSA expects three 256-wide local heads")
    if (
        static_start < 0
        or static_start % _ROWS
        or tokens % _ROWS
        or lengths.shape != (tokens,)
        or table.shape[0] != 1
        or table.shape[1] < pl.cdiv(static_start + tokens, page)
        or gathered.shape != ((tokens, 512) if direct else (tokens, 2, 512, 4, 256))
    ):
        raise ValueError("Expected aligned single-request prefill and one page table")
    if not direct and output_scale is None and o_proj_weight.dtype == jnp.bfloat16:
        return qsa_sc_prefill.qsa(
            query,
            gate,
            gathered,
            table,
            pool,
            o_proj_weight,
            start_position=start_position,
            main_slot=main_slot,
            k_scale=k_scale,
            v_scale=v_scale,
        )
    scale = k_scale * math.log2(math.e) / 16
    # A direct row consists of up to 512 DMAs. Limit its outstanding
    # requests separately from the contiguous one-DMA SC result.
    all_full = static_start >= 2048
    metadata = table.reshape(-1)
    if runtime:
        metadata = jnp.concatenate((metadata, start_position.reshape(1)))
    depth = 2 if direct else 8
    row_shape = (2, 512, 4, 256)

    def kernel(
        pages,
        queries,
        gates,
        kv,
        carrier,
        weight,
        scale_ref,
        out,
        ring,
        window,
        ids,
        q,
        g,
        heads,
        sem,
    ):
        base = pl.program_id(0) * _ROWS
        past = pages[table.shape[1]] if runtime else static_start
        offset = past + base
        # Both planes contain the same aligned window of four-token groups.
        start = pages[offset // page] * page + offset % page // 4
        tails = [
            pltpu.async_copy(
                carrier.at[pl.ds(start + (component + side) * (page // 4), _ROWS // 4)],
                window.at[side],
                sem.at[depth],
            )
            for side in range(2)
        ]

        def transfer(i, wait):
            slot = i % depth
            if not direct:
                dma = pltpu.make_async_copy(
                    kv.at[base + i], ring.at[slot], sem.at[slot]
                )
                if wait:
                    dma.wait()
                else:
                    dma.start()
                return

            count = 512 if all_full else jnp.minimum((offset + i + 1) // 4, 512)
            if not wait:
                pltpu.async_copy(
                    kv.at[pl.ds((base + i) * 512, 512)],
                    ids.at[pl.ds(slot * 512, 512)],
                    sem.at[depth + 1],
                ).wait()

                @pl.when(count < 512)
                def clear():
                    ring[slot] = jnp.zeros(row_shape, pool.dtype)

            @pl.loop(0, count)
            def group(j):
                logical = ids[slot * 512 + j]
                physical = pages[logical // (page // 4)] * page + logical % (page // 4)
                for side in range(2):
                    dma = pltpu.make_async_copy(
                        carrier.at[physical + (component + side) * (page // 4)],
                        ring.at[slot, side, j],
                        sem.at[slot],
                    )
                    if wait:
                        dma.wait()
                    else:
                        dma.start()

        @pl.loop(0, depth)
        def prime(i):
            transfer(i, False)

        # Q/G arrive head-major. Reorder a single query block on chip
        # while the first KV transfers are in flight.
        q[...] = queries[...].transpose(1, 0, 2)
        g[...] = gates[...].transpose(1, 0, 2)
        for copy in tails:
            copy.wait()

        @pl.loop(0, _ROWS)
        def step(i):
            slot = i % depth
            n = offset + i + 1
            count = jnp.minimum(n // 4, 512)
            transfer(i, True)
            key, value = (
                ring[slot, side].reshape(2048, 256).astype(jnp.bfloat16)
                for side in range(2)
            )
            valid = None if all_full else jnp.arange(2048) < count * 4

            @pl.when(i + depth < _ROWS)
            def refill():
                transfer(i + depth, False)

            tail = tuple(window[side, i // 4].astype(jnp.bfloat16) for side in range(2))
            heads[i] = _attend(
                q[i], g[i], key, value, valid, tail, n % 4, scale, v_scale
            )

        out[...] = project_tile(
            heads[...].reshape(_ROWS, 768),
            weight[...],
            None if scale_ref is None else scale_ref[...],
        )

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    inputs = pl.BlockSpec((3, _ROWS, 256), lambda b, *_: (0, b, 0))
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(tokens // _ROWS,),
            in_specs=[
                inputs,
                inputs,
                hbm,
                hbm,
                pl.BlockSpec(o_proj_weight.shape, lambda *_: (0, 0)),
                pl.BlockSpec((2560,), lambda *_: (0,))
                if output_scale is not None
                else None,
            ],
            out_specs=pl.BlockSpec((_ROWS, 2560), lambda b, *_: (b, 0)),
            scratch_shapes=[
                pltpu.VMEM((depth, *row_shape), pool.dtype),
                pltpu.VMEM((2, _ROWS // 4, 4, 256), pool.dtype),
                pltpu.SMEM((depth * 512,), jnp.int32) if direct else None,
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
        name="qsa_paged_prefill_direct" if direct else "qsa_paged_prefill_packed",
    )(
        metadata,
        query.transpose(1, 0, 2),
        gate.transpose(1, 0, 2),
        gathered.reshape(-1) if direct else gathered,
        pool.reshape(-1, 4, 256),
        o_proj_weight,
        output_scale,
    )
