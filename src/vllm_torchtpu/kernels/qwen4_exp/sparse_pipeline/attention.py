# SPDX-License-Identifier: Apache-2.0
"""One local KV head shared by three query heads."""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .cache import key_component, page_size
from .kv_prefill import _smem_row_width
from .qsa_paged_prefill import _attend


def _physical(ids, table, groups, num_pages):
    pages = jnp.clip(
        jnp.take_along_axis(table, ids // groups, axis=1), 0, num_pages - 1
    )
    return pages * (4 * groups) + ids % groups


def qsa(
    query,
    gate,
    gathered,
    lengths,
    table,
    pool,
    *,
    main_slot=-1,
    k_scale=1.0,
    v_scale=1.0,
):
    """Use a compact SC result or stream physical groups for large HBM pools.

    The last 0..3 causal tokens have no completed index key. Fetch their
    native group separately, masking all uncommitted bytes before the PV dot.
    """
    tokens = len(query)
    direct = gathered.ndim == 2
    groups = page_size(pool) // 4
    component = key_component(main_slot)
    if query.shape != (tokens, 3, 256) or gate.shape != query.shape:
        raise ValueError("TP8 QSA expects three 256-wide local heads")
    if gathered.shape != ((tokens, 512) if direct else (tokens, 2, 512, 4, 256)):
        raise ValueError("Expected 512 IDs or two FP8 component planes")
    full = lengths[:, None] // 4
    tail = jnp.where(lengths[:, None] % 4 != 0, full, 0)
    num_pages = len(pool)
    tails = _physical(tail, table, groups, num_pages).reshape(-1)
    if direct:
        live = jnp.arange(512)[None, :] < full
        # Keep each query's 512 IDs contiguous. A tiled [tokens, 512] row
        # would require strided transfers to scalar memory.
        gathered = _physical(
            jnp.where(live, jnp.maximum(gathered, 0), 0),
            table,
            groups,
            num_pages,
        ).reshape(-1)
    scale = k_scale * math.log2(math.e) / 16

    if direct and tokens > 0:
        padded = pl.cdiv(max(tokens, 16), 16) * 16
        pad_rows = padded - tokens
        if pad_rows:
            query_in = jnp.pad(query, ((0, pad_rows), (0, 0), (0, 0)))
            gate_in = jnp.pad(gate, ((0, pad_rows), (0, 0), (0, 0)))
            lengths_in = jnp.pad(lengths, (0, pad_rows))
            tails_in = jnp.pad(tails, (0, pad_rows))
            gathered_in = jnp.pad(gathered, (0, pad_rows * 512))
        else:
            query_in, gate_in = query, gate
            lengths_in, tails_in, gathered_in = lengths, tails, gathered
        active_rows = jnp.max(
            jnp.where(
                lengths_in[:padded] > 0,
                jnp.arange(1, padded + 1, dtype=jnp.int32),
                0,
            )
        )
        active_in = jnp.broadcast_to(active_rows, (128,))
        phys_3d = gathered_in.reshape(padded, 64, 8)
        count_2d = jnp.minimum(jnp.maximum(lengths_in[:padded], 0) // 4, 512)[:, None]
        pkt_end = (jnp.arange(64, dtype=jnp.int32)[None, :] + 1) * 8
        bulk_in = (
            (
                (pkt_end <= count_2d)
                & jnp.all(
                    phys_3d[:, :, 1:]
                    == phys_3d[:, :, :1]
                    + jnp.arange(1, 8, dtype=jnp.int32)[None, None, :],
                    axis=-1,
                )
            )
            .astype(jnp.int32)
            .reshape(-1)
        )
        pf_width = _smem_row_width(padded)
        if pf_width > padded:
            lengths_in = jnp.pad(lengths_in, (0, pf_width - padded))
            tails_in = jnp.pad(tails_in, (0, pf_width - padded))
        chunk = 64 if padded % 64 == 0 else 16
        depth = 4

        def ring_kernel(
            lens,
            last,
            active_ref,
            q,
            g,
            kv,
            bulk_kv,
            carrier,
            out,
            ring,
            tail_ring,
            sem,
            tail_sem,
        ):
            base = pl.program_id(0) * chunk
            block_live = jnp.minimum(jnp.maximum(active_ref[0] - base, 0), chunk)

            def transfer_row(i, *, wait: bool):
                slot = i % depth
                row = base + i
                n = jnp.maximum(lens[row], 0)
                count = jnp.minimum(n // 4, 512)
                if not wait:

                    @pl.when((n > 0) & (count < 512))
                    def clear_buf():
                        ring[slot] = jnp.zeros((2, 512, 4, 256), pool.dtype)

                    @pl.when((n > 0) & (n % 4 == 0))
                    def clear_tail():
                        tail_ring[slot] = jnp.zeros((2, 4, 256), pool.dtype)

                @pl.loop(0, pl.cdiv(count, 8))
                def copy_packets(p):
                    j0 = pl.multiple_of(p * 8, 8)

                    @pl.when(bulk_kv[i * 64 + p] != 0)
                    def copy_bulk():
                        grp0 = kv[i * 512 + j0]
                        for side in range(2):
                            dma = pltpu.make_async_copy(
                                carrier.at[
                                    pl.ds(grp0 + (component + side) * groups, 8)
                                ],
                                ring.at[slot, side, pl.ds(j0, 8)],
                                sem.at[slot],
                            )
                            if wait:
                                dma.wait()
                            else:
                                dma.start()

                    @pl.when(bulk_kv[i * 64 + p] == 0)
                    def copy_singles():
                        rem = jnp.minimum(count - j0, 8)

                        @pl.loop(0, rem)
                        def copy_one(k):
                            j = j0 + k
                            grp = kv[i * 512 + j]
                            for side in range(2):
                                dma = pltpu.make_async_copy(
                                    carrier.at[grp + (component + side) * groups],
                                    ring.at[slot, side, j],
                                    sem.at[slot],
                                )
                                if wait:
                                    dma.wait()
                                else:
                                    dma.start()

                @pl.when(n % 4 != 0)
                def copy_tail():
                    t_grp = last[row]
                    for side in range(2):
                        tdma = pltpu.make_async_copy(
                            carrier.at[t_grp + (component + side) * groups],
                            tail_ring.at[slot, side],
                            tail_sem.at[slot],
                        )
                        if wait:
                            tdma.wait()
                        else:
                            tdma.start()

            @pl.when(block_live == 0)
            def zero_block():
                out[...] = jnp.zeros((chunk, 3, 256), query.dtype)

            @pl.when(block_live > 0)
            def run_block():
                @pl.when(block_live < chunk)
                def zero_trailing():
                    out[...] = jnp.zeros((chunk, 3, 256), query.dtype)

                @pl.loop(0, jnp.minimum(depth, block_live))
                def prime(i):
                    transfer_row(i, wait=False)

                @pl.loop(0, block_live)
                def step(i):
                    slot = i % depth
                    row = base + i
                    n = jnp.maximum(lens[row], 0)
                    transfer_row(i, wait=True)

                    @pl.when(n == 0)
                    def zero_row():
                        out[i] = jnp.zeros((3, 256), query.dtype)

                    @pl.when(n > 0)
                    def attend_row():
                        count = jnp.minimum(n // 4, 512)
                        key, value = (
                            ring[slot, side].reshape(2048, 256).astype(jnp.bfloat16)
                            for side in range(2)
                        )
                        valid = jnp.arange(2048) < count * 4
                        tail_kv = tuple(
                            tail_ring[slot, side].astype(jnp.bfloat16)
                            for side in range(2)
                        )
                        out[i] = _attend(
                            q[i],
                            g[i],
                            key,
                            value,
                            valid,
                            tail_kv,
                            n % 4,
                            scale,
                            v_scale,
                        )

                    @pl.when(i + depth < block_live)
                    def refill():
                        transfer_row(i + depth, wait=False)

        chunk_heads = pl.BlockSpec((chunk, 3, 256), lambda b, *_: (b, 0, 0))
        return pl.pallas_call(
            ring_kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=3,
                grid=(padded // chunk,),
                in_specs=[
                    chunk_heads,
                    chunk_heads,
                    pl.BlockSpec(
                        (chunk * 512,), lambda b, *_: (b,), memory_space=pltpu.SMEM
                    ),
                    pl.BlockSpec(
                        (chunk * 64,), lambda b, *_: (b,), memory_space=pltpu.SMEM
                    ),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=chunk_heads,
                scratch_shapes=[
                    pltpu.VMEM((depth, 2, 512, 4, 256), pool.dtype),
                    pltpu.VMEM((depth, 2, 4, 256), pool.dtype),
                    pltpu.SemaphoreType.DMA((depth,)),
                    pltpu.SemaphoreType.DMA((depth,)),
                ],
            ),
            out_shape=jax.ShapeDtypeStruct(query_in.shape, query_in.dtype),
            name="qsa_tp8_paged",
        )(
            lengths_in,
            tails_in,
            active_in,
            query_in,
            gate_in,
            gathered_in,
            bulk_in,
            pool.reshape(-1, 4, 256),
        )[:tokens]

    def kernel(lens, last, q, g, kv, carrier, out, buf, tail_buf, sem):
        row = pl.program_id(0)
        n = jnp.maximum(lens[row], 0)

        @pl.when(n == 0)
        def zero_out():
            out[0] = jnp.zeros((3, 256), query.dtype)

        @pl.when(n > 0)
        def compute_out():
            count = jnp.minimum(n // 4, 512)
            source = carrier
            if direct:

                @pl.when(count < 512)
                def clear_buf():
                    buf[...] = jnp.zeros(buf.shape, pool.dtype)

                def gather(wait):
                    @pl.loop(0, count)
                    def copy(i):
                        for side in range(2):
                            dma = pltpu.make_async_copy(
                                source.at[kv[i] + (component + side) * groups],
                                buf.at[side, i],
                                sem,
                            )
                            if wait:
                                dma.wait()
                            else:
                                dma.start()

                gather(False)
                gather(True)
                key, value = (
                    buf[side].reshape(2048, 256).astype(jnp.bfloat16)
                    for side in range(2)
                )
            else:
                key, value = (
                    kv[0, side].reshape(2048, 256).astype(jnp.bfloat16)
                    for side in range(2)
                )
            valid = jnp.arange(2048) < count * 4

            @pl.when(n % 4 == 0)
            def clear_tail():
                tail_buf[...] = jnp.zeros(tail_buf.shape, pool.dtype)

            @pl.when(n % 4 != 0)
            def fetch_tail():
                copies = [
                    pltpu.async_copy(
                        source.at[last[row] + (component + side) * groups],
                        tail_buf.at[side],
                        sem,
                    )
                    for side in range(2)
                ]
                for dma in copies:
                    dma.wait()

            tail = tuple(tail_buf[i].astype(jnp.bfloat16) for i in range(2))
            out[0] = _attend(q[0], g[0], key, value, valid, tail, n % 4, scale, v_scale)

    heads = pl.BlockSpec((1, 3, 256), lambda i, *_: (i, 0, 0))
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(tokens,),
            in_specs=[
                heads,
                heads,
                pl.BlockSpec((512,), lambda i, *_: (i,), memory_space=pltpu.SMEM)
                if direct
                else pl.BlockSpec((1, 2, 512, 4, 256), lambda i, *_: (i, 0, 0, 0, 0)),
                hbm,
            ],
            out_specs=heads,
            scratch_shapes=[
                pltpu.VMEM((2, 512, 4, 256), pool.dtype) if direct else None,
                pltpu.VMEM((2, 4, 256), pool.dtype),
                pltpu.SemaphoreType.DMA,
            ],
        ),
        out_shape=jax.ShapeDtypeStruct(query.shape, query.dtype),
        name="qsa_tp8_paged" if direct else "qsa_tp8_packed",
    )(lengths, tails, query, gate, gathered, pool.reshape(-1, 4, 256))
