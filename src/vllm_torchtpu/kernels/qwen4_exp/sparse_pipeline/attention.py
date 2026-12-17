# SPDX-License-Identifier: Apache-2.0
"""One local KV head shared by three query heads."""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .cache import key_component, page_size
from .qsa_paged_prefill import _attend


def _physical(ids, table, groups):
    pages = jnp.take_along_axis(table, ids // groups, axis=1)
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
    tails = _physical(tail, table, groups).reshape(-1)
    if direct:
        live = jnp.arange(512)[None, :] < full
        # Keep each query's 512 IDs contiguous. A tiled [tokens, 512] row
        # would require strided transfers to scalar memory.
        gathered = _physical(jnp.where(live, gathered, 0), table, groups).reshape(-1)
    scale = k_scale * math.log2(math.e) / 16

    def kernel(lens, last, q, g, kv, carrier, out, buf, tail_buf, sem):
        row = pl.program_id(0)
        n = lens[row]
        count = jnp.minimum(n // 4, 512)
        source = carrier
        if direct:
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
                buf[side].reshape(2048, 256).astype(jnp.bfloat16) for side in range(2)
            )
        else:
            key, value = (
                kv[0, side].reshape(2048, 256).astype(jnp.bfloat16) for side in range(2)
            )
        valid = jnp.arange(2048) < count * 4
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
