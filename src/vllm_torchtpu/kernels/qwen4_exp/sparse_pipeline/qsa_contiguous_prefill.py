# SPDX-License-Identifier: Apache-2.0
"""Causal prefill with query-block reuse over the grouped FP8 pool."""

import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ..block_sparse_gqa_prefill import _selection_bitset
from .cache import key_component
from .cache import page_size as pool_page_size
from .projection import project_tile

FULL_PREFIX = 2048
MASK_LIMIT = 8192
KV_TILE = 512
# Time the whole TP8 layer, including TopK and output reduction. This
# crossover applies only to one aligned 8K BF16 chunk, not packed batches.
DENSE_HISTORY_LIMIT = 104 * 1024


def dense_history(past):
    """Only read complete 2K tiles within the measured history range."""
    return (past >= 8192) & (past <= DENSE_HISTORY_LIMIT) & (past % 2048 == 0)


def _attend_block(
    q,
    g,
    masks,
    start_position,
    count,
    dense,
    load_tile,
    kv_rows,
    scale,
    v_scale,
    maximum,
    mass,
    acc,
    *,
    diagonal_first=False,
    return_lse=False,
    dcp_rank=None,
    dcp_world=1,
):
    """Online softmax for local or DCP-gathered heads over resident or paged KV."""
    nh, q_rows = q.shape[-3], q.shape[-2]
    rows = nh * q_rows
    queries = q[...].reshape(rows, 256)
    if not diagonal_first:
        maximum[...] = jnp.full(maximum.shape, -jnp.inf, jnp.float32)
        mass[...] = jnp.zeros(mass.shape, jnp.float32)
        acc[...] = jnp.zeros(acc.shape, jnp.float32)
    positions = start_position + jnp.arange(q_rows)[None, :]
    bitset_shift = 31 - jnp.arange(128, dtype=jnp.int32)[:, None] // 4

    def step(slot, _, *, dense, first=False):
        tile, key, value = load_tile(slot, dense)
        global_tile = tile * dcp_world + dcp_rank if dcp_world > 1 else tile
        visible = global_tile * kv_rows + jnp.arange(kv_rows)[:, None] <= positions

        if not dense:
            parts = kv_rows // 128
            signs = jnp.concatenate(
                [
                    masks[0, parts * tile + i, :][None, :] << bitset_shift
                    for i in range(parts)
                ],
                axis=0,
            )
            # A prefix hit can put the 2K boundary inside this Q block.
            visible &= (positions < FULL_PREFIX) | (signs < 0)
        score = jnp.dot(key, queries.T, preferred_element_type=jnp.float32)
        if not dense:
            # All local heads share one mask. Form its additive bias once.
            bias = jnp.where(visible, 0.0, -jnp.inf)
            score = score * scale + jnp.concatenate([bias] * nh, axis=1)
        else:
            score *= scale
            if first or not diagonal_first:
                keep = jnp.concatenate([visible] * nh, axis=1)
                score = jnp.where(keep, score, -jnp.inf)
        high = jnp.max(score, axis=0)
        if not first:
            high = jnp.maximum(maximum[...], high)
        # A masked or unowned DCP tile may have no visible keys for a query.
        safe = (
            high
            if (dense and dcp_world == 1)
            else jnp.where(jnp.isneginf(high), 0.0, high)
        )
        prob = jnp.exp2(score - safe[None, :])
        weighted = jnp.dot(
            value, prob.astype(jnp.bfloat16), preferred_element_type=jnp.float32
        )
        total = jnp.sum(prob, axis=0)
        if not first:
            adjust = jnp.exp2(maximum[...] - safe)
            total = mass[...] * adjust + total
            weighted = acc[...] * adjust[None, :] + weighted
        maximum[...] = high
        mass[...] = total
        acc[...] = weighted

    def attend_block(dense):
        if diagonal_first:
            # Square aligned tiles have a single causal diagonal. Seed the
            # online softmax there, then reuse all earlier resident KV.
            step(count - 1, None, dense=dense, first=True)
            lax.fori_loop(
                0, count - 1, lambda i, state: step(i, state, dense=dense), None
            )
        else:
            lax.fori_loop(0, count, lambda i, state: step(i, state, dense=dense), None)

    if isinstance(dense, bool):
        attend_block(dense)
    else:
        lax.cond(dense, lambda: attend_block(True), lambda: attend_block(False))
    if return_lse:
        safe_mass = jnp.maximum(mass[...], 1e-30)
        inv_mass = jnp.where(mass[...] > 0, v_scale / safe_mass, 0.0)
        y = acc[...].T * inv_mass[:, None]
        y_flat = jnp.concatenate(
            [y[h * q_rows : (h + 1) * q_rows, :] for h in range(nh)], axis=1
        )
        lse = jnp.where(
            mass[...] > 0,
            (maximum[...] + jnp.log2(safe_mass)) * math.log(2.0),
            -jnp.inf,
        )
        return y_flat.astype(jnp.bfloat16), lse
    y = acc[...].T * (v_scale / jnp.maximum(mass[...], 1e-30))[:, None]
    y = y.astype(jnp.bfloat16) * jax.nn.sigmoid(
        g[...].reshape(rows, 256).astype(jnp.float32)
    ).astype(jnp.bfloat16)
    return y.reshape(nh, q_rows, 256).transpose(1, 0, 2)


def qsa(
    query: jax.Array,
    gate: jax.Array,
    block_ids: jax.Array,
    lengths: jax.Array,
    table: jax.Array,
    cache: jax.Array,
    *,
    main_slot: int = -1,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    start_position: int = 0,
    o_proj_weight: jax.Array | None = None,
    output_scale: jax.Array | None = None,
) -> jax.Array:
    """Dense attention for a short aligned prefix or a quantized O projection."""
    tokens = query.shape[0]
    if query.shape != (tokens, 3, 256) or gate.shape != query.shape:
        raise ValueError("TP8 QSA expects three 256-wide local heads")
    end = start_position + tokens
    if (
        start_position < 0
        or start_position % 1024
        or not tokens
        or tokens % 1024
        or lengths.shape != (tokens,)
        or end > MASK_LIMIT
        or table.shape != (1, pl.cdiv(end, pool_page_size(cache)))
        or block_ids.shape not in ((tokens, 512), (tokens, end // 128))
        or block_ids.dtype != jnp.int32
    ):
        raise ValueError(
            "Expected aligned prefill with block IDs or a packed selection mask"
        )
    page_size = pool_page_size(cache)
    # Three heads times 256 queries fill three 256-column MXU panels.
    # Keep queries on lanes for the softmax, reusing V.T for every block.
    q_rows, kv_rows = 256, KV_TILE
    num_blocks, num_tiles = tokens // q_rows, end // kv_rows
    words = end // 128
    dense_rows = min(tokens, max(0, FULL_PREFIX - start_position))
    counts = (
        start_position + jnp.arange(num_blocks, dtype=jnp.int32) * q_rows
    ) // kv_rows + 1
    bits = None
    if dense_rows < tokens:
        selected = block_ids[dense_rows:]
        if selected.shape[1] == words:
            bits = selected.reshape(-1, q_rows, words).transpose(0, 2, 1)
        else:
            bits = _selection_bitset(
                selected,
                lengths[dense_rows:],
                ratio=4,
                groups=end // 4,
                words=words,
                query_block=q_rows,
                width=q_rows,
                ranged=False,
            )
    n_pages = pl.cdiv(end, page_size)
    rows = 3 * q_rows
    component = key_component(main_slot)
    scale = k_scale * (math.log2(math.e) / 16)
    scales = jnp.broadcast_to(jnp.stack((scale, v_scale))[:, None], (2, rows)).astype(
        jnp.float32
    )

    def kernel(
        pages,
        sizes,
        q,
        g,
        masks,
        pool,
        weight,
        scale_ref,
        kv_scale,
        out,
        maximum,
        mass,
        acc,
        resident,
        keys,
        values,
        sem,
    ):
        block = pl.program_id(0)

        @pl.when(block == 0)
        def stage_pages():
            # Independent K and V transfers skip the other layer and land
            # in token order. No interleaved staging or byte extraction.
            transfers = []
            for p in range(n_pages):
                start = page_size * p
                n = min(page_size, end - start)
                for side in range(2):
                    transfers.append(
                        pltpu.async_copy(
                            pool.at[pages[p], component + side, pl.ds(0, n // 4)],
                            resident.at[side, pl.ds(start // 4, n // 4)],
                            sem.at[2 * p + side],
                        )
                    )
            for dma in transfers:
                dma.wait()

            @pl.loop(0, num_tiles)
            def convert(i):
                span = pl.ds(i * kv_rows, kv_rows)
                groups = pl.ds(i * (kv_rows // 4), kv_rows // 4)
                key = resident[0, groups].reshape(kv_rows, 256).astype(jnp.bfloat16)
                value = resident[1, groups].reshape(kv_rows, 256).astype(jnp.bfloat16)
                keys[span, :] = key
                values[:, span] = value.T

        def load_tile(slot, dense):
            span = pl.ds(slot * kv_rows, kv_rows)
            return slot, keys[span, :], values[:, span]

        dense = (
            block < dense_rows // q_rows
            if 0 < dense_rows < tokens
            else dense_rows == tokens
        )

        heads = _attend_block(
            q,
            g,
            masks,
            start_position + block * q_rows,
            sizes[block],
            dense,
            load_tile,
            kv_rows,
            kv_scale[0, :],
            kv_scale[1, :],
            maximum,
            mass,
            acc,
        )

        out[...] = (
            heads
            if weight is None
            else project_tile(
                heads.reshape(q_rows, 768),
                weight[...],
                None if scale_ref is None else scale_ref[...],
            )
        )

    input_spec = pl.BlockSpec((3, q_rows, 256), lambda b, *_: (0, b, 0))
    if o_proj_weight is None:
        weight_spec = None
        output_spec = pl.BlockSpec((q_rows, 3, 256), lambda b, *_: (b, 0, 0))
        output_shape = (tokens, 3, 256)
    else:
        weight_spec = pl.BlockSpec(o_proj_weight.shape, lambda *_: (0, 0))
        output_spec = pl.BlockSpec((q_rows, 2560), lambda b, *_: (b, 0))
        output_shape = (tokens, 2560)
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(num_blocks,),
            in_specs=[
                input_spec,
                input_spec,
                None
                if bits is None
                else pl.BlockSpec(
                    (1, words, q_rows),
                    lambda b, *_: (
                        jnp.clip(b - dense_rows // q_rows, 0, bits.shape[0] - 1),
                        0,
                        0,
                    ),
                ),
                pl.BlockSpec(memory_space=pltpu.HBM),
                weight_spec,
                pl.BlockSpec((2560,), lambda *_: (0,))
                if output_scale is not None
                else None,
                pl.BlockSpec(scales.shape, lambda b, *_: (0, 0)),
            ],
            out_specs=output_spec,
            scratch_shapes=[
                pltpu.VMEM((rows,), jnp.float32),
                pltpu.VMEM((rows,), jnp.float32),
                pltpu.VMEM((256, rows), jnp.float32),
                pltpu.VMEM((2, end // 4, 4, 256), cache.dtype),
                pltpu.VMEM((end, 256), jnp.bfloat16),
                pltpu.VMEM((256, end), jnp.bfloat16),
                pltpu.SemaphoreType.DMA((2 * n_pages,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=63 * 1024**2
        ),
        out_shape=jax.ShapeDtypeStruct(output_shape, jnp.bfloat16),
        name="qsa_contiguous_prefill",
    )(
        table.reshape(-1),
        counts,
        query.transpose(1, 0, 2),
        gate.transpose(1, 0, 2),
        bits,
        cache.reshape(len(cache), 4, page_size // 4, 4, 256),
        o_proj_weight,
        output_scale,
        scales,
    )


def streamed_dense(q, g, ids, table, cache, w, *, history, main_slot, k_scale, v_scale):
    """Dense online softmax over 2K KV tiles with a per-query selection mask.

    The caller proves a complete 8K chunk and a 2K-aligned prefix. The
    table may span a larger bucket. Only the causal KV tiles are read.
    """
    rows, depth, kv = 1024, 2, 2048
    component = key_component(main_slot)

    t = len(q)
    blocks = t // rows
    words = ids.shape[1]
    page = cache.shape[1]
    if t != 8192 or page % 256 or ids.shape[0] != t:
        raise ValueError("Expected an aligned 8K chunk with one mask per row")
    masks = ids.reshape(blocks, rows, words).transpose(0, 2, 1)
    counts = (history + (jnp.arange(blocks) + 1) * rows + kv - 1) // kv
    positions = jnp.asarray(history, jnp.int32).reshape(1)
    scales = jnp.broadcast_to(
        jnp.array([k_scale * math.log2(math.e) / 16, v_scale], jnp.float32)[:, None],
        (2, 3 * rows),
    )
    slots = depth + 1

    def kernel(
        pages,
        positions,
        counts,
        query,
        gate,
        mask,
        pool,
        weight,
        scale,
        out,
        maximum,
        mass,
        acc,
        ring,
        sem,
    ):
        b = pl.program_id(0)
        count = counts[b]
        pos = positions[0] + b * rows

        def transfer(i, wait):
            for stripe in range(kv // 256):
                token = i * kv + stripe * 256
                page_id = pages[token // page]
                for side in range(2):
                    dma = pltpu.make_async_copy(
                        pool.at[
                            page_id, component + side, pl.ds((token % page) // 4, 64)
                        ],
                        ring.at[i % slots, side, pl.ds(stripe * 64, 64)],
                        sem.at[i % slots],
                    )
                    if wait:
                        dma.wait()
                    else:
                        dma.start()

        @pl.loop(0, jnp.minimum(count, depth))
        def prime(i):
            transfer(i, False)

        def load(i, dense):
            transfer(i, True)

            @pl.when(i + depth < count)
            def prefetch():
                transfer(i + depth, False)

            k, v = (ring[i % slots, side].reshape(kv, 256) for side in range(2))
            return i, k.astype(jnp.bfloat16), v.astype(jnp.bfloat16).T

        heads = _attend_block(
            query,
            gate,
            mask,
            pos,
            count,
            False,
            load,
            kv,
            scale[0, :],
            scale[1, :],
            maximum,
            mass,
            acc,
        )
        out[...] = project_tile(heads.reshape(rows, 768), weight[...], None)

    spec = pl.BlockSpec((3, rows, 256), lambda b, *_: (0, b, 0))
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(blocks,),
            in_specs=[
                spec,
                spec,
                pl.BlockSpec(
                    (1, words, rows),
                    lambda b, *_: (b, 0, 0),
                    pipeline_mode=pl.Buffered(1),
                ),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(w.shape, lambda *_: (0, 0)),
                pl.BlockSpec(scales.shape, lambda *_: (0, 0)),
            ],
            out_specs=pl.BlockSpec(
                (rows, 2560), lambda b, *_: (b, 0), pipeline_mode=pl.Buffered(1)
            ),
            scratch_shapes=[
                pltpu.VMEM((3 * rows,), jnp.float32),
                pltpu.VMEM((3 * rows,), jnp.float32),
                pltpu.VMEM((256, 3 * rows), jnp.float32),
                pltpu.VMEM((slots, 2, kv // 4, 4, 256), cache.dtype),
                pltpu.SemaphoreType.DMA((slots,)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=63 * 1024**2
        ),
        out_shape=jax.ShapeDtypeStruct((t, 2560), jnp.bfloat16),
        name="dense_prefill",
    )(
        table.reshape(-1),
        positions,
        counts,
        q.transpose(1, 0, 2),
        g.transpose(1, 0, 2),
        masks,
        cache.reshape(len(cache), 4, page // 4, 4, 256),
        w,
        scales,
    )
