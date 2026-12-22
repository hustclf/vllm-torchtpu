# SPDX-License-Identifier: Apache-2.0
"""Three-head TP8 QSA for Qwen3.8. Outputs are local projection partials."""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from ..qsa import _token_metadata
from . import (
    attention,
    kv_prefill,
    qsa_contiguous_prefill,
    qsa_paged_prefill,
)
from .cache import page_size
from .projection import project_output
from .qg_proj import query_gate
from .qsa_prefill import _stream_prefill
from .qsa_prefill import qsa_prefill as qsa_prefill
from .topk_gather import _RESIDENT_GROUPS, _resident_eligible, topk_gather


class Weights(NamedTuple):
    """Rank-local input-major weights and replicated indexer/norms."""

    qg: jax.Array
    key: jax.Array
    value: jax.Array
    index: jax.Array
    output: jax.Array
    nq: jax.Array
    nk: jax.Array
    niq: jax.Array
    nik: jax.Array

    @property
    def kv(self):
        return (self.key, self.value, self.index, self.nk, self.niq, self.nik)

    def validate(self, scales):
        if tuple(w.shape for w in self) != (
            (2560, 1536),
            (2560, 256),
            (2560, 256),
            (2560, 640),
            (768, 2560),
            (256,),
            (256,),
            (128,),
            (128,),
        ):
            raise ValueError(
                "Expected TP8 weights for 3 Q heads, 1 KV head and a replicated indexer"
            )
        if any(w.dtype != jnp.bfloat16 for w in self[5:]):
            raise ValueError("Expected BF16 norms")
        for w, s in zip(self[:5], scales, strict=True):
            if s is None and w.dtype == jnp.bfloat16:
                continue
            if (
                s is None
                or w.dtype != jnp.float8_e4m3fn
                or s.dtype != jnp.float32
                or s.shape != (w.shape[1],)
            ):
                raise ValueError("E4M3 projections require per-column FP32 scales")


BF16 = (None,) * 5


def attend(
    x,
    w,
    positions,
    rope,
    pool,
    scores,
    counts,
    lengths,
    starts,
    context,
    table,
    *,
    main_slot,
    k_scale,
    v_scale,
    scales=BF16,
    all_full=False,
    prefill_start=None,
    stream_dense=False,
):
    # Synchronize the producers once. Selection and Q/G then have independent
    # SC and TC operands until the attention join.
    pool, x = jax.lax.optimization_barrier((pool, x))
    contiguous = (
        isinstance(prefill_start, int)
        and prefill_start + len(x) <= qsa_contiguous_prefill.MASK_LIMIT
    )
    # Fresh BF16 chunks can stream the cache one 512-token tile at a time.
    # The pipeline builds its own bitmap while prefetching the next tile.
    fresh = contiguous and prefill_start == 0 and scales[4] is None
    pool_bytes = math.prod(pool.shape) * jnp.dtype(pool.dtype).itemsize
    indices_only = (
        stream_dense or contiguous or len(table) > 1 or pool_bytes > 16 * 2**30
    )

    def select(full, max_groups=None):
        gathered, selected = topk_gather(
            scores,
            counts,
            pool,
            starts,
            context,
            table,
            all_full=full,
            max_groups=max_groups,
            main_slot=main_slot,
            indices_only=indices_only,
            return_mask=stream_dense
            or (contiguous and not fresh and scores.shape[1] > 512),
        )

        q, g = query_gate(x, w.qg, w.nq, positions, rope, scale=scales[0])
        # Join the streams after Q/G. Reading TopK earlier lets
        # XLA move the SC wait ahead of the independent projection.
        return jax.lax.optimization_barrier((q, g, gathered, selected))

    groups = min(scores.shape[1], _RESIDENT_GROUPS)
    if (
        prefill_start is not None
        and not isinstance(prefill_start, int)
        and not indices_only
        and _resident_eligible(len(x), groups, len(table))
    ):
        # Serving sizes the score buffer for the sequence limit. Bound each
        # SC transfer by the live prefix without copying a slice of the buffer.
        fits = (prefill_start >= 2048) & (prefill_start + len(x) <= 4 * groups)
        q, g, gathered, selected = jax.lax.cond(
            fits, lambda: select(True, groups), lambda: select(False)
        )
    else:
        q, g, gathered, selected = select(all_full)
    if stream_dense:
        y = qsa_contiguous_prefill.streamed_dense(
            q,
            g,
            gathered,
            table,
            pool,
            w.output,
            history=prefill_start,
            main_slot=main_slot,
            k_scale=k_scale,
            v_scale=v_scale,
        )
    elif fresh:
        y = _stream_prefill(
            q,
            g,
            gathered,
            starts,
            table,
            pool,
            w.output,
            limit=len(x),
            main_slot=main_slot,
            k_scale=k_scale,
            v_scale=v_scale,
        )
    elif prefill_start is not None:
        prefill = qsa_contiguous_prefill if contiguous else qsa_paged_prefill
        y = prefill.qsa(
            q,
            g,
            gathered,
            lengths,
            table,
            pool,
            k_scale=k_scale,
            v_scale=v_scale,
            main_slot=main_slot,
            start_position=prefill_start,
            o_proj_weight=w.output,
            output_scale=scales[4],
        )
    else:
        req, _, _ = _token_metadata(len(x), starts, context)
        rows = table[req]
        heads = attention.qsa(
            q,
            g,
            gathered,
            lengths,
            rows,
            pool,
            k_scale=k_scale,
            v_scale=v_scale,
            main_slot=main_slot,
        )
        y = project_output(heads, w.output, scales[4])
    return pool, y, selected


def qsa_layer(
    x,
    weights,
    rope,
    pool,
    main_table,
    compressed_table,
    ring_ids,
    *,
    end_position,
    start_position=None,
    stream_dense=False,
    compressed_slot=0,
    main_slot=-1,
    k_scale=1.0,
    v_scale=1.0,
    scales=BF16,
):
    """Aligned single-request prefill on native FP8 pages.

    With a device start_position, end_position is the static sequence limit.
    The caller checks alignment, contiguity and bounds before dispatch.
    """
    tokens, requests = len(x), len(ring_ids)
    pages = pl.cdiv(end_position, page_size(pool))
    if (
        x.shape != (tokens, 2560)
        or x.dtype != jnp.bfloat16
        or rope.ndim != 2
        or rope.dtype != jnp.bfloat16
        or rope.shape[0] < end_position
        or rope.shape[1:] != (128,)
        or main_table.shape != (requests, pages)
        or compressed_table.shape != main_table.shape
        or not 0 <= compressed_slot < 8
    ):
        raise ValueError("Invalid TP8 QSA inputs or page tables")
    weights.validate(scales)
    runtime = start_position is not None
    if (
        requests != 1
        or tokens % 1024
        or (not runtime and end_position % 1024)
        or end_position > 262144
    ):
        raise ValueError("Expected aligned single-request prefill")
    width = tokens // requests
    past = end_position - width
    if past < 0:
        raise ValueError("History cannot be negative")
    if runtime:
        past = start_position
    else:
        stream_dense = (
            tokens == 8192
            and page_size(pool) % 256 == 0
            and scales[4] is None
            and qsa_contiguous_prefill.dense_history(past)
        )
    starts = jnp.arange(requests + 1, dtype=jnp.int32) * width
    context = jnp.full((requests,), past, jnp.int32)
    opts = dict(
        compressed_slot=compressed_slot,
        main_slot=main_slot,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    # KV and Q/G share one absolute RoPE slice.
    rope = (
        jax.lax.dynamic_slice_in_dim(rope, past, tokens)
        if runtime
        else rope[past:end_position]
    )
    positions = None
    pool, scores, counts = kv_prefill.kv_proj_indexer_prefill(
        x,
        weights.key,
        weights.value,
        weights.index,
        weights.nk,
        weights.niq,
        weights.nik,
        rope,
        pool,
        main_table,
        compressed_table,
        ring_ids,
        capacity=pl.cdiv(end_position, 8192) * 2048 if runtime else end_position // 4,
        start_position=start_position,
        scales=scales[1:4],
        **opts,
    )
    lengths = past + jnp.arange(1, tokens + 1, dtype=jnp.int32)
    return attend(
        x,
        weights,
        positions,
        rope,
        pool,
        scores,
        counts,
        lengths,
        starts,
        context,
        main_table,
        main_slot=main_slot,
        k_scale=k_scale,
        v_scale=v_scale,
        scales=scales,
        stream_dense=stream_dense,
        all_full=stream_dense or (not runtime and past >= 2048),
        prefill_start=past,
    )
