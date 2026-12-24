# SPDX-License-Identifier: Apache-2.0
"""Target TP8 QSA over the framework's native, optionally paired FP8 pool."""

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from ..pooled_qsa import select_blocks, token_shard_selection
from ..qsa_rpa import dcp_combine, dcp_combine_own, selected_tokens
from ..request_types import short_request_prefix_tokens
from . import (
    Weights,
    attend,
    attention,
    kv_prefill,
    project_output,
    qsa_layer,
    qsa_prefill,
    query_gate,
)
from .cache import page_size
from .qsa_contiguous_prefill import (
    DENSE_HISTORY_LIMIT,
    MASK_LIMIT,
    dense_history,
)


def _attend_mixed(
    q: jax.Array,
    g: jax.Array,
    blocks: jax.Array,
    lengths: jax.Array,
    req: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    main: jax.Array,
    cache: jax.Array,
    wo: jax.Array,
    output_scale: jax.Array | None,
    *,
    max_query_len: int,
    mask_max_len: int,
    k_scale: float,
    v_scale: float,
    main_slot: int,
    return_selected: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    tokens = len(q)
    common = dict(k_scale=k_scale, v_scale=v_scale, main_slot=main_slot)
    sel = (
        selected_tokens(blocks, lengths, 2048, 4)
        if return_selected
        else jnp.empty((0, 0), jnp.int32)
    )
    capacity = len(context) * max_query_len
    if tokens > max(128, capacity):
        # Short rows consume the same four-token cache as prefill.
        # Clipping starts removes whole requests without shifting Q/G,
        # copying cache pages or expanding the table to T rows.
        prefix = short_request_prefix_tokens(starts, capacity)
        live = jnp.arange(capacity) < prefix
        y, cache = qsa_prefill(
            q,
            g,
            blocks,
            jnp.maximum(starts, prefix),
            context,
            main,
            cache,
            wo,
            output_scale=output_scale,
            mask_max_len=mask_max_len,
            **common,
        )

        def _with_short():
            short_heads = attention.qsa(
                q[:capacity],
                g[:capacity],
                blocks[:capacity],
                jnp.where(live, lengths[:capacity], 0),
                main[req[:capacity]],
                cache,
                **common,
            )
            short_out = project_output(short_heads, wo, output_scale)
            return y.at[:capacity].set(
                jnp.where(live[:, None], short_out, y[:capacity])
            )

        if isinstance(prefix, jax.core.Tracer):
            y = jax.lax.cond(prefix > 0, _with_short, lambda: y)
        elif int(prefix) > 0:
            y = _with_short()
        cache, y = jax.lax.optimization_barrier((cache, y))
        return cache, y, sel
    heads = attention.qsa(q, g, blocks, lengths, main[req], cache, **common)
    y = project_output(heads, wo, output_scale)
    cache, y = jax.lax.optimization_barrier((cache, y))
    return cache, y, sel


def _attend_mixed_dcp(
    q_pair: jax.Array,
    blocks: jax.Array,
    lengths: jax.Array,
    req: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    main: jax.Array,
    cache: jax.Array,
    dcp_rank: jax.Array,
    *,
    dcp_size: int,
    max_query_len: int,
    mask_max_len: int,
    k_scale: float,
    v_scale: float,
    main_slot: int,
    return_selected: bool = True,
    key_norm_bound: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    tokens = len(q_pair)
    common = dict(
        k_scale=k_scale,
        v_scale=v_scale,
        main_slot=main_slot,
        dcp=(dcp_rank, dcp_size),
        return_lse=True,
    )
    sel = (
        selected_tokens(blocks, lengths, 2048, 4)
        if return_selected
        else jnp.empty((0, 0), jnp.int32)
    )
    capacity = len(context) * max_query_len
    if tokens > max(128, capacity):
        prefix = short_request_prefix_tokens(starts, capacity)
        live = jnp.arange(capacity) < prefix
        out_f32, lse_f32, cache = qsa_prefill(
            q_pair,
            None,
            blocks,
            jnp.maximum(starts, prefix),
            context,
            main,
            cache,
            None,
            mask_max_len=mask_max_len,
            key_norm_bound=key_norm_bound,
            **common,
        )

        def _with_short():
            s_out, s_lse = attention.qsa(
                q_pair[:capacity],
                None,
                blocks[:capacity],
                jnp.where(live, lengths[:capacity], 0),
                main[req[:capacity]],
                cache,
                starts=jnp.minimum(starts, prefix),
                req_table=main,
                **common,
            )
            merged_out = out_f32.at[:capacity].set(
                jnp.where(live[:, None, None], s_out, out_f32[:capacity])
            )
            merged_lse = lse_f32.at[:capacity].set(
                jnp.where(live[:, None], s_lse, lse_f32[:capacity])
            )
            return merged_out, merged_lse

        if isinstance(prefix, jax.core.Tracer):
            out_f32, lse_f32 = jax.lax.cond(
                prefix > 0, _with_short, lambda: (out_f32, lse_f32)
            )
        elif int(prefix) > 0:
            out_f32, lse_f32 = _with_short()
        cache, out_f32, lse_f32 = jax.lax.optimization_barrier(
            (cache, out_f32, lse_f32)
        )
        return cache, out_f32, lse_f32, sel
    out_f32, lse_f32 = attention.qsa(
        q_pair,
        None,
        blocks,
        lengths,
        main[req],
        cache,
        starts=jnp.minimum(starts, tokens),
        req_table=main,
        **common,
    )
    cache, out_f32, lse_f32 = jax.lax.optimization_barrier((cache, out_f32, lse_f32))
    return cache, out_f32, lse_f32, sel


def tp8_qsa_step(
    hidden: jax.Array,
    wqg: jax.Array,
    wk: jax.Array,
    wv: jax.Array,
    wi: jax.Array,
    wo: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    qg_scale: jax.Array | None = None,
    key_scale: jax.Array | None = None,
    value_scale: jax.Array | None = None,
    index_scale: jax.Array | None = None,
    output_scale: jax.Array | None = None,
    compress_ratio: int = 4,
    token_topk: int = 2048,
    norm_eps: float = 1e-6,
    rotary_dim: int = 64,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
    mask_max_len: int = MASK_LIMIT,
    return_selected: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """All ranks see all requests. The caller reduces the O-projection once."""
    if (compress_ratio, token_topk, norm_eps, rotary_dim) != (4, 2048, 1e-6, 64):
        raise ValueError("Unsupported TP8 QSA indexer or rotary geometry")
    tokens = len(hidden)
    main = main_table.reshape(len(context), -1)
    comp = compressed_table.reshape(len(context), -1)
    ring = ring_ids.reshape(len(context), -1)[:, 0]
    weights = Weights(wqg, wk, wv, wi, wo, nq, nk, niq, nik)
    scales = (qg_scale, key_scale, value_scale, index_scale, output_scale)
    weights.validate(scales)
    size = page_size(pool)
    common = dict(k_scale=k_scale, v_scale=v_scale, main_slot=main_slot)
    writes = dict(**common, compressed_slot=compressed_slot)
    limit = min(262144, min(main.shape[1], comp.shape[1]) * size, len(trig))

    custom_limits = mask_max_len != MASK_LIMIT
    split_long = tokens > 8192 and limit > mask_max_len and not custom_limits

    def packed(cache):
        # All requests write the same grouped layout, including partial
        # groups at a cached prefix or a packed request boundary.
        cache, iq, req, lengths = kv_prefill.project_and_write(
            hidden,
            weights.kv,
            positions,
            trig,
            cache,
            starts,
            context,
            ring,
            main,
            comp,
            scales=scales[1:4],
            max_query_len=max_query_len,
            **writes,
        )

        def long_prefill(cache):
            # Reuse the same updated pool for all chunks. A split through a
            # request advances its context but never resets the causal mask.
            ys, ids = [], []
            for base in range(0, tokens, 8192):
                stop = min(base + 8192, tokens)
                rows = slice(base, stop)
                offsets = jnp.clip(starts - base, 0, stop - base)
                past = context + jnp.clip(base - starts[:-1], 0, jnp.diff(starts))
                scores = kv_prefill.packed_scores(
                    iq[rows],
                    cache,
                    comp,
                    offsets,
                    past,
                    capacity=pl.cdiv(limit, 4),
                    slot=compressed_slot,
                )
                _, y, chosen = attend(
                    hidden[rows],
                    weights,
                    positions[rows],
                    trig,
                    cache,
                    scores,
                    jnp.minimum(lengths[rows] // 4, scores.shape[1]),
                    lengths[rows],
                    offsets,
                    past,
                    main,
                    scales=scales,
                    **common,
                )
                ys.append(y)
                ids.append(chosen)
            return (
                cache,
                jnp.concatenate(ys),
                jnp.concatenate(ids)
                if return_selected
                else jnp.empty((0, 0), jnp.int32),
            )

        def mixed(cache):
            # Bound short-path metadata by the live dispatch range even
            # when the server has allocated a full 256K page table.
            cols = pl.cdiv(mask_max_len, size) if split_long else main.shape[1]
            blocks = select_blocks(
                iq,
                cache,
                lengths,
                comp[:, :cols],
                req,
                starts,
                context,
                ratio=4,
                block_topk=512,
                slot=compressed_slot,
                max_query_len=max_query_len,
            )
            q, g = query_gate(hidden, wqg, nq, positions, trig, scale=qg_scale)
            return _attend_mixed(
                q,
                g,
                blocks,
                lengths,
                req,
                starts,
                context,
                main[:, :cols],
                cache,
                wo,
                output_scale,
                max_query_len=max_query_len,
                mask_max_len=mask_max_len,
                return_selected=return_selected,
                **common,
            )

        if split_long:
            return jax.lax.cond(
                jnp.any(lengths > mask_max_len), long_prefill, mixed, cache
            )
        return mixed(cache)

    def prefill(cache, width=tokens, *, past=None, dense=False):
        end = width if past is None else limit
        if dense:
            end = min(limit, DENSE_HISTORY_LIMIT + tokens)
        pages = pl.cdiv(end, size)
        cache, y, ids = qsa_layer(
            hidden[:width],
            weights,
            trig,
            cache,
            main[:1, :pages],
            comp[:1, :pages],
            ring[:1],
            end_position=end,
            start_position=past,
            stream_dense=dense,
            scales=scales,
            **writes,
        )
        extra = ((0, tokens - width), (0, 0))
        sel_out = (
            jnp.pad(ids, extra, constant_values=-1)
            if return_selected
            else jnp.empty((0, 0), jnp.int32)
        )
        return cache, jnp.pad(y, extra), sel_out

    # One transfer per 128-token tile requires a page-aligned tile origin.
    # The runtime prefix may be anywhere in the allocated page table.
    if tokens % 1024 or tokens > limit or tokens > 16384 or custom_limits:
        return packed(pool)
    single = (starts[0] == 0) & (starts[1] == starts[-1])
    idx = jnp.arange(tokens, dtype=jnp.int32)
    single &= jnp.all((idx >= starts[1]) | (positions == context[0] + idx))
    fresh = single & (context[0] == 0)
    mode = jnp.where(fresh & (starts[1] == tokens), 1, 0)
    paths: list[Callable] = [packed, prefill]
    if tokens in (4096, 8192):
        width = 3 * tokens // 4
        mode = jnp.where(fresh & (starts[1] == width), len(paths), mode)
        paths.append(lambda c: prefill(c, width))
    if limit > tokens:
        cached = single & (starts[1] == tokens) & (context[0] > 0)
        cached &= (context[0] % 128 == 0) & (context[0] <= limit - tokens)
        pool_bytes = math.prod(pool.shape) * jnp.dtype(pool.dtype).itemsize
        if pool_bytes <= 16 * 2**30:
            mode = jnp.where(cached, len(paths), mode)
            paths.append(lambda c: prefill(c, past=context[0]))
        if (
            tokens == 8192
            and size % 256 == 0
            and output_scale is None
            and limit >= 16384
        ):
            mode = jnp.where(cached & dense_history(context[0]), len(paths), mode)
            paths.append(lambda c: prefill(c, past=context[0], dense=True))
    return jax.lax.switch(mode, paths, pool)


def tp8_qsa_token_select_step(
    hidden: jax.Array,
    wqg: jax.Array,
    wk: jax.Array,
    wv: jax.Array,
    wi: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    shard_index: jax.Array,
    qg_scale: jax.Array | None = None,
    key_scale: jax.Array | None = None,
    value_scale: jax.Array | None = None,
    index_scale: jax.Array | None = None,
    compress_ratio: int = 4,
    token_topk: int = 2048,
    norm_eps: float = 1e-6,
    rotary_dim: int = 64,
    shard_size: int = 8,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Write KV/indexer caches, project Q/G and score this TP rank's token shard."""
    if (compress_ratio, token_topk, norm_eps, rotary_dim) != (4, 2048, 1e-6, 64):
        raise ValueError("Unsupported TP8 QSA indexer or rotary geometry")
    main = main_table.reshape(len(context), -1)
    comp = compressed_table.reshape(len(context), -1)
    ring = ring_ids.reshape(len(context), -1)[:, 0]
    dummy_wo = jnp.zeros((768, 2560), jnp.bfloat16)
    weights = Weights(wqg, wk, wv, wi, dummy_wo, nq, nk, niq, nik)
    weights.validate((qg_scale, key_scale, value_scale, index_scale, None))
    cache, iq, req, lengths = kv_prefill.project_and_write(
        hidden,
        weights.kv,
        positions,
        trig,
        pool,
        starts,
        context,
        ring,
        main,
        comp,
        scales=(key_scale, value_scale, index_scale),
        max_query_len=max_query_len,
        k_scale=k_scale,
        v_scale=v_scale,
        main_slot=main_slot,
        compressed_slot=compressed_slot,
    )
    q, g = query_gate(hidden, wqg, nq, positions, trig, scale=qg_scale)

    def _select(q_shard, *, lengths, req, starts, context, max_query_len):
        return select_blocks(
            q_shard,
            cache,
            lengths,
            comp,
            req,
            starts,
            context,
            ratio=4,
            block_topk=512,
            slot=compressed_slot,
            max_query_len=max_query_len,
        )

    blocks = token_shard_selection(
        _select,
        iq,
        lengths,
        req,
        starts,
        context,
        max_query_len,
        (shard_index, shard_size),
    )
    return cache, q, g, lengths, req, blocks


def tp8_qsa_token_attend_step(
    q: jax.Array,
    g: jax.Array,
    blocks: jax.Array,
    lengths: jax.Array,
    req: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    main_table: jax.Array,
    pool: jax.Array,
    wo: jax.Array,
    output_scale: jax.Array | None = None,
    compress_ratio: int = 4,
    token_topk: int = 2048,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    main_slot: int = -1,
    max_query_len: int = 1,
    mask_max_len: int = MASK_LIMIT,
    return_selected: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Attend all tokens with all-gathered Top-512 block IDs on local TP8 KV planes."""
    if (compress_ratio, token_topk) != (4, 2048):
        raise ValueError("Unsupported TP8 QSA attention geometry")
    main = main_table.reshape(len(context), -1)
    return _attend_mixed(
        q,
        g,
        blocks,
        lengths,
        req,
        starts,
        context,
        main,
        pool,
        wo,
        output_scale,
        max_query_len=max_query_len,
        mask_max_len=mask_max_len,
        k_scale=k_scale,
        v_scale=v_scale,
        main_slot=main_slot,
        return_selected=return_selected,
    )


def tp8_qsa_dcp_select_step(
    hidden: jax.Array,
    wqg: jax.Array,
    wk: jax.Array,
    wv: jax.Array,
    wi: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    dcp_rank: jax.Array,
    qg_scale: jax.Array | None = None,
    key_scale: jax.Array | None = None,
    value_scale: jax.Array | None = None,
    index_scale: jax.Array | None = None,
    compress_ratio: int = 4,
    token_topk: int = 2048,
    norm_eps: float = 1e-6,
    rotary_dim: int = 64,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Write owned DCP-2 plane-major KV + indexer caches, project Q/G and score."""
    if (compress_ratio, token_topk, norm_eps, rotary_dim) != (4, 2048, 1e-6, 64):
        raise ValueError("Unsupported TP8 QSA indexer or rotary geometry")
    main = main_table.reshape(len(context), -1)
    comp = compressed_table.reshape(len(context), -1)
    ring = ring_ids.reshape(len(context), -1)[:, 0]
    dummy_wo = jnp.zeros((768, 2560), jnp.bfloat16)
    weights = Weights(wqg, wk, wv, wi, dummy_wo, nq, nk, niq, nik)
    weights.validate((qg_scale, key_scale, value_scale, index_scale, None))
    cache, iq, req, lengths = kv_prefill.project_and_write(
        hidden,
        weights.kv,
        positions,
        trig,
        pool,
        starts,
        context,
        ring,
        main,
        comp,
        scales=(key_scale, value_scale, index_scale),
        max_query_len=max_query_len,
        k_scale=k_scale,
        v_scale=v_scale,
        main_slot=main_slot,
        compressed_slot=compressed_slot,
        dcp=(dcp_rank, dcp_size),
    )
    q, g = query_gate(hidden, wqg, nq, positions, trig, scale=qg_scale)
    blocks = select_blocks(
        iq,
        cache,
        lengths,
        comp,
        req,
        starts,
        context,
        ratio=4,
        block_topk=512,
        slot=compressed_slot,
        max_query_len=max_query_len,
    )
    return cache, q, g, lengths, req, blocks


def tp8_qsa_token_select_dcp_step(
    hidden: jax.Array,
    wqg: jax.Array,
    wk: jax.Array,
    wv: jax.Array,
    wi: jax.Array,
    nq: jax.Array,
    nk: jax.Array,
    niq: jax.Array,
    nik: jax.Array,
    positions: jax.Array,
    trig: jax.Array,
    pool: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    ring_ids: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    shard_index: jax.Array,
    dcp_rank: jax.Array,
    qg_scale: jax.Array | None = None,
    key_scale: jax.Array | None = None,
    value_scale: jax.Array | None = None,
    index_scale: jax.Array | None = None,
    compress_ratio: int = 4,
    token_topk: int = 2048,
    norm_eps: float = 1e-6,
    rotary_dim: int = 64,
    shard_size: int = 8,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    max_query_len: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Write owned DCP-2 plane-major KV + indexer caches and score this token shard."""
    if (compress_ratio, token_topk, norm_eps, rotary_dim) != (4, 2048, 1e-6, 64):
        raise ValueError("Unsupported TP8 QSA indexer or rotary geometry")
    main = main_table.reshape(len(context), -1)
    comp = compressed_table.reshape(len(context), -1)
    ring = ring_ids.reshape(len(context), -1)[:, 0]
    dummy_wo = jnp.zeros((768, 2560), jnp.bfloat16)
    weights = Weights(wqg, wk, wv, wi, dummy_wo, nq, nk, niq, nik)
    weights.validate((qg_scale, key_scale, value_scale, index_scale, None))
    cache, iq, req, lengths = kv_prefill.project_and_write(
        hidden,
        weights.kv,
        positions,
        trig,
        pool,
        starts,
        context,
        ring,
        main,
        comp,
        scales=(key_scale, value_scale, index_scale),
        max_query_len=max_query_len,
        k_scale=k_scale,
        v_scale=v_scale,
        main_slot=main_slot,
        compressed_slot=compressed_slot,
        dcp=(dcp_rank, dcp_size),
    )
    q, g = query_gate(hidden, wqg, nq, positions, trig, scale=qg_scale)

    def _select(q_shard, *, lengths, req, starts, context, max_query_len):
        return select_blocks(
            q_shard,
            cache,
            lengths,
            comp,
            req,
            starts,
            context,
            ratio=4,
            block_topk=512,
            slot=compressed_slot,
            max_query_len=max_query_len,
        )

    blocks = token_shard_selection(
        _select,
        iq,
        lengths,
        req,
        starts,
        context,
        max_query_len,
        (shard_index, shard_size),
    )
    return cache, q, g, lengths, req, blocks


def tp8_qsa_dcp_attend_step(
    q_pair: jax.Array,
    blocks: jax.Array,
    lengths: jax.Array,
    req: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    main_table: jax.Array,
    pool: jax.Array,
    dcp_rank: jax.Array,
    compress_ratio: int = 4,
    token_topk: int = 2048,
    dcp_size: int = 2,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    main_slot: int = -1,
    max_query_len: int = 1,
    mask_max_len: int = MASK_LIMIT,
    return_selected: bool = True,
    key_norm_bound: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Attend pair queries against this DCP rank's owned plane-major KV pages."""
    if (compress_ratio, token_topk) != (4, 2048):
        raise ValueError("Unsupported TP8 QSA attention geometry")
    main = main_table.reshape(len(context), -1)
    return _attend_mixed_dcp(
        q_pair,
        blocks,
        lengths,
        req,
        starts,
        context,
        main,
        pool,
        dcp_rank,
        dcp_size=dcp_size,
        max_query_len=max_query_len,
        mask_max_len=mask_max_len,
        k_scale=k_scale,
        v_scale=v_scale,
        main_slot=main_slot,
        return_selected=return_selected,
        key_norm_bound=key_norm_bound,
    )


def tp8_qsa_dcp_combine_own_project_step(
    out_mine: jax.Array,
    lse_mine: jax.Array,
    gate: jax.Array,
    wo: jax.Array,
    output_scale: jax.Array | None = None,
) -> jax.Array:
    """Merge pair partials for local heads, gate, and run BF16/FP8 O-projection."""
    gated = dcp_combine_own(out_mine, lse_mine, gate)
    return project_output(gated, wo, output_scale)


def tp8_qsa_dcp_combine_full_project_step(
    out_pair: jax.Array,
    lse_pair: jax.Array,
    gate: jax.Array,
    dcp_rank: jax.Array,
    wo: jax.Array,
    output_scale: jax.Array | None = None,
) -> jax.Array:
    """Merge gathered pair partials for local heads, gate, and run O-projection."""
    gated = dcp_combine(out_pair, lse_pair, gate, dcp_rank)
    return project_output(gated, wo, output_scale)
