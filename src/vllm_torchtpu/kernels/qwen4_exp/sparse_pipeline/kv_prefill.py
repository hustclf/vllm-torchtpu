# SPDX-License-Identifier: Apache-2.0
# Ported from tpu-infer-qwen38-flash-next, artifacts/kernel-opt-impl/
# kv_indexer/{prefill_score_dma_headmajor,prefill_transforms}.py.
# Causal phases for fresh and cached prefill.
"""Single-request, 1024-token-aligned prefill with resident weights and index K.

Caller checks a single contiguous request and nonaliasing page ownership.
Capacity bounds the number of visible groups. In serving, the absolute
start is a device scalar and only live pages are transferred. The manager
pool stores separate FP8 planes for K and V.
RoPE input is read-only BF16[T,128], selected once in X token order and
shared with Q/G. Absolute positions are implicit in the chunk geometry.
"""

import math

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ..pooled_qsa import qsa_cache_writes
from ..qsa import produce_index, produce_kv, quantize_kv
from . import kv_prefill_pipeline
from .cache import key_component
from .cache import page_size as pool_page_size
from .projection import project
from .qg_prefill import gemma_norm, rotate_query


def kv_proj_indexer_prefill(
    x: jax.Array,
    w_k: jax.Array,
    w_v: jax.Array,
    w_index_qk: jax.Array,
    norm_k: jax.Array,
    norm_iq: jax.Array,
    norm_ik: jax.Array,
    rope_cache: jax.Array,
    pool: jax.Array,
    main_table: jax.Array,
    compressed_table: jax.Array,
    ring_ids: jax.Array,
    *,
    capacity: int,
    start_position=None,
    scales=(None, None, None),
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    compressed_slot: int = 0,
    main_slot: int = -1,
    debug_checks: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Project one KV head per rank and the replicated four-head indexer.

    Write consecutive four-token K and V planes.
    The layout is static for the entire lifetime of a cache.
    """
    if (
        w_k.shape != (2560, 256)
        or w_v.shape != (2560, 256)
        or w_index_qk.shape != (2560, 640)
    ):
        raise ValueError("Expected one local KV head and a replicated TP8 indexer")
    t = x.shape[0]
    runtime = start_position is not None
    static_past = capacity * 4 - t
    if (
        x.shape != (t, 2560)
        or not t
        or t % 1024
        or static_past < 0
        or static_past % 1024
        or capacity > 65536
        or rope_cache.shape != (t, 128)
        or any(z.dtype != jnp.bfloat16 for z in (x, rope_cache))
    ):
        raise ValueError("Expected aligned BF16 prefill with one RoPE row per token")
    page_size = pool_page_size(pool)
    if (
        main_table.shape[0] != 1
        or main_table.shape[1] < pl.cdiv(t if runtime else capacity * 4, page_size)
        or compressed_table.shape != main_table.shape
        or ring_ids.shape != (1,)
        or not 0 <= compressed_slot < 8
    ):
        raise ValueError("Expected single-request TP8 page tables and a valid slot")
    table_width = _smem_row_width(main_table.shape[1])
    pad_cols = table_width - main_table.shape[1]
    main_1d = jnp.pad(main_table, ((0, 0), (0, pad_cols))).reshape(-1)
    comp_1d = jnp.pad(compressed_table, ((0, 0), (0, pad_cols))).reshape(-1)
    if runtime:
        ring_ids = jnp.concatenate((ring_ids, start_position.reshape(1)))
    ring_1d = jnp.pad(ring_ids, (0, 128 - len(ring_ids)))
    fresh = not runtime and static_past == 0
    tiles = t // 128
    phases = 8 if fresh and t == 8192 else (4 if t % 2048 == 0 else 2)
    # Stream large score matrices through two bounded VMEM buffers.
    wide = runtime or capacity > 8192
    if wide:
        phases = 1
    phase_width = t // (4 * phases)
    extra_sem = 32 + compressed_table.shape[1]
    component = key_component(main_slot)
    # Reserve full-row score buffers only for the 8K BF16 schedule.
    pipeline = (
        t == 8192
        and not wide
        and all(w.dtype == jnp.bfloat16 for w in (w_k, w_v, w_index_qk))
        and all(scale is None for scale in scales)
    )
    x_rows = kv_prefill_pipeline.ROWS if pipeline else 128
    score_rows = kv_prefill_pipeline.HALF if pipeline else 128
    band = math.gcd(capacity, 2048) if wide else capacity
    page_rows = page_size // 8
    flat = pool.reshape(-1, 4, 256)

    def body(
        mi,
        ii,
        ri,
        xr,
        wkr,
        wvr,
        wir,
        nkr,
        nqr,
        nir,
        rr,
        old,
        scale_refs,
        out,
        scores,
        counts,
        mt,
        it,
        rid,
        *buffers,
    ):
        xb, wkb, wvb, wib, *rest = buffers
        nk, nq, ni, rb, kbuf, main, sbuf, cb, ring, tags, sems = rest
        main_out = out
        out = out.bitcast(jnp.uint32).reshape((-1, 256))
        old = old.bitcast(jnp.uint32).reshape((-1, 256))

        def cp(src, dst, s):
            return pltpu.make_async_copy(src, dst, sems.at[s])

        meta = [
            cp(a, b, 7 + i) for i, (a, b) in enumerate(zip((mi, ii, ri), (mt, it, rid)))
        ]
        for c in meta:
            c.start()
        # Fetch just KI with the first X tile. The QI and main K/V
        # transfers can finish while earlier projections are running.
        norms = [cp(nkr, nk, 3), cp(nqr, nq, 4), cp(nir, ni, 5)]
        kv = [cp(wkr, wkb, 0), cp(wvr, wvb, 1)]
        stagger = pipeline and fresh
        if stagger:
            fixed = [cp(wir.at[:, 512:], wib.at[:, 512:], 2), *norms]
            qi = cp(wir.at[:, :512], wib.at[:, :512], 10)
        else:
            fixed = [cp(wir, wib, 2), *kv, *norms]
            qi = None

        def x_copy(group):
            slot = group % 2
            return cp(xr.at[pl.ds(group * x_rows, x_rows), :], xb.at[slot], 12 + slot)

        def inputs(i, wait):
            copies = [
                x_copy(i),
                cp(rr.at[pl.ds(i * x_rows, x_rows), :], rb.at[i % 2], 16 + i % 2),
            ]
            for c in copies:
                if wait:
                    c.wait()
                else:
                    c.start()

        if pipeline:
            fixed[0].start()
            inputs(0, False)
            for c in fixed[1:]:
                c.start()
        else:
            for c in fixed:
                c.start()
        for c in meta:
            c.wait()
        past = rid[1] if runtime else static_past
        history_pages = pl.cdiv(past, page_size)
        if not pipeline:

            @pl.loop(0, capacity // 256)
            def clear_keys(i):
                kbuf[pl.ds(pl.multiple_of(i * 128, 128), 128)] = jnp.zeros(
                    (128, 256), jnp.uint32
                )

        def history(p, wait):
            def transfer(n):
                columns = slice(None)
                c = cp(
                    old.at[
                        pl.ds(it[p] * page_size + compressed_slot * page_rows, n),
                        columns,
                    ],
                    kbuf.at[pl.ds(p * page_rows, n), :],
                    32 + p,
                )
                if wait:
                    c.wait()
                else:
                    c.start()

            tail = past // 8 - (history_pages - 1) * page_rows
            if runtime:
                tail = pl.multiple_of(tail, 16)
            if not runtime and history_pages == 1:
                transfer(tail)
            else:
                jax.lax.cond(
                    p == history_pages - 1,
                    lambda: transfer(tail),
                    lambda: transfer(page_rows),
                )

        if runtime or history_pages:
            jax.lax.fori_loop(0, history_pages, lambda p, _: history(p, False), None)
        tagcopy = cp(old.at[pl.ds(rid[0] * page_size + 2, 1), :], tags, 6)
        tagcopy.start()
        if qi is not None:
            qi.start()

        if pipeline:
            # Width grows monotonically. Unwritten suffixes stay masked.
            first = past // 4 + 256
            suffix = jnp.full((2, score_rows, capacity - first), -jnp.inf, jnp.float32)
            sbuf[:, :, first:] = jax.lax.bitcast_convert_type(suffix, jnp.int32)
        else:
            inputs(0, False)
        for c in fixed:
            c.wait()
        tagcopy.wait()
        if runtime or history_pages:
            jax.lax.fori_loop(0, history_pages, lambda p, _: history(p, True), None)
        norm = gemma_norm

        def normalize_key(z):
            if not fresh:
                return norm(z, nk[...])
            norm_keys_t[...] = z.T
            columns = norm_keys_t[...].astype(jnp.float32)
            inv_rms = jax.lax.rsqrt(jnp.mean(columns * columns, axis=0) + 1e-06)
            normalized = (
                columns * inv_rms[None, :] * (1 + nk[...].astype(jnp.float32))[:, None]
            )
            return normalized.astype(jnp.bfloat16).T

        if fresh:
            norm_keys_t = jax.empty_ref(
                jax.ShapeDtypeStruct((256, score_rows), x.dtype),
                memory_space=pltpu.VMEM,
            )

        def transfer_state(i, wait):
            # A tile may span disjoint physical pages. Each subcopy stays
            # inside one page. Main, compressed and count DMAs use separate
            # semaphores for each of the two live tiles.
            span = 256 if pipeline and page_size % 256 == 0 else 128
            slot = i % 2

            def submit(copy):
                if wait:
                    copy.wait()
                else:
                    copy.start()

            for j in range(x_rows // span):
                logical = past + i * x_rows + j * span
                page, offset = logical // page_size, logical % page_size
                start = mt[page] * page_size + offset // 4
                for side in range(2):
                    src = main.at[slot, side, pl.ds(j * span // 4, span // 4)]
                    addr = start + (component + side) * (page_size // 4)
                    dst = main_out.at[pl.ds(pl.multiple_of(addr, span // 4), span // 4)]
                    submit(cp(src, dst, 18 + slot))
                base = it[page] * page_size + compressed_slot * page_rows + offset // 8
                size = span // 8
                src = pl.ds(pl.multiple_of(logical // 8, size), size)
                dst = pl.ds(pl.multiple_of(base, size), size)
                submit(cp(kbuf.at[src, :], out.at[dst, :], 20 + slot))
            submit(cp(cb.at[slot], counts.at[pl.ds(i * x_rows, x_rows)], 24 + slot))

        def transfer_scores(i, wait):
            if wide:
                return
            copy = cp(
                sbuf.at[i % 2],
                scores.at[pl.ds(i * score_rows, score_rows), :],
                22 + i % 2,
            )
            if wait:
                copy.wait()
            else:
                copy.start()

        def finish_ring(raw):
            ring[...] = pltpu.bitcast(raw[-8:, :].reshape(4, 256), jnp.uint32)
            col = jnp.arange(256)[None, :]
            vals = past + t - 8 + col // 2
            tags[...] = jnp.where(
                col < 16,
                jnp.where(col % 2 == 0, vals, 0).astype(jnp.uint32),
                tags[...],
            )
            cp(ring, out.at[pl.ds(rid[0] * page_size, 2), :], 26).start()
            cp(tags, out.at[pl.ds(rid[0] * page_size + 2, 1), :], 27).start()

        def wait_ring():
            cp(ring, out.at[pl.ds(rid[0] * page_size, 2), :], 26).wait()
            cp(tags, out.at[pl.ds(rid[0] * page_size + 2, 1), :], 27).wait()

        if pipeline:
            if stagger:
                for c in kv:
                    c.start()

            def wait_weights(block, panel):
                if qi is None or panel not in (1, 3):
                    return

                @pl.when(block == 0)
                def wait():
                    if panel == 1:
                        qi.wait()
                    else:
                        for c in kv:
                            c.wait()

            kv_prefill_pipeline.run(
                t,
                past,
                buffers,
                k_scale=k_scale,
                v_scale=v_scale,
                inputs=inputs,
                wait_weights=wait_weights,
                transfer_state=transfer_state,
                transfer_scores=transfer_scores,
                normalize_key=normalize_key,
                finish_ring=finish_ring,
            )
            wait_ring()
            return

        sbuf[...] = jax.lax.bitcast_convert_type(
            jnp.full(sbuf.shape, -jnp.inf, jnp.float32), jnp.int32
        )

        panel = jax.ShapeDtypeStruct((128, 256), jnp.bfloat16)
        acc = [jax.empty_ref(panel, memory_space=pltpu.VMEM) for _ in range(5)]

        def project(group, *panels):
            a = xb[group % 2]
            for p in panels:
                if p < 2:
                    rhs = wkb[...] if p == 0 else wvb[...]
                elif p < 4:
                    rhs = wib[:, (p - 2) * 256 : (p - 1) * 256]
                else:
                    rhs = wib[:, 512:640]
                z = jnp.dot(a, rhs, preferred_element_type=jnp.float32)
                # Apply the 1210 output-column scale before the first
                # BF16 rounding. The last index panel is 128 columns.
                scale = scale_refs[min(p, 2)]
                if scale is not None:
                    col = max(0, p - 2) * 256
                    z *= scale[pl.ds(col, rhs.shape[1])][None, :]
                if p == 4:
                    z = jnp.concatenate(
                        (z, jnp.zeros((a.shape[0], 128), jnp.float32)), axis=1
                    )
                acc[p][...] = z.astype(acc[p].dtype)

        def finish_scores(z, limits, score_width):
            positive = jnp.maximum(z, 0)
            even = positive[0] + positive[2]
            odd = positive[1] + positive[3]
            reduced = even + odd
            return scale_and_mask(reduced, limits, score_width)

        def scale_and_mask(reduced, limits, score_width):
            value = reduced * jnp.float32(128 ** (-0.5))
            history_cols = 0 if wide else score_width - phase_width
            keep = (
                history_cols + jnp.arange(score_width - history_cols)[None, :]
                < limits[:, None]
            )
            tail = jnp.where(keep, value[:, history_cols:], -jnp.inf)
            masked = (
                jnp.concatenate((value[:, :history_cols], tail), axis=1)
                if history_cols
                else tail
            )
            return jax.lax.bitcast_convert_type(masked, jnp.int32)

        def visible_groups(i):
            # Each tile begins at a group boundary. A group's last token
            # includes that group in the selection.
            return past // 4 + i * 32 + (jnp.arange(128, dtype=jnp.int32) + 1) // 4

        def pack_state(i, cs, panel_rows, reclaimed=False):
            if not reclaimed:

                @pl.when(i >= 2)
                def reclaim_state():
                    transfer_state(i - 2, True)

            key = rotate_query(normalize_key(panel_rows(0)), cs)
            main[i % 2, 0] = quantize_kv(key, k_scale).reshape(-1, 4, 256)
            main[i % 2, 1] = quantize_kv(panel_rows(1), v_scale).reshape(-1, 4, 256)
            cb[i % 2] = visible_groups(i)
            transfer_state(i, False)

        if not fresh:
            saved_angles = jax.empty_ref(
                jax.ShapeDtypeStruct((128, 128), x.dtype), memory_space=pltpu.VMEM
            )

        # The next index projection can reuse its panels before K/V retires.
        def commit_previous(index, reclaimed=False):
            pack_state(
                index,
                saved_angles[...],
                lambda p: acc[p][...],
                reclaimed=reclaimed,
            )

        def tile(i, _, last=None, score_width=capacity, steady=False):
            if steady:
                transfer_state(i - 3, True)
                transfer_scores(i - 2, True)
            inputs(i, True)
            if last is None:

                @pl.when(i + 1 < tiles)
                def preload():
                    inputs(i + 1, False)
            elif not last:
                inputs(i + 1, False)
            group = i

            def panel_rows(panel):
                return acc[panel][...]

            cs = rb[i % 2]
            project(group, 2, 3, 4)
            if not fresh:
                if steady:
                    commit_previous(i - 1, reclaimed=True)
                else:
                    pl.when(i > 0)(lambda: commit_previous(i - 1))
                saved_angles[...] = cs
            project(group, 0)
            iq = []
            for p in (2, 3):
                z = panel_rows(p)
                for h in range(2):
                    iq.append(
                        rotate_query(
                            norm(z[:, h * 128 : (h + 1) * 128], nq[...]), cs, index=True
                        )
                    )
            lhs = jnp.concatenate(iq, axis=0)
            project(group, 1)
            raw = panel_rows(4)[:, :128]
            mean = (
                raw.astype(jnp.float32).reshape(32, 4, 128).sum(axis=1) * 0.25
            ).astype(jnp.bfloat16)
            # v7x needs unpacked sublanes to select every fourth angle row.
            angles = cs.astype(jnp.float32).reshape(32, 4, 128)[:, 0, :]
            keys = rotate_query(
                norm(mean, ni[...]), angles.astype(jnp.bfloat16), index=True
            )
            padded_keys = jnp.pad(keys, ((0, 0), (0, 128)))
            words = pltpu.bitcast(padded_keys, jnp.uint32)
            key_rows = pl.ds(pl.multiple_of((past + i * 128) // 8, 16), 16)
            kbuf[key_rows, :] = words

            def store_state():
                pack_state(i, cs, panel_rows)

            def reclaim_scores():
                if not steady:

                    @pl.when(i >= 2)
                    def wait():
                        transfer_scores(i - 2, True)

            if wide:

                def copy_scores(j):
                    return cp(
                        sbuf.at[j % 2],
                        scores.at[pl.ds(i * 128, 128), pl.ds(j * band, band)],
                        22 + j % 2,
                    )

                # TopK reads only columns below counts. Do not compute or
                # transfer the unused suffix of a serving bucket.
                bands = (
                    pl.cdiv(past + (i + 1) * 128, 4 * band)
                    if runtime
                    else capacity // band
                )

                @pl.loop(0, bands)
                def score_band(j):
                    addr = pl.ds(pl.multiple_of(j * (band // 2), band // 2), band // 2)
                    rhs = pltpu.bitcast(kbuf[addr, :], jnp.bfloat16)[:, :128]
                    z = jnp.dot(lhs, rhs.T, preferred_element_type=jnp.float32).reshape(
                        4, 128, band
                    )
                    value = finish_scores(z, visible_groups(i) - j * band, band)

                    @pl.when(j >= 2)
                    def reclaim():
                        copy_scores(j - 2).wait()

                    sbuf[j % 2] = value
                    copy_scores(j).start()

                @pl.loop(jnp.maximum(0, bands - 2), bands)
                def drain(slot):
                    copy_scores(slot).wait()
            else:
                allkeys = pltpu.bitcast(kbuf[...], jnp.bfloat16)[:, :128]
                rhs = allkeys if score_width == capacity else allkeys[:score_width]
                z = jnp.dot(lhs, rhs.T, preferred_element_type=jnp.float32).reshape(
                    4, 128, score_width
                )
                value = finish_scores(z, visible_groups(i), score_width)
                reclaim_scores()
                if score_width == capacity:
                    sbuf[i % 2] = value
                else:
                    sbuf[i % 2, :, :score_width] = value
                transfer_scores(i, False)
            if fresh:
                store_state()

            if last is None:
                pl.when(i == tiles - 1)(lambda: finish_ring(raw))
            elif last:
                finish_ring(raw)

        # Keep each causal score increment aligned to 128 columns.
        phase_tiles = tiles // phases
        for phase in range(phases):
            cols = capacity - (phases - phase - 1) * phase_width

            def phase_tile(i, carry, cols=cols):
                tile(i, carry, score_width=cols)

            if not fresh:
                start, end = (phase * phase_tiles, (phase + 1) * phase_tiles)
                if phase == 0:
                    jax.lax.fori_loop(0, 3, phase_tile, None)
                    start = 3
                if end == tiles:
                    end -= 1

                def steady_tile(i, carry, cols=cols):
                    tile(i, carry, last=False, score_width=cols, steady=True)

                jax.lax.fori_loop(start, end, steady_tile, None)
                if phase == phases - 1:
                    tile(tiles - 1, None, last=True, score_width=cols, steady=True)
            else:
                jax.lax.fori_loop(
                    phase * phase_tiles, (phase + 1) * phase_tiles, phase_tile, None
                )
        if not fresh:
            commit_previous(tiles - 1)
        for i in range(max(0, tiles - 2), tiles):
            transfer_state(i, True)
        writes = tiles
        for i in range(writes - 2, writes):
            if i >= 0:
                transfer_scores(i, True)
        wait_ring()

    projection_scratch = (
        pltpu.VMEM((2, x_rows, 2560), x.dtype),
        pltpu.VMEM(w_k.shape, w_k.dtype),
        pltpu.VMEM(w_v.shape, w_v.dtype),
        pltpu.VMEM(w_index_qk.shape, w_index_qk.dtype),
    )
    scratch = [
        *[pltpu.SMEM(a.shape, a.dtype) for a in (main_1d, comp_1d, ring_1d)],
        *projection_scratch,
        pltpu.VMEM(norm_k.shape, norm_k.dtype),
        pltpu.VMEM(norm_iq.shape, norm_iq.dtype),
        pltpu.VMEM(norm_ik.shape, norm_ik.dtype),
        pltpu.VMEM((2, x_rows, 128), jnp.bfloat16),
        pltpu.VMEM((capacity // 2, 256), jnp.uint32),
        pltpu.VMEM((2, 2, x_rows // 4, 4, 256), pool.dtype),
        pltpu.VMEM((2, score_rows, band), jnp.int32),
        pltpu.VMEM((2, x_rows), jnp.int32),
        pltpu.VMEM((2, 256), jnp.uint32),
        pltpu.VMEM((1, 256), jnp.uint32),
        pltpu.SemaphoreType.DMA((extra_sem,)),
    ]
    outs = pl.pallas_call(
        body,
        out_shape=(
            jax.ShapeDtypeStruct(flat.shape, flat.dtype),
            jax.ShapeDtypeStruct((t, capacity), jnp.int32),
            jax.ShapeDtypeStruct((t,), jnp.int32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 12
            + [tuple(pl.BlockSpec() if s is not None else None for s in scales)],
            out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 3,
            scratch_shapes=scratch,
        ),
        input_output_aliases={11: 0},
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=66060288,
            disable_bounds_checks=not debug_checks,
            disable_semaphore_checks=not debug_checks,
        ),
        name="kv_indexer_prefill",
    )(
        main_1d,
        comp_1d,
        ring_1d,
        x,
        w_k,
        w_v,
        w_index_qk,
        norm_k,
        norm_iq,
        norm_ik,
        rope_cache,
        flat,
        scales,
    )
    return (outs[0].reshape(pool.shape), outs[1], outs[2])


def project_and_write(
    x,
    weights,
    positions,
    trig,
    pool,
    starts,
    context,
    ring,
    main,
    compressed,
    *,
    compressed_slot,
    main_slot,
    k_scale,
    v_scale,
    max_query_len,
    scales=(None, None, None),
    dcp=None,
):
    """All ranks write the same index keys and their own KV pair."""
    wk, wv, wi, nk, niq, nik = weights
    key = project(x, wk, scales[0])
    value = project(x, wv, scales[1])
    index = project(x, wi, scales[2])
    k, v = produce_kv(key, value, nk, positions, trig, 1e-6, 64)
    iq, raw = produce_index(index, niq, positions, trig, 1e-6, 64)
    pool, req, logical, valid = qsa_cache_writes(
        pool,
        k,
        v,
        raw,
        positions,
        nik,
        trig,
        starts,
        context,
        ring,
        main,
        compressed,
        token_packed_main=True,
        compress_ratio=4,
        norm_eps=1e-6,
        rotary_dim=64,
        k_scale=k_scale,
        v_scale=v_scale,
        compressed_slot=compressed_slot,
        main_slot=main_slot,
        max_query_len=max_query_len,
        dcp=dcp,
    )
    return pool, iq, req, jnp.where(valid, logical + 1, 0)


def _smem_row_width(n: int) -> int:
    # TPU rank-1 SMEM transfers require powers of two below 1024
    # elements and 1024-element multiples for larger metadata rows.
    if n < 1024:
        return max(128, 1 << (n - 1).bit_length())
    return pl.cdiv(n, 1024) * 1024


def packed_scores(iq, pool, table, starts, context, *, capacity, slot):
    """Score packed Q rows against their own request's compressed BF16 pages.

    A block may cover multiple requests. Only their live page ranges are
    transferred. TopK consumes counts, so empty score tiles need no DMA.
    """
    size = pool_page_size(pool)
    groups = size // 4
    page_rows = size // 8
    rows = 128
    tile = math.lcm(groups, 128)
    pages = tile // groups
    t = len(iq)
    blocks = pl.cdiv(t, rows)
    padded = pl.cdiv(capacity, tile) * tile
    row_width = _smem_row_width(table.shape[1])
    if table.shape[1] < row_width:
        table = jnp.pad(table, ((0, 0), (0, row_width - table.shape[1])))
    table_1d = table.reshape(-1)
    offsets = jnp.arange(blocks + 1, dtype=jnp.int32) * rows
    first = jnp.searchsorted(starts[1:], offsets, side="right")
    q = jnp.pad(iq, ((0, blocks * rows - t), (0, 0), (0, 0)))
    q = q.reshape(blocks, rows, 4, 128).transpose(0, 2, 1, 3)
    # Scalar metadata per query block. Padding-only blocks have zero work.
    ends = jnp.minimum(starts[1:, None], offsets[None, 1:])
    begins = jnp.maximum(starts[:-1, None], offsets[None, :-1])
    last = jnp.max(
        jnp.where(ends > begins, context[:, None] + ends - starts[:-1, None], 0), axis=0
    )

    def kernel(
        bounds, ctx, owners, limits, data, ids, query, out, pages_buf, keys, buf, sem
    ):
        b = pl.program_id(0)
        base = b * rows
        left = owners[b]
        right = jnp.minimum(owners[b + 1] + 1, len(context))
        q_flat = query[...]
        count = jnp.minimum(pl.cdiv(limits[b] // 4, tile), padded // tile)

        @pl.loop(0, count)
        def score(i):
            buf[...] = jnp.full(buf.shape, -jnp.inf, jnp.float32)

            @pl.loop(left, right)
            def request(r):
                begin = bounds[r]
                end = jnp.minimum(bounds[r + 1], base + rows)
                live = (ctx[r] + end - begin) // 4 - i * tile

                @pl.when((end > jnp.maximum(begin, base)) & (live > 0))
                def rank():
                    pltpu.async_copy(
                        ids.at[pl.ds(r * row_width, row_width)], pages_buf, sem
                    ).wait()
                    keys[...] = jnp.zeros(keys.shape, pool.dtype)
                    n = jnp.minimum(pages, pl.cdiv(live, groups))

                    def transfer(wait):
                        @pl.loop(0, n)
                        def read(j):
                            src = pages_buf[i * pages + j] * size + slot * page_rows
                            dma = pltpu.make_async_copy(
                                data.at[pl.ds(src, page_rows)],
                                keys.at[pl.ds(j * page_rows, page_rows)],
                                sem,
                            )
                            if wait:
                                dma.wait()
                            else:
                                dma.start()

                    transfer(False)
                    transfer(True)
                    key = pltpu.bitcast(keys[...].reshape(tile * 2, 256), jnp.bfloat16)[
                        :, :128
                    ]
                    z = jnp.dot(q_flat, key.T, preferred_element_type=jnp.float32)
                    z = jnp.maximum(z.reshape(4, rows, tile), 0)
                    value = ((z[0] + z[2]) + (z[1] + z[3])) * jnp.float32(128 ** (-0.5))
                    row = base + jnp.arange(rows, dtype=jnp.int32)
                    limit = (ctx[r] + row - begin + 1) // 4
                    limit = jnp.where((row >= begin) & (row < end), limit, 0)
                    mask = i * tile + jnp.arange(tile)[None, :] < limit[:, None]
                    buf[...] = jnp.where(mask, value, buf[...])

            pltpu.async_copy(
                buf, out.at[pl.ds(base, rows), pl.ds(i * tile, tile)], sem
            ).wait()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    scores = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(blocks,),
            in_specs=[
                hbm,
                hbm,
                pl.BlockSpec((4 * rows, 128), lambda b, *_: (b, 0)),
            ],
            out_specs=hbm,
            scratch_shapes=[
                pltpu.SMEM((row_width,), jnp.int32),
                pltpu.VMEM((tile // 2, 4, 256), pool.dtype),
                pltpu.VMEM((rows, tile), jnp.float32),
                pltpu.SemaphoreType.DMA,
            ],
        ),
        out_shape=jax.ShapeDtypeStruct((blocks * rows, padded), jnp.float32),
        name="qsa_tp8_packed_scores",
    )(
        starts,
        context,
        first,
        last,
        pool.reshape(-1, 4, 256),
        table_1d,
        q.reshape(-1, 128),
    )
    return jax.lax.bitcast_convert_type(scores[:t, :capacity], jnp.int32)
