# SPDX-License-Identifier: Apache-2.0
# Ported from tpu-infer-qwen38-flash-next, artifacts/kernel-opt-impl/
# qsa/{radix_topk_gather,stream_radix_gather}.py, wide ring only.
import jax
import jax.numpy as jnp
from jax import lax
from jax._src import core as jax_core
from jax._src.pallas.mosaic import sc_lowering
from jax.experimental import pallas as pl
from jax.experimental.layout import Layout, with_layout_constraint
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas import tpu_sc as plsc
from jaxlib.mlir import ir
from jaxlib.mosaic.python import tpu as tpu_dialect

from .cache import key_component, page_size

_mask_prefix_p = jax_core.Primitive("sc_topk_mask_prefix")
_mask_prefix_p.def_abstract_eval(lambda x: jax_core.ShapedArray(x.shape, jnp.int32))


@sc_lowering.register_lowering_rule(_mask_prefix_p)
def _mask_prefix_lowering(ctx, mask):
    return tpu_dialect.scan(
        ir.VectorType.get((16,), ir.IntegerType.get_signless(32)),
        mask,
        ir.Attribute.parse("#tpu.reduction_kind<sum>"),
        dimension=0,
    )


_RESIDENT_GROUPS = 8192
OUTPUT_LAYOUTS = (Layout((0, 1, 2, 3, 4)), Layout((0, 1)))


def _resident_eligible(t, capacity, requests):
    # Up to 32 KiB of scores and 384 KiB of gathered data per TEC. Every
    # TEC needs at least one row and the whole score row must be aligned.
    return (
        requests == 1
        and 32 <= t <= 8192
        and 512 < capacity <= _RESIDENT_GROUPS
        and capacity % 128 == 0
    )


def topk_gather(
    scores_arg: jax.Array,
    counts_arg: jax.Array,
    pool: jax.Array,
    starts_arg: jax.Array,
    context_arg: jax.Array,
    table_arg: jax.Array,
    *,
    main_slot: int = -1,
    all_full: bool = False,
    max_groups: int | None = None,
    indices_only: bool = False,
    return_mask: bool = False,
    debug_checks: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Select blocks and return either packed KV or group indices plus token IDs.

    All TP8 ranks use the same indexer scores for each token. Gather
    reads only this rank's KV pages, shared by its three query heads.
    Gathered FP8 KV is [T,2,512,4,256]. Each component plane keeps
    the four consecutive tokens of a group in their original order.
    Dense prefill can consume a little-endian bit per group instead of
    512 block IDs. This includes the partial group. Public token IDs
    always use -1 for padding, including after a partial final group.
    For full single-request prefill, max_groups can bound the active
    score columns in a wider allocation. It must cover every count.
    """
    if scores_arg.ndim != 2 or counts_arg.shape != (scores_arg.shape[0],):
        raise ValueError("TP8 selection expects one score row and count per token")
    t, capacity = scores_arg.shape
    if max_groups is not None:
        if (
            not all_full
            or indices_only
            or not 0 < max_groups <= capacity
            or max_groups % 128
        ):
            raise ValueError("Expected an aligned upper bound for full KV gather")
        capacity = max_groups
    if return_mask and (
        not indices_only or capacity % 256 or not 512 < capacity <= 65536
    ):
        raise ValueError("Selection masks require aligned index-only prefill")
    # Short masks use the final radix pass directly. Larger masks are
    # built from the 512 winning IDs after screening the score row.
    screen_mask = return_mask and capacity > 2048
    resident_ids = indices_only and not screen_mask
    # A 512-score sample covers at least 1/16 of these rows. Keep the
    # full row locally so a missed cutoff can replay without another DMA.
    resident_mask = screen_mask and capacity <= 8192
    requests, pages = table_arg.shape
    groups = page_size(pool) // 4
    component = key_component(main_slot)
    k_max, lanes, batches = (512, 16, 32)
    mask_words = capacity // 32
    resident_gather = (
        all_full and not indices_only and _resident_eligible(t, capacity, requests)
    )
    if resident_gather:
        # A serving table can cover a much wider allocation than this prefix.
        pages = min(pages, pl.cdiv(capacity, groups))
    dma_rows = 64 if resident_gather else 32
    ring_slots = 6 if resident_gather else 12
    distance = ring_slots // 2
    segments = 4
    kv_batches = k_max // dma_rows
    limit = min(2048, capacity)
    stride = 32
    dma_alignment = 128
    physical_capacity = pl.cdiv(capacity, dma_alignment) * dma_alignment
    if resident_ids or resident_gather or resident_mask:
        tile = physical_capacity
    elif screen_mask:
        # Standalone TopK has no KV ring to pace. Coalesce score reads
        # independently of the sample used to estimate the cutoff.
        tile = 4096
    else:
        tile = pl.cdiv(capacity, batches * dma_alignment) * dma_alignment

    def align(n):
        return pl.cdiv(n, lanes) * lanes

    starts_base = align(t)
    context_base = starts_base + align(requests + 1)
    meta_size = context_base + align(requests) + lanes
    candidate_words = limit + lanes
    key_words = candidate_words
    # The next row's scores must not alias the current public token IDs.
    prefetch_ids = resident_ids and t > stride and capacity > k_max
    # On short rows overlap the next DMA with selection itself.
    # Larger ID rows overlap it with expansion of the public token IDs.
    pipeline = prefetch_ids and capacity <= 2048
    token_base = tile if prefetch_ids or resident_gather else 0
    if pipeline:
        token_base = 2 * tile
    tile_storage = max(
        tile if resident_ids or resident_gather else 2 * tile, token_base + 2064
    )
    data_shape = (1, 1, 256) if indices_only else (ring_slots, dma_rows, 256)
    # Reads can outlive the query that issued them. Keep the two maps
    # disjoint until the last indirect DMA has consumed its indices.
    address_words = (
        max(k_max, align(mask_words))
        if screen_mask
        else k_max
        if indices_only
        else (4 if resident_gather else 2) * k_max
    )
    words = (
        tile_storage
        + key_words
        + candidate_words
        + 272
        + 528
        + address_words
        + meta_size
        + align(pages)
        + lanes
        + lanes
        + data_shape[0] * data_shape[1] * 256
    )
    if words * 4 > 501760:
        raise ValueError("streaming TopK scratch exceeds the per-TEC budget")
    mesh = plsc.VectorSubcoreMesh(
        num_cores=2, num_subcores=16, core_axis_name="core", subcore_axis_name="subcore"
    )

    def vmem(n):
        return pltpu.VMEM((n,), jnp.int32)

    @pl.kernel(
        out_type=(
            jax.ShapeDtypeStruct((t, mask_words if return_mask else k_max), jnp.int32)
            if indices_only
            else jax.ShapeDtypeStruct((t, 2, k_max, 4, 256), pool.dtype),
            jax.ShapeDtypeStruct((t, 2051), jnp.int32),
        ),
        mesh=mesh,
        scratch_types=(
            vmem(tile_storage),
            vmem(key_words),
            vmem(candidate_words),
            vmem(272),
            vmem(528),
            vmem(address_words),
            vmem(meta_size),
            vmem(align(pages) + lanes),
            vmem(lanes),
            pltpu.VMEM(data_shape, jnp.int32),
            pltpu.SemaphoreType.DMA,
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.SemaphoreType.DMA((ring_slots,)),
            pltpu.SemaphoreType.DMA((ring_slots,)),
        ),
        compiler_params=pltpu.CompilerParams(
            use_tc_tiling_on_sc=True,
            needs_layout_passes=False,
            disable_bounds_checks=not debug_checks,
            disable_semaphore_checks=not debug_checks,
        ),
        name="sc_stream_radix_topk_ids"
        if indices_only
        else "sc_resident_topk_gather"
        if resident_gather
        else "sc_stream_radix_topk_gather",
    )
    def kernel(
        scores,
        counts,
        cache,
        starts,
        ctx,
        table,
        out,
        selected,
        tiles,
        cand_keys,
        cand_ids,
        hist,
        ids,
        physical,
        meta,
        page_map,
        saved,
        data,
        sem,
        score_sem,
        read_sem,
        write_sem,
    ):
        if not indices_only:
            # SC indirect DMA requires 32-bit elements. Alias the already
            # grouped FP8 rows for the transfer only, with no packing op.
            cache = cache.bitcast(jnp.int32).reshape(-1, 256)
            out = out.bitcast(jnp.int32).reshape(t, 2, k_max, 256)
        lane = jnp.arange(lanes, dtype=jnp.int32)
        zero = jnp.int32(0)
        uzero = jnp.uint32(0)

        def scalar(ref, i):
            return ref[pl.ds(i, lanes)][0]

        def count(mask):
            return plsc.all_reduce_population_count(mask)[0]

        def ordered(bits):
            u = lax.bitcast_convert_type(bits, jnp.uint32)
            sign = lax.bitcast_convert_type(bits >> 31, jnp.uint32) | jnp.uint32(
                2147483648
            )
            return u ^ sign

        def clear_hist():
            @plsc.parallel_loop(0, 256, step=lanes, unroll=8)
            def clear(off):
                hist[pl.ds(off, lanes)] = jnp.zeros((lanes,), jnp.int32)

        def add_digit(x, shift, valid):
            bucket = 255 - (x >> shift & 255).astype(jnp.int32)
            duplicates, last = plsc.scan_count(bucket, mask=valid)
            plsc.addupdate_scatter(hist, (bucket,), duplicates, mask=last)

        def select_bucket(rank):
            def prefix(i, carry):
                total, index = carry
                values = plsc.cumsum(hist[pl.ds(i * lanes, lanes)]) + total
                hist[pl.ds(i * lanes, lanes)] = values
                return values[15], index + count(values < rank)

            _, index = plsc.parallel_loop(0, 16, unroll=4, carry=(zero, zero))(prefix)
            above = jnp.where(index > 0, scalar(hist, jnp.maximum(0, index - 1)), 0)
            within = rank - above
            return (
                (255 - index).astype(jnp.uint32),
                within,
                scalar(hist, index) - above,
            )

        def tile_position(i):
            return jnp.minimum(i * tile, physical_capacity - tile)

        def tile_offset(i):
            return i % 2 * tile

        def row_offset(row):
            return (row // stride % 2) * tile if pipeline else 0

        def score_copy(row, i):
            if resident_gather:
                src = (
                    scores.at[row]
                    if scores.shape[1] == tile
                    else scores.at[row, pl.ds(0, tile)]
                )
                return pltpu.make_async_copy(
                    src, tiles.at[pl.ds(0, tile)], score_sem.at[0]
                )
            width = tile
            if resident_ids or resident_mask:
                # Read through the last valid 128-score line. Only rows
                # with more than 512 completed groups issue this DMA.
                width = (scalar(meta, row) + 127) // 128 * 128
            offset = row_offset(row) if pipeline else i % 2 * tile
            return pltpu.make_async_copy(
                scores.at[row, pl.ds(tile_position(i), width)],
                tiles.at[pl.ds(offset, width)],
                score_sem.at[i % 2],
            )

        def stage_tile(row, i, length):
            lax.cond(
                (i + 1) * tile < length,
                lambda: score_copy(row, i + 1).start(),
                lambda: None,
            )
            score_copy(row, i).wait()

        def bounds(i, length):
            base = tile_position(i)
            skip = (i * tile - base) // lanes
            end = (jnp.minimum(base + tile, length) - base + lanes - 1) // lanes
            return (base, skip, end)

        # Estimate a cutoff. A candidate overflow or underflow replays full radix.
        def predict(length):
            sample = 256 if resident_gather else tile
            if screen_mask:
                sample = k_max
            target = 768 if resident_mask else 2 * k_max
            n = jnp.minimum(sample, length)
            rank = (n * jnp.minimum(length, target) + length - 1) // length
            clear_hist()

            @plsc.parallel_loop(0, (n + lanes - 1) // lanes, unroll=8)
            def first(i):
                off = i * lanes
                add_digit(ordered(tiles[pl.ds(off, lanes)]), 24, off + lane < n)

            digit, rank, _ = select_bucket(rank)
            floor = digit << 24
            clear_hist()

            @plsc.parallel_loop(0, (n + lanes - 1) // lanes, unroll=8)
            def second(i):
                off = i * lanes
                x = ordered(tiles[pl.ds(off, lanes)])
                add_digit(x, 16, (off + lane < n) & (x >> 24 == digit))

            digit2, _, _ = select_bucket(rank)
            floor |= digit2 << 16
            return floor

        def pack_scores(length, floor, used: jax.Array, base, offset, skip, end):
            def pack(j, cursor):
                off = (skip + j) * lanes
                bits = tiles[pl.ds(offset + off, lanes)]
                pos = base + off + lane
                keep = (pos < length) & (ordered(bits) >= floor)
                dst = pl.ds(jnp.minimum(cursor, limit), lanes)
                plsc.store_compressed(
                    cand_keys.at[dst],
                    lax.bitcast_convert_type(ordered(bits), jnp.int32),
                    mask=keep,
                )
                plsc.store_compressed(cand_ids.at[dst], pos, mask=keep)
                return cursor + count(keep)

            return plsc.parallel_loop(0, end - skip, unroll=8, carry=used)(pack)

        def screen_tile(row, i, length, state):
            floor, used = state
            stage_tile(row, i, length)
            floor = lax.cond(i == 0, lambda: predict(length), lambda: floor)
            base, skip, end = bounds(i, length)
            return floor, pack_scores(
                length, floor, used, base, tile_offset(i), skip, end
            )

        def screen_segment(segment, length, floor, used):
            # Interleave work on the resident scores with the current KV transfers.
            width = tile // segments
            base = segment * width
            n = jnp.clip(length - base, 0, width)
            return pack_scores(
                length, floor, used, base, base, zero, (n + lanes - 1) // lanes
            )

        def select_ids(row, length, survivors, packed):
            n = survivors if packed else length

            def visit(
                fn, state: jax.Array | tuple[jax.Array, jax.Array], *, first=False
            ):
                if resident_ids or ((resident_gather or resident_mask) and not packed):
                    # Convert FP32 bits to ordered keys during the first
                    # histogram. Later passes reuse the same VMEM row.
                    def resident_vector(j, carry):
                        off = j * lanes
                        pos = off + lane
                        part = pl.ds(row_offset(row) + off if pipeline else off, lanes)
                        raw = tiles[part]
                        if indices_only and not first:
                            x = lax.bitcast_convert_type(raw, jnp.uint32)
                        else:
                            x = ordered(raw)
                            if indices_only:
                                tiles[part] = lax.bitcast_convert_type(x, jnp.int32)
                        return fn(x, pos, pos < length, carry)

                    return plsc.parallel_loop(
                        0, (length + lanes - 1) // lanes, unroll=8, carry=state
                    )(resident_vector)

                if packed:

                    def compact_vector(j, carry):
                        off = j * lanes
                        pos = cand_ids[pl.ds(off, lanes)]
                        valid = off + lane < n
                        x = lax.bitcast_convert_type(
                            cand_keys[pl.ds(off, lanes)], jnp.uint32
                        )
                        return fn(x, pos, valid, carry)

                    return plsc.parallel_loop(
                        0, (n + lanes - 1) // lanes, unroll=8, carry=state
                    )(compact_vector)
                score_copy(row, zero).start()

                def consume(i, carry: jax.Array | tuple[jax.Array, jax.Array]):
                    stage_tile(row, i, length)
                    base, skip, end = bounds(i, length)

                    def vector(j, state):
                        off = (skip + j) * lanes
                        x = ordered(tiles[pl.ds(tile_offset(i) + off, lanes)])
                        pos = base + off + lane
                        return fn(x, pos, pos < length, state)

                    return plsc.parallel_loop(0, end - skip, unroll=8, carry=carry)(
                        vector
                    )

                return lax.fori_loop(0, (length + tile - 1) // tile, consume, state)

            state = (uzero, jnp.int32(k_max), jnp.bool_(False))
            for shift in (24, 16, 8, 0):

                def refine(state, shift=shift):
                    floor, rank, _ = state
                    clear_hist()
                    mask = jnp.uint32(4294967295 << shift + 8 & 4294967295)

                    def histogram(x, pos, valid, carry):
                        add_digit(x, shift, valid & (x & mask == floor))
                        return carry

                    visit(histogram, zero, first=shift == 24)
                    digit, rank, size = select_bucket(rank)
                    return (floor | digit << shift, rank, rank == size)

                state = lax.cond(state[2], lambda st: st, refine, state)
            floor, quota, whole = state

            if return_mask and resident_ids:
                # Each 16-score vector contributes one half of a bitset word.
                # The histogram is dead after the last radix pass.
                @plsc.parallel_loop(0, 2 * align(mask_words), step=lanes)
                def clear_halves(off):
                    hist[pl.ds(off, lanes)] = jnp.zeros((lanes,), jnp.int32)

            def store_selected(pos, take, used):
                if return_mask and resident_ids:
                    bits = plsc.cumsum(jnp.where(take, jnp.int32(1) << lane, 0))
                    plsc.store_compressed(
                        hist.at[pl.ds(pos[0] // lanes, lanes)],
                        bits,
                        mask=lane == lanes - 1,
                    )
                plsc.store_compressed(ids.at[pl.ds(used, lanes)], pos, mask=take)
                return used + count(take)

            def emit(x, pos, valid, state):
                used, seen = state
                equal = valid & (x == floor)
                if indices_only:
                    prefix = _mask_prefix_p.bind(equal) + seen
                    take = valid & ((x > floor) | equal & (whole | (prefix <= quota)))
                    seen += count(equal)
                    return store_selected(pos, take, used), seen

                # Keep the fused Gather loop branch-free.
                take = valid & (
                    (x > floor)
                    | equal & (whole | (_mask_prefix_p.bind(equal) + seen <= quota))
                )
                return store_selected(pos, take, used), seen + count(equal)

            if indices_only:
                # Only a split cutoff bucket needs a stable prefix rank.
                def emit_whole(x, pos, valid, state):
                    used, seen = state
                    return store_selected(pos, valid & (x >= floor), used), seen

                lax.cond(
                    whole,
                    lambda: visit(emit_whole, (zero, zero)),
                    lambda: visit(emit, (zero, zero)),
                )
            else:
                visit(emit, (zero, zero))

        first_q = lax.axis_index("core") * 16 + lax.axis_index("subcore")
        if resident_gather:
            score_copy(first_q, zero).start()
        pltpu.async_copy(counts, meta.at[pl.ds(0, t)], sem).wait()
        if not resident_gather:
            pltpu.async_copy(
                starts, meta.at[pl.ds(starts_base, requests + 1)], sem
            ).wait()
        pltpu.async_copy(ctx, meta.at[pl.ds(context_base, requests)], sem).wait()
        if resident_gather:
            pltpu.async_copy(
                table.at[0, pl.ds(0, pages)], page_map.at[pl.ds(0, pages)], sem
            ).wait()

        @pl.loop(first_q, t, step=stride)
        def query(q):
            length = scalar(meta, q)
            k = jnp.minimum(length, k_max)

            if resident_gather:
                visible = scalar(meta, context_base) + q + 1
            else:

                def locate(r, owner):
                    return jnp.where(q >= scalar(meta, starts_base + r), r, owner)

                req = lax.fori_loop(0, requests, locate, zero)
                visible = (
                    scalar(meta, context_base + req)
                    + q
                    - scalar(meta, starts_base + req)
                    + 1
                )
                visible = jnp.where(
                    q < scalar(meta, starts_base + requests), visible, 0
                )
                if not indices_only:
                    pltpu.async_copy(
                        table.at[req], page_map.at[pl.ds(0, pages)], sem
                    ).wait()

            def choose(row, n, used):
                lax.cond(
                    (used >= k_max) & (used <= limit),
                    lambda: select_ids(row, n, used, True),
                    lambda: select_ids(row, n, used, False),
                )

            def next_row():
                next_q = q + stride
                next_c = scalar(meta, jnp.minimum(next_q, t - 1))
                needs_next = next_q < t
                if not resident_gather:
                    needs_next &= next_c > k_max
                return next_q, next_c, needs_next

            def prefetch(row):
                index, _, needed = row
                lax.cond(needed, lambda: score_copy(index, zero).start(), lambda: None)

            ahead = next_row() if pipeline else None

            def ranked():
                if resident_ids:
                    if prefetch_ids:
                        lax.cond(
                            q < stride,
                            lambda: score_copy(q, zero).start(),
                            lambda: None,
                        )
                    else:
                        score_copy(q, zero).start()
                    score_copy(q, zero).wait()
                    if ahead is not None:
                        prefetch(ahead)
                    select_ids(q, length, zero, False)
                    if return_mask:
                        # One output word represents 32 complete KV groups.
                        @plsc.parallel_loop(0, align(mask_words), step=lanes)
                        def merge(off):
                            word = off + lane
                            low = plsc.load_gather(hist, (word * 2,))
                            high = plsc.load_gather(hist, (word * 2 + 1,))
                            tail = jnp.where(
                                (visible % 4 != 0) & (word == length // 32),
                                jnp.int32(1) << (length % 32),
                                0,
                            )
                            physical[pl.ds(off, lanes)] = low | (high << 16) | tail

                    return

                def cold():
                    score_copy(q, zero).start()
                    if resident_mask:
                        return screen_tile(q, zero, length, (uzero, zero))[1]
                    return lax.fori_loop(
                        0,
                        (length + tile - 1) // tile,
                        lambda i, st: screen_tile(q, i, length, st),
                        (uzero, zero),
                    )[1]

                used = (
                    cold()
                    if screen_mask
                    else lax.cond(q < stride, cold, lambda: scalar(saved, 0))
                )
                choose(q, length, used)

                if screen_mask:

                    @plsc.parallel_loop(0, align(mask_words), step=lanes)
                    def zero_mask(off):
                        physical[pl.ds(off, lanes)] = jnp.zeros((lanes,), jnp.int32)

                    # IDs are unique. Atomic addition merges bits targeting
                    # the same word without carrying into adjacent groups.
                    @plsc.parallel_loop(0, k_max, step=lanes)
                    def put(off):
                        x = ids[pl.ds(off, lanes)]
                        plsc.addupdate_scatter(
                            physical, (x // 32,), jnp.int32(1) << (x % 32)
                        )

                    final = lane * 0 + length
                    plsc.addupdate_scatter(
                        physical,
                        (jnp.minimum(mask_words - 1, final // 32),),
                        jnp.int32(1) << (final % 32),
                        mask=(lane == 0) & (visible % 4 != 0),
                    )

            def all_fit():
                if ahead is not None:
                    prefetch(ahead)
                if return_mask:

                    @plsc.parallel_loop(0, align(mask_words), step=lanes)
                    def contiguous(off):
                        groups_live = (visible + 3) // 4
                        word = off + lane
                        last = ~(jnp.int32(-1) << (groups_live % 32))
                        physical[pl.ds(off, lanes)] = jnp.where(
                            word < groups_live // 32,
                            -1,
                            jnp.where(word == groups_live // 32, last, 0),
                        )

                    return

                @plsc.parallel_loop(0, k_max, step=lanes)
                def store(off):
                    ids[pl.ds(off, lanes)] = jnp.where(
                        off + lane < k, off + lane, capacity if indices_only else -1
                    )

            if resident_gather:
                # The steady-state loop selects q + stride during gather(q).
                @pl.when(q < stride)
                def first():
                    score_copy(q, zero).wait()
                    floor = predict(length)
                    used = lax.fori_loop(
                        0,
                        segments,
                        lambda i, used: screen_segment(i, length, floor, used),
                        zero,
                    )
                    choose(q, length, used)
            else:
                lax.cond(length > k_max, ranked, all_fit)

            row = next_row() if ahead is None else ahead
            if ahead is None and (prefetch_ids or not indices_only):
                prefetch(row)
            next_q, next_c, needs_next = row

            def publish_tokens():
                # Full selections need no per-token length or sentinel checks.
                # Short rows select a contiguous causal prefix.
                def full():
                    @plsc.parallel_loop(0, 2048, step=lanes, unroll=8)
                    def expand(off):
                        pos = off + lane
                        b = plsc.load_gather(ids, (pos // 4,))
                        tiles[pl.ds(token_base + off, lanes)] = b * 4 + pos % 4

                    tiles[pl.ds(token_base + 2048, lanes)] = jnp.where(
                        lane < visible % 4, visible - visible % 4 + lane, -1
                    )

                def short():
                    @plsc.parallel_loop(0, 2064, step=lanes, unroll=8)
                    def prefix(off):
                        pos = off + lane
                        tiles[pl.ds(token_base + off, lanes)] = jnp.where(
                            pos < visible, pos, -1
                        )

                if all_full and not return_mask:
                    full()
                else:
                    lax.cond(length > k_max, full, short)
                return pltpu.async_copy(
                    tiles.at[pl.ds(token_base, 2051)], selected.at[q], sem
                )

            if indices_only:
                if return_mask:
                    dma = pltpu.async_copy(
                        physical.at[pl.ds(0, mask_words)], out.at[q], read_sem.at[0]
                    )
                else:
                    dma = pltpu.async_copy(
                        ids.at[pl.ds(0, k_max)], out.at[q], read_sem.at[0]
                    )
                publish_tokens().wait()
                dma.wait()
                return

            address = (q // stride % 2) * (2 * k_max) if resident_gather else 0

            @plsc.parallel_loop(0, k_max, step=lanes, unroll=8)
            def translate(off):
                b = jnp.maximum(ids[pl.ds(off, lanes)], 0)
                page = plsc.load_gather(page_map, (b // groups,))
                key_row = page * (4 * groups) + component * groups + b % groups
                physical[pl.ds(address + off, lanes)] = key_row
                physical[pl.ds(address + k_max + off, lanes)] = key_row + groups

            def read(step, wait, base=address):
                batch, part = step // 2, step % 2
                first = batch * dma_rows
                slot = step % ring_slots
                n = dma_rows if all_full else jnp.minimum(dma_rows, k - first)

                def transfer():
                    rows = plsc.Indices(
                        physical.at[pl.ds(base + part * k_max + first, dma_rows)]
                    )
                    source = cache.at[rows, :]
                    dst = data.at[slot]
                    dma = pltpu.make_async_copy(source, dst, read_sem.at[slot])
                    if wait:
                        dma.wait()
                    else:
                        dma.start()

                if all_full:
                    transfer()
                    return
                # Retire a full, aligned DMA before clearing any padding.
                # Empty batches skip the cache read and still write a zero tile.
                lax.cond(n > 0, transfer, lambda: None)
                if wait:

                    @pl.when(n < dma_rows)
                    def clear():
                        @plsc.parallel_loop(
                            jnp.maximum(0, n) * 256,
                            dma_rows * 256,
                            step=lanes,
                            unroll=8,
                        )
                        def clear_vector(off):
                            data[slot, off // 256, pl.ds(off % 256, lanes)] = jnp.zeros(
                                (lanes,), jnp.int32
                            )

            def write(step, row=q):
                slot = step % ring_slots
                first = step // 2 * dma_rows
                return pltpu.make_async_copy(
                    data.at[slot],
                    out.at[row, step % 2, pl.ds(first, dma_rows)],
                    write_sem.at[slot],
                )

            # Alternate K/V components, landing directly in their output
            # planes. There is no vector merge between the two DMAs.
            steps = kv_batches * 2

            def finish_step(step, row=q, base=address):
                read(step, True, base)
                write(step, row).start()

            if resident_gather:
                # Six 64 KiB slots. The last two reads (14, 15) use slots
                # 2 and 3. Issue reads 0 and 1 of the new row while retiring
                # those reads into the previous row's output.
                carry = 2

                def issue(step):
                    if step < ring_slots:
                        previous = (
                            step + ((steps - 1 - step) // ring_slots) * ring_slots
                        )

                        @pl.when(q >= stride)
                        def recycle():
                            write(previous, q - stride).wait()
                    else:
                        write(step - ring_slots).wait()
                    read(step, False)
                    if step < carry:

                        @pl.when(q >= stride)
                        def retire():
                            finish_step(
                                steps - carry + step, q - stride, 2 * k_max - address
                            )

                for step in range(distance):
                    issue(step)
                token_dma = publish_tokens()

                def next_floor():
                    score_copy(next_q, zero).wait()
                    return predict(next_c)

                # Screen a single score transfer in four intervals.
                # Finish radix while the final K/V transfers are in flight.
                floor = lax.cond(needs_next, next_floor, lambda: uzero)
                used = zero
                for step in range(steps - carry):
                    if step < segments * distance and step % distance == 0:
                        used = lax.cond(
                            needs_next,
                            lambda n, segment=step // distance: screen_segment(
                                segment, next_c, floor, n
                            ),
                            lambda n: n,
                            used,
                        )
                        if step == (segments - 1) * distance:
                            lax.cond(
                                needs_next,
                                lambda n: choose(next_q, next_c, n),
                                lambda n: None,
                                used,
                            )
                    if step + distance < steps:
                        issue(step + distance)
                    finish_step(step)
                token_dma.wait()

                @pl.when(~needs_next)
                def flush():
                    for step in range(steps - carry, steps):
                        finish_step(step)
                    for step in range(steps - ring_slots, steps):
                        write(step).wait()

                return

            def ring_step(step, state):
                old = step - ring_slots
                lax.cond(old >= 0, lambda: write(old).wait(), lambda: None)
                read(step, False)
                done = step - distance
                lax.cond(done >= 0, lambda: finish_step(done), lambda: None)
                steps_per_tile = steps // batches
                i = step // steps_per_tile
                return lax.cond(
                    needs_next
                    & (step % steps_per_tile == steps_per_tile - 1)
                    & (i * tile < next_c),
                    lambda: screen_tile(next_q, i, next_c, state),
                    lambda: state,
                )

            _, used = lax.fori_loop(0, steps, ring_step, (uzero, zero))
            lax.fori_loop(
                steps - distance, steps, lambda step, _: finish_step(step), None
            )
            saved[pl.ds(0, lanes)] = jnp.full((lanes,), used, jnp.int32)

            for step in range(steps - ring_slots, steps):
                write(step).wait()
            publish_tokens().wait()

    if physical_capacity > capacity:
        scores_arg = jnp.pad(scores_arg, ((0, 0), (0, physical_capacity - capacity)))
    result = kernel(
        scores_arg,
        counts_arg,
        None if indices_only else pool.reshape((-1, 4, 256)),
        starts_arg,
        context_arg,
        table_arg,
    )
    layouts = (Layout((0, 1)), Layout((0, 1))) if indices_only else OUTPUT_LAYOUTS
    return with_layout_constraint(result, layouts)
