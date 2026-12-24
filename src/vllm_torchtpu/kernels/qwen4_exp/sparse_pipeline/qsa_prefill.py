# SPDX-License-Identifier: Apache-2.0
"""Packed TP8 prefill over the framework's native FP8 page pool."""

import math
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ..block_sparse_gqa_prefill import (
    _compact_active,
    _gather_aligned_blocks,
    _selection_bitset,
)
from ..row_segments import copy_row_segments
from . import qsa_prefill_pipeline
from .cache import key_component, page_size
from .projection import project_output, project_tile
from .qsa_contiguous_prefill import (
    FULL_PREFIX,
    MASK_LIMIT,
    _attend_block,
)
from .qsa_contiguous_prefill import (
    KV_TILE as _KV,
)

_Q = 256
_VMEM_BYTES = 63 * 1024**2


class _Schedule(NamedTuple):
    request: jax.Array
    first: jax.Array
    count: jax.Array
    position: jax.Array
    stage: jax.Array


def _segments(starts, context, mask_max_len, q_rows=_Q, *, split_mask=True):
    """Split only when the KV traversal changes. A block may straddle 2K."""
    sizes = jnp.diff(starts)
    cut = (
        jnp.clip(mask_max_len - context, 0, sizes)
        if split_mask
        else jnp.zeros_like(sizes)
    )
    ends = jnp.stack((cut, sizes), axis=1)
    begins = jnp.stack((jnp.zeros_like(cut), cut), axis=1)
    offsets = jnp.cumsum(pl.cdiv((ends - begins).reshape(-1), q_rows))
    return begins.reshape(-1), ends.reshape(-1), offsets


def _schedule(
    starts, context, segments, mask_max_len, block, q_rows=_Q, *, split_mask=True
):
    """Map a window of query blocks back to requests, skipping empty spans."""
    begins, ends, offsets = segments
    segment = jnp.minimum(
        jnp.sum(block[:, None] >= offsets[None, :], axis=1), len(offsets) - 1
    )
    request = segment // (len(offsets) // len(context))
    start = begins[segment]
    local = start + (block - jnp.pad(offsets, (1, 0))[segment]) * q_rows
    count = jnp.clip(ends[segment] - local, 0, q_rows)
    position = context[request] + local
    # A new request replaces the previous resident KV. The first block of
    # each launch also has to stage KV when a request spans two launches.
    stage = (
        jnp.where(
            ((local == 0) | (block == block[0]))
            & (position < mask_max_len)
            & (count > 0),
            jnp.minimum(context[request] + jnp.diff(starts)[request], mask_max_len),
            0,
        )
        if split_mask
        else jnp.zeros_like(position)
    )
    return _Schedule(request, starts[request] + local, count, position, stage)


def _scales(k_scale, v_scale):
    return jnp.stack((k_scale * (math.log2(math.e) / 16), v_scale)).astype(jnp.float32)


def _topk_mask(ids, masks, start, end, *, defer_prefix=False):
    """Pack top-k group IDs into VMEM. One word covers 128 KV tokens."""
    lengths = start + jnp.arange(1, ids.shape[0] + 1)
    tail = lengths // 4
    ids = ids.T
    # A logical shift uses an unsigned count and yields zero for counts
    # >= 32. Only the word containing a group gets a nonzero bit. Distinct
    # top-k groups can be reduced by addition without any carries.
    # The streaming diagonal applies causality after unpacking. Future
    # groups cannot affect an earlier bit, and the partial group is ORed
    # below. The other paths require an already clipped bitmap.
    if not defer_prefix:
        ids = jnp.where(ids < tail[None, :], ids, -1)
    # The incomplete final group is visible even with all 512 slots used.
    tail_id = jnp.where((lengths & 3) != 0, tail, -1)

    def pack(group, nwords, *, complete=False):
        lines = []
        for i in range(nwords):
            base = (group * 8 + i) * 32
            packed = jnp.sum(jnp.int32(1) << (ids - base), axis=0)
            if not complete:
                packed |= jnp.int32(1) << (tail_id - base)
            lines.append(packed)
        # Keep VMEM stores aligned even when the last 512-token tile is
        # unpaired. Zero the unused words without scanning top-k for them.
        if nwords == 4:
            lines.extend([jnp.zeros_like(tail)] * 4)
        words = pl.ds(pl.multiple_of(group * 8, 8), 8)
        masks[0, words, :] = jnp.stack(lines)

    tiles = pl.cdiv(end, _KV)
    pairs = tiles // 2
    begin = 0
    if defer_prefix:
        # Mask starts at 2048. The output projection packs the first
        # 1024 tokens. The next 1024 are also complete for every row.
        pack(1, 8, complete=True)
        begin = 2
    pl.loop(begin, pairs)(lambda i: pack(i, 8))

    @pl.when((tiles & 1) != 0)
    def last():
        pack(pairs, 4)


def _attention(
    q,
    gate,
    blocks,
    table,
    cache,
    w_o,
    plan,
    *,
    output_scale=None,
    aligned,
    q_rows,
    mask_max_len,
    main_slot,
    k_scale,
    v_scale,
):
    """One ordered grid. Each program owns one segment of one request."""
    width = 2560 if aligned else 768
    batch = len(plan.count)
    size = page_size(cache)
    capacity = table.shape[1] * size
    resident = pl.cdiv(min(capacity, mask_max_len), _KV) * _KV
    words = pl.cdiv(capacity, 1024) * 8
    ntiles = words // (_KV // 128)
    component = key_component(main_slot)
    rows = 3 * q_rows
    # Above the resident prefix, standalone callers can supply a long
    # page table. Stream its active tiles with a compact selection mask.
    paged = capacity > mask_max_len
    slots = resident // _KV
    scales = jnp.broadcast_to(_scales(k_scale, v_scale)[:, None], (2, rows))

    def align(x, fill=0):
        if aligned:
            return x
        return _gather_aligned_blocks(x, plan.first, plan.count, q_rows, fill)

    def heads(x):
        return align(x).reshape(batch, q_rows, 3, 256).transpose(0, 2, 1, 3)

    # Plan sparse KV reads only for live rows beyond the mask limit.
    end = plan.position + plan.count
    lengths = plan.position[:, None] + jnp.arange(1, q_rows + 1)
    lengths = jnp.where(
        (lengths <= end[:, None]) & (end[:, None] > mask_max_len), lengths, 0
    ).reshape(-1)

    def selection():
        ids = align(blocks, -1)
        ids = jnp.where(ids < lengths[:, None] // 4, ids, -1)
        return _selection_bitset(
            ids,
            lengths,
            ratio=4,
            groups=capacity // 4,
            words=words,
            query_block=q_rows,
            width=q_rows,
            ranged=None,
        )

    # Stream only this program's page table and tile list through SMEM.
    def scalar_rows(x):
        # TPU rank-1 SMEM transfers require powers of two below 1024
        # elements and 1024-element multiples for larger metadata rows.
        n = x.shape[1]
        width = (
            max(128, 1 << (n - 1).bit_length()) if n < 1024 else pl.cdiv(n, 1024) * 1024
        )
        return jnp.pad(x, ((0, 0), (0, width - x.shape[1]))).reshape(-1), pl.BlockSpec(
            (width,), lambda b, *_: (b,), memory_space=pltpu.SMEM
        )

    if paged:
        bits = lax.cond(
            jnp.any((end > mask_max_len) & (plan.count > 0)),
            selection,
            lambda: jnp.zeros((batch, words, q_rows), jnp.int32),
        )
        active = jnp.any(bits.reshape(batch, ntiles, -1) != 0, axis=-1)
        counts = jnp.where(
            end <= mask_max_len,
            pl.cdiv(end, _KV),
            jnp.sum(active, axis=1, dtype=jnp.int32),
        )
        tiles, tile_spec = scalar_rows(_compact_active(active))

    else:
        bits = tiles = tile_spec = None
        counts = pl.cdiv(end, _KV)
    pages, page_spec = scalar_rows(table[plan.request])

    def kernel(
        positions,
        first,
        ends,
        stages,
        sizes,
        page,
        tile_ids,
        query,
        logits,
        compact,
        topk,
        pool,
        weight,
        out_scale_ref,
        scale_ref,
        out,
        buf,
        kv,
        keys,
        values,
        ready,
        sem,
        maximum,
        mass,
        acc,
        selected,
        masks,
        mask_sem,
    ):
        b = pl.program_id(0)
        pos = positions[b]
        last = ends[b]
        direct_mask = (last > FULL_PREFIX) & (last <= mask_max_len)
        tile_count = sizes[b]
        # Native top-k tiles have eight rows. Cover an unaligned query
        # block with at most one extra tile, then align the rows in VMEM.
        offset = first[b] % 8
        low = pl.multiple_of(first[b] - offset, 8)
        count = pl.multiple_of(pl.cdiv(last - pos + offset, 8) * 8, 8)

        def make_topk_dma():
            return pltpu.make_async_copy(
                topk.at[pl.ds(low, count), :],
                selected.at[pl.ds(0, count), :],
                mask_sem,
            )

        @pl.when(direct_mask)
        def start_topk():
            make_topk_dma().start()

        def transfer(slot, tile, limit, *, wait):
            # A 512-token tile can straddle physical pages. Never dereference
            # the table past the final live page, even for a masked lane.
            for part in range(_KV // 128):
                index = tile * _KV + part * 128
                p = jnp.minimum(index // size, (limit - 1) // size)
                for side in range(2):
                    dma = pltpu.make_async_copy(
                        pool.at[
                            page[p], component + side, pl.ds(index % size // 4, 32)
                        ],
                        buf.at[slot, side, pl.ds(part * 32, 32)],
                        sem.at[slot, part, side],
                    )
                    if wait:
                        dma.wait()
                    else:
                        dma.start()

        def fetch(i, tile, limit, length, tile_at):
            # Keep one tile in flight during QK, softmax and PV.
            @pl.when(i + 1 < length)
            def prefetch():
                transfer((i + 1) % 2, tile_at(i + 1), limit, wait=False)

            transfer(i % 2, tile, limit, wait=True)
            k = buf[i % 2, 0].reshape(_KV, 256).astype(jnp.bfloat16)
            v = buf[i % 2, 1].reshape(_KV, 256).astype(jnp.bfloat16)
            # Unwritten FP8 bytes can be NaNs. Masking the score alone
            # would still allow 0 * NaN into the PV accumulator.
            live = jnp.arange(_KV)[:, None] + tile * _KV < limit
            return jnp.where(live, k, 0), jnp.where(live, v, 0).T

        # Load each request's dense prefix once and reuse it in causal
        # order. A page consists of independent FP8 K and V planes.
        live = stages[b]

        @pl.when(live > 0)
        def stage_prefix():
            def copy(p, wait):
                offset = p * size
                groups = pl.cdiv(jnp.minimum(size, live - offset), 4)
                for side in range(2):
                    dma = pltpu.make_async_copy(
                        pool.at[page[p], component + side, pl.ds(0, groups)],
                        kv.at[side, pl.ds(offset // 4, groups)],
                        ready,
                    )
                    if wait:
                        dma.wait()
                    else:
                        dma.start()

            page_count = pl.cdiv(live, size)
            pl.loop(0, page_count)(lambda i: copy(i, False))
            pl.loop(0, page_count)(lambda i: copy(i, True))

            @pl.loop(0, pl.cdiv(live, _KV))
            def convert(i):
                groups = pl.ds(i * (_KV // 4), _KV // 4)
                valid = i * _KV + jnp.arange(_KV)[:, None] < live
                # Unwritten lanes at the end of a page can contain NaNs.
                k = kv[0, groups].reshape(_KV, 256).astype(jnp.bfloat16)
                v = kv[1, groups].reshape(_KV, 256).astype(jnp.bfloat16)
                keys[i] = jnp.where(valid, k, 0)
                values[i] = jnp.where(valid, v, 0).T

        @pl.when(direct_mask)
        def read_topk():
            make_topk_dma().wait()
            ids = pltpu.roll(selected[...], q_rows + 8 - offset, 0)[:q_rows, :]
            _topk_mask(ids, masks, pos, last)

        if paged:

            @pl.when(last > mask_max_len)
            def start_paged():
                masks[...] = compact[...]

                @pl.when(tile_count > 0)
                def first_tile():
                    transfer(0, tile_ids[0], last, wait=False)

        def load_tile(i, dense):
            def resident_tile():
                return i, keys[i], values[i]

            if not paged or dense:
                return resident_tile()

            def paged_tile():
                tile = tile_ids[i]
                return tile, *fetch(i, tile, last, tile_count, lambda j: tile_ids[j])

            return lax.cond(last <= mask_max_len, resident_tile, paged_tile)

        heads = _attend_block(
            query,
            logits,
            masks,
            pos,
            tile_count,
            last <= FULL_PREFIX,
            load_tile,
            _KV,
            scale_ref[0, :],
            scale_ref[1, :],
            maximum,
            mass,
            acc,
        )
        partial = heads.reshape(q_rows, 768)
        if aligned:
            w_scale = None if out_scale_ref is None else out_scale_ref[...]
            out[...] = project_tile(partial, weight[...], w_scale)
        else:
            out[...] = partial

    head_spec = pl.BlockSpec((1, 3, q_rows, 256), lambda b, *_: (b, 0, 0, 0))
    has_out_scale = aligned and output_scale is not None
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=5,
            grid=(batch if aligned else jnp.sum(plan.count > 0),),
            in_specs=[
                page_spec,
                tile_spec,
                head_spec,
                head_spec,
                None
                if not paged
                else pl.BlockSpec((1, words, q_rows), lambda b, *_: (b, 0, 0)),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(w_o.shape, lambda *_: (0, 0)) if aligned else None,
                pl.BlockSpec((2560,), lambda *_: (0,)) if has_out_scale else None,
                pl.BlockSpec(scales.shape, lambda *_: (0, 0)),
            ],
            out_specs=pl.BlockSpec((q_rows, width), lambda b, *_: (b, 0)),
            scratch_shapes=[
                pltpu.VMEM((2, 2, _KV // 4, 4, 256), cache.dtype),
                pltpu.VMEM((2, resident // 4, 4, 256), cache.dtype),
                pltpu.VMEM((slots, _KV, 256), jnp.bfloat16),
                pltpu.VMEM((slots, 256, _KV), jnp.bfloat16),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA((2, _KV // 128, 2)),
                pltpu.VMEM((rows,), jnp.float32),
                pltpu.VMEM((rows,), jnp.float32),
                pltpu.VMEM((256, rows), jnp.float32),
                pltpu.VMEM((q_rows + 8, 512), jnp.int32),
                pltpu.VMEM((1, words, q_rows), jnp.int32),
                pltpu.SemaphoreType.DMA,
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=_VMEM_BYTES
        ),
        out_shape=jax.ShapeDtypeStruct((batch * q_rows, width), jnp.bfloat16),
        name="qsa_tp8_packed_prefill",
    )(
        plan.position,
        plan.first,
        end,
        plan.stage,
        jnp.where(plan.count > 0, counts, 0),
        pages,
        tiles,
        heads(q),
        heads(gate),
        bits,
        jnp.pad(blocks, ((0, 8 + (-len(blocks) % 8)), (0, 0))),
        cache.reshape(len(cache), 4, size // 4, 4, 256),
        w_o if aligned else None,
        output_scale if has_out_scale else None,
        scales,
    )


def _stream_prefill(
    q, gate, blocks, starts, table, cache, w_o, *, main_slot, k_scale, v_scale, limit
):
    """Stream new KV alongside query blocks. Reuse earlier blocks of this request."""
    tokens = len(q)
    size = page_size(cache)
    width = _KV
    rows = 3 * width
    component = key_component(main_slot)
    first = jnp.arange(0, tokens, width, dtype=jnp.int32)
    owner = jnp.sum(first[:, None] >= starts[None, 1:], axis=1, dtype=jnp.int32)
    words = pl.cdiv(limit, 1024) * 8
    # Keep the current prefix resident and leave space to prefetch the
    # next request without overwriting a tile that is still in use.
    slots = min(tokens // width, pl.cdiv(limit, width) + 1)
    # Split only at boundaries shared by pages and query tiles. E.g. a
    # 512-token tile can span two nonconsecutive 3328-token pages.
    stripe = math.gcd(size, width) if size < limit else width
    pieces = width // stripe
    pages = table[:, : pl.cdiv(limit, size)]
    page_count = pages.shape[1]
    offsets = starts[:-1] // width
    # Stage the two scales in SMEM with the page table.
    scale = _scales(k_scale, v_scale)
    # Explicit ACC operations require the v7x dual MXUs. Keep the dot
    # implementation for other devices and Pallas CPU interpretation.
    pipeline = (
        pltpu.is_tpu_device()
        and pltpu.get_tpu_info().chip_version == pltpu.ChipVersion.TPU_7X
    )
    count = tokens // width
    # Avoid integer division on every K/V push. Up to eight live tiles
    # leave room to round the ring to a power of two (at most 4 MiB).
    # Longer requests need that space for the FP32 score workspace.
    if pipeline and pl.cdiv(limit, width) <= 8:
        slots = min(count, 1 << (slots - 1).bit_length())
    plane = (slots, width // 4, 4, 256)
    state_shapes = (
        [
            pltpu.VMEM(w_o.shape, w_o.dtype),
            pltpu.SemaphoreType.DMA,
            pltpu.VMEM((2, 3, width, 256), q.dtype),
            pltpu.VMEM((2, 3, width, 256), gate.dtype),
            pltpu.VMEM((2, width, 2560), q.dtype),
            *qsa_prefill_pipeline.scratch_shapes(pl.cdiv(limit, width)),
        ]
        if pipeline
        else [
            pltpu.VMEM((rows,), jnp.float32),
            pltpu.VMEM((rows,), jnp.float32),
            pltpu.VMEM((256, rows), jnp.float32),
        ]
    )

    metadata = (owner, offsets, pages.reshape(-1), scale)
    meta_sem = 3 * pieces + 11

    def kernel(
        owners,
        offsets,
        pages,
        scales,
        q_ref,
        g_ref,
        ids,
        pool,
        w_ref,
        out,
        keys,
        values,
        selected,
        masks,
        sem,
        *state,
    ):
        metadata_dma = []
        if pipeline:
            # Q and Gate have fixed tile addresses. Start them alongside
            # the request metadata. Only K and V need the page lookup.
            sources = owners, offsets, pages, scales
            owners, offsets, pages, scales, *state = state
            for i, (src, dst) in enumerate(
                zip(sources, (owners, offsets, pages, scales))
            ):
                dma = pltpu.make_async_copy(src, dst, sem.at[meta_sem + i])
                dma.start()
                metadata_dma.append(dma)

        def topk_copy(b):
            return pltpu.make_async_copy(
                ids.at[pl.ds(b * width, width), :], selected, sem.at[2 * pieces]
            )

        def transfers(b, *, initial=False):
            """Build each copy once for both start and wait."""
            qk, vg = [], []
            # The first V and Gate can still be in flight when block 1
            # starts prefetching. Give them independent completion counters.
            extra = 2 * pieces + 10
            if pipeline:
                for i, (src, dst) in enumerate(((q_ref, queries), (g_ref, gates))):
                    copy = pltpu.make_async_copy(
                        src.at[:, pl.ds(b * width, width), :],
                        dst.at[b % 2],
                        sem.at[extra + pieces if initial and i else 2 * pieces + 1 + i],
                    )
                    (qk, vg)[i].append(copy)

                if initial:
                    qk[0].start()
                    vg[0].start()
                    for dma in metadata_dma:
                        dma.wait()
            req = owners[b]
            base = offsets[req]
            pos = (b - base) * width
            for part in range(pieces):
                first = pos + part * stripe
                p = pages[req * page_count + first // size]
                groups = pl.ds((first % size) // 4, stripe // 4)
                # Mirror kv_proj_indexer_prefill's per-page K and V writes.
                # A row contains four consecutive tokens of one component.
                dest = pl.ds(part * stripe // 4, stripe // 4)
                for side, buf in enumerate((keys, values)):
                    dma = pltpu.make_async_copy(
                        pool.at[p, component + side, groups],
                        buf.at[b % slots, dest],
                        sem.at[extra + part if initial and side else 2 * part + side],
                    )
                    (qk, vg)[side].append(dma)

            def issue(wait):
                for dma in qk + vg:
                    if wait:
                        dma.wait()
                    else:
                        dma.start()

                if pipeline and (not wait or limit <= FULL_PREFIX):
                    # The current block still needs selected for the first
                    # history mask. start_ids issues the copy after that read.
                    return

                @pl.when(pos + width > FULL_PREFIX)
                def mask():
                    topk = topk_copy(b)
                    if wait:
                        topk.wait()
                        _topk_mask(
                            selected[...],
                            masks,
                            pos,
                            pos + width,
                            defer_prefix=pipeline,
                        )
                    else:
                        topk.start()

            return base, qk, vg, issue

        if pipeline:
            # The entire loop shares one set of ACC slots. A separate grid
            # program per block would force a PV pop at every boundary.
            weight, w_sem, queries, gates, outputs, *state = state
            banks = qsa_prefill_pipeline.make_banks()
            w_copy = pltpu.make_async_copy(w_ref, weight, w_sem)
            _, qk, vg, _ = transfers(jnp.int32(0), initial=True)
            # Q and Gate are already in flight. Launch the page stripes.
            for dma in qk[1:] + vg[1:]:
                dma.start()
            w_copy.start()
            for dma in qk:
                dma.wait()

            def ready_pv():
                for dma in vg:
                    dma.wait()

            def write(b):
                # Iteration b projects the previous block. Alternate buffers
                # until the final iteration drains the last projection.
                return pltpu.make_async_copy(
                    outputs.at[b % 2],
                    out.at[pl.ds((b - 1) * width, width), :],
                    sem.at[2 * pieces + 3 + b % 2],
                )

            def last_panel(panel):
                # No next query to hide the final write. Start each 512-column
                # DMA after its ACC pop, while projecting the remaining panels.
                cols = pl.ds(panel * 512, 512)
                return pltpu.make_async_copy(
                    outputs.at[count % 2, :, cols],
                    out.at[pl.ds((count - 1) * width, width), cols],
                    sem.at[2 * pieces + 5 + panel],
                )

            def tile(block, base):
                @pl.when(block >= 3)
                def reuse_output():
                    write(block - 2).wait()

                # Carry the request offset from prefetch to QK. The drain
                # still traces address arithmetic, so clamp its unused index.
                start = (block - base) * width
                next_base, _, _, prepare = transfers(jnp.minimum(block + 1, count - 1))
                more = block + 1 < count

                @pl.when(more)
                def prefetch():
                    prepare(False)

                def start_ids():
                    pos = (block + 1 - next_base) * width

                    @pl.when(more & (pos >= FULL_PREFIX))
                    def prefetch_ids():
                        topk_copy(block + 1).start()

                def advance():
                    # Block zero has no previous output. Subsequent blocks
                    # can write it while waiting for inputs and packing masks.
                    lax.cond(block == 0, w_copy.wait, lambda: write(block).start())

                    @pl.when(more)
                    def done():
                        prepare(True)

                qsa_prefill_pipeline.run(
                    queries.at[block % 2],
                    gates.at[block % 2],
                    masks,
                    start,
                    keys,
                    values,
                    scales,
                    weight,
                    outputs.at[block % 2],
                    *state,
                    ready_pv=ready_pv,
                    current_ids=selected,
                    start_ids=start_ids,
                    banks=banks,
                    advance=advance,
                    store_panel=lambda panel: last_panel(panel).start(),
                    base=base,
                    block=block,
                    blocks=count,
                    dense=start + width <= FULL_PREFIX,
                )

                return next_base

            lax.fori_loop(0, count + 1, tile, jnp.int32(0))
            if count > 1:
                write(count - 1).wait()
            for panel in range(5):
                last_panel(panel).wait()
            return

        block = pl.program_id(0)
        base = offsets[owners[block]]
        start = (block - base) * width

        @pl.when(block == 0)
        def start_first():
            _, _, _, load = transfers(block)
            load(False)
            load(True)

        _, _, _, prepare = transfers(jnp.minimum(block + 1, count - 1))

        @pl.when(block + 1 < count)
        def prefetch():
            prepare(False)

        maximum, mass, acc = state

        def load_tile(tile, dense):
            i = (base + tile) % slots
            return (
                tile,
                keys[i].reshape(width, 256).astype(jnp.bfloat16),
                values[i].reshape(width, 256).astype(jnp.bfloat16).T,
            )

        heads = _attend_block(
            q_ref,
            g_ref,
            masks,
            start,
            start // width + 1,
            start + width <= FULL_PREFIX,
            load_tile,
            width,
            scales[0],
            scales[1],
            maximum,
            mass,
            acc,
            diagonal_first=True,
        )
        out[...] = project_tile(heads.reshape(width, 768), w_ref[...], None)

        @pl.when(block + 1 < count)
        def done():
            prepare(True)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    heads = hbm if pipeline else pl.BlockSpec((3, width, 256), lambda b, *_: (0, b, 0))
    output = hbm if pipeline else pl.BlockSpec((width, 2560), lambda b, *_: (b, 0))
    return pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0 if pipeline else len(metadata),
            grid=(1 if pipeline else count,),
            in_specs=([hbm] * len(metadata) if pipeline else [])
            + [
                heads,
                heads,
                hbm,
                hbm,
                hbm if pipeline else pl.BlockSpec(w_o.shape, lambda *_: (0, 0)),
            ],
            out_specs=output,
            scratch_shapes=[
                pltpu.VMEM(plane, cache.dtype),
                pltpu.VMEM(plane, cache.dtype),
                pltpu.VMEM((width, 512), jnp.int32),
                pltpu.VMEM((1, words, width), jnp.int32),
                pltpu.SemaphoreType.DMA(
                    (meta_sem + len(metadata) if pipeline else 2 * pieces + 1,)
                ),
                *([pltpu.SMEM(a.shape, a.dtype) for a in metadata] if pipeline else []),
                *state_shapes,
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",), vmem_limit_bytes=_VMEM_BYTES
        ),
        out_shape=jax.ShapeDtypeStruct((tokens, 2560), jnp.bfloat16),
        name="qsa_tp8_stream_prefill",
    )(
        *metadata,
        q.transpose(1, 0, 2),
        gate.transpose(1, 0, 2),
        blocks,
        cache.reshape(len(cache), 4, size // 4, 4, 256),
        w_o,
    )


_DCP_BUF_PAD = 4
_BOUND_STAB_MARGIN = 1.1
_BOUND_STAB_SHIFT = 60.0
_BOUND_STAB_LOW_NAT = -55.0
_BOUND_STAB_HIGH_NAT = 65.0


def _attend_dcp_block(
    query,
    masks,
    start_position,
    interior_count,
    tile_count,
    dense,
    load_tile,
    scale_ref,
    stab_ref,
    maximum,
    mass,
    acc,
    *,
    dcp_rank,
    dcp_world,
):
    """Two-group DCP-2 softmax with interior-tile fast path and optional bound stab."""
    nh, q_rows = query.shape[-3], query.shape[-2]
    groups = nh // 3
    sub_rows = 3 * q_rows
    q_full = query[...]
    q_transposed = [
        q_full[0, 3 * g : 3 * (g + 1)].reshape(sub_rows, 256).T for g in range(groups)
    ]
    k_scales = [
        scale_ref[0, pl.ds(g * sub_rows, sub_rows)][None, :] for g in range(groups)
    ]
    v_scales = [scale_ref[1, pl.ds(g * sub_rows, sub_rows)] for g in range(groups)]
    use_bound = stab_ref is not None
    for g in range(groups):
        maximum[g] = (
            stab_ref[0, g, :]
            if use_bound
            else jnp.full((sub_rows,), -jnp.inf, jnp.float32)
        )
        mass[g] = jnp.zeros((sub_rows,), jnp.float32)
        acc[g] = jnp.zeros((sub_rows, 256), jnp.float32)
    positions = start_position + jnp.arange(q_rows, dtype=jnp.int32)[None, :]
    bitset_shift = 31 - jnp.arange(128, dtype=jnp.int32)[:, None] // 4
    parts = _KV // 128

    def apply_tile(key, value, vis):
        vis3 = jnp.concatenate([vis, vis, vis], axis=1)
        raws = [
            jnp.dot(key, q_t, preferred_element_type=jnp.float32)
            for q_t in q_transposed
        ]
        if use_bound:
            for g, raw in enumerate(raws):
                sc = jnp.where(vis3, raw * k_scales[g] - maximum[g][None, :], -jnp.inf)
                prob = jnp.exp2(sc)
                w = lax.dot_general(
                    prob.astype(jnp.bfloat16),
                    value,
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                mass[g] = mass[g] + jnp.sum(prob, axis=0)
                acc[g] = acc[g] + w
            return
        for g, raw in enumerate(raws):
            sc = jnp.where(vis3, raw * k_scales[g], -jnp.inf)
            prev_m = maximum[g]
            high = jnp.maximum(prev_m, jnp.max(sc, axis=0))
            safe = jnp.where(jnp.isneginf(high), 0.0, high)
            prob = jnp.exp2(sc - safe[None, :])
            w = lax.dot_general(
                prob.astype(jnp.bfloat16),
                value,
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            adj = jnp.exp2(prev_m - safe)
            maximum[g] = high
            mass[g] = mass[g] * adj + jnp.sum(prob, axis=0)
            acc[g] = acc[g] * adj[:, None] + w

    def step_interior(slot, _):
        tile, key, value = load_tile(slot, interior=True)
        signs = jnp.concatenate(
            [
                masks[0, parts * tile + i, :][None, :] << bitset_shift
                for i in range(parts)
            ],
            axis=0,
        )
        apply_tile(key, value, signs < 0)

    def step_boundary(slot, _, *, is_dense: bool):
        tile, key, value = load_tile(slot, interior=False)
        global_tile = tile * dcp_world + dcp_rank
        vis = global_tile * _KV + jnp.arange(_KV, dtype=jnp.int32)[:, None] <= positions
        if not is_dense:
            signs = jnp.concatenate(
                [
                    masks[0, parts * tile + i, :][None, :] << bitset_shift
                    for i in range(parts)
                ],
                axis=0,
            )
            vis &= (positions < FULL_PREFIX) | (signs < 0)
        apply_tile(key, value, vis)

    lax.fori_loop(0, interior_count, step_interior, None)
    lax.cond(
        dense,
        lambda: lax.fori_loop(
            interior_count,
            tile_count,
            lambda i, s: step_boundary(i, s, is_dense=True),
            None,
        ),
        lambda: lax.fori_loop(
            interior_count,
            tile_count,
            lambda i, s: step_boundary(i, s, is_dense=False),
            None,
        ),
    )

    ys, lses = [], []
    for g in range(groups):
        m_g = mass[g]
        safe_m = jnp.maximum(m_g, 1e-30)
        inv_m = jnp.where(m_g > 0, v_scales[g] / safe_m, 0.0)
        y_g = acc[g] * inv_m[:, None]
        for h in range(3):
            ys.append(y_g[h * q_rows : (h + 1) * q_rows, :])
        lses.append(
            jnp.where(
                m_g > 0,
                (maximum[g] + jnp.log2(safe_m)) * math.log(2.0),
                -jnp.inf,
            )
        )
    return jnp.concatenate(ys, axis=1).astype(jnp.bfloat16), jnp.concatenate(
        lses, axis=0
    )


def _attention_dcp(
    q,
    blocks,
    table,
    cache,
    plan,
    *,
    dcp,
    aligned,
    q_rows,
    main_slot,
    k_scale,
    v_scale,
    key_norm_bound: float | None = None,
):
    """DCP-2 owned-page prefill returning (out_bf16 [B*Q, H, 256], lse [B*Q, H])."""
    rank_arr, dcp_world = dcp
    if dcp_world != 2:
        raise ValueError("TP8 QSA prefill DCP supports dcp_world=2 only")
    nh = q.shape[1]
    groups = nh // 3
    sub_rows = 3 * q_rows
    batch = len(plan.count)
    size = page_size(cache)
    if size != _KV:
        raise ValueError(f"TP8 QSA DCP prefill expects {_KV}-row pages, got {size}")
    rank0 = jnp.asarray(rank_arr, jnp.int32).reshape(())
    rank_1d = jnp.asarray(rank_arr, jnp.int32).reshape(1)
    local_ntiles = table.shape[1]
    words_per_tile = _KV // 128
    live_words = local_ntiles * words_per_tile
    words = pl.cdiv(live_words, 8) * 8
    component = key_component(main_slot)
    rows = nh * q_rows
    scales = jnp.broadcast_to(_scales(k_scale, v_scale)[:, None], (2, rows))

    def align(x, fill=0):
        if aligned:
            return x
        return _gather_aligned_blocks(x, plan.first, plan.count, q_rows, fill)

    def heads(x):
        return align(x).reshape(batch, q_rows, nh, 256).transpose(0, 2, 1, 3)

    q_heads = heads(q)
    end = plan.position + plan.count
    lengths = plan.position[:, None] + jnp.arange(1, q_rows + 1)
    lengths = jnp.where(
        (lengths <= end[:, None]) & (end[:, None] > FULL_PREFIX), lengths, 0
    ).reshape(-1)

    def selection():
        ids = align(blocks, -1)
        ids = jnp.where(ids < lengths[:, None] // 4, ids, -1)
        return _selection_bitset(
            ids,
            lengths,
            ratio=4,
            groups=local_ntiles * dcp_world * size // 4,
            words=words,
            query_block=q_rows,
            width=q_rows,
            owned=(rank0, dcp_world, words_per_tile, live_words),
            ranged=None,
            shift_owned=True,
        )

    bits = lax.cond(
        jnp.any((end > FULL_PREFIX) & (plan.count > 0)),
        selection,
        lambda: jnp.zeros((batch, words, q_rows), jnp.int32),
    )
    active_sparse = jnp.any(
        bits[:, :live_words, :].reshape(batch, local_ntiles, -1) != 0, axis=-1
    )
    tile_starts = (jnp.arange(local_ntiles, dtype=jnp.int32) * dcp_world + rank0) * _KV
    active_dense = (plan.position[:, None] < FULL_PREFIX) & (
        tile_starts[None, :] < jnp.minimum(end[:, None], FULL_PREFIX)
    )
    active = (active_sparse | active_dense) & (plan.count[:, None] > 0)
    counts = jnp.where(plan.count > 0, jnp.sum(active, axis=1, dtype=jnp.int32), 0)
    full_hist = (plan.position[:, None] >= FULL_PREFIX) & (
        (tile_starts + _KV)[None, :] <= plan.position[:, None]
    )
    interior_counts = jnp.where(
        plan.count > 0,
        jnp.sum(active & full_hist, axis=1, dtype=jnp.int32),
        0,
    )

    def scalar_rows(x):
        n = x.shape[1]
        w = max(128, 1 << (n - 1).bit_length()) if n < 1024 else pl.cdiv(n, 1024) * 1024
        return jnp.pad(x, ((0, 0), (0, w - n))).reshape(-1), pl.BlockSpec(
            (w,), lambda b, *_: (b,), memory_space=pltpu.SMEM
        )

    tiles, tile_spec = scalar_rows(_compact_active(active))
    pages, page_spec = scalar_rows(table[plan.request])
    pool_5d = cache.reshape(len(cache), 4, size // 4, 4, 256)

    def _run_dcp(stab_in):
        def kernel(
            positions,
            ends,
            interiors,
            sizes,
            dcp_rank_ref,
            page,
            tile_ids,
            query,
            compact,
            pool,
            scale_ref,
            stab_ref,
            out,
            lse_out,
            buf,
            sem,
            maximum,
            mass,
            acc,
        ):
            b = pl.program_id(0)
            pos = positions[b]
            last = ends[b]
            interior_count = interiors[b]
            tile_count = sizes[b]
            own_rank = dcp_rank_ref[0]

            def transfer(slot, tile, limit, *, wait):
                max_col = jnp.maximum(limit - 1, 0) // (dcp_world * size)
                p = jnp.minimum(tile, max_col)
                for side in range(2):
                    dma = pltpu.make_async_copy(
                        pool.at[page[p], component + side, pl.ds(0, _KV // 4)],
                        buf.at[slot, side, pl.ds(0, _KV // 4)],
                        sem.at[slot, side],
                    )
                    if wait:
                        dma.wait()
                    else:
                        dma.start()

            def load_tile(i, *, interior: bool):
                tile = tile_ids[i]

                @pl.when(i + 1 < tile_count)
                def prefetch():
                    transfer((i + 1) % 2, tile_ids[i + 1], last, wait=False)

                transfer(i % 2, tile, last, wait=True)
                k = (
                    buf[i % 2, 0, pl.ds(0, _KV // 4)]
                    .reshape(_KV, 256)
                    .astype(jnp.bfloat16)
                )
                v = (
                    buf[i % 2, 1, pl.ds(0, _KV // 4)]
                    .reshape(_KV, 256)
                    .astype(jnp.bfloat16)
                )
                if interior:
                    return tile, k, v
                g_start = (tile * dcp_world + own_rank) * _KV
                live = jnp.arange(_KV)[:, None] + g_start < last
                return tile, jnp.where(live, k, 0), jnp.where(live, v, 0)

            @pl.when(tile_count == 0)
            def empty_block():
                out[...] = jnp.zeros((q_rows, nh * 256), jnp.bfloat16)
                lse_out[...] = jnp.full((8, rows), -jnp.inf, jnp.float32)

            @pl.when(tile_count > 0)
            def active_block():
                transfer(0, tile_ids[0], last, wait=False)
                heads_flat, lse_1d = _attend_dcp_block(
                    query,
                    compact,
                    pos,
                    interior_count,
                    tile_count,
                    last <= FULL_PREFIX,
                    load_tile,
                    scale_ref,
                    stab_ref,
                    maximum,
                    mass,
                    acc,
                    dcp_rank=own_rank,
                    dcp_world=dcp_world,
                )
                out[...] = heads_flat
                lse_out[...] = jnp.broadcast_to(lse_1d[None, :], (8, rows))

        head_spec = pl.BlockSpec((1, nh, q_rows, 256), lambda b, *_: (b, 0, 0, 0))
        stab_spec = (
            None
            if stab_in is None
            else pl.BlockSpec((1, groups, sub_rows), lambda b, *_: (b, 0, 0))
        )
        raw_out, raw_lse = pl.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=5,
                grid=(batch,),
                in_specs=[
                    page_spec,
                    tile_spec,
                    head_spec,
                    pl.BlockSpec((1, words, q_rows), lambda b, *_: (b, 0, 0)),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(scales.shape, lambda *_: (0, 0)),
                    stab_spec,
                ],
                out_specs=(
                    pl.BlockSpec((q_rows, nh * 256), lambda b, *_: (b, 0)),
                    pl.BlockSpec((8, rows), lambda b, *_: (b, 0)),
                ),
                scratch_shapes=[
                    pltpu.VMEM((2, 2, _KV // 4 + _DCP_BUF_PAD, 4, 256), cache.dtype),
                    pltpu.SemaphoreType.DMA((2, 2)),
                    pltpu.VMEM((groups, sub_rows), jnp.float32),
                    pltpu.VMEM((groups, sub_rows), jnp.float32),
                    pltpu.VMEM((groups, sub_rows, 256), jnp.float32),
                ],
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",), vmem_limit_bytes=_VMEM_BYTES
            ),
            out_shape=(
                jax.ShapeDtypeStruct((batch * q_rows, nh * 256), jnp.bfloat16),
                jax.ShapeDtypeStruct((batch * 8, rows), jnp.float32),
            ),
            name=(
                "qsa_tp8_dcp_prefill_bound"
                if stab_in is not None
                else "qsa_tp8_dcp_prefill"
            ),
        )(
            plan.position,
            end,
            interior_counts,
            counts,
            rank_1d,
            pages,
            tiles,
            q_heads,
            bits,
            pool_5d,
            scales,
            stab_in,
        )
        lse_out = (
            raw_lse[::8]
            .reshape(batch, nh, q_rows)
            .transpose(0, 2, 1)
            .reshape(batch * q_rows, nh)
        )
        return raw_out.reshape(batch * q_rows, nh, 256), lse_out

    if key_norm_bound is not None and key_norm_bound > 0:
        log2_e = math.log2(math.e)
        q_f32 = q_heads.astype(jnp.float32)
        q_norm = jnp.sqrt(jnp.sum(q_f32 * q_f32, axis=-1))
        stab_factor = float(key_norm_bound) * _BOUND_STAB_MARGIN * (log2_e / 16.0)
        stab_3d = q_norm * stab_factor - (_BOUND_STAB_SHIFT * log2_e)
        out_b, lse_b = _run_dcp(stab_3d.reshape(batch, groups, sub_rows))
        stab_nat = stab_3d.transpose(0, 2, 1).reshape(batch * q_rows, nh) * math.log(
            2.0
        )
        diff = lse_b - stab_nat
        bad = jnp.any(
            jnp.isfinite(lse_b)
            & ((diff < _BOUND_STAB_LOW_NAT) | (diff > _BOUND_STAB_HIGH_NAT))
        )
        return lax.cond(bad, lambda: _run_dcp(None), lambda: (out_b, lse_b))
    return _run_dcp(None)


def _scheduled_prefill_dcp(starts, context, tokens, mask_max_len, attend, nh):
    """Scheduled DCP-2 prefill returning (out_bf16 [T, H, 256], lse_f32 [T, H])."""
    if tokens <= 384:
        q_rows = 128
    elif tokens >= 1024 and tokens % 512 == 0:
        q_rows = 512
    elif tokens % 256 == 0:
        q_rows = 256
    else:
        q_rows = 128
    attend = partial(attend, q_rows=q_rows)
    segments = _segments(starts, context, mask_max_len, q_rows, split_mask=False)
    offsets = segments[-1]
    schedule = partial(
        _schedule,
        starts,
        context,
        segments,
        mask_max_len,
        q_rows=q_rows,
        split_mask=False,
    )

    def packed_single(width):
        lanes = jnp.arange(width, dtype=jnp.int32)
        plan = schedule(lanes)
        out_blk, lse_blk = attend(plan, aligned=False)
        lse_pad = jnp.pad(
            lse_blk, ((0, 0), (0, 128 - nh)), constant_values=-jnp.inf
        ).reshape(-1, 1, 128)
        dst = jnp.minimum(plan.first, tokens)
        out_res = copy_row_segments(
            out_blk.reshape(-1, nh * 2, 128),
            jnp.zeros((tokens, nh * 2, 128), jnp.bfloat16),
            lanes * q_rows,
            dst,
            plan.count,
            max_length=q_rows,
        )
        lse_res = copy_row_segments(
            lse_pad,
            jnp.full((tokens, 1, 128), -jnp.inf, jnp.float32),
            lanes * q_rows,
            dst,
            plan.count,
            max_length=q_rows,
        )
        return out_res.reshape(tokens, nh, 256), lse_res[:, 0, :nh]

    def packed_loop():
        width = pl.cdiv(tokens, q_rows) + 4
        lanes = jnp.arange(width, dtype=jnp.int32)

        def run(i, state):
            out_acc, lse_acc = state
            plan = schedule(lanes + i * width)
            out_blk, lse_blk = attend(plan, aligned=False)
            lse_pad = jnp.pad(
                lse_blk, ((0, 0), (0, 128 - nh)), constant_values=-jnp.inf
            ).reshape(-1, 1, 128)
            dst = jnp.minimum(plan.first, tokens)
            next_out = copy_row_segments(
                out_blk.reshape(-1, nh * 2, 128),
                out_acc,
                lanes * q_rows,
                dst,
                plan.count,
                max_length=q_rows,
            )
            next_lse = copy_row_segments(
                lse_pad,
                lse_acc,
                lanes * q_rows,
                dst,
                plan.count,
                max_length=q_rows,
            )
            return next_out, next_lse

        out_res, lse_res = lax.fori_loop(
            0,
            pl.cdiv(offsets[-1], width),
            run,
            (
                jnp.zeros((tokens, nh * 2, 128), jnp.bfloat16),
                jnp.full((tokens, 1, 128), -jnp.inf, jnp.float32),
            ),
        )
        return out_res.reshape(tokens, nh, 256), lse_res[:, 0, :nh]

    if tokens % q_rows == 0:
        num_blocks = tokens // q_rows
        block_ids = jnp.arange(num_blocks, dtype=jnp.int32)
        aligned_plan = schedule(block_ids)

        def aligned():
            out_blk, lse_blk = attend(aligned_plan, aligned=True)
            live = jnp.arange(tokens, dtype=jnp.int32) < starts[-1]
            return (
                jnp.where(live[:, None, None], out_blk, jnp.bfloat16(0.0)),
                jnp.where(live[:, None], lse_blk, -jnp.inf),
            )

        def packed():
            return lax.cond(
                offsets[-1] <= num_blocks,
                lambda: packed_single(num_blocks),
                packed_loop,
            )

        in_place = (
            (starts[0] == 0)
            & (offsets[-1] <= num_blocks)
            & jnp.all(
                (aligned_plan.count == 0) | (aligned_plan.first == block_ids * q_rows)
            )
        )
        return lax.cond(in_place, aligned, packed)
    return packed_loop()


def _scheduled_prefill(
    starts, context, tokens, mask_max_len, attend, w_o, output_scale=None
):
    """Handle history, partial blocks and compact KV traversal."""
    # Short prefill buckets would otherwise compute a full 256 rows for
    # every small fragment. Keep <=1024-token buckets on 256-row query blocks
    # and use 512-row query blocks above 1024 to halve Main-KV HBM reads.
    if tokens <= 256:
        q_rows = 128
    elif tokens > 1024 and tokens % 512 == 0:
        q_rows = 512
    else:
        q_rows = 256
    attend = partial(attend, q_rows=q_rows)
    segments = _segments(starts, context, mask_max_len, q_rows)
    offsets = segments[-1]
    schedule = partial(
        _schedule, starts, context, segments, mask_max_len, q_rows=q_rows
    )

    def packed():
        # Bound temporaries by the input bucket even with many short requests.
        # More fragmented inputs continue at the next window of query blocks.
        width = pl.cdiv(tokens, q_rows) + 4
        lanes = jnp.arange(width, dtype=jnp.int32)

        def run(i, result):
            plan = schedule(lanes + i * width)
            output = attend(plan, aligned=False)
            return copy_row_segments(
                output.reshape(-1, 6, 128),
                result,
                lanes * q_rows,
                jnp.minimum(plan.first, tokens),
                plan.count,
                max_length=q_rows,
            )

        result = lax.fori_loop(
            0,
            pl.cdiv(offsets[-1], width),
            run,
            jnp.zeros((tokens, 6, 128), jnp.bfloat16),
        )
        # Gather valid heads first. Avoid projecting 128 or 256 rows for
        # each short request and copying the wider projected padding.
        return project_output(result.reshape(tokens, 3, 256), w_o, output_scale)

    if tokens % q_rows == 0:
        # Single-request partial buckets and q_rows-aligned multi-request
        # batches already sit at block_ids * q_rows in Q/G/blocks, so they can
        # run the VMEM-fused aligned kernel directly without gather/scatter.
        num_blocks = tokens // q_rows
        block_ids = jnp.arange(num_blocks, dtype=jnp.int32)
        aligned_plan = schedule(block_ids)

        def aligned():
            out = attend(aligned_plan, aligned=True)
            live = (jnp.arange(tokens, dtype=jnp.int32) < starts[-1])[:, None]
            return jnp.where(live, out, jnp.zeros_like(out))

        in_place = (
            (starts[0] == 0)
            & (offsets[-1] <= num_blocks)
            & jnp.all(
                (aligned_plan.count == 0) | (aligned_plan.first == block_ids * q_rows)
            )
        )
        return lax.cond(in_place, aligned, packed)
    return packed()


def qsa_prefill(
    q: jax.Array,
    gate: jax.Array | None,
    blocks: jax.Array,
    starts: jax.Array,
    context: jax.Array,
    main_table: jax.Array,
    cache: jax.Array,
    w_o: jax.Array | None = None,
    *,
    output_scale: jax.Array | None = None,
    mask_max_len: int = MASK_LIMIT,
    main_slot: int = -1,
    k_scale: float | jax.Array = 1.0,
    v_scale: float | jax.Array = 1.0,
    dcp: tuple[jax.Array, int] | None = None,
    return_lse: bool = False,
    key_norm_bound: float | None = None,
):
    """Return local BF16 projection partials in token order and the unchanged pool.

    With ``dcp=(dcp_rank, 2)`` and ``return_lse=True``, returns
    ``(out_bf16 [T, H, 256], lse_f32 [T, H], cache)`` over this rank's owned pages.
    """
    tokens, requests = len(q), len(context)
    if not FULL_PREFIX <= mask_max_len <= MASK_LIMIT:
        raise ValueError("Expected 2048 <= mask_max_len <= 8192")
    if dcp is not None or return_lse:
        if dcp is None or not return_lse:
            raise ValueError("TP8 QSA prefill requires both dcp and return_lse")
        nh = q.shape[1] if q.ndim == 3 else 0
        if nh not in (3, 6) or q.shape != (tokens, nh, 256) or q.dtype != jnp.bfloat16:
            raise ValueError("Expected BF16 Q [T, 3|6, 256] for TP8 DCP prefill")
        if (
            not requests
            or starts.shape != (requests + 1,)
            or context.ndim != 1
            or blocks.shape != (tokens, 512)
            or main_table.ndim != 2
            or main_table.shape[0] != requests
            or not main_table.shape[1]
            or any(x.dtype != jnp.int32 for x in (starts, context, main_table, blocks))
        ):
            raise ValueError(
                "Expected int32 starts, context, per-request pages and block IDs"
            )
        if not tokens:
            return (
                jnp.zeros((0, nh, 256), jnp.bfloat16),
                jnp.full((0, nh), -jnp.inf, jnp.float32),
                cache,
            )
        attend_dcp = partial(
            _attention_dcp,
            q,
            blocks,
            main_table,
            cache,
            dcp=dcp,
            main_slot=main_slot,
            k_scale=k_scale,
            v_scale=v_scale,
            key_norm_bound=key_norm_bound,
        )
        out_f32, lse_f32 = _scheduled_prefill_dcp(
            starts, context, tokens, mask_max_len, attend_dcp, nh
        )
        return out_f32, lse_f32, cache

    valid_wo = w_o is not None and (
        w_o.dtype == jnp.bfloat16
        if output_scale is None
        else (
            w_o.dtype == jnp.float8_e4m3fn
            and output_scale.shape == (2560,)
            and output_scale.dtype == jnp.float32
        )
    )
    if (
        gate is None
        or w_o is None
        or q.shape != (tokens, 3, 256)
        or gate.shape != q.shape
        or w_o.shape != (768, 2560)
        or any(x.dtype != jnp.bfloat16 for x in (q, gate))
        or not valid_wo
    ):
        raise ValueError("Expected BF16 Q/G [T,3,256] and BF16/FP8 W_O [768,2560]")
    if (
        not requests
        or starts.shape != (requests + 1,)
        or context.ndim != 1
        or blocks.shape != (tokens, 512)
        or main_table.ndim != 2
        or main_table.shape[0] != requests
        or not main_table.shape[1]
        or any(x.dtype != jnp.int32 for x in (starts, context, main_table, blocks))
    ):
        raise ValueError(
            "Expected int32 starts, context, per-request pages and block IDs"
        )

    if not tokens:
        return jnp.zeros((0, 2560), jnp.bfloat16), cache

    attend = partial(
        _attention,
        q,
        gate,
        blocks,
        main_table,
        cache,
        w_o,
        output_scale=output_scale,
        mask_max_len=mask_max_len,
        main_slot=main_slot,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    general = partial(
        _scheduled_prefill,
        starts,
        context,
        tokens,
        mask_max_len,
        attend,
        w_o,
        output_scale,
    )
    # Streaming consumes exactly one full KV tile per Q tile. Prefix hits,
    # partial requests and clipped short requests need the scheduled traversal.
    limit = min(tokens, main_table.shape[1] * page_size(cache), mask_max_len)
    if (
        output_scale is None
        and tokens % _KV == 0
        and limit >= _KV
        and tokens <= requests * limit
    ):
        sizes = jnp.diff(starts)
        stream = (
            (starts[0] == 0)
            & (starts[-1] == tokens)
            & jnp.all(
                (sizes == 0) | ((context == 0) & (sizes <= limit) & (sizes % _KV == 0))
            )
        )

        def direct(span):
            return _stream_prefill(
                q,
                gate,
                blocks,
                starts,
                main_table,
                cache,
                w_o,
                limit=span,
                main_slot=main_slot,
                k_scale=k_scale,
                v_scale=v_scale,
            )

        # Keep the streaming grid in the first XLA branch to reduce code loads.
        def dense():
            # The 4K schedule keeps all three heads in flight. Reserve the
            # two-pass schedule only for requests that need the extra tiles.
            if limit > 4096 and requests > 1 and tokens <= requests * 4096:
                return lax.cond(
                    jnp.max(sizes) <= 4096, lambda: direct(4096), lambda: direct(limit)
                )
            return direct(limit)

        return lax.cond(~stream, general, dense), cache
    return general(), cache
