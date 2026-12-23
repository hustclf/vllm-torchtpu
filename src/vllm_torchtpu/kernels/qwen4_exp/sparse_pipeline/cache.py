# SPDX-License-Identifier: Apache-2.0
"""One K plane and one V plane per local TP8 head.

A page stores K then V, each as P/4 FP8[4, 256] rows.
A plane holds P/4 words per channel. Byte t%4 in word t//4 stores token t.
Only the physical base depends on the allocator's optional layer pairing.
Compressed keys, rings and tags retain their existing page formats.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ..qsa import quantize_kv


def page_size(pool):
    if (
        pool.dtype != jnp.float8_e4m3fn
        or pool.shape[2:] != (1, 4, 256)
        or pool.shape[1] % 128
    ):
        raise ValueError("Expected native FP8 pages with 128-aligned token rows")
    return pool.shape[1]


def key_component(main_slot):
    if main_slot not in (-1, 0, 1):
        raise ValueError("Expected an unpaired page or one of two layer slots")
    return 2 * max(main_slot, 0)


def _prepare_token_writes(
    pool_len, size, groups_cap, key, value, pages, logical, comp, k_scale, v_scale
):
    n = len(key)
    valid = (pages >= 0) & (pages < pool_len)
    pos = logical % size
    addr = pages * size + comp * (size // 4) + pos // 4
    first = valid & jnp.concatenate((jnp.ones(1, bool), addr[1:] != addr[:-1]))
    lanes = jnp.arange(n, dtype=jnp.int32)
    slots = jnp.cumsum(first, dtype=jnp.int32) - 1
    slots = jnp.where(first & (slots < groups_cap), slots, groups_cap + lanes)
    indices = (
        jnp.full((groups_cap + n,), n, jnp.int32)
        .at[slots]
        .set(lanes, unique_indices=True)[:groups_cap]
    )
    head = jnp.minimum(indices, n - 1)
    base = jnp.where(indices < n, addr[head], -1)
    src = head[:, None] - pos[head, None] % 4 + jnp.arange(4)
    keep = (src >= indices[:, None]) & (src < n)
    src = jnp.clip(src, 0, n - 1)
    keep &= valid[src] & (addr[src] == base[:, None])
    bits = jnp.sum(keep.astype(jnp.int32) << (8 * jnp.arange(4)), axis=1) * 255
    values = jnp.stack(
        [
            quantize_kv(x[:, 0, :], scale)[src]
            for x, scale in ((key, k_scale), (value, v_scale))
        ],
        axis=1,
    )
    return base, bits, values


def _smem_width(n: int) -> int:
    if n < 1024:
        return max(128, 1 << (n - 1).bit_length())
    return pl.cdiv(n, 1024) * 1024


def _grouped_main_write(pool, base, bits, values, *, size: int, tile: int):
    padded = len(base)
    view = pool.reshape(-1, 4, 256)
    planes = jnp.swapaxes(values, 0, 1)
    packet = 32 if tile % 32 == 0 else 0
    pf_len = _smem_width(padded)
    base_pf = (
        jnp.pad(base, (0, pf_len - padded), constant_values=-1)
        if pf_len > padded
        else base
    )
    bits_pf = jnp.pad(bits, (0, pf_len - padded)) if pf_len > padded else bits
    if packet:
        b2 = base.reshape(-1, packet)
        m2 = bits.reshape(-1, packet)
        seq = jnp.arange(1, packet, dtype=jnp.int32)[None, :]
        bulk = (
            (b2[:, 0] >= 0)
            & jnp.all(m2 == -1, axis=1)
            & jnp.all(b2[:, 1:] == b2[:, :1] + seq, axis=1)
        ).astype(jnp.int32)
    else:
        bulk = jnp.zeros((1,), jnp.int32)
    bulk_pf_len = _smem_width(len(bulk))
    bulk_pf = (
        jnp.pad(bulk, (0, bulk_pf_len - len(bulk))) if bulk_pf_len > len(bulk) else bulk
    )

    def kernel(targets, masks, bulk_ref, data, _old, out, buf, sem):
        start = pl.program_id(0) * tile

        def copy_one(i, *, read: bool, wait: bool):
            index = targets[start + i]
            active = index >= 0
            if read:
                active &= masks[start + i] != -1

            @pl.when(active)
            def issue():
                for part in range(2):
                    dest = out.at[index + part * (size // 4)]
                    local = buf.at[part, i]
                    dma = pltpu.make_async_copy(
                        dest if read else local, local if read else dest, sem
                    )
                    if wait:
                        dma.wait()
                    else:
                        dma.start()

        def merge_one(i):
            mask = masks[start + i]

            @pl.when((mask != -1) & (targets[start + i] >= 0))
            def partial():
                old = pltpu.bitcast(
                    jnp.stack((buf[0, i], buf[1, i]), axis=0).reshape(8, 256),
                    jnp.uint32,
                )
                new = pltpu.bitcast(
                    jnp.stack((data[0, i], data[1, i]), axis=0).reshape(8, 256),
                    jnp.uint32,
                )
                word_mask = mask.astype(jnp.uint32)
                merged = pltpu.bitcast(
                    (old & ~word_mask) | (new & word_mask), pool.dtype
                ).reshape(2, 4, 256)
                buf[0, i] = merged[0]
                buf[1, i] = merged[1]

        buf[...] = data[...]
        if packet:
            n_pkt = tile // packet
            pkt_base = pl.program_id(0) * n_pkt

            def read_packets(wait: bool):
                @pl.loop(0, n_pkt)
                def _(p):
                    j0 = pl.multiple_of(p * packet, packet)

                    @pl.when(bulk_ref[pkt_base + p] == 0)
                    def _():
                        @pl.loop(0, packet)
                        def _(k):
                            copy_one(j0 + k, read=True, wait=wait)

            read_packets(False)
            read_packets(True)

            @pl.loop(0, n_pkt)
            def _(p):
                j0 = pl.multiple_of(p * packet, packet)

                @pl.when(bulk_ref[pkt_base + p] == 0)
                def _():
                    @pl.loop(0, packet)
                    def _(k):
                        merge_one(j0 + k)

            def write_packets(wait: bool):
                @pl.loop(0, n_pkt)
                def _(p):
                    j0 = pl.multiple_of(p * packet, packet)

                    @pl.when(bulk_ref[pkt_base + p] != 0)
                    def _():
                        idx0 = targets[start + j0]
                        for part in range(2):
                            dma = pltpu.make_async_copy(
                                buf.at[part, pl.ds(j0, packet)],
                                out.at[pl.ds(idx0 + part * (size // 4), packet)],
                                sem,
                            )
                            if wait:
                                dma.wait()
                            else:
                                dma.start()

                    @pl.when(bulk_ref[pkt_base + p] == 0)
                    def _():
                        @pl.loop(0, packet)
                        def _(k):
                            copy_one(j0 + k, read=False, wait=wait)

            write_packets(False)
            write_packets(True)
        else:
            pl.loop(0, tile)(lambda i: copy_one(i, read=True, wait=False))
            pl.loop(0, tile)(lambda i: copy_one(i, read=True, wait=True))
            pl.loop(0, tile)(merge_one)
            pl.loop(0, tile)(lambda i: copy_one(i, read=False, wait=False))
            pl.loop(0, tile)(lambda i: copy_one(i, read=False, wait=True))

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    block = (2, tile, 4, 256)
    updated = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(padded // tile,),
            in_specs=[pl.BlockSpec(block, lambda i, *_: (0, i, 0, 0)), hbm],
            out_specs=hbm,
            scratch_shapes=[pltpu.VMEM(block, pool.dtype), pltpu.SemaphoreType.DMA],
        ),
        input_output_aliases={4: 0},
        out_shape=jax.ShapeDtypeStruct(view.shape, view.dtype),
        name="tp8_grouped_main_write",
    )(base_pf, bits_pf, bulk_pf, planes, view)
    return updated.reshape(pool.shape)


def write_tokens(
    pool, key, value, pages, logical, main_slot, k_scale, v_scale, *, requests
):
    """Write each touched group once, reading only partial groups for merge.

    The page manager supplies disjoint writable ranges. A request may touch
    three extra lanes at either end. Padding never acquires a destination.
    """
    size = page_size(pool)
    n = len(key)
    if n == 0:
        return pool
    groups = min(n, (n + 6 * requests) // 4)
    tile = min(128, groups)
    padded = pl.cdiv(groups, tile) * tile
    base, bits, values = _prepare_token_writes(
        len(pool),
        size,
        padded,
        key,
        value,
        pages,
        logical,
        key_component(main_slot),
        k_scale,
        v_scale,
    )
    return _grouped_main_write(pool, base, bits, values, size=size, tile=tile)


def write_tokens_stacked(
    pool,
    keys,
    values,
    pages,
    logical,
    main_slots,
    k_scales,
    v_scales,
    *,
    requests,
):
    """Write all QSA layers' plane-major main-KV groups in one Pallas call.

    Different layer groups own disjoint physical pages and paired layers within a
    group own disjoint component planes (`comp in {0, 2}`), so all layers' group
    descriptors are prepared with `jax.vmap` and merged in a single kernel call.
    """
    size = page_size(pool)
    num_layers = len(keys)
    if num_layers == 0 or keys.shape[1] == 0:
        return pool
    n = keys.shape[1]
    comps = jnp.asarray([key_component(int(s)) for s in main_slots], jnp.int32)
    per_layer = min(n, (n + 6 * requests) // 4)
    base, bits, vals = jax.vmap(
        lambda k, v, p, c, ks, vs: _prepare_token_writes(
            len(pool), size, per_layer, k, v, p, logical, c, ks, vs
        )
    )(keys, values, pages, comps, k_scales, v_scales)
    total = num_layers * per_layer
    tile = min(128, total)
    padded = pl.cdiv(total, tile) * tile
    base = base.reshape(total)
    bits = bits.reshape(total)
    vals = vals.reshape(total, 2, 4, 256)
    extra = padded - total
    if extra > 0:
        base = jnp.pad(base, (0, extra), constant_values=-1)
        bits = jnp.pad(bits, (0, extra), constant_values=0)
        vals = jnp.pad(vals, ((0, extra), (0, 0), (0, 0), (0, 0)))
    return _grouped_main_write(pool, base, bits, vals, size=size, tile=tile)
