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
    (indices,) = jnp.nonzero(first, size=groups_cap, fill_value=n)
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


def _grouped_main_write(pool, base, bits, values, *, size: int, tile: int):
    padded = len(base)
    view = pool.reshape(-1, 4, 256)

    def kernel(targets, masks, data, _old, out, buf, sem):
        start = pl.program_id(0) * tile

        def transfer(read, wait):
            @pl.loop(0, tile)
            def copy(i):
                index = targets[start + i]
                active = index >= 0
                if read:
                    active &= masks[start + i] != -1

                @pl.when(active)
                def issue():
                    for part in range(2):
                        dest = out.at[index + part * (size // 4)]
                        local = buf.at[i, part]
                        dma = pltpu.make_async_copy(
                            dest if read else local, local if read else dest, sem
                        )
                        if wait:
                            dma.wait()
                        else:
                            dma.start()

        buf[...] = data[...]
        transfer(True, False)
        transfer(True, True)

        # Mask the bytes of both component words identically. Keep accepted
        # tokens in the first group and future bytes in the last group.
        @pl.loop(0, tile)
        def merge(i):
            mask = masks[start + i]

            @pl.when((mask != -1) & (targets[start + i] >= 0))
            def partial():
                old = pltpu.bitcast(buf[i].reshape(8, 256), jnp.uint32)
                new = pltpu.bitcast(data[i].reshape(8, 256), jnp.uint32)
                bits = mask.astype(jnp.uint32)
                result = (old & ~bits) | (new & bits)
                buf[i] = pltpu.bitcast(result, pool.dtype).reshape(2, 4, 256)

        transfer(False, False)
        transfer(False, True)

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    block = (tile, 2, 4, 256)
    updated = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(padded // tile,),
            in_specs=[pl.BlockSpec(block, lambda i, *_: (i, 0, 0, 0)), hbm],
            out_specs=hbm,
            scratch_shapes=[pltpu.VMEM(block, pool.dtype), pltpu.SemaphoreType.DMA],
        ),
        input_output_aliases={3: 0},
        out_shape=jax.ShapeDtypeStruct(view.shape, view.dtype),
        name="tp8_grouped_main_write",
    )(base, bits, values, view)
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
