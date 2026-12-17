# SPDX-License-Identifier: Apache-2.0
"""TP8 Q/G prefill on v7x. One rank owns three Q/G pairs.

Each input tile contains two 256-row GEMMs per local head.
The columns are [Q0, G0, Q1, G1, Q2, G2], each 256 channels wide.
"""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def gemma_norm(z, weight):
    f = z.astype(jnp.float32)
    return (
        f
        * jax.lax.rsqrt(jnp.mean(f * f, -1, keepdims=True) + 1e-06)
        * (1 + weight.astype(jnp.float32))
    ).astype(jnp.bfloat16)


def rotate_query(z, angles, *, index=False):
    """Rotate lanes 0:64 using fixed shifts within one 128-lane vector."""
    lo = z[:, :128]
    lane = jnp.arange(128)[None, :]
    first = lane < 32
    # The cache stores [cos, sin, padding]. A right shift by 96 is a
    # left shift by 32. Lanes 64:128 are selected from the input below.
    cos = jnp.where(first, angles, pltpu.roll(angles, 32, axis=1))
    sin = jnp.where(first, pltpu.roll(angles, 96, axis=1), angles)
    other = jnp.where(first, -pltpu.roll(lo, 96, axis=1), pltpu.roll(lo, 32, axis=1))
    x, y = lo.astype(jnp.float32) * cos, other.astype(jnp.float32) * sin
    if index:
        # The indexer rounds one product per half before the addition.
        x = jnp.where(first, x, x.astype(jnp.bfloat16).astype(jnp.float32))
        y = jnp.where(first, y.astype(jnp.bfloat16).astype(jnp.float32), y)
    rotated = (x + y).astype(z.dtype)
    low = jnp.where(lane < 64, rotated, z[:, :128])
    if z.shape[1] == 128:
        return low
    return jnp.concatenate((low, z[:, 128:]), axis=1)


# Each head reuses the same RHS for two 256-row accumulations.
TILE_ROWS = 512


def supports_prefill(tokens, trig_dtype):
    """Keep one RoPE row in VMEM per token, up to the TP8 QSA layer limit."""
    return (
        0 < tokens <= 32768 and tokens % TILE_ROWS == 0 and trig_dtype == jnp.bfloat16
    )


def qg_prefill(x, weight, norm, positions, trig, *, scale=None):
    """Run with one MXU each for Q and G. Pass positions=None for sliced RoPE."""
    tokens = len(x)
    if (
        not supports_prefill(tokens, trig.dtype)
        or x.shape != (tokens, 2560)
        or weight.shape != (2560, 1536)
        or norm.shape != (256,)
        or (positions is not None and positions.shape != (tokens,))
        or (positions is None and trig.shape != (tokens, 128))
        or trig.ndim != 2
        or trig.shape[1] != 128
        or any(v.dtype != jnp.bfloat16 for v in (x, norm))
        or weight.dtype != (jnp.bfloat16 if scale is None else jnp.float8_e4m3fn)
        or (
            scale is not None and (scale.shape != (1536,) or scale.dtype != jnp.float32)
        )
    ):
        raise ValueError("Expected aligned BF16 rows and three TP8 Q/G pairs")
    indexed = positions is not None
    rows = trig[positions] if indexed else trig
    tile, bm = TILE_ROWS, TILE_ROWS // 2
    blocks = tokens // tile
    # At 14K rows the bulk RoPE DMA can outlast tile 0. Prime two
    # tiles together so tile 1 can compute while that copy finishes.
    ready_tiles = 2 if tokens >= 14 * 1024 else 1
    ready_rows = tile * ready_tiles

    def body(xr, wr, nr, rr, scales, q, g, xb, wb, ob, rope, n, sem):
        # Each MXU has four 256-row accumulators. Heads 0 and 1 alternate
        # pairs. Splitting head 2 frees slots 0 and 1 for the next tile.
        slots = (0, 1, 2, 3, 0, 2)
        shape = jax.ShapeDtypeStruct((bm, 256), jnp.float32)
        banks = [
            [jax.empty_ref(shape, memory_space=pltpu.ACC(m)) for m in range(2)]
            for _ in range(4)
        ]

        def inputs(i, s):
            return pltpu.make_async_copy(
                xr.at[pl.ds(i * tile, tile), :], xb.at[s], sem.at[s]
            )

        def output(i, s, m, *, first_two=False):
            # Write completed heads 0/1 while head 2 is still accumulating.
            # Semaphores 2..5 cover head 2 and 12..15 cover heads 0/1.
            hs = slice(0, 2) if first_two else slice(2, 3)
            return pltpu.make_async_copy(
                ob.at[s, m, hs, :, :],
                (q, g)[m].at[hs, pl.ds(i * tile, tile), :],
                sem.at[(12 if first_two else 2) + 2 * s + m],
            )

        def push(h, k):
            # Alternate which of Q/G is read first and reverse the order
            # from K4 onwards. k is unrolled, so the XOR folds at trace time.
            first = (k & 1) ^ int(k >= 4)
            for slot in range(2):
                m = slot ^ first
                panel = wb[h, pl.ds(k * 256, 256), pl.ds(m * 256, 256)]
                pltpu.matmul_push_rhs(panel, k % 2, m)

        def retire(i, s, j, m):
            head, half = divmod(j, 2)
            pos = half * bm
            z = pltpu.matmul_pop(banks[slots[j]][m])
            if scales is not None:
                offset = head * 512 + m * 256
                z *= scales[pl.ds(offset, 256)][None, :]
            z = z.astype(jnp.bfloat16)
            if m == 0:
                table = rr if indexed else rope
                cs = table[pl.ds(i * tile + pos, bm), :]
                z = rotate_query(gemma_norm(z, n[...]), cs)
            ob[s, m, head, pl.ds(pos, bm), :] = z

        # Begin computing with just head 0 and the first input tile in VMEM.
        weights = [
            pltpu.make_async_copy(
                wr.at[:, pl.ds(h * 512, 512)], wb.at[h], sem.at[6 + h]
            )
            for h in range(3)
        ]
        norm_copy = pltpu.make_async_copy(nr, n, sem.at[9])
        trig_copy = (
            None
            if indexed
            else pltpu.make_async_copy(
                rr.at[:ready_rows, :], rope.at[:ready_rows, :], sem.at[10]
            )
        )

        def trig_rest():
            return pltpu.make_async_copy(
                rr.at[ready_rows:, :], rope.at[ready_rows:, :], sem.at[11]
            )

        weights[0].start()
        inputs(0, 0).start()
        norm_copy.start()
        if trig_copy is not None:
            trig_copy.start()
        weights[1].start()
        weights[2].start()
        if blocks > 1:
            inputs(1, 1).start()
            if not indexed:
                trig_rest().start()
        weights[0].wait()
        push(0, 0)

        def issue(i, s, j, *, drain=False):
            head = j // 2
            count = 2 if head < 2 else 1
            for k in range(10):
                if j == 5 and k == 9:

                    @pl.when(i + 1 < blocks)
                    def early():
                        push(0, 0)

                # Before head 0 uses K9 from MSR1, MSR0 is already free
                # for head 1's K0. Only tile 0 needs the weight DMA wait.
                if head == 0 and not drain and k == 8:
                    weights[1].wait()

                if head == 0 and k == 9:
                    push(1, 0)

                for r in range(count):
                    half = (j + r) % 2
                    lhs = xb[s, pl.ds(half * bm, bm), pl.ds(k * 256, 256)]
                    for m in range(2):
                        pltpu.matmul_acc_lhs(
                            banks[slots[j + r]][m],
                            lhs,
                            load_staged_rhs=k % 2 if r == 0 else None,
                        )

                    if r == 0:
                        if k < 9:
                            if not (head == 1 and k == 0):
                                push(head, k + 1)
                        elif head == 0:
                            # MSR1 is free after K9 is loaded. Preload head
                            # 1's K1 here and skip the usual push at K0.
                            push(1, 1)
                        elif head == 1:

                            @pl.when(i == 0)
                            def ready():
                                weights[2].wait()

                            push(2, 0)
                        elif j == 4:
                            push(2, 0)

                # Defer the input wait to K7, before the next tile reads X.
                if blocks > 1 and j == 5 and k == 7:

                    @pl.when(i + 1 < blocks)
                    def wait_input():
                        inputs(i + 1, 1 - s).wait()

                if j == 2 and k == 0:

                    @pl.when(i >= 2)
                    def reuse():
                        for c in range(2):
                            output(i - 2, s, c, first_two=True).wait()
                            output(i - 2, s, c).wait()

                if j and k == 0:
                    for prev in range(j - (1 if j == 5 else 2), j):
                        for c in (1, 0):
                            retire(i, s, prev, c)

                # Head 2's second half overlaps the two writebacks. The
                # final tile uses the same schedule as all preceding tiles.
                if j == 5 and k == 4:
                    output(i, s, 1, first_two=True).start()
                if j == 5 and k == 6:
                    output(i, s, 0, first_two=True).start()

                # Drain the previous tile's last head while projecting
                # the first half of the next tile.
                if drain:
                    if k == 1 and not indexed:

                        @pl.when(i == ready_tiles)
                        def rest():
                            trig_rest().wait()

                    if k == 9:

                        @pl.when(i + 1 < blocks)
                        def refill():
                            inputs(i + 1, 1 - s).start()

                    if k in (2, 5):
                        m = int(k == 2)
                        retire(i - 1, 1 - s, 5, m)
                        output(i - 1, 1 - s, m).start()

        inputs(0, 0).wait()
        issue(0, 0, 0)
        norm_copy.wait()
        if trig_copy is not None:
            trig_copy.wait()

        def step(i, _):
            s = i % 2
            for j in (2, 4, 5):
                issue(i, s, j)

            if blocks > 1:

                @pl.when(i + 1 < blocks)
                def advance():
                    issue(i + 1, 1 - s, 0, drain=True)

        jax.lax.fori_loop(0, blocks, step, None)
        last = blocks - 1
        for m in (1, 0):
            retire(last, last % 2, 5, m)
            output(last, last % 2, m).start()
        # Only the last two tiles can still have outstanding writes.
        for i in range(max(0, last - 1), blocks):
            for m in range(2):
                output(i, i % 2, m, first_two=True).wait()
                output(i, i % 2, m).wait()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)

    def v(*s):
        return pltpu.VMEM(s, jnp.bfloat16)

    q, g = pl.pallas_call(
        body,
        grid=(),
        # Let XLA keep the gather result in VMEM for indexed batches.
        # Contiguous tables use explicit DMA and overlap with projection.
        in_specs=[hbm] * 3
        + [
            pl.BlockSpec() if indexed else hbm,
            pl.BlockSpec() if scale is not None else None,
        ],
        out_specs=(hbm, hbm),
        out_shape=(jax.ShapeDtypeStruct((3, tokens, 256), jnp.bfloat16),) * 2,
        scratch_shapes=[
            v(2, tile, 2560),
            pltpu.VMEM((3, 2560, 512), weight.dtype),
            v(2, 2, 3, tile, 256),
            # Keep RoPE aligned by placing the one-row norm buffer last.
            None if indexed else v(tokens, 128),
            v(256),
            pltpu.SemaphoreType.DMA((16,)),
        ],
        # Leave VMEM for the producer of the indexed table (up to 8 MiB).
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=(32 if indexed else 63) * 2**20
        ),
        name="qsa_tp8_qg",
    )(x, weight, norm, rows, scale)
    return q.transpose(1, 0, 2), g.transpose(1, 0, 2)
