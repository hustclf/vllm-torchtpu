# SPDX-License-Identifier: Apache-2.0
"""Numerical and routing tests for TP8 packed prefill."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from ml_dtypes import bfloat16, float8_e4m3fn

from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import qsa_prefill


def _case(slot):
    rng = np.random.default_rng(543)
    starts = np.array([0, 3, 3, 9, 15, 19], np.int32)
    context = np.array([0, 0, 2046, 3070, 4095], np.int32)
    tokens, page = 23, 384
    table = np.full((len(context), 11), -1, np.int32)
    pages = rng.permutation(32)
    pool = np.full((32, page, 1, 4, 256), np.nan, float8_e4m3fn)
    pair = max(0, slot) * 2
    q, g = (rng.normal(size=(tokens, 3, 256)).astype(bfloat16) for _ in range(2))
    w = rng.normal(0, 0.02, (768, 2560)).astype(bfloat16)
    ids = np.full((tokens, 512), -1, np.int32)
    z = np.zeros_like(q)
    for b, size in enumerate(np.diff(starts)):
        if not size:
            continue
        end = context[b] + size
        n = (end + page - 1) // page
        table[b, :n], pages = pages[:n], pages[n:]
        k, v = (rng.normal(size=(end, 256)).astype(float8_e4m3fn) for _ in range(2))
        # The last partial group must be visible even with 512 selected groups.
        v[-3:] = 12
        pos = np.arange(end)
        row = pos % page // 4 + pair * (page // 4)
        pool[table[b, pos // page], row, 0, pos % 4] = k
        pool[table[b, pos // page], row + page // 4, 0, pos % 4] = v
        for t in range(starts[b], starts[b + 1]):
            length = context[b] + t - starts[b] + 1
            if length <= 2048:
                # Dense must ignore the empty selection.
                keys = np.arange(length)
            else:
                # Alternate full selections with disjoint, sparse masks.
                count = 512 if t % 2 else 7
                groups = rng.choice(length // 4, count, replace=False)
                ids[t, :count] = groups
                keys = np.concatenate(
                    (
                        (4 * groups[:, None] + np.arange(4)).ravel(),
                        np.arange(length - length % 4, length),
                    )
                )
            logits = q[t].astype(np.float32) @ k[keys].astype(np.float32).T * (0.5 / 16)
            prob = np.exp(logits - logits.max(axis=1, keepdims=True))
            prob /= prob.sum(axis=1, keepdims=True)
            heads = (prob @ v[keys].astype(np.float32) * 0.75).astype(bfloat16)
            gate = (1 / (1 + np.exp(-g[t].astype(np.float32)))).astype(bfloat16)
            z[t] = heads * gate
    ref = (z.reshape(tokens, -1).astype(np.float32) @ w.astype(np.float32)).astype(
        bfloat16
    )
    return tuple(map(jnp.asarray, (q, g, ids, starts, context, table, pool, w))), ref


@pytest.mark.parametrize("slot,mask", [(1, 8192), (1, 3073), (-1, 2048)])
def test_packed_prefill(slot, mask):
    args, ref = _case(slot)
    fn = partial(
        qsa_prefill,
        main_slot=slot,
        k_scale=0.5,
        v_scale=0.75,
        mask_max_len=mask,
    )
    with pltpu.force_tpu_interpret_mode():
        y, cache = jax.jit(fn)(*args)
    assert y.dtype == jnp.bfloat16 and y.shape == ref.shape
    np.testing.assert_array_equal(cache.view(jnp.uint8), args[6].view(jnp.uint8))
    np.testing.assert_array_equal(y[19:], 0)
    np.testing.assert_allclose(
        y.astype(jnp.float32), ref.astype(np.float32), atol=0.003, rtol=0.02
    )


def test_aligned_requests_and_empty_bucket():
    q = jnp.zeros((512, 3, 256), jnp.bfloat16)
    ids = jnp.full((512, 512), -1, jnp.int32)
    pool = jnp.full((4, 128, 1, 4, 256), jnp.nan, jnp.float8_e4m3fn)
    pool = pool.at[:, :32, 0].set(0)
    pool = pool.at[:2, 32:64, 0].set(-2).at[2:, 32:64, 0].set(4)
    table = jnp.array([[3, 2], [1, 0]], jnp.int32)
    weight = jnp.eye(768, 2560, dtype=jnp.bfloat16)
    fn = jax.jit(partial(qsa_prefill, main_slot=0))
    with pltpu.force_tpu_interpret_mode():
        for starts in ([0, 256, 512], [0, 0, 0]):
            y, _ = fn(
                q,
                q,
                ids,
                jnp.array(starts),
                jnp.zeros(2, jnp.int32),
                table,
                pool,
                weight,
                v_scale=jnp.float32(0.5),
            )
            np.testing.assert_array_equal(y[:256, :768], 1 if starts[-1] else 0)
            np.testing.assert_array_equal(y[256:, :768], -0.5 if starts[-1] else 0)
            np.testing.assert_array_equal(y[:, 768:], 0)


def test_mixed_serving_prefix(monkeypatch):
    """Handle complete short requests without shifting packed rows."""
    from vllm_torchtpu.kernels.qwen4_exp.qsa import _token_metadata
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import serving

    (q, g, ids, starts, ctx, main, pool, w), ref = _case(1)
    n = 256
    q, g, ids = (
        jnp.pad(x, [(0, n - len(x))] + [(0, 0)] * (x.ndim - 1)) for x in (q, g, ids)
    )
    req, pos, valid = _token_metadata(n, starts, ctx)
    lengths = jnp.where(valid, pos + 1, 0)

    def short_rows(q, g, blocks, lens, table, cache, **kwargs):
        np.testing.assert_array_equal(lens[:3], [1, 2, 3])
        np.testing.assert_array_equal(lens[3:], 0)
        np.testing.assert_array_equal(table[:3], main[req[:3]])
        assert kwargs["main_slot"] == 1
        return jnp.ones_like(q)

    monkeypatch.setattr(serving.attention, "qsa", short_rows)
    monkeypatch.setattr(serving, "select_blocks", lambda *a, **kw: ids)
    monkeypatch.setattr(serving, "query_gate", lambda *a, **kw: (q, g))
    monkeypatch.setattr(
        serving.kv_prefill,
        "project_and_write",
        lambda *a, **kw: (pool, None, req, lengths),
    )

    def bf(*shape):
        return jax.ShapeDtypeStruct(shape, jnp.bfloat16)

    with pltpu.force_tpu_interpret_mode():
        cache, y, selected = serving.tp8_qsa_step(
            bf(n, 2560),
            bf(2560, 1536),
            bf(2560, 256),
            bf(2560, 256),
            bf(2560, 640),
            w,
            bf(256),
            bf(256),
            bf(128),
            bf(128),
            pos,
            bf(8192, 128),
            pool,
            starts,
            ctx,
            jnp.arange(len(ctx)),
            main.reshape(-1),
            main.reshape(-1),
            compress_ratio=4,
            token_topk=2048,
            norm_eps=1e-6,
            rotary_dim=64,
            max_query_len=4,
            main_slot=1,
            k_scale=0.5,
            v_scale=0.75,
            mask_max_len=3073,
        )
    np.testing.assert_array_equal(cache.view(jnp.uint8), pool.view(jnp.uint8))
    expected = serving.project_output(jnp.ones_like(q[:3]), w, None)
    np.testing.assert_array_equal(y[:3], expected)
    np.testing.assert_allclose(
        y[3:19].astype(jnp.float32), ref[3:19].astype(np.float32), atol=0.003, rtol=0.02
    )
    np.testing.assert_array_equal(y[19:], 0)
    np.testing.assert_array_equal(selected[0, :3], [0, -1, -1])
    assert selected.shape == (n, 2051)


@pytest.mark.parametrize("mask", [2047, 8193])
def test_segment_limits(mask):
    def spec(shape, dtype=jnp.int32):
        return jax.ShapeDtypeStruct(shape, dtype)

    q = spec((8192, 3, 256), jnp.bfloat16)
    args = (
        q,
        q,
        spec((8192, 512)),
        spec((5,)),
        spec((4,)),
        spec((4, 512)),
        spec((2048, 512, 1, 4, 256), jnp.float8_e4m3fn),
        spec((768, 2560), jnp.bfloat16),
    )
    with pytest.raises(ValueError, match="mask_max_len"):
        jax.eval_shape(partial(qsa_prefill, mask_max_len=mask), *args)


def test_kv_proj_prefill_roundtrip(monkeypatch):
    """Read the framework projector's FP8 output across nonconsecutive pages."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import kv_prefill

    # Only exercise main KV. CPU interpret mode cannot bitcast the ring
    # references, and no compressed index is used below the dense limit.
    monkeypatch.setattr(
        kv_prefill,
        "qsa_cache_writes",
        partial(kv_prefill.qsa_cache_writes, write_indexer=False),
    )
    # Distinct keys and values in all four lanes on permuted pages.
    tokens, page = 1024, 384
    main = jnp.array([[4, 1, 6]], jnp.int32)
    comp = jnp.array([[5, 2, 3]], jnp.int32)
    pool = jnp.zeros((7, page, 1, 4, 256), jnp.float8_e4m3fn)

    def bf(*shape):
        return jnp.zeros(shape, jnp.bfloat16)

    pos = np.arange(tokens)
    key = np.where(pos % 5 < 2, -1, 1).astype(np.float32)
    value = ((pos % 4) + (pos // page) * 4).astype(np.float32)
    x = (
        bf(tokens, 2560)
        .at[:, 0]
        .set(key.astype(jnp.bfloat16))
        .at[:, 1]
        .set(value.astype(jnp.bfloat16))
    )
    wk = bf(2560, 256).at[0].set(1)
    wv = bf(2560, 256).at[1].set(1)
    trig = bf(tokens, 128).at[:, :32].set(1)
    scales = dict(main_slot=1, k_scale=0.25, v_scale=0.5)
    with pltpu.force_tpu_interpret_mode():
        pool, _, _, _ = kv_prefill.project_and_write(
            x,
            (wk, wv, bf(2560, 640), bf(256), bf(128), bf(128)),
            jnp.arange(tokens),
            trig,
            pool,
            jnp.array([0, tokens]),
            jnp.array([0]),
            jnp.array([0], jnp.int32),
            main,
            comp,
            compressed_slot=7,
            max_query_len=4,
            **scales,
        )
        q = bf(tokens, 3, 256).at[:, :, 0].set(8)
        out, _ = qsa_prefill(
            q,
            jnp.zeros_like(q),
            jnp.full((tokens, 512), -1, jnp.int32),
            jnp.array([0, tokens]),
            jnp.zeros(1, jnp.int32),
            main,
            pool,
            jnp.eye(768, 2560, dtype=jnp.bfloat16),
            **scales,
        )
    weights = np.exp(key / 2)
    expected = np.cumsum(weights * value) / np.cumsum(weights) * 0.5
    np.testing.assert_allclose(
        np.asarray(out[:, 0], np.float32), expected, atol=0.01, rtol=0.01
    )


@pytest.mark.parametrize("end", [2560, 3073, 3584, 3585, 4096])
def test_topk_mask_word_boundaries(end):
    """Check unsigned shift counts and the implicit incomplete KV group."""
    from jax.experimental import pallas as pl

    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.qsa_prefill import (
        _topk_mask,
    )

    rows = 512
    start = end - rows
    rng = np.random.default_rng(543)
    ids = np.stack([rng.choice(1024, 512, replace=False) for _ in range(rows)])
    ids[::4] = -1
    ids[1::4] = np.arange(512)
    ids[2::4] = np.arange(512, 1024)
    ids = ids.astype(np.int32)
    # Independent reference, including IDs before and after the target word.
    visible = np.zeros((rows, 1024), np.uint8)
    lengths = start + 1 + np.arange(rows)
    row, col = np.nonzero((ids >= 0) & (ids < lengths[:, None] // 4))
    visible[row, ids[row, col]] = 1
    tail = np.flatnonzero(lengths % 4)
    visible[tail, lengths[tail] // 4] = 1
    expected = np.packbits(visible, axis=1, bitorder="little").view("<i4")

    def kernel(selected, masks):
        _topk_mask(selected[...], masks, start, start + rows)

    with pltpu.force_tpu_interpret_mode():
        masks = pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((1, 32, rows), jnp.int32),
            interpret=True,
        )(jnp.asarray(ids))
    written = 8 * ((end + 1023) // 1024)
    np.testing.assert_array_equal(masks[0, :written], expected.T[:written])


@pytest.mark.parametrize("page, first", [(512, 2048), (3328, 3584), (3328, 4608)])
def test_streaming_topk(page, first):
    """Read KV once across the dense prefix, a masked suffix and a page break."""
    tokens = first + 512
    starts = jnp.array([0, first, first, tokens], jnp.int32)
    context = jnp.array([0, 8192, 0], jnp.int32)
    n = (first + page - 1) // page
    table = np.full((3, n), -1, np.int32)
    table[0] = np.arange(n, 0, -1)
    table[2, 0] = 0
    pool = np.full((n + 1, page, 1, 4, 256), np.nan, float8_e4m3fn)
    ids = np.full((tokens, 512), -1, np.int32)
    q = np.zeros((tokens, 3, 256), bfloat16)
    q[:, :, 0] = [8, -8, 16]
    expected = np.empty((tokens, 3), np.float32)
    for req, offset, size in ((0, 0, first), (2, first, 512)):
        pos = np.arange(size)
        pages = table[req, pos // page]
        key = (pos % 5 - 2).astype(np.float32)
        value = (pos // 512 + req - 1).astype(np.float32)
        row = pos % page // 4 + page // 2
        pool[pages, row, 0, pos % 4] = 0
        pool[pages, row, 0, pos % 4, 0] = key
        pool[pages, row + page // 4, 0, pos % 4] = value[:, None]
        weights = np.exp(key[:, None] * np.array([0.25, -0.25, 0.5]))
        weighted = weights * value[:, None]
        ref = weighted.cumsum(0) / weights.cumsum(0)
        for row in range(2048, size):
            # Query rows with a full final group have no diagonal selection.
            # Include bit 31 and two non-adjacent 512-token KV tiles.
            ids[row, :3] = [0, 31, 384]
            selected = (ids[row, :3, None] * 4 + np.arange(4)).reshape(-1)
            keep = np.r_[selected, np.arange((row + 1) // 4 * 4, row + 1)]
            ref[row] = weighted[keep].sum(0) / weights[keep].sum(0)
        expected[offset : offset + size] = ref * 0.375

    with pltpu.force_tpu_interpret_mode():
        out, _ = jax.jit(partial(qsa_prefill, main_slot=1))(
            jnp.asarray(q),
            jnp.zeros_like(q),
            jnp.asarray(ids),
            starts,
            context,
            jnp.asarray(table),
            jnp.asarray(pool),
            jnp.eye(768, 2560, dtype=jnp.bfloat16),
            k_scale=jnp.float32(0.5),
            v_scale=jnp.float32(0.75),
        )
    actual = np.asarray(out[:, :768], np.float32).reshape(tokens, 3, 256)
    np.testing.assert_allclose(
        actual,
        np.broadcast_to(expected[:, :, None], actual.shape),
        atol=0.005,
        rtol=0.01,
    )
    np.testing.assert_array_equal(out[:, 768:], 0)


def test_streaming_ring_wrap():
    """The first tile of a new request must not evict a live prefix."""
    tokens = 4096
    # Five slots for four live tiles and one prefetch. The second
    # request starts at slot four, so its KV prefix wraps back to zero.
    page = 2048
    table = jnp.array([[1], [-1], [0]], jnp.int32)
    starts = jnp.array([0, 2048, 2048, 4096], jnp.int32)
    cache = np.full((2, page, 1, 4, 256), np.nan, float8_e4m3fn)
    kv = cache.reshape(2, 4, page, 256)
    kv[:, 0] = 0
    values = np.repeat(
        np.array([-2.0, 1.0, 0.0, 3.0, 5.0, 0.0, -3.0, 2.0], np.float32), 512
    )
    kv[[1, 0], 1] = values.reshape(2, page, 1)
    q = jnp.zeros((tokens, 3, 256), jnp.bfloat16)
    with pltpu.force_tpu_interpret_mode():
        out, _ = jax.jit(partial(qsa_prefill, mask_max_len=2048))(
            q,
            q,
            jnp.full((tokens, 512), -1, jnp.int32),
            starts,
            jnp.zeros(3, jnp.int32),
            table,
            jnp.asarray(cache),
            jnp.eye(768, 2560, dtype=jnp.bfloat16),
        )
    expected = values.reshape(2, page).cumsum(1) / (2 * np.arange(1, page + 1))
    np.testing.assert_allclose(
        np.asarray(out[:, 0], np.float32), expected.ravel(), atol=0.005, rtol=0.005
    )


def test_dense_mask_share_one_query_block():
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.qsa_prefill import (
        _schedule,
        _segments,
    )

    starts = jnp.array([0, 512], jnp.int32)
    context = jnp.array([2046], jnp.int32)
    spans = _segments(starts, context, 8192)
    plan = _schedule(starts, context, spans, 8192, jnp.arange(2))
    np.testing.assert_array_equal(plan.count, [256, 256])
    np.testing.assert_array_equal(plan.position, [2046, 2302])
    np.testing.assert_array_equal(plan.stage, [2558, 0])


@pytest.mark.parametrize(
    "start", [0, 512, 1024, 1536, 2048, 2560, 3584, 5632, 6144, 7680]
)
def test_stream_mxu_pipeline(monkeypatch, start):
    """Replay the actual ACC lifetimes, including the diagonal-only drain."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import (
        qsa_prefill_pipeline as pipeline,
    )
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.qsa_prefill import (
        _scales,
        _topk_mask,
    )

    # CPU Pallas cannot interpret ACC. Latch each RHS once, accumulate
    # in FP32 until a destructive pop, and reject staged register reuse.
    staged, active, pending = {}, {}, {}
    kinds = {}
    latched = [[], []]
    live_scores: list[list[int]] = [[], []]
    pushes = []
    advances = []
    pv_waits = []
    banks = [[(slot, m) for m in range(2)] for slot in range(4)]
    pv_pops = []

    def push(rhs, register, mxu, *, transpose=False):
        assert (mxu, register) not in staged
        assert rhs.shape == (256, 256)
        pushes.append((rhs.dtype, transpose))
        x = np.asarray(rhs, np.float32)
        kind = "K" if transpose else ("V" if rhs.dtype == float8_e4m3fn else "O")
        staged[mxu, register] = kind, x.T if transpose else x

    def acc(bank, lhs, *, load_staged_rhs):
        m = bank[1]
        if load_staged_rhs is not None:
            kind, active[m] = staged.pop((m, load_staged_rhs))
            latched[m].append(kind)
        if latched[m][-1] == "K":
            assert bank not in pending
            live_scores[m].append(1 + sum(unit == m for _, unit in pending))
        kinds[bank] = latched[m][-1]
        pending[bank] = pending.get(bank, 0) + np.asarray(lhs, np.float32) @ active[m]

    def pop(bank):
        if kinds.pop(bank) == "V":
            pv_pops.append(bank)
        return pending.pop(bank)

    def loop(begin, end):
        def run(body):
            for i in range(begin, end):
                body(i)

        return run

    monkeypatch.setattr(pltpu, "matmul_push_rhs", push)
    monkeypatch.setattr(pltpu, "matmul_acc_lhs", acc)
    monkeypatch.setattr(pltpu, "matmul_pop", pop)
    monkeypatch.setattr(pipeline.pl, "ds", lambda i, n: slice(i, i + n))
    monkeypatch.setattr(pipeline.pl, "loop", loop)

    rng = np.random.default_rng(543)
    length = start + 512
    q, gate = (rng.normal(size=(3, 512, 256)).astype(bfloat16) for _ in range(2))
    key, value = (
        rng.normal(size=(length, 256)).astype(float8_e4m3fn) for _ in range(2)
    )
    weight = rng.normal(0, 0.02, (768, 2560)).astype(bfloat16)
    masks = np.full((1, 8 * ((length + 1023) // 1024), 512), -1, np.int32)
    pos = np.arange(length)[None, :]
    lengths = start + 1 + np.arange(512)[:, None]
    keep = pos < lengths
    ids = np.full((512, 512), -1, np.int32)
    if start >= 2048:
        # Vary group membership across MXUs, skip whole KV tiles,
        # and leave one query with no visible keys in any tile.
        ids[::2, :4] = [0, 31, 384, 511]
        ids[1::2, :3] = [128, 254, 512]
        ids[3] = -1
        if start in (2048, 2560, 3584, 7680):
            ids[::4] = np.stack(
                [rng.choice(length // 4, 512, replace=False) for _ in range(128)]
            )
        _topk_mask(jnp.asarray(ids), masks, start, length, defer_prefix=True)
        assert np.all(masks[0, :8] == -1)
        visible = (lengths % 4 != 0) & (pos // 4 == lengths // 4)
        groups = np.zeros((512, length // 4), bool)
        row, col = np.nonzero((ids >= 0) & (ids < lengths // 4))
        groups[row, ids[row, col]] = True
        visible |= np.repeat(groups, 4, axis=1)
        keep &= visible

    tiles = length // 512
    # Independent, unblocked attention in token-major order.
    score = (q.astype(np.float32) @ key.astype(np.float32).T) * (0.5 / 16)
    score = np.where(keep, score, -np.inf)
    high = np.max(score, axis=-1, keepdims=True)
    prob = np.exp(score - np.where(np.isneginf(high), 0.0, high))
    expected_max = np.where(np.isneginf(high), 0.0, high).squeeze(-1) * np.log2(np.e)
    expected_sum = prob.sum(axis=-1)

    state = [np.full(s.shape, np.nan, s.dtype) for s in pipeline.scratch_shapes(tiles)]
    out = np.full((512, 2560), np.nan, bfloat16)
    base = 5

    def plane(x):
        # Start at a nonzero slot so a prefix can wrap the VMEM ring.
        return np.roll(x.reshape(tiles, 128, 4, 256), base, axis=0)

    def when(pred):
        def run(body):
            if pred:
                body()

        return run

    monkeypatch.setattr(pipeline.pl, "when", when)
    monkeypatch.setattr(pipeline, "switch", lambda i, cases: cases[i]())
    monkeypatch.setattr(pipeline, "cond", lambda pred, yes, no: yes() if pred else no())
    # Surround the tested block with two different requests. The first
    # program only seeds attention, and the last only drains projection.
    key_buf, value_buf = plane(key), plane(value)
    prev_out, next_out = (np.full_like(out, np.nan) for _ in range(2))
    drained = []

    def store_panel(panel):
        assert len(drained) == panel
        drained.append(next_out[:, 512 * panel : 512 * (panel + 1)].copy())

    for block in range(4):
        for m in range(2):
            latched[m].clear()
            live_scores[m].clear()
        pipeline.run(
            q if block == 1 else np.zeros_like(q),
            gate if block == 1 else np.zeros_like(gate),
            masks,
            start if block == 1 else 0,
            key_buf if block == 1 else np.zeros_like(key_buf),
            value_buf
            if block == 1
            else np.full_like(value_buf, 2 if block == 2 else -2),
            _scales(0.5, 0.75),
            weight,
            (prev_out, prev_out, out, next_out)[block],
            *state,
            banks=banks,
            current_ids=ids,
            start_ids=lambda: ids.fill(-1),
            ready_pv=lambda: pv_waits.append(len(pushes)),
            advance=lambda: advances.append(len(pushes)),
            store_panel=store_panel,
            base=base,
            block=block,
            blocks=3,
            dense=block != 1 or start < 2048,
        )
        assert not staged
        if tiles <= 12 and block < 3:
            assert kinds == {(slot, m): "V" for slot in (1, 2, 3) for m in range(2)}
        else:
            assert not pending and not kinds
        if block == 1:
            # Verify the two-pass reduction before the next query reuses VMEM.
            row_max = state[2][:, :, 0].reshape(3, 512)
            factor = state[3][:, :, 0].reshape(3, 512)
            np.testing.assert_allclose(row_max, expected_max, atol=2e-5, rtol=2e-5)
            np.testing.assert_allclose(
                factor, 0.75 / np.maximum(expected_sum, 1e-30), atol=1e-7, rtol=2e-5
            )
            activation = jax.nn.sigmoid(gate.astype(np.float32)).astype(bfloat16)
            np.testing.assert_array_equal(state[0], activation)
            # Each group visits all K tiles before its first V. Only
            # the first group overlaps the previous output projection.
            cut = 3 if tiles == 2 else 2
            sequence = (
                ["K"]
                + ["O"] * (cut * 3)
                + ["K"] * (tiles - 1)
                + ["O"] * ((5 - cut) * 3)
            )
            sequence += ["V"] * (tiles * 2)
            # First QK shares the four slots with previous PV. Each
            # consumed PV slot immediately takes the next QK half-head.
            live = [4] * 6 + [1, 2, 3, 4, 4, 4] * (tiles - 1)
            if tiles > 12:
                sequence += ["K"] * tiles + ["V"] * (tiles * 2)
                live = [1, 2, 3, 4] * tiles + [1, 2] * tiles
            for m in range(2):
                assert latched[m] == sequence
                assert live_scores[m] == live
        if block == 0:
            assert np.all(np.isnan(prev_out.astype(np.float32)))
    np.testing.assert_array_equal(np.concatenate(drained, axis=1), next_out)
    # A full request has one PV pop per head and MXU, independent of length.
    assert len(pv_pops) == 3 * 3 * 2
    groups = 2 if tiles > 12 else 1
    visits = groups * (tiles + 2)
    assert pushes.count((float8_e4m3fn, True)) == 2 * visits
    assert pushes.count((float8_e4m3fn, False)) == 4 * visits
    assert pushes.count((bfloat16, False)) == 90
    assert len(pushes) == 6 * visits + 90
    assert pv_waits == [2]
    assert advances == [6 * groups, 6 * groups * (tiles + 1) + 30, 6 * visits + 60]
    np.testing.assert_array_equal(
        prev_out.astype(np.float32), -next_out.astype(np.float32)
    )
    next_ref = (0.75 * weight.astype(np.float32).sum(axis=0)).astype(bfloat16)
    np.testing.assert_allclose(
        next_out.astype(np.float32),
        np.broadcast_to(next_ref.astype(np.float32), next_out.shape),
        atol=0.005,
        rtol=0.01,
    )

    prob /= np.maximum(expected_sum[..., None], 1e-30)
    heads = (prob @ value.astype(np.float32) * 0.75).astype(bfloat16)
    heads *= (1 / (1 + np.exp(-gate.astype(np.float32)))).astype(bfloat16)
    x = heads.transpose(1, 0, 2).reshape(512, 768)
    expected = (x.astype(np.float32) @ weight.astype(np.float32)).astype(bfloat16)
    np.testing.assert_allclose(
        out.astype(np.float32), expected.astype(np.float32), atol=0.003, rtol=0.02
    )
    if start >= 2048:
        np.testing.assert_array_equal(out[3], 0)


@pytest.mark.parametrize("tiles", [1, 5, 8])
def test_stream_dma(monkeypatch, tiles):
    """Check Q/G prefetch and delayed output DMA with the TPU interpreter."""
    from types import SimpleNamespace

    from jax.experimental import pallas as pl

    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import (
        qsa_prefill_pipeline as pipeline,
    )
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.qsa_prefill import (
        _stream_prefill,
    )

    # Explicit MXU operations are tested separately. Echo each tile one
    # iteration later to check both output buffers and the final drain.
    def echo(
        q,
        g,
        masks,
        start,
        keys,
        values,
        scale,
        weight,
        out,
        heads,
        *args,
        block,
        blocks,
        advance,
        start_ids,
        current_ids,
        ready_pv,
        store_panel,
        **kwargs,
    ):
        @pl.when(block > 0)
        def project():
            x = heads[...].transpose(1, 0, 2).reshape(512, 768)
            out[...] = jnp.concatenate([x] * 3 + [x[:, :256]], axis=1)

            @pl.when(block == blocks)
            def drain():
                for panel in range(5):
                    store_panel(panel)

        @pl.when(block < blocks)
        def receive():
            pl.when(block == 0)(ready_pv)
            # Use both SMEM scales to catch a missed metadata wait or
            # an incorrect buffer order when Q and Gate arrive early.
            heads[...] = q[...] * scale[0].astype(jnp.bfloat16) + g[...] * scale[
                1
            ].astype(jnp.bfloat16)
            if tiles == 8:
                # Check the carried request base and both independent
                # FP8 planes, including the page split at position 768.
                slot = block % keys.shape[0]
                heads[0] = keys[slot].reshape(512, 256).astype(jnp.bfloat16)
                heads[1] = values[slot].reshape(512, 256).astype(jnp.bfloat16)
                heads[2] = jnp.full((512, 256), start // 512, jnp.bfloat16)

                @pl.when(start >= 2048)
                def selected():
                    # The prefix is computed in project(), mocked here.
                    # Verify both the raw IDs and the non-deferred words.
                    word = masks[0, 8, :] + current_ids[:, 0]
                    heads[2] = jnp.broadcast_to(word[:, None], (512, 256)).astype(
                        jnp.bfloat16
                    )

            pl.when(start >= 1536)(start_ids)
            advance()

    monkeypatch.setattr(pltpu, "is_tpu_device", lambda: True)
    monkeypatch.setattr(
        pltpu,
        "get_tpu_info",
        lambda: SimpleNamespace(chip_version=pltpu.ChipVersion.TPU_7X),
    )
    monkeypatch.setattr(pipeline, "make_banks", lambda: None)
    monkeypatch.setattr(pipeline, "run", echo)
    n = tiles * 512
    rng = np.random.default_rng(512)
    q, g = (
        jnp.asarray(rng.integers(-30, 30, (n, 3, 256)), jnp.bfloat16) for _ in range(2)
    )
    ids = jnp.full((n, 512), -1, jnp.int32)
    if tiles == 8:
        # Empty requests, one transition into Mask, then a Dense reset.
        starts = jnp.array([0, 0, 512, 3584, n], jnp.int32)
        table = jnp.array(
            [[-1] * 4, [3, -1, -1, -1], [5, 1, 4, 2], [0, -1, -1, -1]], jnp.int32
        )
        page, limit = 768, 3072
        ids = ids.at[:, 0].set(jnp.arange(n) % 7)
        ids = ids.at[:, 1].set(256 + jnp.arange(n) % 7)
        cache = rng.integers(-8, 9, (6, 4, page, 256)).astype(float8_e4m3fn)
        planes = np.concatenate(
            [
                cache[3, 2:, :512],
                cache[[5, 1, 4, 2], 2:]
                .transpose(1, 0, 2, 3)
                .reshape(2, -1, 256)[:, :limit],
                cache[0, 2:, :512],
            ],
            axis=1,
        )
        meta = np.repeat([0, 0, 1, 2, 3, 4, 5, 0], 512)
        bits = np.arange(2560, 3584) % 7
        meta[2560:3584] = (1 << bits) + bits
        x = np.concatenate(
            [*planes.astype(np.float32), np.broadcast_to(meta[:, None], (n, 256))],
            axis=1,
        ).astype(bfloat16)
    else:
        page = limit = 512
        starts = jnp.arange(tiles + 1, dtype=jnp.int32) * 512
        table = jnp.arange(tiles, dtype=jnp.int32)[:, None]
        cache = np.zeros((tiles, 4, page, 256), float8_e4m3fn)
        key_factor = jnp.bfloat16(0.5 * np.log2(np.e) / 16)
        x = (q * key_factor + g * jnp.bfloat16(0.25)).reshape(n, 768)
    with pltpu.force_tpu_interpret_mode():
        out = _stream_prefill(
            q,
            g,
            ids,
            starts,
            table,
            jnp.asarray(cache.reshape(-1, page, 1, 4, 256)),
            jnp.zeros((768, 2560), jnp.bfloat16),
            main_slot=1,
            k_scale=0.5,
            v_scale=0.25,
            limit=limit,
        )
    np.testing.assert_array_equal(out, np.concatenate([x] * 3 + [x[:, :256]], axis=1))


def test_partial_bucket_in_place_aligned_and_ranged_bitset_cpu(monkeypatch):
    """Verify partial-bucket single-request cached prefills (e.g. 600 tokens in a
    1024 bucket with `context > mask_max_len`) take the in-place VMEM-fused
    `aligned()` path + `VLLM_TPU_QSA_PREFILL_BITSET_RANGED=1` and match the
    unaligned `packed()` reference output on live rows while zeroing padding."""
    from vllm_torchtpu import envs

    rng = np.random.default_rng(20261223)
    tokens, live_tokens, page = 1024, 600, 512
    # Allocate 24 pages (12,288 capacity > mask_max_len=2048 -> paged=True).
    num_pages = 24
    pool = rng.uniform(-0.5, 0.5, (num_pages + 1, page, 1, 4, 256)).astype(
        float8_e4m3fn
    )
    table = np.arange(1, num_pages + 1, dtype=np.int32)[None, :]
    table_two = np.vstack([table, table])
    q = rng.uniform(-0.5, 0.5, (tokens, 3, 256)).astype(bfloat16)
    g = rng.uniform(-0.5, 0.5, (tokens, 3, 256)).astype(bfloat16)
    wo = rng.uniform(-0.1, 0.1, (768, 2560)).astype(float8_e4m3fn)
    out_scale = rng.uniform(0.05, 0.2, (2560,)).astype(np.float32)
    ctx_val = 4096
    ids = np.full((tokens, 512), -1, dtype=np.int32)
    for r in range(tokens):
        lim = (ctx_val + r + 1) // 4
        ids[r, :32] = rng.integers(0, lim, size=32, dtype=np.int32)

    # Shifted by 8 rows into request 1 to force `packed()` reference path.
    shift = 8
    q_ref = np.zeros_like(q)
    g_ref = np.zeros_like(g)
    ids_ref = np.full_like(ids, -1)
    q_ref[shift : shift + live_tokens] = q[:live_tokens]
    g_ref[shift : shift + live_tokens] = g[:live_tokens]
    ids_ref[shift : shift + live_tokens] = ids[:live_tokens]

    with pltpu.force_tpu_interpret_mode():
        monkeypatch.setattr(envs, "VLLM_TPU_QSA_PREFILL_BITSET_RANGED", False)
        ref_out, _ = qsa_prefill(
            jnp.asarray(q_ref),
            jnp.asarray(g_ref),
            jnp.asarray(ids_ref),
            jnp.asarray([0, shift, shift + live_tokens], jnp.int32),
            jnp.asarray([0, ctx_val], jnp.int32),
            jnp.asarray(table_two),
            jnp.asarray(pool),
            jnp.asarray(wo),
            output_scale=jnp.asarray(out_scale),
            mask_max_len=2048,
            main_slot=1,
        )
        monkeypatch.setattr(envs, "VLLM_TPU_QSA_PREFILL_BITSET_RANGED", True)
        got_out, _ = qsa_prefill(
            jnp.asarray(q),
            jnp.asarray(g),
            jnp.asarray(ids),
            jnp.asarray([0, live_tokens, live_tokens], jnp.int32),
            jnp.asarray([ctx_val, 0], jnp.int32),
            jnp.asarray(table_two),
            jnp.asarray(pool),
            jnp.asarray(wo),
            output_scale=jnp.asarray(out_scale),
            mask_max_len=2048,
            main_slot=1,
        )
    np.testing.assert_allclose(
        np.asarray(got_out[:live_tokens], np.float32),
        np.asarray(ref_out[shift : shift + live_tokens], np.float32),
        atol=1e-2,
        rtol=1e-2,
    )
    np.testing.assert_array_equal(np.asarray(got_out[live_tokens:], np.float32), 0.0)


@pytest.mark.parametrize("knb", [None, 16.0, 0.001])
@pytest.mark.parametrize(
    "tokens, aligned_single",
    [(384, False), (512, False), (1024, False), (1024, True)],
)
def test_dcp2_mixed_and_prefill_parity_vs_nondcp(tokens, aligned_single, knb):
    """2-rank DCP-2 (`dcp_rank=0` and `dcp_rank=1`) plane-major prefill + short
    mixed attention + LSE combine + FP8 O-projection must match non-DCP
    `_attend_mixed` across:
    - `< 512` rows where `dcp_rank=1` owns zero keys,
    - blocks straddling the 2048 dense/sparse boundary,
    - multi-page sparse history (`> 5000`) with partial 1..3-token tail groups,
    - `packed_single()`, `packed_loop()`, and `aligned()` paths,
    - online softmax (`knb=None`), `BOUND_STAB` (`knb=16.0`), and guard fallback."""
    from vllm_torchtpu.kernels.qwen4_exp.qsa import _token_metadata
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import serving

    rng = np.random.default_rng(20261224 + int(aligned_single) + tokens)
    page, slot = 512, 1
    pair_comp = slot * 2
    # 16 pages per request in non-DCP (8192 tokens) -> 8 columns in DCP-2.
    full_cols, dcp_cols = 16, 8
    n_reqs = 4
    num_full_pages = n_reqs * full_cols + 2
    pool_full = np.full((num_full_pages, page, 1, 4, 256), np.nan, dtype=float8_e4m3fn)
    pool_dcp = [
        np.full((n_reqs * dcp_cols + 2, page, 1, 4, 256), np.nan, dtype=float8_e4m3fn)
        for _ in range(2)
    ]
    full_table = np.zeros((n_reqs, full_cols), dtype=np.int32)
    dcp_table = np.zeros((n_reqs, dcp_cols), dtype=np.int32)
    for r in range(n_reqs):
        full_table[r] = 1 + r * full_cols + np.arange(full_cols, dtype=np.int32)
        dcp_table[r] = 1 + r * dcp_cols + np.arange(dcp_cols, dtype=np.int32)

    if aligned_single:
        starts = np.array([0, 600, 600, 600, 600], dtype=np.int32)
        context = np.array([1900, 0, 0, 0], dtype=np.int32)
    elif tokens == 384:
        # Single prefill after 4 short tokens: exercises q_rows=128 + packed_single.
        starts = np.array([0, 4, 310, 310, 310], dtype=np.int32)
        context = np.array([10, 5201, 0, 0], dtype=np.int32)
    elif tokens == 512:
        # 3 short + 267 + 190 rows (3 blocks > 2): exercises q_rows=256 + packed_loop.
        starts = np.array([0, 3, 270, 460, 460], dtype=np.int32)
        context = np.array([10, 1900, 5201, 0], dtype=np.int32)
    else:
        # Req 0: 3 short tokens (<512, rank 1 owns 0 keys!), Req 1: straddles 2048,
        # Req 2: sparse >5200, Req 3: empty.
        starts = np.array([0, 3, 403, 703, 703], dtype=np.int32)
        context = np.array([10, 1900, 5201, 0], dtype=np.int32)

    # Populate identical logical K/V tokens into non-DCP pool_full and DCP-2
    # [pool_dcp[0], pool_dcp[1]] (where column c stores even block 2c on rank 0
    # and odd block 2c+1 on rank 1).
    for r, sz in enumerate(np.diff(starts)):
        if sz == 0:
            continue
        end = int(context[r] + sz)
        k_tok = rng.uniform(-0.5, 0.5, (end, 256)).astype(float8_e4m3fn)
        v_tok = rng.uniform(-0.5, 0.5, (end, 256)).astype(float8_e4m3fn)
        for pos in range(end):
            p_full = full_table[r, pos // page]
            g_in_page = (pos % page) // 4
            lane = pos % 4
            pool_full[p_full, pair_comp * (page // 4) + g_in_page, 0, lane] = k_tok[pos]
            pool_full[p_full, (pair_comp + 1) * (page // 4) + g_in_page, 0, lane] = (
                v_tok[pos]
            )

            owner = (pos // page) % 2
            p_dcp = dcp_table[r, pos // (2 * page)]
            pool_dcp[owner][p_dcp, pair_comp * (page // 4) + g_in_page, 0, lane] = (
                k_tok[pos]
            )
            pool_dcp[owner][
                p_dcp, (pair_comp + 1) * (page // 4) + g_in_page, 0, lane
            ] = v_tok[pos]

    # Pair has 2 ranks * 3 Q heads = 6 Q heads total.
    q_pair = rng.uniform(-0.5, 0.5, (tokens, 6, 256)).astype(bfloat16)
    g_pair = rng.uniform(-0.5, 0.5, (tokens, 6, 256)).astype(bfloat16)
    wo_pair = [
        rng.uniform(-0.1, 0.1, (768, 2560)).astype(float8_e4m3fn) for _ in range(2)
    ]
    scale_pair = [rng.uniform(0.05, 0.2, (2560,)).astype(np.float32) for _ in range(2)]

    req_j, pos_j, valid_j = _token_metadata(
        tokens, jnp.asarray(starts), jnp.asarray(context)
    )
    lengths_np = np.where(np.asarray(valid_j), np.asarray(pos_j) + 1, 0).astype(
        np.int32
    )
    ids = np.full((tokens, 512), -1, dtype=np.int32)
    for t in range(int(starts[-1])):
        full_grps = int(lengths_np[t]) // 4
        if full_grps > 0:
            cnt = min(full_grps, 512 if t % 3 == 0 else 45)
            ids[t, :cnt] = rng.choice(full_grps, size=cnt, replace=False)

    k_scale, v_scale = 0.5, 0.75
    with pltpu.force_tpu_interpret_mode():
        # Non-DCP reference for rank 0 (heads 0..2) and rank 1 (heads 3..5).
        refs = []
        for rk in range(2):
            _, y_ref, sel_ref = serving._attend_mixed(
                jnp.asarray(q_pair[:, rk * 3 : (rk + 1) * 3]),
                jnp.asarray(g_pair[:, rk * 3 : (rk + 1) * 3]),
                jnp.asarray(ids),
                jnp.asarray(lengths_np),
                req_j,
                jnp.asarray(starts),
                jnp.asarray(context),
                jnp.asarray(full_table),
                jnp.asarray(pool_full),
                jnp.asarray(wo_pair[rk]),
                jnp.asarray(scale_pair[rk]),
                max_query_len=4,
                mask_max_len=8192,
                k_scale=k_scale,
                v_scale=v_scale,
                main_slot=slot,
                return_selected=(rk == 0),
            )
            refs.append((np.asarray(y_ref, np.float32), np.asarray(sel_ref)))

        # DCP-2 execution across rank 0 and rank 1.
        outs_f32, lses_f32, sels_dcp = [], [], []
        for rk in range(2):
            _, out_r, lse_r, sel_r = serving.tp8_qsa_dcp_attend_step(
                jnp.asarray(q_pair),
                jnp.asarray(ids),
                jnp.asarray(lengths_np),
                req_j,
                jnp.asarray(starts),
                jnp.asarray(context),
                jnp.asarray(dcp_table.reshape(-1)),
                jnp.asarray(pool_dcp[rk]),
                jnp.asarray([rk], jnp.int32),
                dcp_size=2,
                k_scale=k_scale,
                v_scale=v_scale,
                main_slot=slot,
                max_query_len=4,
                return_selected=(rk == 0),
                key_norm_bound=knb,
            )
            assert out_r.dtype == jnp.bfloat16
            assert lse_r.dtype == jnp.float32
            outs_f32.append(out_r)
            lses_f32.append(lse_r)
            sels_dcp.append(np.asarray(sel_r))

        out_pair = jnp.stack(outs_f32, axis=0)  # [2, T, 6, 256]
        lse_pair = jnp.stack(lses_f32, axis=0)  # [2, T, 6]
        for rk in range(2):
            out_mine = out_pair[:, :, rk * 3 : (rk + 1) * 3, :]
            lse_mine = lse_pair[:, :, rk * 3 : (rk + 1) * 3]
            y_own = serving.tp8_qsa_dcp_combine_own_project_step(
                out_mine,
                lse_mine,
                jnp.asarray(g_pair[:, rk * 3 : (rk + 1) * 3]),
                jnp.asarray(wo_pair[rk]),
                jnp.asarray(scale_pair[rk]),
            )
            y_full = serving.tp8_qsa_dcp_combine_full_project_step(
                out_pair,
                lse_pair,
                jnp.asarray(g_pair[:, rk * 3 : (rk + 1) * 3]),
                jnp.asarray([rk], jnp.int32),
                jnp.asarray(wo_pair[rk]),
                jnp.asarray(scale_pair[rk]),
            )
            np.testing.assert_array_equal(
                np.asarray(y_own, np.float32), np.asarray(y_full, np.float32)
            )
            np.testing.assert_allclose(
                np.asarray(y_own, np.float32),
                refs[rk][0],
                atol=1.5e-2,
                rtol=1.5e-2,
            )
        np.testing.assert_array_equal(sels_dcp[0], refs[0][1])
        assert sels_dcp[1].shape == (0, 0) and refs[1][1].shape == (0, 0)


@pytest.mark.parametrize("nh", [3, 6])
@pytest.mark.parametrize("dcp", [None, (0, 2), (1, 2)])
def test_qsa_lse_grouped_exact_parity_cpu(nh, dcp):
    """Verify request-grouped `_qsa_lse_grouped` matches per-row `_qsa_lse` across:
    - 1..4-token MTP verify windows and empty intermediate requests,
    - a 4-token window straddling the 512-token DCP-2 page boundary (511..514),
    - partial tails `L % 4 in {0, 1, 2, 3}` with uncommitted FP8 `NaN` bytes in HBM,
    - 8-group `bulk8` runs + scattered single-group DMAs + duplicate GIDs,
    - automatic fallback via `attention.qsa` when any request has `> 4` tokens."""
    from vllm_torchtpu.kernels.qwen4_exp.qsa import _token_metadata
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import attention

    rng = np.random.default_rng(20261225 + nh * 17 + (0 if dcp is None else dcp[0] + 1))
    page, slot = 512, 1
    pair_comp = slot * 2
    n_reqs, cols = 6, 8
    dcp_world = 1 if dcp is None else dcp[1]
    dcp_rank = 0 if dcp is None else dcp[0]
    pool = np.full((n_reqs * cols + 2, page, 1, 4, 256), np.nan, dtype=float8_e4m3fn)
    req_table = np.zeros((n_reqs, cols), dtype=np.int32)
    for r in range(n_reqs):
        req_table[r] = 1 + r * cols + np.arange(cols, dtype=np.int32)

    # Req 0: 4 tokens at <512 (rank 1 owns 0 keys!)
    # Req 1: 4 tokens straddling 512 DCP-2 boundary (lengths 511, 512, 513, 514)
    # Req 2: 0 tokens (empty slot)
    # Req 3: 3 tokens at sparse >2500 with partial tail L % 4 == 1, 2, 3
    # Req 4: 1 token at exact multiple of 4 (L = 2600)
    # Req 5: 2 tokens with contiguous bulk8 + scattered tail
    starts = np.array([0, 4, 8, 8, 11, 12, 14], dtype=np.int32)
    context = np.array([17, 510, 0, 2500, 2599, 1200], dtype=np.int32)
    tokens = 16

    for r, sz in enumerate(np.diff(starts)):
        if sz == 0:
            continue
        end = int(context[r] + sz)
        k_tok = rng.uniform(-0.5, 0.5, (end, 256)).astype(float8_e4m3fn)
        v_tok = rng.uniform(-0.5, 0.5, (end, 256)).astype(float8_e4m3fn)
        for pos in range(end):
            owner = (pos // page) % dcp_world
            if owner != dcp_rank:
                continue
            p_idx = req_table[r, pos // (dcp_world * page)]
            g_in_page = (pos % page) // 4
            lane = pos % 4
            pool[p_idx, pair_comp * (page // 4) + g_in_page, 0, lane] = k_tok[pos]
            pool[p_idx, (pair_comp + 1) * (page // 4) + g_in_page, 0, lane] = v_tok[pos]

    req_j, pos_j, valid_j = _token_metadata(
        tokens, jnp.asarray(starts), jnp.asarray(context)
    )
    lengths_np = np.where(np.asarray(valid_j), np.asarray(pos_j) + 1, 0).astype(
        np.int32
    )
    ids = np.full((tokens, 512), -1, dtype=np.int32)
    for t in range(int(starts[-1])):
        full_g = int(lengths_np[t]) // 4
        if full_g <= 0:
            continue
        if full_g <= 512:
            ids[t, :full_g] = np.arange(full_g, dtype=np.int32)
        else:
            # Mix a 16-group contiguous run (hits bulk8) with scattered Top-K groups.
            chosen = np.concatenate(
                [
                    np.arange(16, dtype=np.int32),
                    rng.choice(
                        np.arange(16, full_g, dtype=np.int32),
                        size=min(full_g - 16, 496),
                        replace=False,
                    ),
                ]
            )
            ids[t, : len(chosen)] = chosen

    q = rng.uniform(-0.5, 0.5, (tokens, nh, 256)).astype(bfloat16)
    dcp_arg = None if dcp is None else (jnp.asarray([dcp_rank], jnp.int32), dcp_world)

    with pltpu.force_tpu_interpret_mode():
        ref_out, ref_lse = attention._qsa_lse(
            jnp.asarray(q),
            jnp.asarray(ids),
            jnp.asarray(lengths_np),
            jnp.asarray(req_table)[req_j],
            jnp.asarray(pool),
            main_slot=slot,
            k_scale=0.5,
            v_scale=0.75,
            dcp=dcp_arg,
        )
        got_out, got_lse = attention.qsa(
            jnp.asarray(q),
            None,
            jnp.asarray(ids),
            jnp.asarray(lengths_np),
            jnp.asarray(req_table)[req_j],
            jnp.asarray(pool),
            main_slot=slot,
            k_scale=0.5,
            v_scale=0.75,
            dcp=dcp_arg,
            return_lse=True,
            starts=jnp.asarray(starts),
            req_table=jnp.asarray(req_table),
        )

    ref_lse_np = np.asarray(ref_lse, np.float32)
    got_lse_np = np.asarray(got_lse, np.float32)
    np.testing.assert_array_equal(np.isneginf(got_lse_np), np.isneginf(ref_lse_np))
    fin = np.isfinite(ref_lse_np)
    np.testing.assert_allclose(got_lse_np[fin], ref_lse_np[fin], atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(
        np.asarray(got_out, np.float32),
        np.asarray(ref_out, np.float32),
        atol=1e-2,
        rtol=1e-2,
    )

    # Also verify automatic fallback when a request has > 4 tokens (5 tokens).
    starts_long = np.array([0, 5, 8, 8, 11, 12, 14], dtype=np.int32)
    req_l, pos_l, valid_l = _token_metadata(
        tokens, jnp.asarray(starts_long), jnp.asarray(context)
    )
    lens_long = jnp.where(np.asarray(valid_l), np.asarray(pos_l) + 1, 0).astype(
        np.int32
    )
    # Commit the extra 5th token of Req 0 (`pos = 17 + 4 = 21`) into HBM.
    owner_extra = (21 // page) % dcp_world
    if owner_extra == dcp_rank:
        p_extra = req_table[0, 21 // (dcp_world * page)]
        g_extra = (21 % page) // 4
        pool[p_extra, pair_comp * (page // 4) + g_extra, 0, 21 % 4] = 0.25
        pool[p_extra, (pair_comp + 1) * (page // 4) + g_extra, 0, 21 % 4] = -0.25

    with pltpu.force_tpu_interpret_mode():
        fb_ref_out, fb_ref_lse = attention._qsa_lse(
            jnp.asarray(q),
            jnp.asarray(ids),
            jnp.asarray(lens_long),
            jnp.asarray(req_table)[req_l],
            jnp.asarray(pool),
            main_slot=slot,
            k_scale=0.5,
            v_scale=0.75,
            dcp=dcp_arg,
        )
        fb_got_out, fb_got_lse = jax.jit(
            partial(
                attention.qsa,
                main_slot=slot,
                k_scale=0.5,
                v_scale=0.75,
                return_lse=True,
            )
        )(
            jnp.asarray(q),
            None,
            jnp.asarray(ids),
            jnp.asarray(lens_long),
            jnp.asarray(req_table)[req_l],
            jnp.asarray(pool),
            dcp=dcp_arg,
            starts=jnp.asarray(starts_long),
            req_table=jnp.asarray(req_table),
        )
    np.testing.assert_array_equal(
        np.asarray(fb_got_out).view(np.uint16),
        np.asarray(fb_ref_out).view(np.uint16),
    )
    np.testing.assert_array_equal(
        np.asarray(fb_got_lse).view(np.uint32),
        np.asarray(fb_ref_lse).view(np.uint32),
    )
