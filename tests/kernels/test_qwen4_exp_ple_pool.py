# SPDX-License-Identifier: Apache-2.0
"""Pooled state contracts: exact continuation and preservation of other owners."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.qwen4_exp.ple import short_conv
from vllm_torchtpu.kernels.qwen4_exp.pool import (
    pooled_short_conv,
    read_region,
    write_region,
)
from vllm_torchtpu.kernels.qwen4_exp.qsa_state import (
    read_ring_and_tags,
    write_ring_and_tags,
)


@pytest.mark.tpu_test
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("batch", [7, 8, 128])
def test_qsa_ring_tag_dma_preserves_exact_bytes_and_inactive_owners(fp8, batch):
    rng = np.random.default_rng(73)
    dtype = jnp.float8_e4m3fn if fp8 else jnp.bfloat16
    page_size, packing = (1664, 4) if fp8 else (896, 2)
    shape = (batch + 5, page_size, 1, packing, 256)
    host = (
        rng.integers(
            0, 256, size=np.prod(shape) * np.dtype(dtype).itemsize, dtype=np.uint8
        )
        .view(np.dtype(dtype))
        .reshape(shape)
    )
    ids = np.arange(1, batch + 1, dtype=np.int32)[::-1].copy()
    ids[0], ids[-1] = 0, -1
    ids = jnp.asarray(ids)
    ring = jnp.asarray(rng.normal(size=(batch, 1024)), jnp.bfloat16)
    tags = jnp.asarray(rng.integers(0, 10000, size=(batch, 16)), jnp.int32)
    pool = jax.device_put(host)
    actual_ring, actual_tags = jax.jit(
        lambda owner: read_ring_and_tags(owner, ids, 1024, 16)
    )(pool)
    expected_ring = read_region(pool, ids, elements=1024, dtype=jnp.bfloat16)
    expected_tags = read_region(pool, ids, elements=16, dtype=jnp.int32, tok0=2)
    for actual, expected in (
        (actual_ring, expected_ring),
        (actual_tags, expected_tags),
    ):
        np.testing.assert_array_equal(
            np.ascontiguousarray(actual).view(np.uint8),
            np.ascontiguousarray(expected).view(np.uint8),
        )

    def reference(owner):
        owner = write_region(owner, ring, ids)
        return write_region(owner, tags, ids, tok0=2)

    expected = jax.jit(reference, donate_argnums=(0,))(jax.device_put(host))
    actual = jax.jit(
        lambda owner: write_ring_and_tags(owner, ring, tags, ids),
        donate_argnums=(0,),
    )(pool)
    actual_bytes = np.ascontiguousarray(actual).view(np.uint8)
    np.testing.assert_array_equal(
        actual_bytes, np.ascontiguousarray(expected).view(np.uint8)
    )
    untouched = [0, batch + 1, batch + 2, batch + 3, batch + 4]
    np.testing.assert_array_equal(
        actual_bytes[untouched], host.view(np.uint8)[untouched]
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("count,group", [(45, 32), (13, 4), (6, 1)])
def test_write_region_groups_write_exact_rows(monkeypatch, fp8, count, group):
    """Grouped row DMAs, a partial last group included: each positive id's
    region reads back its row and every other pool byte is unchanged."""
    from vllm_torchtpu.kernels.qwen4_exp import pool as pool_module

    monkeypatch.setattr(pool_module, "WRITE_GROUP_ROWS", group)
    rng = np.random.default_rng(count)
    carrier, packing = (jnp.float8_e4m3fn, 4) if fp8 else (jnp.bfloat16, 2)
    shape = (count + 4, 16, 1, packing, 256)
    host = rng.integers(0, 256, size=np.prod(shape) * (4 // packing), dtype=np.uint8)
    host = host.view(np.dtype(carrier)).reshape(shape)
    elements, tok0, ntok = 9 * 128 + 5, 3, 3  # the last token partly padding
    values = jnp.asarray(rng.normal(size=(count, elements)), jnp.bfloat16)
    ids = rng.permutation(np.arange(1, count + 4))[:count].astype(np.int32)
    ids[rng.random(count) < 0.3] = 0
    ids[rng.random(count) < 0.2] = -1
    written = ids > 0
    pool = jax.jit(write_region, static_argnames=("tok0",))(
        jnp.asarray(host), values, jnp.asarray(ids), tok0=tok0
    )
    restored = jax.jit(read_region, static_argnames=("elements", "dtype", "tok0"))(
        pool,
        jnp.asarray(ids[written]),
        elements=elements,
        dtype=jnp.bfloat16,
        tok0=tok0,
    )
    np.testing.assert_array_equal(
        np.asarray(restored).view(np.uint16),
        np.asarray(values)[written].view(np.uint16),
    )
    touched = np.zeros(shape[:2], bool)
    touched[ids[written], tok0 : tok0 + ntok] = True
    after = np.asarray(pool).view(np.uint8).reshape(shape[:2] + (-1,))
    before = host.view(np.uint8).reshape(after.shape)
    np.testing.assert_array_equal(after[~touched], before[~touched])


@pytest.mark.tpu_test
@pytest.mark.parametrize("dtype", ["bfloat16", "float8_e4m3fn"])
@pytest.mark.parametrize("channels", [128, 10240])
def test_pooled_ple_matches_private_state_and_preserves_other_pages(dtype, channels):
    rng = np.random.default_rng(48)
    carrier = getattr(jnp, dtype)
    packing = 4 if dtype == "float8_e4m3fn" else 2
    pool = jnp.zeros((7, 1664, 1, packing, 256), carrier)
    ids = jnp.array([3, 0, 5], jnp.int32)
    starts = jnp.array([0, 3, 3, 5], jnp.int32)
    initial = jnp.array([True, False, False])
    history = jnp.asarray(rng.normal(size=(3, 9, channels)), jnp.bfloat16)
    x = jnp.asarray(rng.normal(size=(8, channels)), jnp.bfloat16)
    weight = jnp.asarray(rng.normal(size=(channels, 4)), jnp.bfloat16)
    pool = jax.jit(write_region, donate_argnums=(0,))(pool, history.reshape(3, -1), ids)
    before = np.asarray(pool).view(np.uint8).copy()
    expected, next_history = short_conv(
        x,
        weight,
        history,
        starts,
        jnp.array([0, -1, 2], jnp.int32),
        initial,
        dilation=3,
    )
    run = jax.jit(
        pooled_short_conv,
        donate_argnums=(2,),
        static_argnames=("dilation", "state_len"),
    )
    pool, actual = run(x, weight, pool, starts, ids, initial, dilation=3, state_len=9)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    restored = jax.jit(read_region, static_argnames=("elements", "dtype"))(
        pool, ids, elements=9 * channels, dtype=jnp.bfloat16
    ).reshape(3, 9, channels)
    np.testing.assert_array_equal(
        np.asarray(restored)[[0, 2]], np.asarray(next_history)[[0, 2]]
    )
    # Includes the null page: idle rows must never write it, even if their
    # transient values contain nonzero data.
    after = np.asarray(pool).view(np.uint8)
    np.testing.assert_array_equal(after[[0, 1, 2, 4, 6]], before[[0, 1, 2, 4, 6]])


@pytest.mark.tpu_test
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("first_query", [1, 3])
def test_pooled_qsa_continuation_across_manager_page_and_partial_pairs(
    fp8, first_query
):
    from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import pooled_qsa_step
    from vllm_torchtpu.kernels.qwen4_exp.qsa_rpa import qsa_step

    rng = np.random.default_rng(8192)

    def rand(shape):
        return jnp.asarray(rng.normal(0, 0.3, shape), jnp.bfloat16)

    packing = 4 if fp8 else 2
    carrier = jnp.float8_e4m3fn if fp8 else jnp.bfloat16
    pool = jnp.zeros((12, 1664, 4 // packing, packing, 256), carrier)
    native = pool.reshape(-1, 128, *pool.shape[2:]).copy()
    compressed = jnp.zeros((12 * 13, 32, 1, 128), jnp.bfloat16)
    ring = rand((3, 8, 128))
    tags = jnp.zeros((3, 8, 2), jnp.int32)
    context = jnp.array([1661, 1663, 0], jnp.int32)
    for row in (0, 1):
        tags = tags.at[row, :4, 0].set(
            context[row] - 1 - (context[row] - 1 - jnp.arange(4)) % 4
        )
    ring_ids = jnp.array([3, 6, 0], jnp.int32)
    write = jax.jit(write_region, donate_argnums=(0,), static_argnames=("tok0",))
    pool = write(pool, ring.reshape(3, -1), ring_ids)
    token_bytes = np.prod(pool.shape[2:]) * pool.dtype.itemsize
    tag_start = 8 * 128 * 2 // token_bytes
    pool = write(pool, tags.reshape(3, -1), ring_ids, tok0=tag_start)
    before = np.asarray(pool).view(np.uint8).copy()
    main = jnp.array([[2, 7], [5, 9], [0, 0]], jnp.int32)
    comp = jnp.array([[1, 8], [4, 10], [0, 0]], jnp.int32)

    def expand(t):
        return (t[..., None] * 13 + jnp.arange(13)).reshape(3, -1)

    starts = jnp.array([0, first_query, 7, 7], jnp.int32)
    slots = jnp.array([0, 1, -1], jnp.int32)
    nq, nk, niq, nik = rand((256,)), rand((256,)), rand((128,)), rand((128,))
    angle = jnp.arange(4096)[:, None] * jnp.arange(32)[None, :] / 8192
    trig = jnp.pad(
        jnp.concatenate([jnp.cos(angle), jnp.sin(angle)], 1), ((0, 0), (0, 64))
    ).astype(jnp.bfloat16)
    options = dict(
        compress_ratio=4,
        token_topk=2048,
        norm_eps=1e-6,
        rotary_dim=64,
        k_scale=0.375,
        v_scale=2.5,
    )
    run = jax.jit(pooled_qsa_step, donate_argnums=(10,), static_argnames=tuple(options))
    reference = jax.jit(
        qsa_step, donate_argnums=(10, 11, 12, 13), static_argnames=tuple(options)
    )
    for step in range(3):
        positions = jnp.concatenate(
            [
                context[0] + jnp.arange(first_query),
                context[1] + jnp.arange(7 - first_query),
                jnp.zeros(1, jnp.int32),
            ]
        )
        args = (
            rand((8, 24 * 256 * 2)),
            rand((8, 2 * 256)),
            rand((8, 2 * 256)),
            rand((8, 5 * 128)),
            nq,
            nk,
            niq,
            nik,
            positions,
            trig,
        )
        native, compressed, ring, tags, wanted, selected = reference(
            *args,
            native,
            compressed,
            ring,
            tags,
            starts,
            context,
            slots,
            expand(main),
            expand(comp),
            **options,
        )
        pool, actual, blocks = run(
            *args,
            pool,
            starts,
            context,
            # Native ring rows cover one block, padded to 128 / ratio columns.
            jnp.pad(ring_ids[:, None], ((0, 0), (0, 31))).reshape(-1),
            main,
            comp,
            **options,
        )
        np.testing.assert_allclose(
            np.asarray(actual, np.float32),
            np.asarray(wanted, np.float32),
            rtol=0.05,
            atol=0.03,
        )
        assert np.isfinite(np.asarray(actual, np.float32)).all()
        np.testing.assert_array_equal(
            np.sort(np.asarray(blocks)), np.sort(np.asarray(selected))
        )
        # Check full main-cache contents under both scheduler pages.
        expected_main = np.asarray(native).reshape(pool.shape)[[2, 5, 7, 9]]
        np.testing.assert_array_equal(
            np.asarray(pool)[[2, 5, 7, 9]].view(np.uint8), expected_main.view(np.uint8)
        )
        read = jax.jit(read_region, static_argnames=("elements", "dtype", "tok0"))
        restored_ring = read(pool, ring_ids, elements=8 * 128, dtype=jnp.bfloat16)
        np.testing.assert_array_equal(
            np.asarray(restored_ring)[:2], np.asarray(ring).reshape(3, -1)[:2]
        )
        restored_tags = read(
            pool, ring_ids, elements=8 * 2, dtype=jnp.int32, tok0=tag_start
        )
        np.testing.assert_array_equal(
            np.asarray(restored_tags)[:2], np.asarray(tags).reshape(3, -1)[:2]
        )
        # The compressed pool region pads the lane width to 256; compare
        # every stored BF16 key, not just the subset selected by attention.
        compressed_ids = jnp.array([1, 8, 4, 10], jnp.int32)
        restored_keys = read(
            pool, compressed_ids, elements=416 * 256, dtype=jnp.bfloat16
        ).reshape(4, 416, 256)
        private_keys = np.asarray(compressed).reshape(12, 416, 128)[[1, 8, 4, 10]]
        np.testing.assert_array_equal(
            np.asarray(restored_keys)[..., :128], private_keys
        )
        np.testing.assert_array_equal(np.asarray(restored_keys)[..., 128:], 0)
        np.testing.assert_array_equal(
            np.asarray(pool)[[0, 11]].view(np.uint8), before[[0, 11]]
        )
        context = context + jnp.array([first_query, 7 - first_query, 0], jnp.int32)


@pytest.mark.tpu_test
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("starts", [[0, 128, 256], [0, 96, 256]])
def test_qsa_main_cache_universal_tiled_writer_matches_scatter(fp8, starts):
    from vllm_torchtpu.kernels.qwen4_exp.pooled_qsa import write_main_cache
    from vllm_torchtpu.kernels.qwen4_exp.qsa_rpa import pack_rows

    rng = np.random.default_rng(88421)
    tokens, page_size = 256, 256
    dtype = jnp.float32 if fp8 else jnp.bfloat16
    key = jnp.asarray(
        rng.standard_normal((tokens, 2, 256), dtype=np.float32) * 0.1, dtype
    )
    value = jnp.asarray(
        rng.standard_normal((tokens, 2, 256), dtype=np.float32) * 0.1, dtype
    )
    rows = pack_rows(key, value, fp8=fp8)
    pool = jnp.zeros((5, page_size, *rows.shape[1:]), rows.dtype)
    starts = jnp.asarray(starts, jnp.int32)
    request = jnp.searchsorted(starts[1:], jnp.arange(tokens), side="right")
    logical = jnp.arange(tokens) - starts[request]
    page = 1 + request
    valid = jnp.ones((tokens,), bool)
    expected = pool.at[page, logical].set(rows)
    actual = jax.jit(write_main_cache)(pool, rows, page, logical, valid)
    np.testing.assert_array_equal(
        np.asarray(actual).view(np.uint8), np.asarray(expected).view(np.uint8)
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("query_block", [32, 64, 128, 256])
def test_qsa_block_sparse_matches_exact_mask_with_partial_tail_and_nan(
    fp8, query_block
):
    from vllm_torchtpu.kernels.qwen4_exp.block_sparse_gqa_prefill import (
        block_sparse_gqa_attention,
        block_sparse_gqa_prefill,
    )
    from vllm_torchtpu.kernels.qwen4_exp.qsa_rpa import pack_rows

    rng = np.random.default_rng(731904)
    tokens, context, page_size = query_block, 2304, 128
    query = jnp.asarray(
        rng.standard_normal((tokens, 24, 256), dtype=np.float32) * 0.1,
        dtype=jnp.bfloat16,
    )
    keys = rng.standard_normal((context, 2, 256), dtype=np.float32) * 0.1
    values = rng.standard_normal((context, 2, 256), dtype=np.float32) * 0.1
    keys[2052:] = np.nan if fp8 else 0
    values[2052:] = np.nan if fp8 else 0
    cache_dtype = jnp.float32 if fp8 else jnp.bfloat16
    cache = pack_rows(
        jnp.asarray(keys, cache_dtype), jnp.asarray(values, cache_dtype), fp8=fp8
    ).reshape(
        context // page_size, page_size, 2 if not fp8 else 1, 2 if not fp8 else 4, 256
    )
    probe = np.array([0, 1, 3, 4, 2047, 2048, 2049, 2051, 2052], np.int32)
    lengths = jnp.asarray(np.resize(probe, tokens))
    complete = np.minimum(np.asarray(lengths) // 4, 512)
    groups = np.arange(512, dtype=np.int32)[None, :]
    blocks = jnp.asarray(np.where(groups < complete[:, None], groups, -1))
    table = jnp.broadcast_to(
        jnp.arange(context // page_size, dtype=jnp.int32),
        (tokens, context // page_size),
    )
    native = np.asarray(cache, np.float32).reshape(context, 4, 256)
    native = np.where(np.isfinite(native), native, 0)
    expected = np.zeros(query.shape, np.float32)
    for row, length in enumerate(np.asarray(lengths)):
        completed = min(length // 4, 512)
        ids = np.concatenate(
            (np.arange(completed * 4), np.arange(length // 4 * 4, length))
        )
        if not len(ids):
            continue
        for head in range(24):
            kv_head = head // 12
            scores = (
                native[ids, 2 * kv_head] @ np.asarray(query[row, head], np.float32) / 16
            )
            probs = np.exp(scores - scores.max())
            expected[row, head] = (probs / probs.sum()) @ native[ids, 2 * kv_head + 1]
    actual = block_sparse_gqa_prefill(
        query,
        blocks,
        lengths,
        table,
        cache,
        ratio=4,
        kv_heads=2,
        query_block=query_block,
        bf16_io=query_block > 128,
    )
    actual = np.asarray(actual, np.float32)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(
        actual,
        np.asarray(expected, np.float32),
        rtol=0.05,
        atol=0.03,
    )
    wrapped, _ = block_sparse_gqa_attention(
        query,
        jnp.zeros((tokens, 24, 1), jnp.float32),
        blocks,
        lengths,
        table,
        cache,
        jnp.asarray([0, tokens], jnp.int32),
        ratio=4,
        kv_heads=2,
        query_block=query_block,
    )
    gated_expected = (
        jnp.asarray(expected, jnp.bfloat16).astype(jnp.float32) * 0.5
    ).astype(jnp.bfloat16)
    np.testing.assert_allclose(
        np.asarray(wrapped, np.float32),
        np.asarray(gated_expected, np.float32),
        rtol=0.05,
        atol=0.03,
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("channels", [128, 10240])
def test_pooled_ple_speculative_checkpoints(channels):
    """Verify windows write one history per position; prefill rows write
    their final history to checkpoint 0; idle rows and other pages are kept."""
    from vllm_torchtpu.kernels.qwen4_exp.pool import (
        pooled_short_conv_speculative,
        speculative_history_windows,
    )

    rng = np.random.default_rng(49)
    pool = jnp.zeros((16, 1664, 1, 2, 256), jnp.bfloat16)
    # Row 0: verify window of 4 resuming from checkpoint 2 (block 4).
    # Row 1: idle. Row 2: 5-token prefill without history.
    ids = jnp.array([2, 0, 9], jnp.int32)
    ckpt = jnp.array([[2, 3, 4, 5], [0, 0, 0, 0], [9, 10, 11, 12]], jnp.int32)
    read_ids = jnp.array([4, 0, 9], jnp.int32)
    windowed = jnp.array([True, False, False])
    starts = jnp.array([0, 4, 4, 9], jnp.int32)
    initial = jnp.array([True, False, False])
    history = jnp.asarray(rng.normal(size=(3, 9, channels)), jnp.bfloat16)
    pool = jax.jit(write_region, donate_argnums=(0,))(
        pool, history.reshape(3, -1), read_ids
    )
    before = np.asarray(pool).view(np.uint8).copy()
    x = jnp.asarray(rng.normal(size=(12, channels)), jnp.bfloat16)
    weight = jnp.asarray(rng.normal(size=(channels, 4)), jnp.bfloat16)
    resumed = history.at[2].set(0)
    expected, final = short_conv(
        x,
        weight,
        resumed,
        starts,
        jnp.array([0, -1, 2], jnp.int32),
        initial,
        dilation=3,
    )
    run = jax.jit(
        pooled_short_conv_speculative,
        donate_argnums=(2,),
        static_argnames=("dilation", "state_len"),
    )
    pool, actual = run(
        x,
        weight,
        pool,
        starts,
        ids,
        initial,
        read_ids,
        ckpt,
        windowed,
        dilation=3,
        state_len=9,
    )
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    windows = speculative_history_windows(x, resumed, starts, initial, 4)
    read = jax.jit(read_region, static_argnames=("elements", "dtype"))
    restored = read(
        pool, jnp.array([2, 3, 4, 5, 9]), elements=9 * channels, dtype=jnp.bfloat16
    ).reshape(5, 9, channels)
    np.testing.assert_array_equal(np.asarray(restored[:4]), np.asarray(windows[0]))
    np.testing.assert_array_equal(np.asarray(restored[4]), np.asarray(final[2]))
    after = np.asarray(pool).view(np.uint8)
    untouched = [0, 1, 6, 7, 8, 10, 11, 12, 13, 14, 15]
    np.testing.assert_array_equal(after[untouched], before[untouched])


def _uniform_verify_step(rng, rows, live, buckets, channels, idle=()):
    """Random pooled PLE operands of a uniform verify step (``qsa.uniform_token_meta``):
    ``rows`` request rows, the first ``live`` with 4 tokens each, ``buckets`` * 4
    tokens. Every block id is unique; ``idle`` rows have no PLE slot (0 or -1)."""
    window = 4
    blocks = rng.permutation(np.arange(1, 1 + rows * (window + 1)))
    ckpt = blocks[: rows * window].reshape(rows, window).astype(np.int32)
    ckpt[rng.random(ckpt.shape) < 0.1] = 0
    offsets = rng.integers(0, window, rows)
    read_ids = np.where(
        rng.random(rows) < 0.2, blocks[rows * window :], ckpt[np.arange(rows), offsets]
    ).astype(np.int32)
    ids = blocks[rows * window :].astype(np.int32).copy()
    ids[list(idle)] = [0 if r % 2 else -1 for r in idle]
    starts = (window * np.minimum(np.arange(rows + 1), live)).astype(np.int32)
    windowed = rng.random(rows) < 0.85
    initial = rng.random(rows) < 0.8
    pool_blocks = 2 + rows * (window + 1)
    # Random bytes without bit 6: no byte pair can encode a BF16 NaN or Inf.
    pool = rng.integers(0, 256, (pool_blocks, 192, 1, 4, 256), dtype=np.uint8) & 0xBF
    pool = jnp.asarray(pool).view(jnp.float8_e4m3fn)
    x = jnp.asarray(rng.normal(size=(buckets * window, channels)), jnp.bfloat16)
    weight = jnp.asarray(rng.normal(size=(channels, 4)), jnp.bfloat16)
    return (
        x,
        weight,
        pool,
        jnp.asarray(starts),
        jnp.asarray(ids),
        jnp.asarray(initial),
        jnp.asarray(read_ids),
        jnp.asarray(ckpt),
        jnp.asarray(windowed),
    )


@pytest.mark.tpu_test
@pytest.mark.parametrize("channels", [512, 10240])
@pytest.mark.parametrize(
    "rows,live,buckets,idle",
    [
        (16, 1, 1, ()),
        (16, 2, 2, ()),
        (16, 3, 4, (1, 2)),
        (16, 16, 16, (5, 9)),
        (2, 2, 4, ()),
        (16, 0, 2, ()),
    ],
)
def test_pooled_ple_uniform_matches_speculative(channels, rows, live, buckets, idle):
    """The uniform-verify kernel gives the speculative op's conv output and pool
    bytes (every block, incl. unwritten ones) on uniform verify steps."""
    from vllm_torchtpu.kernels.qwen4_exp.pool import (
        pooled_short_conv_speculative,
        pooled_short_conv_uniform,
    )

    rng = np.random.default_rng(rows * 1000 + live * 100 + buckets + channels)
    args = _uniform_verify_step(rng, rows, live, buckets, channels, idle)
    statics = ("dilation", "state_len")
    outs = []
    for fn in (pooled_short_conv_speculative, pooled_short_conv_uniform):
        pool, out, *kept = jax.jit(fn, static_argnames=statics)(
            *args, dilation=3, state_len=9
        )
        outs.append((np.asarray(pool).view(np.uint8), np.asarray(out).view(np.uint16)))
    (pool_ref, out_ref), (pool_new, out_new) = outs
    np.testing.assert_array_equal(out_new, out_ref)
    np.testing.assert_array_equal(pool_new, pool_ref)
    # forward_with_history's row mask: before starts[-1], with a slot.
    starts, ids = np.asarray(args[3]), np.asarray(args[4])
    t = np.arange(args[0].shape[0])
    req = (t[:, None] >= starts[None, 1:rows]).sum(1)
    np.testing.assert_array_equal(
        np.asarray(kept[0]) != 0, (t < starts[-1]) & (ids[req] >= 0)
    )
    # The step wrote something (else the pool comparison proves little).
    if live:
        assert (pool_ref != np.asarray(args[2]).view(np.uint8)).any()


def _served_ple_layer(hidden, key, key_inv, value, kw, qw, nw, cw, *conv_args):
    """The PLE layer after its projections as the served program computes it:
    the fused gate dot kernel, XLA's gate, conv norm and residual (rounding where
    its fusions round: the barriers) and the uniform short conv op."""
    from vllm_torchtpu.kernels.qwen4_exp.ple_gate import normalized_gate_dot
    from vllm_torchtpu.kernels.qwen4_exp.pool import pooled_short_conv_uniform

    tokens, channels = hidden.shape
    streams = key_inv.shape[1]
    width = channels // streams
    barrier = jax.lax.optimization_barrier

    def inv_rms(x):
        x = x.astype(jnp.float32).reshape(tokens, streams, -1)
        return jax.lax.rsqrt(jnp.sum(x * x, axis=-1) * (1.0 / width) + 1e-6)

    dot = normalized_gate_dot(
        key, hidden, key_inv, inv_rms(hidden), kw, qw, streams=streams
    )
    # XLA folds torch's division by sqrt(width) into a product with the
    # reciprocal and lowers the sigmoid to 1 / (exp(-x) + 1).
    scale = np.asarray(
        1 / np.float32(np.asarray(width**0.5, jnp.bfloat16)), jnp.bfloat16
    )
    gate = dot * scale
    root = jnp.sqrt(jnp.maximum(jnp.abs(gate), jnp.bfloat16(1e-6))) * jnp.sign(gate)
    sig = barrier(
        (1.0 / (jnp.exp(-root.astype(jnp.float32)) + 1.0)).astype(jnp.bfloat16)
    )
    gated = barrier((sig[:, :, None] * value[:, None, :]).reshape(tokens, channels))
    normed = barrier(
        (
            gated.astype(jnp.float32).reshape(tokens, streams, -1)
            * inv_rms(sig[:, :, None] * value[:, None, :])[..., None]
            * (nw.astype(jnp.float32) + 1.0).reshape(streams, -1)
        )
        .astype(jnp.bfloat16)
        .reshape(tokens, channels)
    )
    pool, conv, kept = pooled_short_conv_uniform(
        normed, cw, *conv_args, dilation=3, state_len=9
    )
    return pool, hidden + jnp.where((kept != 0)[:, None], gated + conv, 0)


@pytest.mark.tpu_test
@pytest.mark.parametrize(
    "rows,live,buckets,idle", [(16, 1, 1, ()), (16, 2, 2, (0,)), (16, 3, 4, (1, 2))]
)
def test_pooled_ple_uniform_layer_matches_served_ops(rows, live, buckets, idle):
    """``pooled_ple_uniform`` gives the served ops' output rows and pool bytes."""
    from vllm_torchtpu.kernels.qwen4_exp.pool import pooled_ple_uniform

    channels, streams = 10240, 4
    rng = np.random.default_rng(rows * 100 + live * 10 + buckets)
    x, weight, pool, *meta = _uniform_verify_step(
        rng, rows, live, buckets, channels, idle
    )
    tokens = x.shape[0]

    def rows_of(shape, spread=3.0):
        scale = np.exp(rng.uniform(-spread, spread, (shape[0], 1)))
        return rng.normal(size=shape) * scale

    hidden = jnp.asarray(rows_of((tokens, channels)), jnp.bfloat16)
    key = jnp.asarray(rows_of((tokens, channels)), jnp.bfloat16)
    k = np.asarray(key, np.float32).reshape(tokens, streams, -1)
    key_inv = jnp.asarray(1 / np.sqrt((k * k).mean(-1) + 1e-6), jnp.float32)
    value = jnp.asarray(rows_of((tokens, channels // streams)), jnp.bfloat16)
    kw, qw, nw = (
        jnp.asarray(rng.normal(size=channels) * 0.3, jnp.bfloat16) for _ in range(3)
    )
    args = (hidden, key, key_inv, value, kw, qw, nw, weight, pool, *meta)
    pool_ref, out_ref = jax.jit(_served_ple_layer)(*args)
    pool_new, out_new = jax.jit(
        functools.partial(pooled_ple_uniform, eps=1e-6, dilation=3, state_len=9)
    )(*args)
    np.testing.assert_array_equal(
        np.asarray(out_new).view(np.uint16), np.asarray(out_ref).view(np.uint16)
    )
    np.testing.assert_array_equal(
        np.asarray(pool_new).view(np.uint8), np.asarray(pool_ref).view(np.uint8)
    )


def test_pooled_ple_uniform_b128_vmem_budget_cpu(monkeypatch):
    """Audit `pooled_ple_uniform`'s VMEM operand + scratch footprint at exact
    c32 `wholerows=128` (`rows=32, tokens=128, channels=10240, state_len=9`)
    so it never regresses toward TPU v7x's 32.00 MiB scoped VMEM limit."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.kernels.qwen4_exp.pool import pooled_ple_uniform

    monkeypatch.setattr(pltpu, "with_memory_space_constraint", lambda x, *_: x)
    vmem_scratch_bytes = 0
    orig_vmem = pltpu.VMEM

    def _spy_vmem(shape, dtype):
        nonlocal vmem_scratch_bytes
        vmem_scratch_bytes += int(np.prod(shape)) * np.dtype(dtype).itemsize
        return orig_vmem(shape, dtype)

    monkeypatch.setattr(pltpu, "VMEM", _spy_vmem)
    captured = {}
    orig_pallas_call = pl.pallas_call

    def _capture_pallas_call(kernel, *, grid_spec, out_shape, **kw):
        captured["grid_spec"] = grid_spec
        kw["interpret"] = True
        call = orig_pallas_call(kernel, grid_spec=grid_spec, out_shape=out_shape, **kw)

        def _wrapped(*call_args):
            captured["args"] = call_args
            return call(*call_args)

        return _wrapped

    monkeypatch.setattr(pl, "pallas_call", _capture_pallas_call)
    st = jax.ShapeDtypeStruct
    tokens, rows, channels, streams = 128, 32, 10240, 4
    jax.make_jaxpr(
        functools.partial(pooled_ple_uniform, eps=1e-6, dilation=3, state_len=9)
    )(
        st((tokens, channels), jnp.bfloat16),
        st((tokens, channels), jnp.bfloat16),
        st((tokens, streams), jnp.float32),
        st((tokens, channels // streams), jnp.bfloat16),
        st((channels,), jnp.bfloat16),
        st((channels,), jnp.bfloat16),
        st((channels,), jnp.bfloat16),
        st((channels, 4), jnp.bfloat16),
        st((128, 512, 1, 4, 256), jnp.float8_e4m3fn),
        st((rows + 1,), jnp.int32),
        st((rows,), jnp.int32),
        st((rows,), jnp.bool_),
        st((rows,), jnp.int32),
        st((rows, 4), jnp.int32),
        st((rows,), jnp.bool_),
    )
    gs = captured["grid_spec"]
    call_args = captured["args"]
    vmem_operand_bytes = 0
    for arg, spec in zip(call_args[gs.num_scalar_prefetch :], gs.in_specs, strict=True):
        ms_name = str(getattr(spec, "memory_space", None) or "VMEM").upper()
        if ms_name.endswith("VMEM"):
            vmem_operand_bytes += int(np.prod(arg.shape)) * np.dtype(arg.dtype).itemsize
    vmem_bytes = vmem_operand_bytes + vmem_scratch_bytes
    # Static VMEM buffers must stay ~23.97 MiB (was 28.75 MiB + spill = 33.09 MiB).
    mib = vmem_bytes / 1024**2
    assert 23.5 <= mib <= 24.5, (
        f"pooled_ple_uniform b128 VMEM buffers {mib:.2f} MiB outside [23.5, 24.5] MiB"
    )


def _untiled_ple_uniform_reference(
    hidden, key, key_inv, value, kw, qw, nw, cw, pool, *meta
):
    """Exact pre-optimization un-tiled `pooled_ple_uniform` semantics (separate
    output buffer, FP32 conv buffer, full-matrix gate & residual)."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.kernels.qwen4_exp.ple_gate import stream_dot
    from vllm_torchtpu.kernels.qwen4_exp.pool import (
        _EPILOGUE_LANES,
        _gate_constants,
        _sigmoid_f32,
        _uniform_conv_steps,
        _uniform_scalars,
        _UniformGeometry,
        _whole,
    )

    starts, ids, initial, read_ids, ckpt_ids, windowed = meta
    token_count, channels = hidden.shape
    streams = key_inv.shape[1]
    width = channels // streams
    g = _UniformGeometry(
        token_count,
        channels,
        pool,
        cw.shape[-1],
        ckpt_ids.shape,
        dilation=3,
        state_len=9,
    )
    scale, floor = _gate_constants(width)
    inv_w = 1.0 / width

    def inv_rms(sq):
        return jax.lax.rsqrt(jnp.sum(sq, axis=-1, keepdims=True) * inv_w + 1e-6)

    def kernel(*refs):
        scalars = refs[:6]
        h_hbm, k_r, kinv_r, v_r, kw_r, qw_r, nw_r, cw_r, p_in = refs[6:15]
        out_hbm, p_out = refs[15:17]
        h_r, out_r, io_s, x_r, g_r, rows_v, conv_v, flags_r = refs[17:25]
        hc = pltpu.make_async_copy(h_hbm, h_r, io_s.at[0])
        oc = pltpu.make_async_copy(out_r, out_hbm, io_s.at[1])
        hc.start()

        def gate():
            hc.wait()
            v = v_r[...]
            vf = v.astype(jnp.float32)
            for s in range(streams):
                cols = pl.ds(s * width, width)
                q = h_r[:, cols].astype(jnp.float32)
                dot = stream_dot(
                    k_r[:, cols].astype(jnp.float32),
                    q,
                    kinv_r[:, pl.ds(s, 1)],
                    inv_rms(q * q),
                    kw_r[cols],
                    qw_r[cols],
                )
                d = dot.astype(jnp.float32) * scale
                rt = jnp.sqrt(jnp.maximum(jnp.abs(d), floor))
                sig = _sigmoid_f32(rt * jnp.sign(d)).astype(jnp.bfloat16)
                gt = sig * v
                pr = sig.astype(jnp.float32) * vf
                nm = (gt.astype(jnp.float32) * inv_rms(pr * pr)) * (
                    nw_r[cols].astype(jnp.float32) + 1.0
                )
                g_r[:, cols] = gt
                x_r[:, cols] = nm.astype(jnp.bfloat16)

        def emit(t, taps, live, kept):
            flags_r[0, t] = jnp.asarray(kept).astype(jnp.int32)
            if taps is None:
                conv_v[pl.ds(t, 1), :] = jnp.zeros((1, channels), jnp.float32)
                return
            acc = None
            for tap, val in enumerate([*taps, rows_v[t]]):
                term = val.astype(jnp.float32) * cw_r[tap]
                acc = term if acc is None else acc + term
            pre = acc.astype(jnp.bfloat16).astype(jnp.float32)
            cv = (pre * _sigmoid_f32(pre)).astype(jnp.bfloat16)
            cv = jnp.where(live, cv, jnp.zeros_like(cv))
            conv_v[pl.ds(t, 1), :] = cv.reshape(1, channels).astype(jnp.float32)

        def residual():
            tok = jax.lax.broadcasted_iota(jnp.int32, (token_count, 1), 0)
            kept = jnp.zeros((token_count, 1), jnp.bool_)
            for t in range(token_count):
                kept = kept | ((tok == t) & (flags_r[0, t] != 0))

            @pl.loop(0, channels, step=_EPILOGUE_LANES)
            def _(lane):
                cols = pl.ds(pl.multiple_of(lane, _EPILOGUE_LANES), _EPILOGUE_LANES)
                add = g_r[:, cols].astype(jnp.float32) + conv_v[:, cols]
                out_r[:, cols] = (
                    h_r[:, cols].astype(jnp.float32) + jnp.where(kept, add, 0.0)
                ).astype(jnp.bfloat16)

            oc.start()

        _uniform_conv_steps(
            g, scalars, x_r, p_in, p_out, *refs[25:], emit, gate, residual, rows_v
        )
        oc.wait()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    ops = (
        key,
        key_inv.astype(jnp.float32),
        value,
        kw,
        qw,
        nw,
        cw.T.astype(jnp.float32).reshape(-1, g.step_rows, g.lanes),
    )
    out, pool = pl.pallas_call(
        kernel,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=6,
            grid=(1,),
            in_specs=[hbm] + [_whole(o.shape) for o in ops] + [hbm],
            out_specs=[hbm, hbm],
            scratch_shapes=[
                pltpu.VMEM(hidden.shape, hidden.dtype),
                pltpu.VMEM(hidden.shape, hidden.dtype),
                pltpu.SemaphoreType.DMA((2,)),
                pltpu.VMEM(hidden.shape, jnp.bfloat16),
                pltpu.VMEM(hidden.shape, jnp.bfloat16),
                pltpu.VMEM((token_count, g.step_rows, g.lanes), jnp.bfloat16),
                pltpu.VMEM(hidden.shape, jnp.float32),
                pltpu.SMEM((1, token_count), jnp.int32),
            ]
            + g.scratch(),
        ),
        out_shape=(
            jax.ShapeDtypeStruct(hidden.shape, hidden.dtype),
            jax.ShapeDtypeStruct(pool.shape, pool.dtype),
        ),
        input_output_aliases={6: 0, 7 + len(ops): 1},
        interpret=True,
    )(*_uniform_scalars(*meta), hidden, *ops, pool)
    return pool, out


@pytest.mark.parametrize(
    "rows,live,buckets,idle,channels",
    [
        (4, 1, 1, (), 2048),  # token_count=4 (t_tile == token_count == 4)
        (4, 2, 2, (0,), 10240),  # token_count=8 (t_tile=8, r_step=8)
        (16, 5, 6, (1, 3), 10240),  # token_count=24 (b24 with idle & trailing rows)
        (24, 19, 24, (2, 11), 10240),  # token_count=96 (whole_b96!)
        (32, 32, 32, (4, 17, 29), 10240),  # token_count=128 (c32 whole_b128!)
    ],
)
def test_pooled_ple_uniform_cpu_interpret_matches_served_ops(
    monkeypatch, rows, live, buckets, idle, channels
):
    """Execute `pooled_ple_uniform` on CPU across b4..b128 (including full
    32-request 10240-channel `whole_b128`): verify 0-ULP bit-identity against
    the pre-optimization un-tiled kernel on exact dyadic inputs, plus numerical
    equivalence and byte-exact idle-page isolation against `_served_ple_layer`."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from vllm_torchtpu.kernels.qwen4_exp.pool import pooled_ple_uniform

    orig_pallas_call = pl.pallas_call

    def _cpu_pallas_call(*a, **kw):
        kw["interpret"] = True
        return orig_pallas_call(*a, **kw)

    monkeypatch.setattr(pl, "pallas_call", _cpu_pallas_call)
    monkeypatch.setattr(pltpu, "with_memory_space_constraint", lambda x, *_: x)

    streams = 4
    rng = np.random.default_rng(rows * 1000 + live * 37 + buckets * 7 + channels)
    x, weight, fp8_pool, *meta = _uniform_verify_step(
        rng, rows, live, buckets, channels, idle
    )
    tokens = x.shape[0]
    palette = np.array([-1.0, -0.5, 0.5, 1.0], dtype=np.float32)

    def dyadic(shape):
        return jnp.asarray(palette[rng.integers(0, len(palette), shape)], jnp.bfloat16)

    bf16_pool = dyadic((fp8_pool.shape[0], 192, 1, 2, 256))
    h_np = palette[rng.integers(0, len(palette), (tokens, channels // 128, 128))]
    k_np = np.concatenate([h_np[..., 64:], -h_np[..., :64]], axis=-1)
    h_dy = jnp.asarray(h_np.reshape(tokens, channels), jnp.bfloat16)
    k_dy = jnp.asarray(k_np.reshape(tokens, channels), jnp.bfloat16)
    kinv_dy = jnp.ones((tokens, streams), jnp.float32)
    v_dy = dyadic((tokens, channels // streams))
    kw_dy = jnp.zeros((channels,), jnp.bfloat16)
    qw_dy = jnp.zeros((channels,), jnp.bfloat16)
    nw_dy = dyadic((channels,))
    w_dy = dyadic((channels, 4))
    dy_args = (h_dy, k_dy, kinv_dy, v_dy, kw_dy, qw_dy, nw_dy, w_dy, bf16_pool, *meta)
    with jax.default_device(jax.devices("cpu")[0]):
        pool_untiled, out_untiled = _untiled_ple_uniform_reference(*dy_args)
        pool_dy, out_dy = pooled_ple_uniform(
            *dy_args, eps=1e-6, dilation=3, state_len=9
        )
    np.testing.assert_array_equal(
        np.asarray(out_dy).view(np.uint16), np.asarray(out_untiled).view(np.uint16)
    )
    np.testing.assert_array_equal(
        np.asarray(pool_dy).view(np.uint8), np.asarray(pool_untiled).view(np.uint8)
    )

    # High-dynamic-range Gaussian check against untiled & `_served_ple_layer`.
    def rows_of(shape, spread=2.5):
        scale = np.exp(rng.uniform(-spread, spread, (shape[0], 1)))
        return rng.normal(size=shape) * scale

    raw = rng.integers(0, 256, (fp8_pool.shape[0], 192, 1, 2, 512), dtype=np.uint8)
    pool = jnp.asarray((raw & 0xBF).view(np.uint16)).view(jnp.bfloat16)
    hidden = jnp.asarray(rows_of((tokens, channels)), jnp.bfloat16)
    key = jnp.asarray(rows_of((tokens, channels)), jnp.bfloat16)
    k = np.asarray(key, np.float32).reshape(tokens, streams, -1)
    key_inv = jnp.asarray(1 / np.sqrt((k * k).mean(-1) + 1e-6), jnp.float32)
    value = jnp.asarray(rows_of((tokens, channels // streams)), jnp.bfloat16)
    kw, qw, nw = (
        jnp.asarray(rng.normal(size=channels) * 0.3, jnp.bfloat16) for _ in range(3)
    )
    args = (hidden, key, key_inv, value, kw, qw, nw, weight, pool, *meta)
    with jax.default_device(jax.devices("cpu")[0]):
        pool_ref_g, out_ref_g = _untiled_ple_uniform_reference(*args)
        pool_served, out_served = jax.jit(_served_ple_layer)(*args)
        pool_new, out_new = pooled_ple_uniform(*args, eps=1e-6, dilation=3, state_len=9)
    ckpt_ids = np.asarray(meta[4])
    written_blocks = set(int(b) for b in ckpt_ids.reshape(-1) if b > 0)
    untouched = [b for b in range(pool.shape[0]) if b not in written_blocks]
    np.testing.assert_array_equal(
        np.asarray(pool_new).view(np.uint8)[untouched],
        np.asarray(pool).view(np.uint8)[untouched],
    )
    np.testing.assert_array_equal(
        np.asarray(pool_new).view(np.uint8)[untouched],
        np.asarray(pool_served).view(np.uint8)[untouched],
    )
    out_new_f = np.asarray(out_new, np.float32)
    out_ref_f = np.asarray(out_ref_g, np.float32)
    out_srv_f = np.asarray(out_served, np.float32)
    val_row_max = np.max(np.abs(np.asarray(value, np.float32)), axis=-1, keepdims=True)
    hid_row_max = np.max(np.abs(np.asarray(hidden, np.float32)), axis=-1, keepdims=True)
    mag = np.maximum(
        np.maximum(np.abs(out_srv_f), np.maximum(val_row_max, hid_row_max)), 1.0
    )
    assert float(np.max(np.abs(out_new_f - out_ref_f) / mag)) <= 1.5 / 128.0
    srv_rel = np.abs(out_new_f - out_srv_f) / mag
    assert float(np.quantile(srv_rel, 0.999)) <= 2.0 / 128.0
    assert float(np.max(srv_rel)) <= 6.0 / 128.0
    cos = float(
        np.sum(out_new_f * out_srv_f)
        / (np.linalg.norm(out_new_f) * np.linalg.norm(out_srv_f))
    )
    assert cos >= 0.99995, cos


def test_qwen4_exp_tpu7x_offline_aot_all_c32_buckets_cpu(monkeypatch):
    """Run real offline TPU v7x (`tpu7x:2x2x1`, 8 TensorCores) XLA + Mosaic +
    32.00 MiB scoped-VMEM AOT compilation in a single non-xdist process across:
    1) all 9 `pooled_ple_uniform` whole-step buckets `b4..b128` (`10240` ch),
    2) all 17 `c32` `tp8_qsa_step`, `tp8_qsa_token_select_step`, and
       `tp8_qsa_token_attend_step` buckets `4..8192` (`61.57 GiB` pool)."""
    import importlib.util
    import os

    if os.environ.get("PYTEST_XDIST_WORKER"):
        pytest.skip(
            "libtpu offline AOT holds process-wide /tmp/libtpu_lockfile; "
            "run without pytest-xdist (-n 0)"
        )
    if importlib.util.find_spec("libtpu") is None:
        pytest.skip("libtpu not installed in this Python environment")

    from jax.experimental import topologies

    from vllm_torchtpu import envs
    from vllm_torchtpu.kernels.qwen4_exp.pool import pooled_ple_uniform
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import serving

    monkeypatch.setattr(envs, "VLLM_TPU_QSA_PREFILL_BITSET_RANGED", True)
    topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x1")
    dev0 = topo.devices[0]
    st = jax.ShapeDtypeStruct
    rows, channels, streams = 32, 10240, 4
    with jax.default_device(dev0):
        for tokens in (4, 8, 16, 24, 32, 48, 64, 96, 128):
            compiled = (
                jax.jit(
                    functools.partial(
                        pooled_ple_uniform, eps=1e-6, dilation=3, state_len=9
                    ),
                    donate_argnums=(0, 8),
                )
                .lower(
                    st((tokens, channels), jnp.bfloat16),
                    st((tokens, channels), jnp.bfloat16),
                    st((tokens, streams), jnp.float32),
                    st((tokens, channels // streams), jnp.bfloat16),
                    st((channels,), jnp.bfloat16),
                    st((channels,), jnp.bfloat16),
                    st((channels,), jnp.bfloat16),
                    st((channels, 4), jnp.bfloat16),
                    st((128, 512, 1, 4, 256), jnp.float8_e4m3fn),
                    st((rows + 1,), jnp.int32),
                    st((rows,), jnp.int32),
                    st((rows,), jnp.bool_),
                    st((rows,), jnp.int32),
                    st((rows, 4), jnp.int32),
                    st((rows,), jnp.bool_),
                )
                .compile()
            )
            assert compiled is not None
            del compiled
        jax.clear_caches()

        fp8, bf16, f32, i32 = jnp.float8_e4m3fn, jnp.bfloat16, jnp.float32, jnp.int32
        reqs, cols = 32, 515
        pool_st = st((117438, 512, 1, 4, 256), fp8)
        all_buckets = (4, 128, 384, 1024, 8192)
        for tokens in all_buckets:
            args = (
                st((tokens, 2560), bf16),
                st((2560, 1536), bf16),
                st((2560, 256), bf16),
                st((2560, 256), bf16),
                st((2560, 640), bf16),
                st((768, 2560), bf16),
                st((256,), bf16),
                st((256,), bf16),
                st((128,), bf16),
                st((128,), bf16),
                st((tokens,), i32),
                st((262144, 128), bf16),
                pool_st,
                st((reqs + 1,), i32),
                st((reqs,), i32),
                st((reqs,), i32),
                st((reqs * cols,), i32),
                st((reqs * cols,), i32),
            )
            c_step = (
                jax.jit(
                    functools.partial(
                        serving.tp8_qsa_step,
                        max_query_len=4,
                        main_slot=1,
                        compressed_slot=3,
                    ),
                    donate_argnums=(12,),
                )
                .lower(*args)
                .compile()
            )
            assert c_step is not None
            del c_step
            if tokens >= 64:
                sel_args = (*args[:5], *args[6:18], st((1,), i32))
                c_sel = (
                    jax.jit(
                        functools.partial(
                            serving.tp8_qsa_token_select_step,
                            shard_size=8,
                            max_query_len=4,
                            main_slot=1,
                            compressed_slot=3,
                        ),
                        donate_argnums=(11,),
                    )
                    .lower(*sel_args)
                    .compile()
                )
                att_args = (
                    st((tokens, 3, 256), bf16),
                    st((tokens, 3, 256), bf16),
                    st((tokens, 512), i32),
                    st((tokens,), i32),
                    st((tokens,), i32),
                    st((reqs + 1,), i32),
                    st((reqs,), i32),
                    st((reqs * cols,), i32),
                    pool_st,
                    st((768, 2560), bf16),
                )
                c_att = (
                    jax.jit(
                        functools.partial(
                            serving.tp8_qsa_token_attend_step,
                            max_query_len=4,
                            main_slot=1,
                        ),
                        donate_argnums=(8,),
                    )
                    .lower(*att_args)
                    .compile()
                )
                assert c_sel is not None and c_att is not None
                del c_sel, c_att
            jax.clear_caches()

        scales = (
            st((1536,), f32),
            st((256,), f32),
            st((256,), f32),
            st((640,), f32),
            st((2560,), f32),
        )
        for tokens in (128, 3072, 8192):
            fp8_args = (
                st((tokens, 2560), bf16),
                st((2560, 1536), fp8),
                st((2560, 256), fp8),
                st((2560, 256), fp8),
                st((2560, 640), fp8),
                st((768, 2560), fp8),
                st((256,), bf16),
                st((256,), bf16),
                st((128,), bf16),
                st((128,), bf16),
                st((tokens,), i32),
                st((262144, 128), bf16),
                pool_st,
                st((reqs + 1,), i32),
                st((reqs,), i32),
                st((reqs,), i32),
                st((reqs * cols,), i32),
                st((reqs * cols,), i32),
                *scales,
            )
            c_fp8 = (
                jax.jit(
                    functools.partial(
                        serving.tp8_qsa_step,
                        max_query_len=4,
                        main_slot=1,
                        compressed_slot=3,
                    ),
                    donate_argnums=(12,),
                )
                .lower(*fp8_args)
                .compile()
            )
            fp8_sel = (*fp8_args[:5], *fp8_args[6:18], st((1,), i32), *scales[:4])
            c_fp8_sel = (
                jax.jit(
                    functools.partial(
                        serving.tp8_qsa_token_select_step,
                        shard_size=8,
                        max_query_len=4,
                        main_slot=1,
                        compressed_slot=3,
                    ),
                    donate_argnums=(11,),
                )
                .lower(*fp8_sel)
                .compile()
            )
            fp8_att = (
                st((tokens, 3, 256), bf16),
                st((tokens, 3, 256), bf16),
                st((tokens, 512), i32),
                st((tokens,), i32),
                st((tokens,), i32),
                st((reqs + 1,), i32),
                st((reqs,), i32),
                st((reqs * cols,), i32),
                pool_st,
                st((768, 2560), fp8),
                scales[4],
            )
            c_fp8_att = (
                jax.jit(
                    functools.partial(
                        serving.tp8_qsa_token_attend_step,
                        max_query_len=4,
                        main_slot=1,
                    ),
                    donate_argnums=(8,),
                )
                .lower(*fp8_att)
                .compile()
            )
            assert c_fp8 is not None and c_fp8_sel is not None and c_fp8_att is not None
            del c_fp8, c_fp8_sel, c_fp8_att
        jax.clear_caches()

        dcp_cols = 258
        for tokens in (16, 64, 128, 256, 384, 512, 1024, 1536, 2048, 3072, 4096, 8192):
            if tokens <= 128:
                dcp_sel_args = (
                    st((tokens, 2560), bf16),
                    st((2560, 1536), fp8),
                    st((2560, 256), fp8),
                    st((2560, 256), fp8),
                    st((2560, 640), fp8),
                    st((256,), bf16),
                    st((256,), bf16),
                    st((128,), bf16),
                    st((128,), bf16),
                    st((tokens,), i32),
                    st((262144, 128), bf16),
                    pool_st,
                    st((reqs + 1,), i32),
                    st((reqs,), i32),
                    st((reqs,), i32),
                    st((reqs * dcp_cols,), i32),
                    st((reqs * cols,), i32),
                    st((1,), i32),
                    *scales[:4],
                )
                c_dcp_sel = (
                    jax.jit(
                        functools.partial(
                            serving.tp8_qsa_dcp_select_step,
                            dcp_size=2,
                            max_query_len=4,
                            main_slot=1,
                            compressed_slot=3,
                        ),
                        donate_argnums=(11,),
                    )
                    .lower(*dcp_sel_args)
                    .compile()
                )
                assert c_dcp_sel is not None
                del c_dcp_sel
            if tokens >= 64:
                dcp_tsel_args = (
                    st((tokens, 2560), bf16),
                    st((2560, 1536), fp8),
                    st((2560, 256), fp8),
                    st((2560, 256), fp8),
                    st((2560, 640), fp8),
                    st((256,), bf16),
                    st((256,), bf16),
                    st((128,), bf16),
                    st((128,), bf16),
                    st((tokens,), i32),
                    st((262144, 128), bf16),
                    pool_st,
                    st((reqs + 1,), i32),
                    st((reqs,), i32),
                    st((reqs,), i32),
                    st((reqs * dcp_cols,), i32),
                    st((reqs * cols,), i32),
                    st((1,), i32),
                    st((1,), i32),
                    *scales[:4],
                )
                c_dcp_tsel = (
                    jax.jit(
                        functools.partial(
                            serving.tp8_qsa_token_select_dcp_step,
                            shard_size=8,
                            dcp_size=2,
                            max_query_len=4,
                            main_slot=1,
                            compressed_slot=3,
                        ),
                        donate_argnums=(11,),
                    )
                    .lower(*dcp_tsel_args)
                    .compile()
                )
                assert c_dcp_tsel is not None
                del c_dcp_tsel
            dcp_att_args = (
                st((tokens, 6, 256), bf16),
                st((tokens, 512), i32),
                st((tokens,), i32),
                st((tokens,), i32),
                st((reqs + 1,), i32),
                st((reqs,), i32),
                st((reqs * dcp_cols,), i32),
                pool_st,
                st((1,), i32),
            )
            for ret_sel, knb in ((False, None), (False, 28.0), (True, 28.0)):
                c_dcp_att = (
                    jax.jit(
                        functools.partial(
                            serving.tp8_qsa_dcp_attend_step,
                            dcp_size=2,
                            max_query_len=4,
                            main_slot=1,
                            return_selected=ret_sel,
                            key_norm_bound=knb,
                        ),
                        donate_argnums=(7,),
                    )
                    .lower(*dcp_att_args)
                    .compile()
                )
                assert c_dcp_att is not None
                del c_dcp_att
            c_comb_own = (
                jax.jit(serving.tp8_qsa_dcp_combine_own_project_step)
                .lower(
                    st((2, tokens, 3, 256), bf16),
                    st((2, tokens, 3), f32),
                    st((tokens, 3, 256), bf16),
                    st((768, 2560), fp8),
                    scales[4],
                )
                .compile()
            )
            c_comb_full = (
                jax.jit(serving.tp8_qsa_dcp_combine_full_project_step)
                .lower(
                    st((2, tokens, 6, 256), bf16),
                    st((2, tokens, 6), f32),
                    st((tokens, 3, 256), bf16),
                    st((1,), i32),
                    st((768, 2560), fp8),
                    scales[4],
                )
                .compile()
            )
            assert c_comb_own is not None and c_comb_full is not None
            del c_comb_own, c_comb_full
        for nh_grp in (3, 6):
            c_grp = (
                jax.jit(
                    functools.partial(
                        serving.attention._qsa_lse_grouped,
                        main_slot=1,
                        k_scale=0.5,
                        v_scale=0.75,
                    )
                )
                .lower(
                    st((128, nh_grp, 256), bf16),
                    st((128, 512), i32),
                    st((128,), i32),
                    st((reqs, dcp_cols), i32),
                    pool_st,
                    st((reqs + 1,), i32),
                    dcp=(st((1,), i32), 2),
                )
                .compile()
            )
            assert c_grp is not None
            del c_grp
        jax.clear_caches()

        # Compile a 2-layer x 2-half SP_MICROBATCH_OVERLAP graph on the full
        # 66.12 GiB c32 unified pool (`135,414` pages) where Half A and Half B
        # take independent hidden inputs (`h_a`, `h_b`) and chain `pool` across
        # `token_select_dcp -> dcp_attend -> next half`. Without `pool` donation
        # through `tp8_qsa_dcp_attend_step`, XLA clones `pool` (`3 x 66.12 GiB =
        # 198.35 GiB > 94.74 GiB` CompileTimeHbmOom); with `pool` donation, HLO
        # temporaries stay well below 4 GiB.
        big_pool_st = st((135414, 512, 1, 4, 256), fp8)
        tsel_jit = jax.jit(
            functools.partial(
                serving.tp8_qsa_token_select_dcp_step,
                shard_size=8,
                dcp_size=2,
                max_query_len=4,
                main_slot=1,
                compressed_slot=3,
            ),
            donate_argnums=(11,),
        )
        datt_jit = jax.jit(
            functools.partial(
                serving.tp8_qsa_dcp_attend_step,
                dcp_size=2,
                max_query_len=4,
                main_slot=1,
                return_selected=False,
                key_norm_bound=28.0,
            ),
            donate_argnums=(7,),
        )
        comb_jit = jax.jit(serving.tp8_qsa_dcp_combine_own_project_step)

        def sp_microbatch_two_layers(
            pool,
            h_a,
            h_b,
            wqg,
            wk,
            wv,
            wi,
            wo,
            nq,
            nk,
            niq,
            nik,
            pos_a,
            pos_b,
            trig,
            starts_a,
            ctx_a,
            starts_b,
            ctx_b,
            ring_ids,
            main_tab,
            comp_tab,
            shard_idx,
            dcp_rk,
            s_qg,
            s_k,
            s_v,
            s_i,
            s_o,
        ):
            outs = []
            for layer_slot in range(2):
                for h_half, pos_h, st_h, cx_h in (
                    (h_a, pos_a, starts_a, ctx_a),
                    (h_b, pos_b, starts_b, ctx_b),
                ):
                    pool, q_loc, g_loc, lens, req, l_blk = tsel_jit(
                        h_half,
                        wqg,
                        wk,
                        wv,
                        wi,
                        nq,
                        nk,
                        niq,
                        nik,
                        pos_h,
                        trig,
                        pool,
                        st_h,
                        cx_h,
                        ring_ids,
                        main_tab,
                        comp_tab,
                        shard_idx,
                        dcp_rk,
                        s_qg,
                        s_k,
                        s_v,
                        s_i,
                    )
                    blocks = jnp.tile(l_blk, (8, 1))
                    q_pair = jnp.concatenate([q_loc, q_loc], axis=1)
                    pool, out_p, lse_p, _ = datt_jit(
                        q_pair,
                        blocks,
                        lens,
                        req,
                        st_h,
                        cx_h,
                        main_tab,
                        pool,
                        dcp_rk,
                    )
                    out_mine = out_p.reshape(-1, 2, 3, 256).transpose(1, 0, 2, 3)
                    lse_mine = lse_p.reshape(-1, 2, 3).transpose(1, 0, 2)
                    outs.append(comb_jit(out_mine, lse_mine, g_loc, wo, s_o))
                h_a = h_a + outs[-2]
                h_b = h_b + outs[-1]
            return pool, h_a, h_b

        for half_tokens in (512, 1024, 4096):
            c_sp = (
                jax.jit(sp_microbatch_two_layers, donate_argnums=(0,))
                .lower(
                    big_pool_st,
                    st((half_tokens, 2560), bf16),
                    st((half_tokens, 2560), bf16),
                    st((2560, 1536), fp8),
                    st((2560, 256), fp8),
                    st((2560, 256), fp8),
                    st((2560, 640), fp8),
                    st((768, 2560), fp8),
                    st((256,), bf16),
                    st((256,), bf16),
                    st((128,), bf16),
                    st((128,), bf16),
                    st((half_tokens,), i32),
                    st((half_tokens,), i32),
                    st((262144, 128), bf16),
                    st((reqs + 1,), i32),
                    st((reqs,), i32),
                    st((reqs + 1,), i32),
                    st((reqs,), i32),
                    st((reqs,), i32),
                    st((reqs * dcp_cols,), i32),
                    st((reqs * cols,), i32),
                    st((1,), i32),
                    st((1,), i32),
                    *scales,
                )
                .compile()
            )
            mem = c_sp.memory_analysis()
            assert mem is not None
            assert mem.temp_size_in_bytes < 4 * (1024**3), (
                f"half_tokens={half_tokens} HLO temp_size_in_bytes="
                f"{mem.temp_size_in_bytes} exceeds 4 GiB budget"
            )
            del c_sp
            jax.clear_caches()
