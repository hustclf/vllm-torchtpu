# SPDX-License-Identifier: Apache-2.0
"""TP8 Dense prefill with independent per-query masks and causal tails."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.pallas import tpu as pltpu
from ml_dtypes import bfloat16, float8_e4m3fn

from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import (
    qsa_contiguous_prefill,
    qsa_prefill,
)


@pytest.mark.parametrize("layout", ["packed", "bitmap", "wide_table"])
def test_dense_mask_across_pages(layout):
    # The second query block needs new tiles on both sides of a physical page
    # boundary. Empty requests, padding and invalid FP8 lanes must be inert.
    contiguous = layout == "bitmap"
    starts = np.array([0, 1024] if contiguous else [0, 1, 1, 262, 272], np.int32)
    context = np.array([5120] if contiguous else [5151, 0, 6301, 4913], np.int32)
    tokens = 1024 if contiguous else 281
    slot, page = int(contiguous), 3328
    width = 6 if layout == "wide_table" else 2
    table = np.full((len(context), width), -1, np.int32)
    pool = np.full((2 * len(context), page, 1, 4, 256), np.nan, float8_e4m3fn)
    rng = np.random.default_rng(853)
    q, g = (rng.normal(size=(tokens, 3, 256)).astype(bfloat16) for _ in range(2))
    w = np.eye(768, 2560, dtype=bfloat16)
    ids = np.full((tokens, 512), -1, np.int32)
    bits = np.zeros((tokens, 48), np.uint32)
    expected = np.zeros((tokens, 3, 256), np.float32)
    for r, count in enumerate(np.diff(starts)):
        if not count:
            continue
        table[r, :2] = [2 * r + 1, 2 * r]
        end = context[r] + count
        pos = np.arange(end)
        k, v = (rng.normal(size=(end, 256)).astype(float8_e4m3fn) for _ in range(2))
        for side, x in enumerate((k, v)):
            row = (2 * slot + side) * (page // 4) + pos % page // 4
            pool[table[r, pos // page], row, 0, pos % 4] = x
        for i in range(count):
            t = starts[r] + i
            length = context[r] + i + 1
            groups = [31, 0, 127]
            if i // 256 % 2:
                groups.extend([831, 832, 959])
            if i < 4:
                groups.clear()
            ids[t, : len(groups)] = groups
            if length % 4:
                groups.append(length // 4)
            if contiguous:
                for group in groups:
                    bits[t, group // 32] |= np.uint32(1 << (group % 32))
            if not groups:
                continue
            idx = (np.array(groups)[:, None] * 4 + np.arange(4)).ravel()
            idx = idx[idx < length]
            scores = q[t].astype(np.float32) @ k[idx].astype(np.float32).T / 32
            prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
            prob /= prob.sum(axis=-1, keepdims=True)
            heads = (prob @ v[idx].astype(np.float32) * 0.75).astype(bfloat16)
            gate = (1 / (1 + np.exp(-g[t].astype(np.float32)))).astype(bfloat16)
            expected[t] = heads * gate

    kwargs = dict(main_slot=slot, k_scale=0.5, v_scale=0.75)
    with pltpu.force_tpu_interpret_mode():
        if contiguous:
            fn = partial(qsa_contiguous_prefill.qsa, start_position=5120, **kwargs)
            lengths = jnp.arange(5121, 6145)
            y = jax.jit(fn)(
                q, g, bits.view(np.int32), lengths, table, pool, o_proj_weight=w
            )
        else:
            fn = partial(qsa_prefill, **kwargs)
            y, cache = jax.jit(fn)(q, g, ids, starts, context, table, pool, w)
            np.testing.assert_array_equal(cache.view(jnp.uint8), pool.view(np.uint8))
    y = np.asarray(y, np.float32)
    np.testing.assert_allclose(
        y[:, :768], expected.reshape(tokens, 768), atol=0.005, rtol=0.02
    )
    np.testing.assert_array_equal(y[:, 768:], 0)
    np.testing.assert_array_equal(y[starts[-1] :], 0)


@pytest.mark.parametrize("bitmap", [False, True])
def test_dense_full_selection_and_one_changed_row(bitmap):
    """Two queries can select different groups from the same KV tile."""
    rng = np.random.default_rng(992)
    rows, history, page = 1024, 4096, 3328
    end = history + rows
    q, gate = (rng.normal(size=(rows, 3, 256)).astype(bfloat16) for _ in range(2))
    table = np.array([[1, 0]], np.int32)
    pool = np.full((2, page, 1, 4, 256), np.nan, float8_e4m3fn)
    # Put distinguishable groups on either side of the physical page boundary.
    ids = np.tile(np.r_[np.arange(509), 831, 832, 959], (rows, 1)).astype(np.int32)
    ids[383, 1] = 7 + 512
    ids[512:768] = np.stack(
        [rng.choice(history // 4, 512, replace=False) for _ in range(256)]
    )
    ids[768:] = -1
    ids[768:, ::2] = np.arange(256)
    ids[-4:] = -1
    ids[-4:, -1] = 5000
    k, v = (rng.normal(size=(end, 256)).astype(float8_e4m3fn) for _ in range(2))
    v[519 * 4 : 520 * 4] = 96
    pos = np.arange(end)
    for side, x in enumerate((k, v)):
        pool[
            table[0, pos // page],
            (2 + side) * (page // 4) + (pos % page) // 4,
            0,
            pos % 4,
        ] = x
    selected = ids
    if bitmap:
        # The compatibility input can include an incomplete tail group.
        # It must not displace any of the 512 selected complete groups.
        bits = np.zeros((rows, end // 128), dtype=np.uint32)
        r, col = np.nonzero((ids >= 0) & (ids < end // 4))
        groups = ids[r, col]
        np.bitwise_or.at(bits, (r, groups // 32), np.uint32(1) << (groups % 32))
        lengths = np.arange(history + 1, end + 1)
        r = np.flatnonzero(lengths % 4)
        tail = lengths[r] // 4
        bits[r, tail // 32] |= (1 << (tail % 32)).astype(np.uint32)
        selected = bits.view(np.int32)

    with pltpu.force_tpu_interpret_mode():
        fn = jax.jit(
            qsa_contiguous_prefill.qsa, static_argnames=("start_position", "main_slot")
        )
        result = fn(
            q,
            gate,
            selected,
            jnp.arange(history + 1, end + 1),
            table,
            pool,
            start_position=history,
            main_slot=1,
            k_scale=0.5,
            v_scale=0.75,
        )
    result = np.asarray(result, np.float32)
    for row in [
        0,
        1,
        2,
        3,
        255,
        256,
        382,
        383,
        384,
        512,
        550,
        767,
        768,
        991,
        1020,
        1021,
        1022,
        1023,
    ]:
        length = history + row + 1
        groups = ids[row]
        groups = groups[(groups >= 0) & (groups < length // 4)]
        indices = np.r_[
            (groups[:, None] * 4 + np.arange(4)).ravel(),
            np.arange(length - length % 4, length),
        ]
        if not indices.size:
            np.testing.assert_array_equal(result[row], 0)
            continue
        score = q[row].astype(np.float32) @ k[indices].astype(np.float32).T / 32
        prob = np.exp(score - score.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        expected = (prob @ v[indices].astype(np.float32) * 0.75).astype(bfloat16)
        expected *= (1 / (1 + np.exp(-gate[row].astype(np.float32)))).astype(bfloat16)
        np.testing.assert_allclose(
            result[row], expected.astype(np.float32), atol=0.005, rtol=0.02
        )


def test_shared_partial_groups():
    # At position 4607 the first visible group is complete and outside
    # the selected prefix. The tail starts in a new 512-token tile.
    # The second request spills into an extra group at the 128-row boundary.
    lengths = np.array([7, 132, 8, 5, 1], np.int32)
    starts = np.r_[np.int32(0), np.cumsum(lengths, dtype=np.int32)]
    ctx = np.array([4607, 5185, 6206, 7708, 8191], np.int32)
    n = int(starts[-1])
    page = 3328
    table = np.arange(len(ctx) * 3, dtype=np.int32).reshape(-1, 3)[::-1].copy()
    pool = np.full((len(ctx) * 3, page, 1, 4, 256), np.nan, float8_e4m3fn)
    ids = np.tile(np.arange(512, dtype=np.int32), (n, 1))
    expected = []
    for r, count in enumerate(lengths):
        pos = np.arange(ctx[r] + count)
        slot = table[r, pos // page]
        row = pos % page // 4
        pool[slot, row, 0, pos % 4] = 0
        v = np.where(pos < 2048, 0, (pos % 4 + 1 + (pos // 128) % 2) * 64).astype(
            float8_e4m3fn
        )
        pool[slot, row + page // 4, 0, pos % 4] = v[:, None]
        for length in ctx[r] + np.arange(1, count + 1):
            tail = length % 4
            expected.append(
                v[length - tail : length].astype(np.float32).sum() / (2048 + tail) * 0.5
            )
    q = jnp.zeros((n, 3, 256), jnp.bfloat16)
    weight = jnp.eye(768, 2560, dtype=jnp.bfloat16)
    with pltpu.force_tpu_interpret_mode():
        out, _ = jax.jit(qsa_prefill)(q, q, ids, starts, ctx, table, pool, weight)
    np.testing.assert_allclose(
        np.asarray(out[:, :768], np.float32),
        np.broadcast_to(np.array(expected)[:, None], (n, 768)),
        atol=0.0006,
    )


def test_dense_mask_partial_groups():
    """Vary the last live lane of a group across packed request boundaries."""
    sizes = np.array([1, 3, 4, 5, 7, 8, 9, 15, 16, 17], np.int32)
    starts = np.r_[np.int32(0), np.cumsum(sizes, dtype=np.int32)]
    ctx = np.full(len(sizes), 4608, np.int32)
    page = 5120
    # Shared physical page. V has one distinguishable word per request row.
    pool = np.zeros((1, page, 1, 4, 256), float8_e4m3fn)
    n = int(starts[-1])
    ids = np.full((n, 512), -1, np.int32)
    ids[:, 0] = np.arange(n)
    v = (1 + np.arange(n) % 15).astype(np.float32)
    pool[0, page // 4 : page // 4 + n, 0, :, :] = v[:, None, None]
    tail = np.concatenate([np.arange(1, num + 1) % 4 for num in sizes])
    # One selected complete group, up to three zero V tails, sigmoid(0).
    expected = 2 * v / (4 + tail)
    table = np.zeros((len(ctx), 1), np.int32)
    q = jnp.zeros((n, 3, 256), jnp.bfloat16)
    weight = jnp.eye(768, 2560, dtype=jnp.bfloat16)
    with pltpu.force_tpu_interpret_mode():
        y, _ = jax.jit(qsa_prefill)(q, q, ids, starts, ctx, table, pool, weight)
    np.testing.assert_allclose(
        np.asarray(y[:, :768], np.float32),
        np.broadcast_to(expected[:, None], (n, 768)),
        rtol=0.005,
    )
