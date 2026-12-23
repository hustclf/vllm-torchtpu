# SPDX-License-Identifier: Apache-2.0
"""TP8 QSA contract and sparse DMA tests on TPU7x."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.layout import Format, Layout
from jax.experimental.pallas import tpu as pltpu
from ml_dtypes import bfloat16, float8_e4m3fn

from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import (
    Weights,
    qsa_contiguous_prefill,
    qsa_layer,
    topk_gather,
)


def _tp8_mesh():
    mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )
    return jax.sharding.use_abstract_mesh(mesh)


@pytest.fixture
def _require_tpu7x():
    if jax.devices()[0].device_kind != "TPU7x":
        pytest.skip("Requires TPU7x")


def _specs(tokens, end):
    def bf(*shape):
        return jax.ShapeDtypeStruct(shape, jnp.bfloat16)

    weights = Weights(
        bf(2560, 1536),
        bf(2560, 256),
        bf(2560, 256),
        bf(2560, 640),
        bf(768, 2560),
        bf(256),
        bf(256),
        bf(128),
        bf(128),
    )
    n = 1
    table = jax.ShapeDtypeStruct((n, (end + 3199) // 3200), jnp.int32)
    return (
        bf(tokens, 2560),
        weights,
        bf(end, 128),
        jax.ShapeDtypeStruct((1024, 3200, 1, 4, 256), jnp.float8_e4m3fn),
        table,
        table,
        jax.ShapeDtypeStruct((n,), jnp.int32),
    )


@pytest.mark.parametrize(
    "tokens,end",
    [
        (1024, 1024),
        (2048, 2048),
        (2048, 3072),
        (2048, 5120),
        (3072, 3072),
        (4096, 4096),
        (6144, 6144),
        (8192, 8192),
        (8192, 32768),
        (1024, 33792),
        (8192, 262144),
    ],
)
@pytest.mark.parametrize("fp8", [False, True])
def test_layer_shapes(tokens, end, fp8):
    specs = _specs(tokens, end)
    args = list(specs)
    scales = (None,) * 5
    if fp8:
        w = args[1]
        args[1] = Weights(
            *(jax.ShapeDtypeStruct(m.shape, jnp.float8_e4m3fn) for m in w[:5]),
            *w[5:],
        )
        scales = tuple(jax.ShapeDtypeStruct((m.shape[1],), jnp.float32) for m in w[:5])
    with _tp8_mesh():
        jaxpr, (pool, y, ids) = jax.make_jaxpr(
            partial(qsa_layer, end_position=end), return_shape=True
        )(*args, scales=scales)
    shapes = {v.aval.shape for eqn in jaxpr.eqns for v in eqn.outvars}
    if tokens > 128:
        # Aligned chunks use the same absolute RoPE slice for KV and Q/G.
        trig = jaxpr.jaxpr.invars[1 + len(args[1])]
        uses = [eqn for eqn in jaxpr.eqns if trig in eqn.invars]
        if end != tokens:
            assert len(uses) == 1 and uses[0].primitive.name == "slice"
            assert uses[0].params["start_indices"] == (end - tokens, 0)
            assert uses[0].params["limit_indices"] == (end, 128)
            trig = uses[0].outvars[0]
            uses = [eqn for eqn in jaxpr.eqns if trig in eqn.invars]
        assert [eqn.primitive.name for eqn in uses] == ["pallas_call", "pallas_call"]
        # The projection must consume the three heads in VMEM.
        assert not any(
            v.aval.shape == (tokens, 768) and v.aval.dtype == jnp.bfloat16
            for eqn in jaxpr.eqns
            for v in eqn.outvars
        )
    if tokens > 128 and end <= 8192:
        # Fresh BF16 uses the 512-row pipeline and forms masks on chip.
        # Prefix hits and FP8 output weights can take bitmaps from TopK.
        if end > 2048 and (fp8 or tokens != end):
            assert (tokens, end // 128) in shapes
            assert (tokens, 512) not in shapes
        else:
            assert (tokens, 512) in shapes
            if end > 2048:
                assert (tokens, end // 128) not in shapes
        if not fp8 and tokens == end:
            assert "qsa_tp8_stream_prefill" in str(jaxpr)
        assert (tokens, 2, 512, 4, 256) not in shapes
    else:
        assert (tokens, 2, 512, 4, 256) in shapes
    assert pool.shape == specs[3].shape and pool.dtype == jnp.float8_e4m3fn
    assert y.shape == (tokens, 2560) and y.dtype == jnp.bfloat16
    assert ids.shape == (tokens, 2051) and ids.dtype == jnp.int32


@pytest.mark.parametrize("history,dense", [(104 * 1024, True), (112 * 1024, False)])
def test_cached_layer_materializes_only_the_selected_representation(history, dense):
    tokens = 8192
    end = history + tokens
    args = list(_specs(tokens, end))
    args[3] = jax.ShapeDtypeStruct((1024, 3328, 1, 4, 256), jnp.float8_e4m3fn)
    args[4] = args[5] = jax.ShapeDtypeStruct((1, pl.cdiv(end, 3328)), jnp.int32)
    with _tp8_mesh():
        graph = jax.make_jaxpr(partial(qsa_layer, end_position=end))(*args)
    shapes = {v.aval.shape for eqn in graph.eqns for v in eqn.outvars}
    assert ((tokens, end // 128) in shapes) == dense
    assert ((tokens, 2, 512, 4, 256) in shapes) != dense


@pytest.mark.parametrize("index", [False, True])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_kv_rotary_shifts_match_reference(index, dtype):
    """The indexer has a different product rounding rule from main K."""
    from vllm_torchtpu.kernels.qwen4_exp import qsa
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.qg_prefill import rotate_query

    rng = np.random.default_rng(217)
    x = jnp.asarray(rng.normal(size=(128, 128 if index else 256)), jnp.bfloat16)
    trig = jnp.asarray(rng.normal(size=(128, 128)), jnp.bfloat16)

    def kernel(xr, cs, out):
        out[...] = rotate_query(xr[...], cs[...].astype(dtype), index=index)

    with pltpu.force_tpu_interpret_mode():
        y = pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype))(
            x, trig
        )
    reference = qsa.index_rope if index else qsa.main_rope
    np.testing.assert_array_equal(y, reference(x, jnp.arange(len(x)), trig, 64))


@pytest.mark.parametrize("rows", [4, 2048])
def test_paged_prefill_masks_uncommitted_tail(rows):
    """All 0..3 tail lengths must ignore NaNs in the uncommitted slots."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import qsa_paged_prefill

    # A large tail value keeps a single row visible after BF16 rounding,
    # even when all 512 selected groups are full and the mask is omitted.
    tail_value = 64 if rows == 2048 else 3
    raw = np.full((4, 2, 4, 256), np.nan, float8_e4m3fn)
    for n in range(4):
        raw[n, 0, :n, :] = 0
        raw[n, 1, :n, :] = tail_value

    def kernel(tails, out):
        q = jnp.zeros((3, 256), jnp.bfloat16)
        k = jnp.zeros((2048, 256), jnp.bfloat16)
        v = jnp.where(jnp.arange(2048)[:, None] < rows, jnp.ones_like(k), 0)
        valid = None if rows == 2048 else jnp.arange(2048) < rows
        for n in range(4):
            out[n] = qsa_paged_prefill._attend(
                q, q, k, v, valid, tails[n].astype(jnp.bfloat16), n, 1.0, 1.0
            )

    with pltpu.force_tpu_interpret_mode():
        result = pl.pallas_call(
            kernel, out_shape=jax.ShapeDtypeStruct((4, 3, 256), jnp.bfloat16)
        )(raw)
    for n in range(4):
        expected = bfloat16((rows + tail_value * n) / (rows + n) * 0.5)
        np.testing.assert_array_equal(result[n], expected)


@pytest.mark.usefixtures("_require_tpu7x")
def test_qg_offset_across_dense_tiles():
    """Splitting a masked chunk at 4K must retain the right Q/G rows for each head."""
    rng = np.random.default_rng(142)
    q, g = (
        jnp.asarray(rng.normal(size=(2048, 3, 256)), jnp.bfloat16) for _ in range(2)
    )
    ids = jnp.broadcast_to(jnp.arange(512, dtype=jnp.int32), (2048, 512))
    lengths = jnp.arange(3073, 5121, dtype=jnp.int32)
    table = jnp.array([[0]], dtype=jnp.int32)
    cache = jnp.asarray(rng.normal(size=(1, 5120, 1, 4, 256)), jnp.float8_e4m3fn)
    attend = jax.jit(qsa_contiguous_prefill.qsa, static_argnames=("start_position",))
    together = attend(q, g, ids, lengths, table, cache, start_position=3072)
    groups = np.arange(1280)
    selected = (groups < 512) | (
        (groups == np.asarray(lengths)[:, None] // 4)
        & (np.asarray(lengths)[:, None] % 4 != 0)
    )
    mask = np.packbits(selected, axis=1, bitorder="little").view(np.int32)
    masked = attend(q, g, mask, lengths, table, cache, start_position=3072)
    np.testing.assert_array_equal(masked, together)
    tail = attend(
        q[1024:],
        g[1024:],
        ids[1024:],
        lengths[1024:],
        table,
        cache,
        start_position=4096,
    )
    np.testing.assert_array_equal(together[1024:], tail)
    weight = jnp.asarray(rng.normal(0, 0.03, (768, 2560)), jnp.bfloat16)
    projected = attend(
        q, g, ids, lengths, table, cache, start_position=3072, o_proj_weight=weight
    )
    np.testing.assert_allclose(
        np.asarray(projected, np.float32),
        np.asarray(together.reshape(2048, 768) @ weight, np.float32),
        rtol=0.01,
        atol=0.001,
    )


def test_tp8_prefill_rejects_full_head_inputs():
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.projection import (
        project_output,
    )
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.qg_prefill import qg_prefill

    x, w, trig, cache, table, _, _ = _specs(8192, 8192)
    full = jax.ShapeDtypeStruct((8192, 24, 256), jnp.bfloat16)
    ids = jax.ShapeDtypeStruct((8192, 512), jnp.int32)
    lengths = jax.ShapeDtypeStruct((8192,), jnp.int32)
    global_qg = jax.ShapeDtypeStruct((2560, 12288), jnp.bfloat16)
    with pytest.raises(ValueError, match="TP8"):
        qg_prefill(x, global_qg, w.nq, lengths, trig)
    with pytest.raises(ValueError, match="TP8"):
        qsa_contiguous_prefill.qsa(full, full, ids, lengths, table, cache)
    with pytest.raises(ValueError, match="TP8"):
        project_output(full, w.output, None)


@pytest.mark.parametrize(
    "tokens,sliced_prefill,indexed_prefill",
    [(t, False, False) for t in (4, 32, 128, 257, 513, 8193, 33280)]
    + [(t, True, False) for t in (512, 1024, 1536, 2048, 3072)]
    + [(t, True, True) for t in (3584, 4096, 6144, 8192, 8704, 14336, 32768)],
)
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("indexed", [False, True])
def test_query_gate_dispatch(tokens, sliced_prefill, indexed_prefill, fp8, indexed):
    """Trace both preselected RoPE rows and a packed request's positions."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.qg_proj import query_gate

    x, weights, trig, *_ = _specs(tokens, max(32768, tokens) if indexed else tokens)
    weight, scale = weights.qg, None
    if fp8:
        weight = jax.ShapeDtypeStruct(weight.shape, jnp.float8_e4m3fn)
        scale = jax.ShapeDtypeStruct((1536,), jnp.float32)
    positions = jax.ShapeDtypeStruct((tokens,), jnp.int32) if indexed else None
    with _tp8_mesh():
        graph, out = jax.make_jaxpr(query_gate, return_shape=True)(
            x, weight, weights.nq, positions, trig, scale=scale
        )
    assert tuple(out) == (jax.ShapeDtypeStruct((tokens, 3, 256), jnp.bfloat16),) * 2
    (call,) = [e for e in graph.eqns if e.primitive.name == "pallas_call"]
    # Only the prefill kernel owns the tile loop and streams both outputs.
    prefill = indexed_prefill if indexed else sliced_prefill
    assert (call.params["grid_mapping"].grid == ()) == prefill
    ops = {e.primitive.name for e in call.params["jaxpr"].eqns}
    assert ("matmul_acc_lhs" in ops) == prefill


@pytest.mark.usefixtures("_require_tpu7x")
@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("tokens", [512, 1024, 1536, 6144, 8192])
def test_tp8_prefill_pipeline_matches_resident(tokens, fp8):
    """Cover the first and last DMA slots and all intervening buffer reuse."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.qg_proj import (
        _resident_projection,
        query_gate,
    )

    rng = np.random.default_rng(143)

    def bf(*shape):
        return jnp.asarray(rng.normal(size=shape), jnp.bfloat16)

    x, weight = bf(tokens, 2560), bf(2560, 1536)
    scale = None
    if fp8:
        scale = jnp.max(jnp.abs(weight.astype(jnp.float32)), axis=0) / 448
        weight = (weight.astype(jnp.float32) / scale).astype(jnp.float8_e4m3fn)
    norm, trig = bf(256), bf(32768, 128)
    # Mixed rows with a prefix hit, repeated positions and request resets.
    positions = jnp.arange(tokens, dtype=jnp.int32) % 257
    positions = positions.at[:128].add(24576)
    run = jax.jit(query_gate)
    q, gate = run(x, weight, norm, positions, trig, scale=scale)
    sliced = run(x, weight, norm, None, trig[positions], scale=scale)
    np.testing.assert_array_equal(sliced[0], q)
    np.testing.assert_array_equal(sliced[1], gate)
    for start in range(0, tokens, 4096):
        rows = slice(start, start + 4096)
        ref_q, ref_gate = jax.jit(_resident_projection)(
            x[rows], weight, norm, trig[positions[rows]], scale=scale
        )
        np.testing.assert_array_equal(q[rows], ref_q)
        np.testing.assert_array_equal(gate[rows], ref_gate)


def test_reject_misaligned_context():
    with pytest.raises(ValueError, match="aligned"):
        qsa_layer(*_specs(2048, 4096), end_position=4095)


def test_reject_wrong_number_of_pages():
    with pytest.raises(ValueError, match="page tables"):
        args = list(_specs(8192, 8192))
        args[4] = jax.ShapeDtypeStruct((1, 2), jnp.int32)
        qsa_layer(*args, end_position=8192)


@pytest.mark.usefixtures("_require_tpu7x")
@pytest.mark.parametrize(
    "indices_only,capacity,return_mask",
    [
        (False, 1024, False),
        (True, 1024, False),
        (True, 65536, False),
        (True, 1024, True),
        (True, 2048, True),
        (True, 4096, True),
        (True, 28672, True),
    ],
)
@pytest.mark.parametrize("slot", [0, 1])
def test_topk_padding_after_full_rows(indices_only, capacity, return_mask, slot):
    """Every TEC reuses its ring for full, partial and empty transfers."""
    rng = np.random.default_rng(60)
    n = 128
    lengths = np.resize(
        np.array(
            [4096, 4095, 2049, 2048, 2047, 140, 131, 128, 125, 41, 3, 2, 1], np.int32
        ),
        n,
    )
    lengths[:32] = capacity * 4
    counts = lengths // 4
    pool = rng.normal(size=(3, 3200, 1, 4, 256)).astype(float8_e4m3fn)
    scores = rng.integers(-20, 21, (n, capacity)).astype(np.float32)
    if indices_only:
        # Mix whole cutoff buckets with split ties. Force both underflow
        # and overflow of the sample-based candidate list on long rows.
        scores[:32] = rng.standard_normal((32, capacity), dtype=np.float32)
        scores[:32:4] = 1
        scores[1:32:4, :512] += 100
        scores[2:32:4, :512] -= 100
        scores[np.arange(capacity) >= counts[:, None]] = np.inf
    table = np.tile(np.array([1, 2], np.int32), (n, 1))
    fmt = Format(
        Layout((0, 1), tiling=()), jax.sharding.SingleDeviceSharding(jax.devices()[0])
    )
    table = jax.device_put(table, fmt)
    fn = jax.jit(
        partial(
            topk_gather,
            indices_only=indices_only,
            main_slot=slot,
            debug_checks=True,
            return_mask=return_mask,
        )
    )
    out, ids = map(
        np.asarray,
        fn(
            scores.view(np.int32),
            counts,
            pool,
            np.arange(n + 1, dtype=np.int32),
            lengths - 1,
            table,
        ),
    )
    for i, c in enumerate(counts):
        idx = np.sort(np.argsort(-scores[i, :c], kind="stable")[:512])
        k = len(idx)
        expected = np.concatenate(
            [(idx[:, None] * 4 + np.arange(4)).flatten(), np.arange(4 * c, lengths[i])]
        )
        np.testing.assert_array_equal(
            ids[i], np.pad(expected, (0, 2051 - len(expected)), constant_values=-1)
        )
        if return_mask:
            bits = np.zeros(capacity, np.uint8)
            bits[idx] = 1
            if lengths[i] % 4:
                bits[c] = 1
            np.testing.assert_array_equal(
                out[i], np.packbits(bits, bitorder="little").view(np.int32)
            )
            continue
        if indices_only:
            np.testing.assert_array_equal(out[i, :k], idx)
            np.testing.assert_array_equal(out[i, k:], scores.shape[1])
            continue
        groups = (
            pool[1:]
            .reshape(2, 2, 2, 800, 4, 256)[:, slot]
            .transpose(0, 2, 1, 3, 4)
            .reshape(-1, 2, 4, 256)
        )
        expected_kv = groups[idx].transpose(1, 0, 2, 3)
        np.testing.assert_array_equal(
            out[i, :, :k].view(np.uint8), expected_kv.view(np.uint8)
        )
        np.testing.assert_array_equal(out[i, :, k:], 0)


@pytest.mark.parametrize("end", [32768, 65536])
def test_topk_runtime_prefill_schedules_both_producers(end):
    # With a dynamic prefix, the long branch uses resident score rows.
    # Both arms must keep Q/G inside the branch until the SC/TC join.
    with _tp8_mesh():
        graph = jax.make_jaxpr(partial(qsa_layer, end_position=end))(
            *_specs(8192, end), start_position=jnp.int32(24576)
        )
    branches = [
        eqn.params["branches"]
        for eqn in graph.eqns
        if eqn.primitive.name == "cond"
        and any(
            getattr(v.aval, "shape", None) == (8192, 2, 512, 4, 256)
            for v in eqn.outvars
        )
    ]
    ((short, full),) = branches
    for arm, kernel in (
        (short, "sc_stream_radix_topk_gather"),
        (full, "sc_resident_topk_gather"),
    ):
        calls = {eqn.params.get("name"): eqn for eqn in arm.eqns}
        assert calls[kernel].invars[0].aval.shape == (8192, end // 4)
        assert "qsa_tp8_qg" in calls


@pytest.mark.usefixtures("_require_tpu7x")
@pytest.mark.parametrize("past", [2048, 32672])
def test_topk_full_prefill(past):
    """Three rows per TEC, including ties, bad estimates and all tail sizes."""
    rng = np.random.default_rng(206)
    t, capacity, page = 96, 8192, 3328
    lengths = past + np.arange(1, t + 1, dtype=np.int32)
    counts = lengths // 4
    scores = rng.standard_normal((t, capacity), dtype=np.float32)
    scores[::4] = 1
    scores[1::4, :256] += 100
    scores[2::4, :256] -= 100
    scores[np.arange(capacity) >= counts[:, None]] = np.inf
    table = rng.permutation(np.arange(1, 11, dtype=np.int32))[None, :]
    pool = rng.integers(0, 256, (11, page, 1, 4, 256), dtype=np.uint8).view(
        float8_e4m3fn
    )
    fmt = Format(
        Layout((0, 1), tiling=()), jax.sharding.SingleDeviceSharding(jax.devices()[0])
    )
    fn = jax.jit(partial(topk_gather, all_full=True, main_slot=1, debug_checks=True))
    out, ids = map(
        np.asarray,
        fn(
            scores.view(np.int32),
            counts,
            pool,
            np.array([0, t], np.int32),
            np.array([past], np.int32),
            jax.device_put(table, fmt),
        ),
    )
    for i, n in enumerate(counts):
        groups = np.sort(np.argsort(-scores[i, :n], kind="stable")[:512])
        expected = np.full(2051, -1, np.int32)
        expected[:2048] = (groups[:, None] * 4 + np.arange(4)).ravel()
        expected[2048 : 2048 + lengths[i] % 4] = np.arange(4 * n, lengths[i])
        np.testing.assert_array_equal(ids[i], expected)
        pages, offsets = np.divmod(groups, page // 4)
        for component in range(2):
            rows = offsets + (2 + component) * (page // 4)
            kv = pool[table[0, pages], rows, 0]
            np.testing.assert_array_equal(
                out[i, component].view(np.uint8), kv.view(np.uint8)
            )


def test_reject_replicated_projection_and_wrong_fp8_scale():
    args = list(_specs(1024, 4096))
    w = args[1]
    args[1] = w._replace(qg=jax.ShapeDtypeStruct((2560, 12288), jnp.bfloat16))
    with pytest.raises(ValueError, match="TP8 weights"):
        qsa_layer(*args, end_position=4096)
    args[1] = w._replace(qg=jax.ShapeDtypeStruct((2560, 1536), jnp.float8_e4m3fn))
    with pytest.raises(ValueError, match="per-column"):
        qsa_layer(*args, end_position=4096)


@pytest.mark.parametrize(
    "tokens,fp8", [(4, False), (4, True), (257, False), (257, True)]
)
def test_three_qg_pairs(tokens, fp8):
    from vllm_torchtpu.kernels.qwen4_exp import qsa
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.qg_proj import query_gate

    rng = np.random.default_rng(19)
    x = jnp.asarray(rng.normal(size=(tokens, 2560)), jnp.bfloat16)
    w = jnp.asarray(
        rng.normal(size=(2560, 1536)), jnp.float8_e4m3fn if fp8 else jnp.bfloat16
    )
    scales = jnp.linspace(0.001, 0.02, 1536) if fp8 else None
    norm = jnp.asarray(rng.normal(size=256), jnp.bfloat16)
    trig = jnp.asarray(rng.normal(size=(10, 128)), jnp.bfloat16)
    # Include a partial final tile and non-monotonic positions across requests.
    pos = (jnp.arange(tokens, dtype=jnp.int32) * 7 + 6) % len(trig)
    with jax.default_device(jax.devices("cpu")[0]), pltpu.force_tpu_interpret_mode():
        q, g = query_gate(x, w, norm, pos, trig, scale=scales)
        sliced = query_gate(x, w, norm, None, trig[pos], scale=scales)
    np.testing.assert_array_equal(sliced[0], q)
    np.testing.assert_array_equal(sliced[1], g)
    ref = jnp.dot(x.astype(jnp.float32), w.astype(jnp.float32))
    if fp8:
        ref = ref * scales
    ref = ref.astype(jnp.bfloat16).reshape(tokens, 3, 2, 256)
    expected = qsa.main_rope(qsa.gemma_norm(ref[:, :, 0], norm, 1e-6), pos, trig, 64)
    np.testing.assert_allclose(
        np.asarray(q, "f"), np.asarray(expected, "f"), rtol=0.01, atol=0.02
    )
    np.testing.assert_allclose(
        np.asarray(g, "f"), np.asarray(ref[:, :, 1], "f"), rtol=0.01, atol=0.01
    )


@pytest.mark.parametrize(
    "tokens,width", [(4, 256), (4, 640), (4, 2560), (513, 640), (512, 2560)]
)
def test_fp8_projection_scales_the_accumulator(tokens, width):
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.projection import project

    rng = np.random.default_rng(3)
    x = rng.normal(size=(tokens, 256)).astype(bfloat16)
    w = rng.normal(size=(256, width)).astype(float8_e4m3fn)
    scales = np.linspace(0.0001, 0.2, width, dtype=np.float32)
    out = project(jnp.asarray(x), jnp.asarray(w), jnp.asarray(scales), interpret=True)
    ref = (np.asarray(x, "f") @ np.asarray(w, "f")) * scales
    assert out.shape == (tokens, width) and out.dtype == jnp.bfloat16
    np.testing.assert_allclose(np.asarray(out, "f"), ref, rtol=0.005, atol=0.0001)
    with pytest.raises(ValueError, match="column scales"):
        project(jnp.asarray(x), jnp.asarray(w), None)


@pytest.mark.usefixtures("_require_tpu7x")
@pytest.mark.parametrize("slot", [0, 1])
def test_native_paged_and_packed_paths_match(slot):
    """Rollback, partial groups, unallocated rows and a poisoned sibling."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import attention

    rng = np.random.default_rng(704)
    lengths = np.array([0, 1, 2, 3, 4, 509, 513, 2048, 2049, 2575], np.int32)
    tokens = len(lengths)
    # Each test row addresses its own virtual sequence in reversed page order.
    main = np.tile(np.arange(5, -1, -1, dtype=np.int32), (tokens, 1))
    pages = rng.normal(size=(6, 512, 1, 4, 256)).astype(float8_e4m3fn)
    groups = pages.reshape(6, 2, 2, 128, 4, 256)
    groups[:, 1 - slot] = np.nan
    data = groups[::-1, slot].transpose(0, 2, 1, 3, 4).reshape(-1, 2, 4, 256)
    ids = np.full((tokens, 512), -1, np.int32)
    tile = np.zeros((tokens, 2, 512, 4, 256), float8_e4m3fn)
    for i, n in enumerate(lengths // 4):
        idx = np.sort(rng.choice(n, min(n, 512), replace=False))
        ids[i, : len(idx)] = idx
        tile[i, :, : len(idx)] = data[idx].transpose(1, 0, 2, 3)
    q, g = rng.normal(size=(2, tokens, 3, 256)).astype(bfloat16)
    fn = jax.jit(partial(attention.qsa, main_slot=slot, k_scale=0.75, v_scale=1.25))
    streamed = np.asarray(fn(q, g, ids, lengths, main, pages), "f")
    gathered = np.asarray(fn(q, g, tile, lengths, main, pages), "f")
    assert np.isfinite(streamed).all() and np.isfinite(gathered).all()
    np.testing.assert_array_equal(streamed[0], 0.0)
    np.testing.assert_allclose(streamed, gathered, rtol=0.02, atol=0.003)


def test_tp8_output_matches_global_projection():
    """Each rank computes three gated heads using its own group's KV head."""
    rng = np.random.default_rng(91)
    q, g = rng.normal(size=(2, 4, 24, 256)).astype("f")
    k, v = rng.normal(size=(2, 2, 17, 256)).astype("f")
    w = rng.normal(0, 0.01, (6144, 2560)).astype("f")

    def attend(query, gate, keys, values):
        z = np.einsum("thd,hsd->ths", query, keys) / 16
        e = np.exp(z - z.max(-1, keepdims=True))
        y = np.einsum("ths,hsd->thd", e / e.sum(-1, keepdims=True), values)
        return (y / (1 + np.exp(-gate))).reshape(len(query), -1)

    ref = attend(q, g, np.repeat(k, 12, 0), np.repeat(v, 12, 0)) @ w
    partials = []
    for rank in range(8):
        part = slice(rank * 3, (rank + 1) * 3)
        shared = slice(rank // 4, rank // 4 + 1)
        y = attend(q[:, part], g[:, part], k[shared], v[shared])
        partials.append(y @ w[rank * 768 : (rank + 1) * 768])
    np.testing.assert_allclose(sum(partials), ref, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize(
    "tokens,fp8,uses_mxu",
    [(8192, False, True), (4096, False, False), (8192, True, False)],
)
def test_kv_prefill_pipeline_dispatch(tokens, fp8, uses_mxu):
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.kv_prefill import (
        kv_proj_indexer_prefill,
    )

    x, weights, rope, pool, main, comp, ring = _specs(tokens, tokens)
    scales = (None,) * 3
    w = weights.kv
    if fp8:
        scales = tuple(jax.ShapeDtypeStruct((a.shape[1],), jnp.float32) for a in w[:3])
        w = (*(jax.ShapeDtypeStruct(a.shape, jnp.float8_e4m3fn) for a in w[:3]), *w[3:])
    mesh = jax.sharding.AbstractMesh(
        (1,),
        ("x",),
        axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=jax.sharding.AbstractDevice("TPU7x", 1, "tpu"),
    )
    fn = partial(
        kv_proj_indexer_prefill,
        capacity=tokens // 4,
        main_slot=1,
        compressed_slot=7,
    )
    with jax.sharding.use_abstract_mesh(mesh):
        graph, (_, scores, counts) = jax.make_jaxpr(fn, return_shape=True)(
            x, *w, rope, pool, main, comp, ring, scales=scales
        )
    calls = [e for e in graph.eqns if e.primitive.name == "pallas_call"]
    assert len(calls) == 1
    body = str(calls[0].params["jaxpr"])
    assert "dma_start" in body
    assert ("matmul_acc_lhs" in body) == uses_mxu
    assert ("dot_general" in body) != uses_mxu
    assert scores.shape == (tokens, tokens // 4) and counts.shape == (tokens,)


@pytest.mark.tpu_test
@pytest.mark.usefixtures("_require_tpu7x")
@pytest.mark.parametrize(
    "history,page,slot",
    [(0, 3328, -1), (0, 3328, 1), (1024, 3200, 1), (24576, 3328, 0)],
)
def test_kv_prefill_pipeline_matches_two_chunks(history, page, slot):
    """Use the existing 4K path as an independent check on the 8K pipeline."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.kv_prefill import (
        kv_proj_indexer_prefill,
    )

    rng = np.random.default_rng(842)

    def bf(*shape):
        return jnp.asarray(rng.normal(0, 0.1, shape).astype(bfloat16))

    end = history + 8192
    pages = pl.cdiv(end, page)
    ids = rng.permutation(np.arange(2 * pages + 1, dtype=np.int32))
    main, comp = (jnp.asarray(v[None, :]) for v in np.split(ids[:-1], 2))
    ring = jnp.asarray(ids[-1:])
    native = np.zeros((len(ids), page, 1, 4, 256), float8_e4m3fn)
    native[ids[:pages]] = 1
    if history:
        # Seed the owned slot with nonzero keys on permuted physical pages.
        keys = rng.normal(size=(pages, page // 8, 2, 256)).astype(bfloat16)
        keys[..., 128:] = 0
        packed = keys.view(np.uint8).reshape(pages, page // 8, 2, 256, 2)
        native.view(np.uint8)[ids[pages:-1], 7 * (page // 8) :, 0] = packed.swapaxes(
            -1, -2
        ).reshape(pages, page // 8, 4, 256)
    pool = jnp.asarray(native)
    x, rope = bf(8192, 2560), bf(8192, 128)
    # Repeat the K column to isolate the schedule from the different RMS
    # reduction orders used by the fresh and cached reference chunks.
    wk = jnp.broadcast_to(bf(2560, 1), (2560, 256))
    weights = (wk, bf(2560, 256), bf(2560, 640), bf(256), bf(128), bf(128))
    run = jax.jit(
        partial(
            kv_proj_indexer_prefill,
            main_slot=slot,
            compressed_slot=7,
            k_scale=0.25,
            v_scale=0.5,
        ),
        static_argnames=("capacity",),
    )
    actual, scores, counts = run(
        x, *weights, rope, pool, main, comp, ring, capacity=end // 4
    )
    expected = pool
    for i in (0, 4096):
        rows = slice(i, i + 4096)
        width = (history + i + 4096) // 4
        used = pl.cdiv(4 * width, page)
        expected, ref, _ = run(
            x[rows],
            *weights,
            rope[rows],
            expected,
            main[:, :used],
            comp[:, :used],
            ring,
            capacity=width,
        )
        np.testing.assert_array_equal(scores[rows, :width], ref)
        if width < end // 4:
            assert bool(jnp.all(scores[rows, width:].view(jnp.float32) == -jnp.inf))
    np.testing.assert_array_equal(counts, np.arange(history + 1, end + 1) // 4)
    np.testing.assert_array_equal(actual.view(jnp.uint8), expected.view(jnp.uint8))


@pytest.mark.parametrize(
    "tokens,starts,context,route",
    [
        (4096, [0, 3, 4090], [3, 8192], "packed"),
        (6144, [0, 2048, 6144], [1024, 8192], "packed"),
        (8192, [0, 4096, 8192], [0, 0], "packed"),
        (8192, [0, 4, 1001, 1001, 8190], [3, 129, 0, 5], "packed"),
        (8192, [0, 8192, 8192], [24576, 0], "dense"),
        (8192, [0, 8192], [8192], "dense"),
        (8192, [0, 8192], [8320], "aligned"),
        (8192, [0, 8192], [104 * 1024], "dense"),
        (8192, [0, 8192], [112 * 1024], "aligned"),
        (1024, [0, 512, 1024], [0, 0], "packed"),
        (8192, [0, 8192], [253952], "aligned"),
        (5120, [0, 5120], [32896], "aligned"),
        (1024, [0, 1024], [261120], "aligned"),
        (7168, [0, 7168], [0], "aligned"),
        (8192, [0, 8191], [253953], "packed"),
        (4096, [0, 4096], [3201], "packed"),
        (769, [0, 1, 102, 102, 769], [77, 200001, 0, 261477], "packed"),
    ],
)
def test_tp8_serving_prefill_route(monkeypatch, tokens, starts, context, route):
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import kv_prefill, serving

    class Routed(Exception):
        pass

    def aligned(*args, **kwargs):
        if context[0]:
            assert int(kwargs["start_position"]) == context[0]
            if kwargs["stream_dense"]:
                assert kwargs["end_position"] == 112 * 1024
                raise Routed("dense")
            assert kwargs["end_position"] == 262144
        else:
            assert kwargs["start_position"] is None
        raise Routed("aligned")

    def writer(x, w, positions, trig, cache, offsets, ctx, ring, main, comp, **kw):
        np.testing.assert_array_equal(offsets, starts)
        np.testing.assert_array_equal(ctx, context)
        np.testing.assert_array_equal(positions, pos)
        np.testing.assert_array_equal(main, table.reshape(len(context), -1))
        np.testing.assert_array_equal(comp, main + 32)
        np.testing.assert_array_equal(ring, jnp.arange(len(context)))
        assert kw["main_slot"] == 1 and kw["compressed_slot"] == 7
        raise Routed("packed")

    monkeypatch.setattr(serving, "qsa_layer", aligned)
    monkeypatch.setattr(kv_prefill, "project_and_write", writer)
    x, weights, trig, pool, *_ = _specs(tokens, 262144)
    pool = jax.ShapeDtypeStruct((1024, 3328, 1, 4, 256), pool.dtype)
    lengths = np.diff(starts)
    pos = np.concatenate(
        [np.arange(n) + c for n, c in zip(lengths, context, strict=True)]
    )
    pos = jnp.asarray(np.pad(pos, (0, tokens - len(pos))), jnp.int32)
    table = jnp.arange(len(context) * 82, dtype=jnp.int32)
    with jax.disable_jit(), pytest.raises(Routed, match=route):
        serving.tp8_qsa_step(
            jnp.zeros(x.shape, x.dtype),
            *weights,
            pos,
            trig,
            pool,
            jnp.array(starts),
            jnp.array(context),
            jnp.arange(len(context)),
            table,
            table + 32,
            compress_ratio=4,
            token_topk=2048,
            norm_eps=1e-6,
            rotary_dim=64,
            max_query_len=4,
            main_slot=1,
            compressed_slot=7,
        )


@pytest.mark.parametrize(
    "tokens,starts,context,expected_route",
    [
        (8192, [0, 8192], [0], "aligned"),
        (8192, [0, 8192], [24576], "dense"),
        (8192, [0, 8192], [112 * 1024], "packed"),
        (4096, [0, 4096], [24576], "packed"),
    ],
)
def test_tp8_serving_large_pool_avoids_1kib_direct_paged(
    monkeypatch, tokens, starts, context, expected_route
):
    """Above 16 GiB pool, non-dense cached chunks route to packed qsa_prefill."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import kv_prefill, serving

    class Routed(Exception):
        pass

    def aligned(*args, **kwargs):
        raise Routed("dense" if kwargs["stream_dense"] else "aligned")

    def writer(*args, **kwargs):
        raise Routed("packed")

    monkeypatch.setattr(serving, "qsa_layer", aligned)
    monkeypatch.setattr(kv_prefill, "project_and_write", writer)
    x, weights, trig, pool, *_ = _specs(tokens, 262144)
    big_pool = jax.ShapeDtypeStruct((117438, 512, 1, 4, 256), pool.dtype)
    pos = jnp.arange(tokens, dtype=jnp.int32) + context[0]
    table = jnp.arange(len(context) * 515, dtype=jnp.int32)
    with jax.disable_jit(), pytest.raises(Routed, match=expected_route):
        serving.tp8_qsa_step(
            jnp.zeros(x.shape, x.dtype),
            *weights,
            pos,
            trig,
            big_pool,
            jnp.array(starts, jnp.int32),
            jnp.array(context, jnp.int32),
            jnp.arange(len(context), dtype=jnp.int32),
            table,
            table,
        )


@pytest.mark.tpu_test
@pytest.mark.usefixtures("_require_tpu7x")
def test_tp8_packed_prefill_cache_preserves_sibling():
    """Cover short and long requests, idle rows, prefix hits and padding."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import kv_prefill

    rng = np.random.default_rng(359)

    def bf(*shape):
        return jnp.asarray(rng.normal(0, 0.1, shape).astype(bfloat16))

    tokens, page = 8192, 3328
    starts = np.array([0, 4, 4093, 4093, 8185], np.int32)
    ctx = np.array([3, 129, 0, 5], np.int32)
    positions = np.zeros(tokens, np.int32)
    lengths = np.zeros_like(positions)
    for i, n in enumerate(np.diff(starts)):
        span = slice(starts[i], starts[i + 1])
        lengths[span] = ctx[i] + np.arange(n) + 1
        # RoPE positions need not equal the logical cache offsets.
        positions[span] = lengths[span] + 17
    ids = rng.permutation(np.arange(1, 21, dtype=np.int32))
    main, comp = np.split(ids[:-4].reshape(8, 2), 2)
    native = np.zeros((21, page, 1, 4, 256), float8_e4m3fn)
    native[main] = 1
    native[comp] = 2
    native[ids[-4:], :2].view(np.uint8).fill(61)
    weights = (bf(2560, 256), bf(2560, 256), bf(2560, 640), bf(256), bf(128), bf(128))
    args = (
        bf(tokens, 2560),
        weights,
        jnp.asarray(positions),
        bf(8192, 128),
        jnp.asarray(native),
        jnp.asarray(starts),
        jnp.asarray(ctx),
        jnp.asarray(ids[-4:]),
        jnp.asarray(main),
        jnp.asarray(comp),
    )
    write = jax.jit(
        partial(
            kv_prefill.project_and_write,
            main_slot=1,
            compressed_slot=7,
            max_query_len=4,
            k_scale=0.25,
            v_scale=0.5,
        ),
    )
    actual = write(*args)
    np.testing.assert_array_equal(actual[-1], lengths)
    sibling = (main, slice(None, page // 2))
    np.testing.assert_array_equal(np.asarray(actual[0])[sibling], native[sibling])


@pytest.mark.parametrize("slot", [-1, 0, 1])
def test_tp8_main_planes(slot):
    """A full 128-token tile lands in adjacent K and V planes of one layer."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.cache import write_tokens

    rng = np.random.default_rng(317)
    kv = rng.integers(-16, 16, (2, 128, 1, 256)).astype(bfloat16)
    raw = rng.integers(0, 256, (1, 128, 1, 4, 256), dtype=np.uint8)
    expected = raw.copy()
    fields = kv.astype(float8_e4m3fn).view(np.uint8).reshape(2, 32, 4, 256)
    expected.reshape(2, 2, 32, 4, 256)[max(0, slot)] = fields
    with pltpu.force_tpu_interpret_mode():
        actual = write_tokens(
            jnp.asarray(raw.view(float8_e4m3fn)),
            jnp.asarray(kv[0]) * 0.25,
            jnp.asarray(kv[1]) * 0.5,
            jnp.zeros(128, jnp.int32),
            jnp.arange(128),
            slot,
            0.25,
            0.5,
            requests=1,
        )
    np.testing.assert_array_equal(actual.view(jnp.uint8), expected)


@pytest.mark.parametrize("slot", [0, 1])
def test_tp8_grouped_rollback_and_page_boundary(slot):
    """A retry can overwrite just part of a group and cross a physical page."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.cache import write_tokens

    rng = np.random.default_rng(784)
    initial = rng.integers(0, 256, (4, 128, 1, 4, 256), dtype=np.uint8)
    expected = initial.copy()
    pool = jnp.asarray(initial.view(float8_e4m3fn))
    for pos in (125, 126):
        logical = np.array([pos, pos + 1, pos + 2, pos + 3, 0], np.int32)
        page = np.where(logical < 128, 3, 1)
        page[-1] = len(pool)
        rows = rng.normal(size=(5, 2, 256)).astype(bfloat16)
        for i, t in enumerate(logical[:4]):
            base = 64 * slot + (t % 128) // 4
            expected[page[i], [base, base + 32], 0, t % 4] = (
                rows[i].astype(float8_e4m3fn).view(np.uint8)
            )
        with pltpu.force_tpu_interpret_mode():
            pool = write_tokens(
                pool,
                rows[:, :1],
                rows[:, 1:],
                jnp.asarray(page),
                jnp.asarray(logical),
                slot,
                1.0,
                1.0,
                requests=1,
            )
        np.testing.assert_array_equal(pool.view(jnp.uint8), expected)


def test_tp8_plane_write_and_causal_read():
    """Use a 3328-token serving page and leave token 11 unwritten (NaN)."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import attention, cache

    rng = np.random.default_rng(318)
    k, v = rng.integers(-2, 3, (2, 11, 1, 256)).astype(bfloat16)
    q = rng.normal(size=(1, 3, 256)).astype(bfloat16)
    lengths = jnp.array([11], jnp.int32)
    table = jnp.zeros((1, 1), jnp.int32)
    ids = jnp.arange(512, dtype=jnp.int32)[None, :]
    pool = jnp.full((1, 3328, 1, 4, 256), jnp.nan, jnp.float8_e4m3fn)
    with pltpu.force_tpu_interpret_mode():
        pool = cache.write_tokens(
            pool,
            k,
            v,
            jnp.zeros(11, jnp.int32),
            jnp.arange(11),
            -1,
            1.0,
            1.0,
            requests=1,
        )
        got = attention.qsa(q, jnp.zeros_like(q), ids, lengths, table, pool)
    np.testing.assert_array_equal(pool[0, 2, 0, 2].astype(jnp.bfloat16), k[10, 0])
    np.testing.assert_array_equal(pool[0, 834, 0, 2].astype(jnp.bfloat16), v[10, 0])
    assert np.isnan(np.asarray(pool[0, 834, 0, 3])).all()
    logits = q.astype("f") @ k[:, 0].astype("f").T / 16
    expected = np.asarray(jax.nn.softmax(logits)) @ v[:, 0].astype("f") * 0.5
    np.testing.assert_allclose(got.astype(jnp.float32), expected, atol=0.005, rtol=0.02)


def test_tp8_mixed_group_writes_do_not_cross_requests():
    """Cover a second DMA tile, a partial prefix, an idle request and padding."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.cache import write_tokens

    rng = np.random.default_rng(322)
    initial = rng.integers(0, 256, (5, 256, 1, 4, 256), dtype=np.uint8)
    expected = initial.copy()
    kv = rng.integers(-20, 20, (2, 528, 1, 256)).astype(bfloat16)
    pages = np.full(528, len(initial), np.int32)
    logical = np.zeros(528, np.int32)
    offset = 0
    for start, length, table in [(3, 509, [4, 1]), (0, 0, []), (253, 9, [3, 2])]:
        for t in range(start, start + length):
            page = table[t // 256]
            pages[offset], logical[offset] = page, t
            group = t % 256 // 4
            expected[page, [group, group + 64], 0, t % 4] = (
                kv[:, offset, 0].astype(float8_e4m3fn).view(np.uint8)
            )
            offset += 1
    with pltpu.force_tpu_interpret_mode():
        actual = write_tokens(
            jnp.asarray(initial.view(float8_e4m3fn)),
            kv[0],
            kv[1],
            jnp.asarray(pages),
            jnp.asarray(logical),
            0,
            1.0,
            1.0,
            requests=3,
        )
    np.testing.assert_array_equal(actual.view(jnp.uint8), expected)


@pytest.mark.parametrize("size", [512, 3328])
def test_packed_prefill_scores(size):
    """One block crosses an idle slot, a page boundary and a second request."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.kv_prefill import packed_scores

    rng = np.random.default_rng(924)
    starts = np.array([0, 3, 3, 129, 147], np.int32)
    context = np.array([5, 0, 2 * size - 5, size - 7], np.int32)
    table = rng.permutation(12).astype(np.int32).reshape(4, 3)
    table[1] = -1
    pool = np.zeros((12, size, 1, 4, 256), float8_e4m3fn)
    keys = rng.normal(size=(12, size // 4, 256)).astype(bfloat16)
    chars = keys.view(np.uint8).reshape(12, -1, 2, 256, 2).transpose(0, 1, 2, 4, 3)
    pool[:, 7 * size // 8 :, 0] = chars.reshape(12, -1, 4, 256).view(float8_e4m3fn)
    q = rng.normal(size=(153, 4, 128)).astype(bfloat16)
    with jax.default_device(jax.devices("cpu")[0]), pltpu.force_tpu_interpret_mode():
        fn = jax.jit(partial(packed_scores, capacity=3 * size // 4, slot=7))
        got = np.asarray(fn(q, pool, table, starts, context)).view(np.float32)
    for r, (lo, hi) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
        if hi == lo:
            continue
        k = keys[table[r]].reshape(-1, 256)[:, :128].astype("f")
        dots = q[lo:hi].astype("f") @ k.T
        ref = np.maximum(dots, 0).sum(axis=1) / np.sqrt(128)
        for i, row in enumerate(range(lo, hi)):
            count = (context[r] + i + 1) // 4
            np.testing.assert_allclose(got[row, :count], ref[i, :count], atol=1e-5)
            assert np.isneginf(got[row, count]).all()
    assert np.isneginf(got[starts[-1] :]).all()


@pytest.mark.parametrize(
    "cols,expected_width",
    [(3, 128), (80, 128), (82, 128), (84, 128), (515, 1024), (2051, 3072)],
)
def test_packed_scores_smem_row_alignment_and_last_slot(cols, expected_width):
    """Regression for c32 BoundsCheck on ids.at[31] HBM->SMEM DMA."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline.kv_prefill import (
        packed_scores,
    )

    reqs, size = 32, 128
    q_spec = jax.ShapeDtypeStruct((256, 4, 128), jnp.bfloat16)
    pool_spec = jax.ShapeDtypeStruct((64, size, 1, 4, 256), jnp.float8_e4m3fn)
    table_spec = jax.ShapeDtypeStruct((reqs, cols), jnp.int32)
    starts_spec = jax.ShapeDtypeStruct((reqs + 1,), jnp.int32)
    ctx_spec = jax.ShapeDtypeStruct((reqs,), jnp.int32)
    jaxpr = jax.make_jaxpr(partial(packed_scores, capacity=65536, slot=0))(
        q_spec, pool_spec, table_spec, starts_spec, ctx_spec
    )
    calls = [
        e
        for e in jaxpr.eqns
        if e.primitive.name == "pallas_call"
        and e.params.get("name") == "qsa_tp8_packed_scores"
    ]
    assert len(calls) == 1
    call = calls[0]
    ids_shape = call.invars[5].aval.shape
    smem_shape = call.params["jaxpr"].invars[8].aval.shape
    assert ids_shape == (reqs * expected_width,)
    assert smem_shape == (expected_width,)
    # 1D untiled HBM -> 1D SMEM: even on r = reqs - 1, DMA end == ids.size.
    assert (reqs - 1) * expected_width + smem_shape[0] == ids_shape[0]

    if cols in (84, 515, 2051):
        rng = np.random.default_rng(cols)
        # Put active tokens in slot 0 and the last slot r = 31, plus speculative
        # tail tokens pushing context + query_len past capacity * 4.
        starts = np.zeros(reqs + 1, np.int32)
        starts[1:32] = 4
        starts[32] = 20
        context = np.zeros(reqs, np.int32)
        context[0] = 128
        context[31] = 508
        table = np.zeros((reqs, cols), np.int32)
        table[0, :3] = [1, 2, 3]
        table[31, :5] = [4, 5, 6, 7, 0]
        pool = np.zeros((8, size, 1, 4, 256), float8_e4m3fn)
        keys = rng.normal(size=(8, size // 4, 256)).astype(bfloat16)
        chars = keys.view(np.uint8).reshape(8, -1, 2, 256, 2)
        chars = chars.transpose(0, 1, 2, 4, 3)
        pool[:, : size // 8, 0] = chars.reshape(8, -1, 4, 256).view(float8_e4m3fn)
        q = rng.normal(size=(24, 4, 128)).astype(bfloat16)
        with (
            jax.default_device(jax.devices("cpu")[0]),
            pltpu.force_tpu_interpret_mode(),
        ):
            fn = jax.jit(partial(packed_scores, capacity=128, slot=0))
            got = np.asarray(fn(q, pool, table, starts, context)).view(np.float32)
        for r in (0, 31):
            lo, hi = int(starts[r]), int(starts[r + 1])
            k = keys[table[r, :5]].reshape(-1, 256)[:, :128].astype("f")
            dots = q[lo:hi].astype("f") @ k.T
            ref = np.maximum(dots, 0).sum(axis=1) / np.sqrt(128)
            for i, row in enumerate(range(lo, hi)):
                cnt = min((int(context[r]) + i + 1) // 4, 128)
                np.testing.assert_allclose(got[row, :cnt], ref[i, :cnt], atol=1e-5)


@pytest.mark.parametrize("tokens", [4, 8, 11, 16, 24, 64])
@pytest.mark.parametrize("slot", [-1, 1])
def test_attention_qsa_pipelined_ring_parity_and_nan_safety(tokens, slot):
    """Pipelined ring must match float32 reference and ignore -1/NaN padding."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import attention, cache

    rng = np.random.default_rng(1000 + tokens * 7 + (slot + 2))
    size = 128
    num_pages = 20
    # Fill pool completely with NaNs so any unmasked read or unwritten lane fails.
    pool = jnp.full((num_pages, size, 1, 4, 256), jnp.nan, jnp.float8_e4m3fn)
    seq_cap = 2100
    k_all, v_all = rng.integers(-2, 3, (2, seq_cap, 1, 256)).astype(bfloat16)
    page_ids = jnp.arange(seq_cap, dtype=jnp.int32) // size + 1
    with (
        jax.default_device(jax.devices("cpu")[0]),
        pltpu.force_tpu_interpret_mode(),
    ):
        pool = cache.write_tokens(
            pool,
            k_all,
            v_all,
            page_ids,
            jnp.arange(seq_cap, dtype=jnp.int32),
            slot,
            0.5,
            0.25,
            requests=1,
        )
        q_np = rng.normal(size=(tokens, 3, 256)).astype(bfloat16)
        g_np = rng.normal(size=(tokens, 3, 256)).astype(bfloat16)
        q = jnp.asarray(q_np)
        g = jnp.asarray(g_np)
        raw_lens = [
            0,
            1,
            2,
            3,
            4,
            11,
            0,
            511,
            2048,
            2049,
            2050,
            2051,
            0,
            2099,
            0,
            17,
        ]
        lens_np = np.array(
            [raw_lens[i % len(raw_lens)] for i in range(tokens)], np.int32
        )
        lens = jnp.asarray(lens_np)
        ids_np = np.full((tokens, 512), -1, np.int32)
        for i in range(tokens):
            n_full = int(lens_np[i]) // 4
            if n_full > 0:
                chosen = np.arange(min(n_full, 512), dtype=np.int32)
                if n_full > 512:
                    chosen = np.sort(
                        rng.choice(n_full, size=512, replace=False).astype(np.int32)
                    )
                ids_np[i, : len(chosen)] = chosen
        ids = jnp.asarray(ids_np)
        # Put -1 in unused table columns and inactive rows (lens == 0).
        tab_np = np.full((tokens, num_pages + 3), -1, np.int32)
        for i in range(tokens):
            if lens_np[i] > 0:
                n_pg = (int(lens_np[i]) + size - 1) // size
                tab_np[i, :n_pg] = np.arange(1, 1 + n_pg, dtype=np.int32)
        got = np.asarray(
            attention.qsa(
                q,
                g,
                ids,
                lens,
                jnp.asarray(tab_np),
                pool,
                main_slot=slot,
                k_scale=0.5,
                v_scale=0.25,
            )
        )
    # Pure float32 NumPy reference over quantized FP8 K/V values.
    kq = (k_all[:, 0].astype(np.float32) / 0.5).astype(float8_e4m3fn).astype(np.float32)
    vq = (
        (v_all[:, 0].astype(np.float32) / 0.25).astype(float8_e4m3fn).astype(np.float32)
    )
    ref = np.zeros((tokens, 3, 256), dtype=bfloat16)
    for i in range(tokens):
        n = int(lens_np[i])
        if n == 0:
            continue
        cnt = min(n // 4, 512)
        grps = ids_np[i, :cnt]
        keys_idx = np.concatenate(
            [
                (4 * grps[:, None] + np.arange(4)).ravel()
                if cnt
                else np.empty(0, np.int32),
                np.arange(n - (n % 4), n, dtype=np.int32),
            ]
        )
        logits = q_np[i].astype(np.float32) @ kq[keys_idx].T * (0.5 / 16.0)
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob_bf16 = prob.astype(bfloat16).astype(np.float32)
        acc = prob_bf16 @ vq[keys_idx]
        heads = (acc * (0.25 / prob.sum(axis=1, keepdims=True))).astype(bfloat16)
        gate = (1.0 / (1.0 + np.exp(-g_np[i].astype(np.float32)))).astype(bfloat16)
        ref[i] = heads * gate
    assert not np.isnan(got.astype(np.float32)).any()
    np.testing.assert_allclose(
        got.astype(np.float32), ref.astype(np.float32), atol=0.02, rtol=0.02
    )
    for i in range(tokens):
        if int(lens_np[i]) == 0:
            np.testing.assert_array_equal(got[i], 0)


@pytest.mark.parametrize("fp8_wo", [False, True])
@pytest.mark.parametrize("aligned_tokens", [256, 384])
def test_qsa_prefill_fp8_output_scale_and_c32_paged_r31(fp8_wo, aligned_tokens):
    """Test qsa_prefill at c32 (32 slots, r=31 active, 515-col table, >8192 paged)."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import qsa_prefill

    rng = np.random.default_rng(7700 + int(fp8_wo) * 13 + aligned_tokens)
    reqs = 32
    page = 512
    cols = 515
    # Test slot 0 crossing 2048, slot 15 crossing 8192, and last slot r=31 > 8192!
    starts = np.zeros(reqs + 1, np.int32)
    context = np.zeros(reqs, np.int32)
    context[0] = 2045
    starts[1:16] = 6
    context[15] = 8189
    starts[16:32] = 13
    context[31] = 8700
    starts[32] = 25
    total_pages = 48
    pool_np = np.full((total_pages, page, 1, 4, 256), np.nan, dtype=float8_e4m3fn)
    table_np = np.full((reqs, cols), -1, np.int32)
    free_pages = rng.permutation(total_pages).astype(np.int32)
    q_np = rng.normal(0, 0.3, (aligned_tokens, 3, 256)).astype(bfloat16)
    g_np = rng.normal(0, 0.3, (aligned_tokens, 3, 256)).astype(bfloat16)
    if fp8_wo:
        wo_raw = rng.normal(0, 0.05, (768, 2560)).astype(float8_e4m3fn)
        out_scale_np = rng.uniform(0.2, 0.8, (2560,)).astype(np.float32)
        wo_eff = wo_raw.astype(np.float32) * out_scale_np[None, :]
    else:
        wo_raw = rng.normal(0, 0.02, (768, 2560)).astype(bfloat16)
        out_scale_np = None
        wo_eff = wo_raw.astype(np.float32)
    ids_np = np.full((aligned_tokens, 512), -1, np.int32)
    z_np = np.zeros_like(q_np)
    slot = 1
    pair = 2
    for r in (0, 15, 31):
        sz = int(starts[r + 1] - starts[r])
        end = int(context[r]) + sz
        n_pg = (end + page - 1) // page
        table_np[r, :n_pg], free_pages = free_pages[:n_pg], free_pages[n_pg:]
        k = rng.normal(0, 0.5, (end, 256)).astype(float8_e4m3fn)
        v = rng.normal(0, 0.5, (end, 256)).astype(float8_e4m3fn)
        pos = np.arange(end)
        row = pos % page // 4 + pair * (page // 4)
        pool_np[table_np[r, pos // page], row, 0, pos % 4] = k
        pool_np[table_np[r, pos // page], row + page // 4, 0, pos % 4] = v
        for t in range(int(starts[r]), int(starts[r + 1])):
            length = int(context[r]) + t - int(starts[r]) + 1
            if length <= 2048:
                keys = np.arange(length)
            else:
                cnt = 512 if (t % 2 == 0) else 19
                grps = np.sort(
                    rng.choice(length // 4, size=min(cnt, length // 4), replace=False)
                ).astype(np.int32)
                ids_np[t, : len(grps)] = grps
                keys = np.concatenate(
                    [
                        (4 * grps[:, None] + np.arange(4)).ravel(),
                        np.arange(length - length % 4, length),
                    ]
                )
            logits = (
                q_np[t].astype(np.float32) @ k[keys].astype(np.float32).T * (0.5 / 16.0)
            )
            prob = np.exp(logits - logits.max(axis=1, keepdims=True))
            prob /= prob.sum(axis=1, keepdims=True)
            heads = (prob @ v[keys].astype(np.float32) * 0.75).astype(bfloat16)
            gate = (1.0 / (1.0 + np.exp(-g_np[t].astype(np.float32)))).astype(bfloat16)
            z_np[t] = heads * gate
    ref = (z_np.reshape(aligned_tokens, 768).astype(np.float32) @ wo_eff).astype(
        bfloat16
    )
    with (
        jax.default_device(jax.devices("cpu")[0]),
        pltpu.force_tpu_interpret_mode(),
    ):
        y, _ = qsa_prefill(
            jnp.asarray(q_np),
            jnp.asarray(g_np),
            jnp.asarray(ids_np),
            jnp.asarray(starts),
            jnp.asarray(context),
            jnp.asarray(table_np),
            jnp.asarray(pool_np),
            jnp.asarray(wo_raw),
            output_scale=None if out_scale_np is None else jnp.asarray(out_scale_np),
            main_slot=slot,
            k_scale=0.5,
            v_scale=0.75,
        )
    got = np.asarray(y)
    assert not np.isnan(got.astype(np.float32)).any()
    np.testing.assert_array_equal(got[25:], 0)
    np.testing.assert_allclose(
        got[:25].astype(np.float32), ref[:25].astype(np.float32), atol=0.02, rtol=0.03
    )


@pytest.mark.parametrize("fp8_wo", [False, True])
def test_qsa_paged_prefill_direct_1d_smem_parity(fp8_wo):
    """qsa_paged_prefill direct=True must use 1D SMEM and match attention.qsa."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import (
        attention,
        cache,
        projection,
        qsa_paged_prefill,
    )

    rng = np.random.default_rng(8800 + int(fp8_wo))
    tokens = 128
    size = 512
    past = 2560
    end = past + tokens
    n_pages = (end + size - 1) // size
    pool = jnp.full((n_pages + 2, size, 1, 4, 256), jnp.nan, jnp.float8_e4m3fn)
    k_all, v_all = rng.integers(-2, 3, (2, end, 1, 256)).astype(bfloat16)
    table = jnp.arange(1, 1 + n_pages, dtype=jnp.int32)[None, :]
    page_ids = table[0, jnp.arange(end, dtype=jnp.int32) // size]
    q = jnp.asarray(rng.normal(0, 0.3, (tokens, 3, 256)).astype(bfloat16))
    g = jnp.asarray(rng.normal(0, 0.3, (tokens, 3, 256)).astype(bfloat16))
    if fp8_wo:
        wo = jnp.asarray(rng.normal(0, 0.05, (768, 2560)).astype(float8_e4m3fn))
        oscale = jnp.asarray(rng.uniform(0.2, 0.8, (2560,)).astype(np.float32))
    else:
        wo = jnp.asarray(rng.normal(0, 0.02, (768, 2560)).astype(bfloat16))
        oscale = None
    lengths = past + jnp.arange(1, tokens + 1, dtype=jnp.int32)
    ids_np = np.zeros((tokens, 512), np.int32)
    for i in range(tokens):
        ids_np[i] = np.sort(
            rng.choice((past + i + 1) // 4, size=512, replace=False)
        ).astype(np.int32)
    ids = jnp.asarray(ids_np)
    fn = partial(
        qsa_paged_prefill.qsa,
        start_position=jnp.int32(past),
        o_proj_weight=wo,
        output_scale=oscale,
        main_slot=1,
        k_scale=0.5,
        v_scale=0.25,
    )
    jp = jax.make_jaxpr(fn)(q, g, ids, lengths, table, pool)
    calls = [e for e in jp.jaxpr.eqns if e.primitive.name == "pallas_call"]
    assert len(calls) == 1
    assert calls[0].params.get("name") == "qsa_paged_prefill_direct"
    # Verify kv operand passed to qsa_paged_prefill_direct is 1D!
    assert calls[0].invars[3].aval.shape == (tokens * 512,)
    with (
        jax.default_device(jax.devices("cpu")[0]),
        pltpu.force_tpu_interpret_mode(),
    ):
        pool = cache.write_tokens(
            pool,
            k_all,
            v_all,
            page_ids,
            jnp.arange(end, dtype=jnp.int32),
            1,
            0.5,
            0.25,
            requests=1,
        )
        got = np.asarray(fn(q, g, ids, lengths, table, pool))
        heads_ref = attention.qsa(
            q,
            g,
            ids,
            lengths,
            jnp.broadcast_to(table, (tokens, n_pages)),
            pool,
            main_slot=1,
            k_scale=0.5,
            v_scale=0.25,
        )
        ref = np.asarray(projection.project_output(heads_ref, wo, oscale))
    np.testing.assert_allclose(
        got.astype(np.float32), ref.astype(np.float32), atol=0.02, rtol=0.02
    )


@pytest.mark.parametrize("fp8_weights", [False, True])
def test_tp8_token_shard_8way_parity_at_r31(monkeypatch, fp8_weights):
    """8-way tp8_qsa_token_select_step + all_gather + attend must match tp8_qsa_step."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import kv_prefill, serving

    rng = np.random.default_rng(9100 + int(fp8_weights))
    tokens = 512  # 512 // 8 = 64 rows per shard > 32 request slots
    reqs = 32
    page = 512
    cols = 8
    monkeypatch.setattr(
        kv_prefill,
        "qsa_cache_writes",
        partial(kv_prefill.qsa_cache_writes, write_indexer=False),
    )

    def deterministic_select(q_in, cache, lens, comp, req_in, st_in, ctx_in, **kw):
        n = len(q_in)
        out = []
        for i in range(n):
            lim = jnp.maximum(lens[i] // 4, 1)
            score_seed = jnp.sum(q_in[i].astype(jnp.int32)) & 7
            row = (jnp.arange(512, dtype=jnp.int32) + score_seed) % lim
            row = jnp.where(jnp.arange(512, dtype=jnp.int32) < (lens[i] // 4), row, -1)
            out.append(row)
        return jnp.stack(out, axis=0) if n else jnp.zeros((0, 512), jnp.int32)

    monkeypatch.setattr(serving, "select_blocks", deterministic_select)

    starts = np.zeros(reqs + 1, np.int32)
    context = np.zeros(reqs, np.int32)
    starts[1:32] = 4
    starts[32] = 264
    context[0] = 1024
    context[31] = 2100
    positions = np.zeros(tokens, np.int32)
    positions[:4] = 1024 + np.arange(4)
    positions[4:264] = 2100 + np.arange(260)

    total_pages = 20
    pool_init = np.zeros((total_pages, page, 1, 4, 256), dtype=float8_e4m3fn)
    main_tab = np.zeros((reqs, cols), np.int32)
    main_tab[0, :3] = [1, 2, 3]
    main_tab[31, :6] = [4, 5, 6, 7, 8, 9]
    comp_tab = main_tab.copy()
    ring_ids = np.arange(reqs, dtype=np.int32)

    hidden = jnp.asarray(rng.normal(0, 0.2, (tokens, 2560)).astype(bfloat16))
    trig = jnp.asarray(rng.normal(0, 0.5, (4096, 128)).astype(bfloat16))
    nq = jnp.asarray(rng.normal(0, 0.1, (256,)).astype(bfloat16))
    nk = jnp.asarray(rng.normal(0, 0.1, (256,)).astype(bfloat16))
    niq = jnp.asarray(rng.normal(0, 0.1, (128,)).astype(bfloat16))
    nik = jnp.asarray(rng.normal(0, 0.1, (128,)).astype(bfloat16))
    shapes = ((2560, 1536), (2560, 256), (2560, 256), (2560, 640), (768, 2560))
    if fp8_weights:
        ws = tuple(
            jnp.asarray(rng.normal(0, 0.05, s).astype(float8_e4m3fn)) for s in shapes
        )
        scales = tuple(
            jnp.asarray(rng.uniform(0.2, 0.7, (s[1],)).astype(np.float32))
            for s in shapes
        )
    else:
        ws = tuple(jnp.asarray(rng.normal(0, 0.02, s).astype(bfloat16)) for s in shapes)
        scales = ()

    with (
        jax.default_device(jax.devices("cpu")[0]),
        pltpu.force_tpu_interpret_mode(),
    ):
        seeded_pool = jnp.asarray(
            rng.integers(-2, 3, pool_init.shape).astype(float8_e4m3fn)
        )
        ref_pool, ref_y, ref_sel = serving.tp8_qsa_step(
            hidden,
            *ws,
            nq,
            nk,
            niq,
            nik,
            jnp.asarray(positions),
            trig,
            seeded_pool,
            jnp.asarray(starts),
            jnp.asarray(context),
            jnp.asarray(ring_ids),
            jnp.asarray(main_tab.reshape(-1)),
            jnp.asarray(comp_tab.reshape(-1)),
            *scales,
            max_query_len=4,
            main_slot=1,
            compressed_slot=2,
            k_scale=0.5,
            v_scale=0.75,
        )
        shard_blocks = []
        out_pool = q_out = g_out = lengths_out = req_out = None
        for r_idx in range(8):
            p_r, q_r, g_r, l_r, rq_r, blk_r = serving.tp8_qsa_token_select_step(
                hidden,
                *ws[:4],
                nq,
                nk,
                niq,
                nik,
                jnp.asarray(positions),
                trig,
                seeded_pool,
                jnp.asarray(starts),
                jnp.asarray(context),
                jnp.asarray(ring_ids),
                jnp.asarray(main_tab.reshape(-1)),
                jnp.asarray(comp_tab.reshape(-1)),
                jnp.asarray([r_idx], jnp.int32),
                *scales[:4],
                shard_size=8,
                max_query_len=4,
                main_slot=1,
                compressed_slot=2,
                k_scale=0.5,
                v_scale=0.75,
            )
            shard_blocks.append(blk_r)
            if r_idx == 0:
                out_pool, q_out, g_out, lengths_out, req_out = (
                    p_r,
                    q_r,
                    g_r,
                    l_r,
                    rq_r,
                )
        gathered_blocks = jnp.concatenate(shard_blocks, axis=0)
        got_y, got_sel = serving.tp8_qsa_token_attend_step(
            q_out,
            g_out,
            gathered_blocks,
            lengths_out,
            req_out,
            jnp.asarray(starts),
            jnp.asarray(context),
            jnp.asarray(main_tab.reshape(-1)),
            out_pool,
            ws[4],
            *(scales[4:5]),
            max_query_len=4,
            main_slot=1,
            k_scale=0.5,
            v_scale=0.75,
        )
    np.testing.assert_array_equal(
        np.asarray(out_pool).view(np.uint8), np.asarray(ref_pool).view(np.uint8)
    )
    np.testing.assert_array_equal(np.asarray(got_sel), np.asarray(ref_sel))
    np.testing.assert_array_equal(np.asarray(got_y), np.asarray(ref_y))


def _audit_closed_jaxpr_1d_smem(closed_jaxpr):
    """Return every pallas_call name and assert all SMEM operands are 1D."""
    names = []

    def walk(cj):
        jp = cj.jaxpr if hasattr(cj, "jaxpr") else cj
        for eqn in jp.eqns:
            if eqn.primitive.name == "pallas_call":
                name = eqn.params.get("name") or ""
                names.append(name)
                gs = eqn.params.get("grid_mapping")
                n_sp = getattr(gs, "num_scalar_prefetch", 0) if gs is not None else 0
                for idx in range(n_sp):
                    aval = eqn.invars[idx].aval
                    assert aval.ndim == 1, (
                        f"{name}: scalar_prefetch[{idx}] is {aval.shape} (must be 1D)"
                    )
                bm = getattr(gs, "block_mappings", ()) if gs is not None else ()
                n_in = len(eqn.invars) - n_sp
                for idx, mapping in enumerate(bm[:n_in]):
                    ms = getattr(mapping, "memory_space", None)
                    if ms == pltpu.SMEM:
                        aval = eqn.invars[n_sp + idx].aval
                        assert aval.ndim == 1, (
                            f"{name}: SMEM in_spec[{idx}] is {aval.shape} (must be 1D)"
                        )
            for val in eqn.params.values():
                if hasattr(val, "eqns") or hasattr(val, "jaxpr"):
                    walk(val)
                elif isinstance(val, (list, tuple)):
                    for item in val:
                        if hasattr(item, "eqns") or hasattr(item, "jaxpr"):
                            walk(item)

    walk(closed_jaxpr)
    return names


@pytest.mark.parametrize(
    "tokens",
    [4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 384, 512, 1024, 2048, 3072, 4096, 8192],
)
@pytest.mark.parametrize("fp8_weights", [False, True])
@pytest.mark.parametrize(
    "num_pages,size,cols",
    [
        (117438, 512, 515),  # Exact 61.57 GiB live c32 unified pool (> 16 GiB)!
        (256, 3328, 82),
        (256, 128, 2051),
    ],
)
def test_tp8_qsa_step_all_c32_buckets_jaxpr(tokens, fp8_weights, num_pages, size, cols):
    """Audit all 17 c32 buckets (unsharded & token-sharded, 61.57 GiB pool) on CPU."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import serving

    reqs = 32

    def st(shape, dtype):
        return jax.ShapeDtypeStruct(shape, dtype)

    fp8 = jnp.float8_e4m3fn
    bf16 = jnp.bfloat16
    f32 = jnp.float32
    i32 = jnp.int32
    wdtype = fp8 if fp8_weights else bf16
    pool = st((num_pages, size, 1, 4, 256), fp8)
    scales = (
        (
            st((1536,), f32),
            st((256,), f32),
            st((256,), f32),
            st((640,), f32),
            st((2560,), f32),
        )
        if fp8_weights
        else ()
    )
    args = (
        st((tokens, 2560), bf16),
        st((2560, 1536), wdtype),
        st((2560, 256), wdtype),
        st((2560, 256), wdtype),
        st((2560, 640), wdtype),
        st((768, 2560), wdtype),
        st((256,), bf16),
        st((256,), bf16),
        st((128,), bf16),
        st((128,), bf16),
        st((tokens,), i32),
        st((262144, 128), bf16),
        pool,
        st((reqs + 1,), i32),
        st((reqs,), i32),
        st((reqs,), i32),
        st((reqs * cols,), i32),
        st((reqs * cols,), i32),
        *scales,
    )
    with _tp8_mesh():
        jaxpr = jax.make_jaxpr(
            partial(
                serving.tp8_qsa_step,
                max_query_len=4,
                main_slot=1,
                compressed_slot=3,
            )
        )(*args)
        names = _audit_closed_jaxpr_1d_smem(jaxpr)
        assert "qsa_tp8_paged" in names
        assert "qsa_tp8_packed_scores" not in names
        if tokens > reqs * 4:
            assert "qsa_tp8_packed_prefill" in names
        if num_pages * size * 4 * 256 > 16 * 2**30:
            # On the 61.57 GiB c32 pool, cached non-dense requests must never
            # enter the 1-KiB scalar-DMA qsa_paged_prefill_direct path.
            assert "qsa_paged_prefill_direct" not in names

        # Also audit 8-way token-sharded RP (64..512) & SP (1024..8192) ops.
        if (
            tokens in (64, 96, 128, 256, 384, 512, 1024, 2048, 3072, 4096, 8192)
            and size == 512
        ):
            sel_args = (
                *args[:5],
                *args[6:18],
                st((1,), i32),
                *scales[:4],
            )
            sel_jp = jax.make_jaxpr(
                partial(
                    serving.tp8_qsa_token_select_step,
                    shard_size=8,
                    max_query_len=4,
                    main_slot=1,
                    compressed_slot=3,
                )
            )(*sel_args)
            sel_names = _audit_closed_jaxpr_1d_smem(sel_jp)
            assert "qsa_tp8_packed_scores" not in sel_names

            att_args = (
                st((tokens, 3, 256), bf16),
                st((tokens, 3, 256), bf16),
                st((tokens, 512), i32),
                st((tokens,), i32),
                st((tokens,), i32),
                st((reqs + 1,), i32),
                st((reqs,), i32),
                st((reqs * cols,), i32),
                pool,
                st((768, 2560), wdtype),
                *(scales[4:5]),
            )
            att_jp = jax.make_jaxpr(
                partial(
                    serving.tp8_qsa_token_attend_step,
                    max_query_len=4,
                    main_slot=1,
                )
            )(*att_args)
            att_names = _audit_closed_jaxpr_1d_smem(att_jp)
            if tokens > reqs * 4:
                assert "qsa_tp8_packed_prefill" in att_names
            assert "qsa_tp8_paged" in att_names


def test_tp8_grouped_main_write_bulk_and_partial_packets_cpu():
    """Verify `cache.write_tokens` and `cache.write_tokens_stacked` across full
    32-group (`128`-token) bulk DMA packets, unaligned partial head/tail groups,
    and multi-page crossings against an exact reference."""
    from vllm_torchtpu.kernels.qwen4_exp.qsa import quantize_kv
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import cache

    rng = np.random.default_rng(20261223)
    num_pages, size = 10, 512
    raw_pool = rng.integers(0, 256, (num_pages, size, 1, 4, 256), dtype=np.uint8) & 0x7F
    pool0 = jnp.asarray(raw_pool).view(jnp.float8_e4m3fn)

    def ref_write_one(pool_arr, k, v, pages, logical, slot, ks, vs):
        out = np.asarray(pool_arr).view(np.uint8).copy()
        comp = cache.key_component(slot)
        kq = np.asarray(quantize_kv(k[:, 0, :], ks)).view(np.uint8)
        vq = np.asarray(quantize_kv(v[:, 0, :], vs)).view(np.uint8)
        pg_np, lg_np = np.asarray(pages), np.asarray(logical)
        for idx in range(len(pg_np)):
            p = int(pg_np[idx])
            if 0 <= p < num_pages:
                pos = int(lg_np[idx]) % size
                grp, byte_lane = pos // 4, pos % 4
                out[p, comp * (size // 4) + grp, 0, byte_lane, :] = kq[idx]
                out[p, (comp + 1) * (size // 4) + grp, 0, byte_lane, :] = vq[idx]
        return out

    n = 640
    live = 600
    k = jnp.asarray(rng.normal(0, 0.4, (n, 1, 256)), jnp.bfloat16)
    v = jnp.asarray(rng.normal(0, 0.4, (n, 1, 256)), jnp.bfloat16)
    logical = np.zeros(n, dtype=np.int32)
    logical[:live] = 3 + np.arange(live, dtype=np.int32)
    page_map = np.array([2, 7], dtype=np.int32)
    pages = np.full(n, num_pages, dtype=np.int32)
    pages[:live] = page_map[logical[:live] // size]
    with (
        jax.default_device(jax.devices("cpu")[0]),
        pltpu.force_tpu_interpret_mode(),
    ):
        got = cache.write_tokens(
            pool0,
            k,
            v,
            jnp.asarray(pages),
            jnp.asarray(logical),
            1,
            0.5,
            0.75,
            requests=4,
        )
    want = ref_write_one(pool0, k, v, pages, logical, 1, 0.5, 0.75)
    np.testing.assert_array_equal(np.asarray(got).view(np.uint8), want)

    k2 = jnp.asarray(rng.normal(0, 0.4, (2, n, 1, 256)), jnp.bfloat16)
    v2 = jnp.asarray(rng.normal(0, 0.4, (2, n, 1, 256)), jnp.bfloat16)
    pages2 = jnp.stack([jnp.asarray(pages), jnp.asarray(pages)], axis=0)
    with (
        jax.default_device(jax.devices("cpu")[0]),
        pltpu.force_tpu_interpret_mode(),
    ):
        got_stacked = cache.write_tokens_stacked(
            pool0,
            k2,
            v2,
            pages2,
            jnp.asarray(logical),
            (0, 1),
            jnp.asarray([0.5, 0.25], jnp.float32),
            jnp.asarray([0.75, 1.25], jnp.float32),
            requests=4,
        )
    want2 = ref_write_one(pool0, k2[0], v2[0], pages, logical, 0, 0.5, 0.75)
    want2 = ref_write_one(
        jnp.asarray(want2).view(jnp.float8_e4m3fn),
        k2[1],
        v2[1],
        pages,
        logical,
        1,
        0.25,
        1.25,
    )
    np.testing.assert_array_equal(np.asarray(got_stacked).view(np.uint8), want2)


def test_tp8_paged_attention_active_rows_and_rp_buckets_cpu(monkeypatch):
    """Verify `attention.qsa` active-row early exit + 8-group bulk DMA coalescing
    and `Qwen4ExpBackboneRP` token-sharded execution on narrow & wide shards."""
    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import (
        attention,
        kv_prefill,
        serving,
    )

    rng = np.random.default_rng(991122)
    num_pages, size = 8, 512
    raw_pool = rng.integers(0, 256, (num_pages, size, 1, 4, 256), dtype=np.uint8) & 0x77
    pool = jnp.asarray(raw_pool).view(jnp.float8_e4m3fn)
    tokens = 128
    q = jnp.asarray(rng.normal(0, 0.3, (tokens, 3, 256)), jnp.bfloat16)
    g = jnp.asarray(rng.normal(0, 0.3, (tokens, 3, 256)), jnp.bfloat16)
    lengths = np.zeros(tokens, dtype=np.int32)
    lengths[:10] = [64, 65, 66, 67, 132, 33, 4, 3, 2051, 512]
    blocks = np.zeros((tokens, 512), dtype=np.int32)
    for r in range(10):
        blocks[r, :16] = np.arange(16, dtype=np.int32)
        blocks[r, 16:40] = (np.arange(24, dtype=np.int32) * 3) % 120
        blocks[r, 40:] = np.arange(40, 512, dtype=np.int32) % 250
    table = jnp.asarray(
        np.tile(np.array([[1, 3, 5, 6, 7]], dtype=np.int32), (tokens, 1))
    )
    with (
        jax.default_device(jax.devices("cpu")[0]),
        pltpu.force_tpu_interpret_mode(),
    ):
        out128 = attention.qsa(
            q,
            g,
            jnp.asarray(blocks),
            jnp.asarray(lengths),
            table,
            pool,
            main_slot=1,
            k_scale=0.5,
            v_scale=0.75,
        )
        out16 = attention.qsa(
            q[:16],
            g[:16],
            jnp.asarray(blocks[:16]),
            jnp.asarray(lengths[:16]),
            table[:16],
            pool,
            main_slot=1,
            k_scale=0.5,
            v_scale=0.75,
        )
    np.testing.assert_array_equal(
        np.asarray(out128[:16]).view(np.uint16),
        np.asarray(out16).view(np.uint16),
    )
    assert np.all(np.asarray(out128[10:], np.float32) == 0.0)

    monkeypatch.setattr(
        kv_prefill,
        "qsa_cache_writes",
        partial(kv_prefill.qsa_cache_writes, write_indexer=False),
    )

    def deterministic_select(q_in, cache, lens, comp, req_in, st_in, ctx_in, **kw):
        cols = jnp.arange(512, dtype=jnp.int32)[None, :]
        lim = jnp.maximum(lens[:, None] // 4, 1)
        seed = (jnp.sum(q_in.astype(jnp.int32), axis=(1, 2)) & 7)[:, None]
        return jnp.where(cols < (lens[:, None] // 4), (cols + seed) % lim, -1)

    monkeypatch.setattr(serving, "select_blocks", deterministic_select)

    # Verify RP narrow-shard (width == reqs: 32 tokens, 4 reqs) and wide-shard
    # (160 tokens, 4 reqs, both pure prefill prefix==0 and mixed prefix==4) parity.
    reqs = 4
    ws = (
        jnp.asarray(rng.normal(0, 0.05, (2560, 1536)), jnp.bfloat16),
        jnp.asarray(rng.normal(0, 0.05, (2560, 256)), jnp.bfloat16),
        jnp.asarray(rng.normal(0, 0.05, (2560, 256)), jnp.bfloat16),
        jnp.asarray(rng.normal(0, 0.05, (2560, 640)), jnp.bfloat16),
        jnp.asarray(rng.normal(0, 0.05, (768, 2560)), jnp.bfloat16),
    )
    norms = tuple(
        jnp.asarray(rng.normal(0, 0.1, (d,)), jnp.bfloat16)
        for d in (256, 256, 128, 128)
    )
    angle = jnp.arange(4096)[:, None] * jnp.arange(32)[None, :] / 8192.0
    trig = jnp.pad(
        jnp.concatenate([jnp.cos(angle), jnp.sin(angle)], axis=1), ((0, 0), (0, 64))
    ).astype(jnp.bfloat16)
    ring_ids = jnp.arange(1, reqs + 1, dtype=jnp.int32)
    rp_pool = jnp.zeros((24, 512, 1, 4, 256), jnp.float8_e4m3fn)
    main_tab = jnp.array([[9, 10], [11, 12], [13, 14], [0, 0]], jnp.int32)
    comp_tab = jnp.array([[15, 16], [17, 18], [19, 20], [0, 0]], jnp.int32)
    for n_rp, starts_list, ctx_list in (
        (32, [0, 4, 8, 12, 12], [16, 20, 8, 0]),
        (32, [0, 32, 32, 32, 32], [12, 0, 0, 0]),
        (160, [0, 160, 160, 160, 160], [0, 0, 0, 0]),
        (160, [0, 4, 160, 160, 160], [20, 0, 0, 0]),
    ):
        hidden = jnp.asarray(rng.normal(0, 0.2, (n_rp, 2560)), jnp.bfloat16)
        starts = jnp.asarray(starts_list, jnp.int32)
        context = jnp.asarray(ctx_list, jnp.int32)
        pos_parts = []
        for r_i in range(reqs):
            cnt = starts_list[r_i + 1] - starts_list[r_i]
            if cnt > 0:
                pos_parts.append(ctx_list[r_i] + np.arange(cnt, dtype=np.int32))
        if sum(starts_list[i + 1] - starts_list[i] for i in range(reqs)) < n_rp:
            rem = n_rp - starts_list[-1]
            pos_parts.append(np.zeros(rem, dtype=np.int32))
        positions = jnp.asarray(np.concatenate(pos_parts), jnp.int32)
        with (
            jax.default_device(jax.devices("cpu")[0]),
            pltpu.force_tpu_interpret_mode(),
        ):
            ref_pool, ref_y, ref_sel = serving.tp8_qsa_step(
                hidden,
                *ws,
                *norms,
                positions,
                trig,
                rp_pool,
                starts,
                context,
                ring_ids,
                main_tab.reshape(-1),
                comp_tab.reshape(-1),
                max_query_len=4,
                main_slot=0,
                compressed_slot=1,
            )
            shard_blocks = []
            for r_idx in range(8):
                p_r, q_r, g_r, l_r, rq_r, blk_r = serving.tp8_qsa_token_select_step(
                    hidden,
                    *ws[:4],
                    *norms,
                    positions,
                    trig,
                    rp_pool,
                    starts,
                    context,
                    ring_ids,
                    main_tab.reshape(-1),
                    comp_tab.reshape(-1),
                    jnp.asarray([r_idx], jnp.int32),
                    shard_size=8,
                    max_query_len=4,
                    main_slot=0,
                    compressed_slot=1,
                )
                shard_blocks.append(blk_r)
                if r_idx == 0:
                    out_pool, q_o, g_o, l_o, rq_o = p_r, q_r, g_r, l_r, rq_r
            got_y, got_sel = serving.tp8_qsa_token_attend_step(
                q_o,
                g_o,
                jnp.concatenate(shard_blocks, axis=0),
                l_o,
                rq_o,
                starts,
                context,
                main_tab.reshape(-1),
                out_pool,
                ws[4],
                max_query_len=4,
                main_slot=0,
            )
        np.testing.assert_array_equal(
            np.asarray(out_pool).view(np.uint8), np.asarray(ref_pool).view(np.uint8)
        )
        np.testing.assert_array_equal(np.asarray(got_sel), np.asarray(ref_sel))
        np.testing.assert_array_equal(np.asarray(got_y), np.asarray(ref_y))


@pytest.mark.parametrize(
    "tokens",
    [4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 384, 512, 1024, 2048, 3072, 4096, 8192],
)
def test_tp8_qsa_tpu7x_aot_compile_all_c32_buckets_cpu(tokens):
    """Run real offline TPU v7x (`tpu7x:2x2x1`, 8 TensorCores, 61.57 GiB pool)
    XLA + Mosaic AOT compilation on CPU across all 17 c32 serving buckets for
    `tp8_qsa_step`, `tp8_qsa_token_select_step`, and `tp8_qsa_token_attend_step`."""
    import importlib.util

    if importlib.util.find_spec("libtpu") is None:
        pytest.skip("libtpu not installed in this Python environment")

    from jax.experimental import topologies

    from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import serving

    topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x:2x2x1")
    mesh8 = jax.sharding.Mesh(topo.devices, ("tp",))
    dev0 = topo.devices[0]
    st = jax.ShapeDtypeStruct
    fp8, bf16, f32, i32 = jnp.float8_e4m3fn, jnp.bfloat16, jnp.float32, jnp.int32
    reqs, cols = 32, 515
    pool_st = st((117438, 512, 1, 4, 256), fp8)
    scales = (
        st((1536,), f32),
        st((256,), f32),
        st((256,), f32),
        st((640,), f32),
        st((2560,), f32),
    )
    args = (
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
    with jax.default_device(dev0), jax.sharding.use_mesh(mesh8):
        c_step = (
            jax.jit(
                partial(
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
        if tokens >= 64:
            sel_args = (*args[:5], *args[6:18], st((1,), i32), *scales[:4])
            c_sel = (
                jax.jit(
                    partial(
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
                st((768, 2560), fp8),
                scales[4],
            )
            c_att = (
                jax.jit(
                    partial(
                        serving.tp8_qsa_token_attend_step,
                        max_query_len=4,
                        main_slot=1,
                    )
                )
                .lower(*att_args)
                .compile()
            )
            assert c_sel is not None and c_att is not None
