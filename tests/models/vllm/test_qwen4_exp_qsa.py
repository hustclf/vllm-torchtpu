# SPDX-License-Identifier: Apache-2.0
"""QSA checkpoint loading, producer rounding and native cache binding contracts."""

import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
import torch
from qwen4_exp_test_utils import q4exp_text_config as attention_config

from vllm_torchtpu.kernels.qwen4_exp.qsa import index_rope, main_rope
from vllm_torchtpu.models.vllm.qwen4_exp.qsa import Qwen4ExpQSA, make_rope_cache


@pytest.fixture(autouse=True)
def cpu_vllm_config_context():
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.v1.attention.backends.utils import resolve_kv_cache_layout

    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    resolve_kv_cache_layout(config, [["LBNHC", "LBHNC"]])
    with set_current_vllm_config(config):
        yield


@pytest.mark.parametrize("rotary_dim", [32, 64, 128, 192])
def test_flat_rope_rows_preserve_logical_cos_sin_and_padding(rotary_dim):
    from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

    positions = 33
    cache = make_rope_cache(positions, rotary_dim=rotary_dim, theta=10000000.0)
    assert cache.shape == (positions, (rotary_dim + 127) // 128 * 128)
    assert cache.dtype == torch.bfloat16
    with torch.device("cpu"):
        expected = RotaryEmbedding(
            head_size=rotary_dim,
            rotary_dim=rotary_dim,
            max_position_embeddings=positions,
            base=10000000.0,
            is_neox_style=True,
            dtype=torch.bfloat16,
        ).cos_sin_cache
    torch.testing.assert_close(cache[:, :rotary_dim], expected, rtol=0, atol=0)
    assert torch.count_nonzero(cache[:, rotary_dim:]) == 0


@pytest.mark.parametrize(
    "k_name,v_name",
    [
        ("k_proj.k_scale", "v_proj.v_scale"),
        ("k_proj.output_scale", "v_proj.output_scale"),
        ("attn.k_scale", "attn.v_scale"),
        ("attn._k_scale", "attn._v_scale"),
        ("k_scale", "v_scale"),
        ("_k_scale", "_v_scale"),
    ],
)
def test_cuda_checkpoint_scale_aliases_keep_write_and_read_scales_consistent(
    k_name, v_name, monkeypatch
):
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1
    )
    with torch.device("cpu"):
        model = Qwen4ExpQSA(
            config=attention_config(hidden_size=16),
            tp_size=1,
            tp_rank=0,
            max_model_len=128,
            cache_dtype="fp8_e4m3",
        )
        assert model._k_scale.item() == model._k_scale_float == 1.0
        assert model._v_scale.item() == model._v_scale_float == 1.0
        for bad in (torch.ones(2), torch.tensor(0.0), torch.tensor(float("nan"))):
            with pytest.raises(ValueError, match="per-tensor|finite positive"):
                model.load_weights([(k_name, bad)])
        loaded = model.load_weights(
            [(k_name, torch.tensor(0.375)), (v_name, torch.tensor(2.5))]
        )
        assert loaded == {"_k_scale", "_v_scale"}
        assert model._k_scale.item() == model._k_scale_float == 0.375
        assert model._v_scale.item() == model._v_scale_float == 2.5
        assert model._k_scale.dtype == model._v_scale.dtype == torch.float32
        with pytest.raises(ValueError, match="Duplicate"):
            model.load_weights([("_k_scale", torch.tensor(1.0))])


@pytest.mark.parametrize("cache_dtype", ["auto", "fp8", "fp8_e4m3"])
def test_alternative_config_drives_checkpoint_cache_and_custom_op(
    cache_dtype, monkeypatch
):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from vllm_torchtpu.models.vllm.qwen4_exp.qsa import QSAMetadata

    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1
    )
    config = attention_config(
        hidden_size=128,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=64,
        indexer_n_heads=2,
        indexer_head_dim=32,
        indexer_budget=128,
        indexer_compress_ratio=8,
        rms_norm_eps=0.01,
        partial_rotary_factor=0.5,
        rope_parameters={"rope_theta": 12345.0},
        max_position_embeddings=256,
    )
    with torch.device("cpu"):
        model = Qwen4ExpQSA(
            config=config,
            tp_size=1,
            tp_rank=0,
            max_model_len=256,
            cache_dtype=cache_dtype,
        )
        model.load_weights(
            [
                ("q_proj.weight", torch.empty(1024, 128, dtype=torch.bfloat16)),
                ("k_proj.weight", torch.empty(256, 128, dtype=torch.bfloat16)),
                ("v_proj.weight", torch.empty(256, 128, dtype=torch.bfloat16)),
                ("o_proj.weight", torch.empty(128, 512, dtype=torch.bfloat16)),
                (
                    "indexer.index_qk_proj.weight",
                    torch.empty(96, 128, dtype=torch.bfloat16),
                ),
            ]
        )
    with torch.device("cpu"), FakeTensorMode(allow_non_fake_inputs=True):
        owners = [
            torch.full(shape, fill, dtype=dtype)
            for _, shape, dtype, fill in model.get_cache_owner_layouts(4, 3)
        ]
        auxiliary_shapes = [(4, 16, 1, 128), (3, 8, 32), (3, 8)]
        expected_shapes = (
            [(4, 128, 4, 2, 128)] + auxiliary_shapes
            if cache_dtype == "auto"
            else [(4, 128, 2, 4, 128)] + auxiliary_shapes
        )
        assert [tuple(owner.shape) for owner in owners] == expected_shapes
        model.bind_cache_owners(owners)
        metadata = QSAMetadata(
            torch.empty(3, dtype=torch.int32),
            torch.empty(2, dtype=torch.int32),
            torch.empty(2, dtype=torch.int32),
            torch.empty(2, 2, dtype=torch.int32),
            torch.empty(2, 2, dtype=torch.int32),
        )
        output, selected = model.forward_with_indices(
            torch.empty(7, 128, dtype=torch.bfloat16),
            torch.empty(7, dtype=torch.int64),
            metadata,
        )
        assert output.shape == (7, 128)
        assert selected.shape == (7, 135)
        assert model.rope_cache.shape == (256, 128)
        specs = model.get_auxiliary_cache_specs()
        assert specs["compressed_k"].tokens_per_state == 8
        assert specs["compressed_k"].head_size == 32
        assert specs["raw_ring"].block_size == 8
        main = model.get_kv_cache_spec(None)
        assert main.head_size == 64 and main.num_kv_heads == 4
        if cache_dtype != "auto":
            from vllm.v1.kv_cache_interface import KVQuantMode

            assert main.kv_quant_mode == KVQuantMode.FP8_PER_TENSOR
            assert main.page_size_bytes == 128 * 4 * 128 * 2


def bf(x):
    return np.asarray(x, ml_dtypes.bfloat16).astype(np.float32)


def norm(x, w, eps=1e-6):
    x = np.asarray(x, np.float32)
    return bf(
        x
        / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        * (1 + np.asarray(w, np.float32))
    )


def round64(x):
    """Direct FP64->BF16 rounding, avoiding FP32 midpoint double rounding."""
    x = np.asarray(x, np.float64)
    m = x.astype(np.float32)
    tie = (m.view(np.uint32) & 65535) == 32768
    m = np.where(
        tie & (m.astype(np.float64) < x),
        np.nextafter(m, np.float32(np.inf)),
        np.where(
            tie & (m.astype(np.float64) > x), np.nextafter(m, np.float32(-np.inf)), m
        ),
    )
    return bf(m)


def rope_oracle(x, positions, cache, index=True):
    cs = np.asarray(cache, np.float32)[positions]
    half = cache.shape[-1]
    shape = (len(x),) + (1,) * (x.ndim - 2) + (half,)
    c, s = cs[:, 0].reshape(shape), cs[:, 1].reshape(shape)
    a, b = x[..., :half], x[..., half : 2 * half]
    if index:
        left = round64(a.astype(np.float64) * c - bf(b * s))
        right = round64(a.astype(np.float64) * s + bf(b * c))
    else:
        left, right = bf(a * c - b * s), bf(b * c + a * s)
    return np.concatenate([left, right, x[..., 2 * half :]], -1)


def compress_oracle(raw, positions, weight, trig):
    rows = []
    for begin in range(0, len(raw) - 3, 4):
        pooled = bf(np.mean(raw[begin : begin + 4], axis=0, dtype=np.float32))
        rows.append(
            rope_oracle(norm(pooled[None], weight), positions[begin : begin + 1], trig)[
                0
            ]
        )
    return np.asarray(rows, np.float32).reshape(-1, 128)


def test_independent_rope_contracts_and_compression_order():
    rng = np.random.default_rng(33)
    raw = bf(rng.normal(size=(12, 128)))
    weight = bf(rng.normal(size=128) * 0.2)
    pos = np.arange(97, 109)
    stored = make_rope_cache(128, rotary_dim=64, theta=10000000.0).float().numpy()
    trig = stored[:, :64].reshape(128, 2, 32)
    normalized = norm(raw, weight)
    args = (
        jnp.asarray(normalized, jnp.bfloat16),
        jnp.asarray(pos),
        jnp.asarray(stored, jnp.bfloat16),
        64,
    )
    np.testing.assert_array_equal(
        np.asarray(index_rope(*args)).astype(np.float32),
        rope_oracle(normalized, pos, trig),
    )
    np.testing.assert_array_equal(
        np.asarray(main_rope(*args)).astype(np.float32),
        rope_oracle(normalized, pos, trig, False),
    )
    expected = compress_oracle(raw, pos, weight, trig)
    wrong = bf(rope_oracle(normalized, pos, trig).reshape(3, 4, 128).mean(1))
    assert np.max(np.abs(expected - wrong)) > 0.1


@pytest.mark.parametrize("dtype", ["auto", "fp8", "fp8_e4m3"])
def test_model_cache_binding_reaches_real_custom_op_schema(dtype, monkeypatch):
    # Kernel-only tests cannot detect the model passing the wrong number or
    # order of persistent owners. Fake dispatch checks the real op schema.
    from torch._subclasses.fake_tensor import FakeTensorMode

    from vllm_torchtpu.models.vllm.qwen4_exp.qsa import QSAMetadata

    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1
    )
    with torch.device("cpu"), FakeTensorMode():
        model = Qwen4ExpQSA(
            config=attention_config(),
            tp_size=1,
            tp_rank=0,
            max_model_len=8192,
            cache_dtype=dtype,
        )
        auxiliary = [
            torch.empty(4, 32, 1, 128, dtype=torch.bfloat16),
            torch.empty(3, 8, 128, dtype=torch.bfloat16),
            torch.empty(3, 8, dtype=torch.int64),
        ]
        if dtype == "auto":
            owners = [
                torch.empty(4, 128, 2, 2, 256, dtype=torch.bfloat16),
                *auxiliary,
            ]
        else:
            owners = [
                torch.empty(4, 128, 1, 4, 256, dtype=torch.float8_e4m3fn),
                *auxiliary,
            ]
        model.bind_cache_owners(owners)
        metadata = QSAMetadata(
            torch.empty(3, dtype=torch.int32),
            torch.empty(2, dtype=torch.int32),
            torch.empty(2, dtype=torch.int32),
            torch.empty(2, 2, dtype=torch.int32),
            torch.empty(2, 2, dtype=torch.int32),
        )
        output, selected = model.forward_with_indices(
            torch.empty(7, 2560, dtype=torch.bfloat16),
            torch.empty(7, dtype=torch.int64),
            metadata,
        )
        assert output.shape == (7, 2560) and output.dtype == torch.bfloat16
        assert selected.shape == (7, 2051)


@pytest.mark.parametrize(
    "tp,rank", [(1, 0), (2, 1), (4, 1), (4, 2), (8, 3), (8, 4), (8, 7)]
)
def test_checkpoint_head_packing_and_kv_replication(tp, rank, monkeypatch):
    # Only replace distributed environment discovery; real upstream loaders
    # still perform every tested slice and copy. No CPU process group needed.
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: rank
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: tp
    )
    with torch.device("cpu"):
        module = Qwen4ExpQSA(
            config=attention_config(), tp_size=tp, tp_rank=rank, max_model_len=8192
        )
        q = (
            torch.arange(12288, dtype=torch.float32)[:, None]
            .expand(-1, 2560)
            .to(torch.bfloat16)
        )
        k = (
            torch.arange(512, dtype=torch.float32)[:, None]
            .expand(-1, 2560)
            .to(torch.bfloat16)
        )
        index = (
            torch.arange(640, dtype=torch.float32)[:, None]
            .expand(-1, 2560)
            .to(torch.bfloat16)
        )
        o = (
            torch.arange(6144, dtype=torch.float32)[None]
            .expand(2560, -1)
            .to(torch.bfloat16)
        )
        module.load_weights(
            [
                ("q_proj.weight", q),
                ("k_proj.weight", k),
                ("v_proj.weight", k),
                ("indexer.index_qk_proj.weight", index),
                ("o_proj.weight", o),
            ]
        )
        width = 12288 // tp
        torch.testing.assert_close(
            module.q_proj.weight, q[rank * width : (rank + 1) * width], rtol=0, atol=0
        )
        kv_rank = rank // max(tp // 2, 1)
        kw = max(512 // tp, 256)
        torch.testing.assert_close(
            module.k_proj.weight, k[kv_rank * kw : (kv_rank + 1) * kw], rtol=0, atol=0
        )
        torch.testing.assert_close(
            module.indexer.index_qk_proj.weight, index, rtol=0, atol=0
        )
        torch.testing.assert_close(
            module.o_proj.weight,
            o[:, rank * width // 2 : (rank + 1) * width // 2],
            rtol=0,
            atol=0,
        )
        assert module.get_attn_backend().get_min_page_size(None) == 128
        assert module.get_attn_backend().is_sparse()
        assert module.get_auxiliary_cache_specs()["compressed_k"].tokens_per_state == 4
        with pytest.raises(ValueError, match="Missing"):
            module.finalize_weights()


@pytest.mark.parametrize("fp8", [False, True])
def test_tp8_checkpoint_is_sharded_before_packing(monkeypatch, fp8):
    from vllm_torchtpu import envs

    monkeypatch.setattr(envs, "VLLM_TPU_QSA_TP8", True)
    # The prefill weight precision has its own switch.
    monkeypatch.setattr(envs, "VLLM_TPU_MK_DENSE_FP8", not fp8)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_TP8_FP8", fp8)
    with torch.device("cpu"):
        model = Qwen4ExpQSA(
            config=attention_config(),
            tp_size=8,
            tp_rank=5,
            max_model_len=128,
            cache_dtype="fp8",
            pooled=True,
            prefix="model.layers.3.self_attn",
        )
        assert (model.tp_rank, model.tp_size) == (5, 8)
        assert (model.num_heads, model.num_kv_heads) == (3, 1)
        projections = {
            "q_proj.weight": (12288, 2560),
            "k_proj.weight": (512, 2560),
            "v_proj.weight": (512, 2560),
            "indexer.index_qk_proj.weight": (640, 2560),
            "o_proj.weight": (2560, 6144),
        }
        params = dict(model.named_parameters())
        for name, shape in projections.items():
            storage = params[name].data_ptr()
            checkpoint = torch.randn(shape, dtype=torch.bfloat16)
            checkpoint[0].zero_()
            assert model.load_weights([(name, checkpoint)]) == {name}
            packed = dict(model.named_parameters())[name]
            assert packed.data_ptr() == storage
            assert packed.is_contiguous()
            if name == "q_proj.weight":
                checkpoint = checkpoint[5 * 1536 : 6 * 1536]
            elif name in ("k_proj.weight", "v_proj.weight"):
                checkpoint = checkpoint[256:]
            elif name == "o_proj.weight":
                checkpoint = checkpoint[:, 5 * 768 : 6 * 768]
            projection = model.get_submodule(name.removesuffix(".weight"))
            if not fp8:
                assert packed.dtype == torch.bfloat16
                assert torch.equal(packed, checkpoint.T)
                assert projection.weight_scale is None
                continue
            assert packed.dtype == torch.float8_e4m3fn
            assert dict(projection.named_buffers()).keys() == {"weight_scale"}
            assert projection.weight_scale.dtype == torch.float32
            scale = checkpoint.float().abs().amax(dim=1) / 448.0
            scale[scale == 0] = 1.0
            assert torch.equal(projection.weight_scale, scale)
            reference = (checkpoint.float() / scale[:, None]).to(torch.float8_e4m3fn)
            assert torch.equal(packed.T.float(), reference.float())


def test_tp8_packed_projection_kn_bridge(monkeypatch):
    """Megakernel `kn()` extracts exact [K, N] BF16 weights from `_PackedProjection`
    (zero-copy in BF16 mode, column-dequantized in `VLLM_TPU_QSA_TP8_FP8=1` mode)."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.megakernel_runtime.qwen38_weights import kn

    monkeypatch.setattr(envs, "VLLM_TPU_QSA_TP8", True)
    for fp8 in (False, True):
        monkeypatch.setattr(envs, "VLLM_TPU_QSA_TP8_FP8", fp8)
        with torch.device("cpu"):
            model = Qwen4ExpQSA(
                config=attention_config(),
                tp_size=8,
                tp_rank=3,
                max_model_len=128,
                cache_dtype="fp8",
                pooled=True,
                prefix="model.layers.3.self_attn",
            )
            q_ckpt = torch.randn((12288, 2560), dtype=torch.bfloat16)
            o_ckpt = torch.randn((2560, 6144), dtype=torch.bfloat16)
            model.load_weights([("q_proj.weight", q_ckpt), ("o_proj.weight", o_ckpt)])
            q_kn = kn(model.q_proj, 2560, 1536)
            o_kn = kn(model.o_proj, 768, 2560)
            assert q_kn.shape == (2560, 1536) and q_kn.dtype == torch.bfloat16
            assert o_kn.shape == (768, 2560) and o_kn.dtype == torch.bfloat16
            q_ref = q_ckpt[3 * 1536 : 4 * 1536].T
            o_ref = o_ckpt[:, 3 * 768 : 4 * 768].T
            if not fp8:
                assert torch.equal(q_kn, q_ref)
                assert torch.equal(o_kn, o_ref)
            else:
                assert (
                    torch.nn.functional.cosine_similarity(
                        q_kn.float().flatten(), q_ref.float().flatten(), dim=0
                    )
                    > 0.999
                )
                assert (
                    torch.nn.functional.cosine_similarity(
                        o_kn.float().flatten(), o_ref.float().flatten(), dim=0
                    )
                    > 0.999
                )


def test_tp8_env_safeguards_rp_graph_microbatch_and_megakernel_config(monkeypatch):
    """Under exp-711g77y4i0's c32 env vars + `VLLM_TPU_QSA_TP8=1`:
    1) `Qwen4ExpBackboneRP` (`replicated_token_shard_enabled` /
       `decode_req_shard_enabled`) is enabled when SparseCore all-gather offload
       is off (c32 recipe) and blocked when SparseCore all-gather offload is on,
       while `microbatch_enabled` stays disabled under TP8;
    2) `validate_config` permits `VLLM_TPU_MEGAKERNEL` with `whole=1` + `WHOLE_L47=1`,
       and rejects segment-only MK or `MAIN_KV_DCP=2`."""
    from tests.models.vllm.test_qwen4_exp_parallel import config as build_cfg
    from vllm_torchtpu import envs
    from vllm_torchtpu.models.vllm.qwen4_exp import config as qcfg
    from vllm_torchtpu.models.vllm.qwen4_exp import sequence_parallel as sp

    monkeypatch.setenv(
        "LIBTPU_INIT_ARGS",
        "--xla_tpu_enable_sparse_core_collective_offload_reduce_scatter=true "
        "--xla_tpu_enable_sparse_core_collective_offload_all_gather=false",
    )
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_TP8", True)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD", True)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_DECODE_INDEXER_REQ_SHARD", True)
    monkeypatch.setattr(envs, "VLLM_TPU_SP_MICROBATCH_OVERLAP", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MAMBA_TAIL_FOLD", False)
    sp._microbatch_decision = None
    try:
        assert sp.replicated_token_shard_enabled() is True
        assert sp.decode_req_shard_enabled() is True
        assert sp.microbatch_enabled() is False
        for b_rp in (64, 96, 128, 256, 384, 512):
            assert sp.replicated_token_shard_eligible(b_rp, 8, 32) or (
                sp.decode_req_shard_eligible(b_rp, 8, 4)
            )
    finally:
        sp._microbatch_decision = None

    monkeypatch.setenv(
        "LIBTPU_INIT_ARGS",
        "--xla_tpu_enable_sparse_core_collective_offload_all_gather=true",
    )
    assert sp.replicated_token_shard_enabled() is False
    assert sp.decode_req_shard_enabled() is False

    cfg = build_cfg()
    cfg.parallel_config.tensor_parallel_size = 8
    cfg.parallel_config.data_parallel_size = 1
    cfg.parallel_config.enable_expert_parallel = True
    cfg.cache_config.cache_dtype = "fp8"
    monkeypatch.setenv("TPU_VLLM_ENABLE_UNIFIED_BLOCK_POOL", "1")
    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "0")
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_MAIN_KV_DCP", 0)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_WHOLE_L47", True)
    monkeypatch.setattr(
        envs,
        "VLLM_TPU_MEGAKERNEL",
        "whole=1,wholeshard=1,wholeunion=1,wholerows=128,wholephys=1",
    )
    # Valid whole-step MK + TP8 prefill configuration must pass cleanly.
    qcfg.validate_config(cfg)

    # Segment-only MK (whole=0) must be rejected under TP8.
    monkeypatch.setattr(envs, "VLLM_TPU_MEGAKERNEL", "buckets=16:64")
    with pytest.raises(ValueError, match="whole=1 and VLLM_TPU_MK_WHOLE_L47=1"):
        qcfg.validate_config(cfg)

    # whole=1 without WHOLE_L47=1 must also be rejected under TP8.
    monkeypatch.setattr(envs, "VLLM_TPU_MEGAKERNEL", "whole=1,wholerows=128")
    monkeypatch.setattr(envs, "VLLM_TPU_MK_WHOLE_L47", False)
    with pytest.raises(ValueError, match="whole=1 and VLLM_TPU_MK_WHOLE_L47=1"):
        qcfg.validate_config(cfg)

    # DCP=2 without compressed DCP must be permitted under TP8; compressed DCP
    # must be rejected.
    monkeypatch.setattr(envs, "VLLM_TPU_MEGAKERNEL", "whole=1,wholerows=128")
    monkeypatch.setattr(envs, "VLLM_TPU_MK_WHOLE_L47", True)
    monkeypatch.setenv("VLLM_TPU_QSA_MAIN_KV_DCP", "2")
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_MAIN_KV_DCP", 2)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_COMPRESSED_DCP", False)
    qcfg.validate_config(cfg)

    monkeypatch.setattr(envs, "VLLM_TPU_QSA_COMPRESSED_DCP", True)
    with pytest.raises(ValueError, match="no compressed DCP"):
        qcfg.validate_config(cfg)


@pytest.mark.parametrize("fp8", [False, True])
def test_tp8_bind_pool_real_jax_op_and_symbolic_trace(monkeypatch, fp8):
    """Register the real `pallas.jax_op` (`build_tp8_qsa_op`) via `bind_pool` with
    zero mocking (verifying `torch_tpu._internal.pallas._verify_signature`,
    `_infer_static_argnums`, and `torch.library` schema inference on both omitted
    and populated FP8 weight scales), then trace `forward_with_indices` under
    `make_fx(..., tracing_mode='symbolic')` with zero token-count guards."""
    from types import SimpleNamespace

    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from vllm.forward_context import override_forward_context

    from vllm_torchtpu import envs
    from vllm_torchtpu.models.vllm.qwen4_exp.qsa import QSAMetadata

    monkeypatch.setattr(envs, "VLLM_TPU_QSA_TP8", True)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_TP8_FP8", fp8)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_MAIN_KV_DCP", 0)
    with torch.device("cpu"):
        layer = Qwen4ExpQSA(
            config=attention_config(),
            tp_size=8,
            tp_rank=0,
            max_model_len=3328,
            cache_dtype="fp8",
            pooled=True,
            prefix="model.layers.3.self_attn",
            max_query_len=4,
        )
        pool = torch.zeros((16, 3328, 1, 4, 256), dtype=torch.float8_e4m3fn)
        layer.bind_pool(
            pool,
            compressed_owner=("g.comp", 1),
            main_owner=("g.main", 1),
        )
        starts = torch.tensor([0, 4, 8, 8, 8], dtype=torch.int32)
        ctx = torch.tensor([12, 0, 0, 0], dtype=torch.int32)
        ring_bt = torch.tensor([[1], [2], [0], [0]], dtype=torch.int32)
        main_bt = torch.tensor([[3], [4], [0], [0]], dtype=torch.int32)
        comp_bt = torch.tensor([[5], [6], [0], [0]], dtype=torch.int32)
        attn_md = {
            "model.layers.3.self_attn.raw_ring": SimpleNamespace(block_tables=ring_bt),
            "g.main": SimpleNamespace(block_tables=main_bt),
            "g.comp": SimpleNamespace(block_tables=comp_bt),
        }
        qsa_md = QSAMetadata(
            query_start_loc=starts,
            context_lens=ctx,
            state_slots=ring_bt,
            main_block_table=main_bt,
            compressed_block_table=comp_bt,
        )

        def step(hidden, positions):
            return layer.forward_with_indices(
                hidden, positions, qsa_md, reduce=False, write_sink=False
            )

        with (
            torch.no_grad(),
            override_forward_context(SimpleNamespace(attn_metadata=attn_md)),
        ):
            ex_h = torch.zeros((16, 2560), dtype=torch.bfloat16)
            ex_p = torch.zeros((16,), dtype=torch.int32)
            shape_env = ShapeEnv()
            with FakeTensorMode(
                allow_non_fake_inputs=True, shape_env=shape_env
            ) as fake_mode:
                layer.cache_owners = (fake_mode.from_tensor(pool),)
                fh = fake_mode.from_tensor(ex_h, static_shapes=False)
                fp = fake_mode.from_tensor(ex_p, static_shapes=False)
                out, sel = step(fh, fp)
                assert out.dtype == torch.bfloat16 and out.shape[1] == 2560
                assert sel.dtype == torch.int32 and sel.shape[1] == 2051
                assert out.shape[0] == fh.shape[0] and sel.shape[0] == fh.shape[0]
                tok_sym = str(fh.shape[0])
                tok_guards = [
                    str(g.expr) for g in shape_env.guards if tok_sym in str(g.expr)
                ]
                assert not tok_guards, (
                    f"unexpected symbolic token-count guards: {tok_guards}"
                )


@pytest.mark.parametrize("fp8", [False, True])
def test_tp8_token_shard_bind_pool_and_symbolic_trace(monkeypatch, fp8):
    """Register `build_tp8_qsa_token_shard_op` via `bind_pool` and symbolically
    trace `forward_with_indices(..., token_shard=True)` across SP buckets."""
    from types import SimpleNamespace

    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from vllm.forward_context import override_forward_context

    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter.custom_ops import qsa_op
    from vllm_torchtpu.models.vllm.qwen4_exp import qsa as qsa_mod
    from vllm_torchtpu.models.vllm.qwen4_exp.qsa import QSAMetadata

    class _FakeTPGroup:
        world_size = 8
        rank_in_group = 3

        def all_gather(self, x, dim=0):
            return x.repeat(8, *([1] * (x.ndim - 1)))

    monkeypatch.setattr(envs, "VLLM_TPU_QSA_TP8", True)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_TP8_FP8", fp8)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_MAIN_KV_DCP", 0)
    monkeypatch.setattr(envs, "QWEN4_EXP_PREFILL_SP", True)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_INDEXER_TOKEN_SHARD", True)
    monkeypatch.setattr(
        qsa_op, "_all_gather_ranks", lambda x, g: g.all_gather(x.unsqueeze(0), dim=0)
    )

    import vllm.distributed as vdist

    monkeypatch.setattr(vdist, "get_tp_group", lambda: _FakeTPGroup())
    with torch.device("cpu"):
        layer = Qwen4ExpQSA(
            config=attention_config(),
            tp_size=8,
            tp_rank=3,
            max_model_len=262144,
            cache_dtype="fp8",
            pooled=True,
            prefix="model.layers.3.self_attn",
            max_query_len=4,
            max_num_seqs=32,
        )
        assert layer.token_shard is True
        assert layer.replicated_token_shard is False
        pool = torch.zeros((16, 512, 1, 4, 256), dtype=torch.float8_e4m3fn)
        layer.bind_pool(
            pool,
            compressed_owner=("g.comp", 1),
            main_owner=("g.main", 1),
        )
        assert layer._tp8_token_shard_op is not None
        reqs = 32
        starts = torch.zeros(reqs + 1, dtype=torch.int32)
        starts[1:] = 1024
        ctx = torch.zeros(reqs, dtype=torch.int32)
        ring_bt = torch.zeros((reqs, 1), dtype=torch.int32)
        main_bt = torch.zeros((reqs, 515), dtype=torch.int32)
        comp_bt = torch.zeros((reqs, 515), dtype=torch.int32)
        attn_md = {
            "model.layers.3.self_attn.raw_ring": SimpleNamespace(block_tables=ring_bt),
            "g.main": SimpleNamespace(block_tables=main_bt),
            "g.comp": SimpleNamespace(block_tables=comp_bt),
        }
        qsa_md = QSAMetadata(
            query_start_loc=starts,
            context_lens=ctx,
            state_slots=ring_bt,
            main_block_table=main_bt,
            compressed_block_table=comp_bt,
        )

        def step(hidden, positions):
            return qsa_mod.Qwen4ExpQSA.forward_with_indices(
                layer,
                hidden,
                positions,
                qsa_md,
                reduce=False,
                token_shard=True,
                write_sink=False,
            )

        with (
            torch.no_grad(),
            override_forward_context(SimpleNamespace(attn_metadata=attn_md)),
        ):
            for n_tok in (1024, 3072, 8192):
                ex_h = torch.zeros((n_tok, 2560), dtype=torch.bfloat16)
                ex_p = torch.zeros((n_tok,), dtype=torch.int32)
                shape_env = ShapeEnv()
                with FakeTensorMode(
                    allow_non_fake_inputs=True, shape_env=shape_env
                ) as fake_mode:
                    layer.cache_owners = (fake_mode.from_tensor(pool),)
                    layer.token_shard_index = fake_mode.from_tensor(
                        torch.tensor([3], dtype=torch.int32)
                    )
                    fh = fake_mode.from_tensor(ex_h, static_shapes=False)
                    fp = fake_mode.from_tensor(ex_p, static_shapes=False)
                    out, sel = step(fh, fp)
                    assert out.dtype == torch.bfloat16
                    assert out.shape == (fh.shape[0], 2560)
                    assert sel.dtype == torch.int32 and sel.shape == (fh.shape[0], 2051)


def test_tp8_replicated_token_shard_backbone_rp_symbolic_trace(monkeypatch):
    """Verify `Qwen4ExpBackboneRP` builds `_tp8_token_shard_op` when SP is off
    (or for non-SP buckets 64..512) and symbolically traces all RP buckets
    (64, 96, 128, 256, 384, 512) without specializing on `tokens // 8 > 32`."""
    from types import SimpleNamespace

    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from vllm.forward_context import override_forward_context

    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter.custom_ops import qsa_op
    from vllm_torchtpu.models.vllm.qwen4_exp import qsa as qsa_mod
    from vllm_torchtpu.models.vllm.qwen4_exp.qsa import QSAMetadata

    class _FakeTPGroup:
        world_size = 8
        rank_in_group = 5

        def all_gather(self, x, dim=0):
            return x.repeat(8, *([1] * (x.ndim - 1)))

    monkeypatch.setenv(
        "LIBTPU_INIT_ARGS",
        "--xla_tpu_enable_sparse_core_collective_offload_all_gather=false",
    )
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_TP8", True)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_TP8_FP8", False)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_MAIN_KV_DCP", 0)
    monkeypatch.setattr(envs, "QWEN4_EXP_PREFILL_SP", False)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_PREFILL_REPLICATED_TOKEN_SHARD", True)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_DECODE_INDEXER_REQ_SHARD", True)
    monkeypatch.setattr(
        qsa_op, "_all_gather_ranks", lambda x, g: g.all_gather(x.unsqueeze(0), dim=0)
    )

    import vllm.distributed as vdist

    monkeypatch.setattr(vdist, "get_tp_group", lambda: _FakeTPGroup())
    with torch.device("cpu"):
        layer = Qwen4ExpQSA(
            config=attention_config(),
            tp_size=8,
            tp_rank=5,
            max_model_len=262144,
            cache_dtype="fp8",
            pooled=True,
            prefix="model.layers.3.self_attn",
            max_query_len=4,
            max_num_seqs=32,
        )
        assert layer.token_shard is False
        assert layer.replicated_token_shard is True
        pool = torch.zeros((16, 512, 1, 4, 256), dtype=torch.float8_e4m3fn)
        layer.bind_pool(
            pool,
            compressed_owner=("g.comp", 1),
            main_owner=("g.main", 1),
        )
        assert layer._tp8_token_shard_op is not None
        reqs = 32
        starts = torch.zeros(reqs + 1, dtype=torch.int32)
        starts[1:] = 64
        ctx = torch.zeros(reqs, dtype=torch.int32)
        ring_bt = torch.zeros((reqs, 1), dtype=torch.int32)
        main_bt = torch.zeros((reqs, 515), dtype=torch.int32)
        comp_bt = torch.zeros((reqs, 515), dtype=torch.int32)
        attn_md = {
            "model.layers.3.self_attn.raw_ring": SimpleNamespace(block_tables=ring_bt),
            "g.main": SimpleNamespace(block_tables=main_bt),
            "g.comp": SimpleNamespace(block_tables=comp_bt),
        }
        qsa_md = QSAMetadata(
            query_start_loc=starts,
            context_lens=ctx,
            state_slots=ring_bt,
            main_block_table=main_bt,
            compressed_block_table=comp_bt,
        )

        with (
            torch.no_grad(),
            override_forward_context(SimpleNamespace(attn_metadata=attn_md)),
        ):
            for n_tok in (64, 96, 128, 256, 384, 512):
                ex_h = torch.zeros((n_tok, 2560), dtype=torch.bfloat16)
                ex_p = torch.zeros((n_tok,), dtype=torch.int32)
                shape_env = ShapeEnv()
                with FakeTensorMode(
                    allow_non_fake_inputs=True, shape_env=shape_env
                ) as fake_mode:
                    layer.cache_owners = (fake_mode.from_tensor(pool),)
                    layer.token_shard_index = fake_mode.from_tensor(
                        torch.tensor([5], dtype=torch.int32)
                    )
                    fh = fake_mode.from_tensor(ex_h, static_shapes=False)
                    fp = fake_mode.from_tensor(ex_p, static_shapes=False)
                    out, sel = qsa_mod.Qwen4ExpQSA.forward_with_indices(
                        layer,
                        fh,
                        fp,
                        qsa_md,
                        reduce=False,
                        token_shard=True,
                        write_sink=False,
                    )
                    assert out.shape == (fh.shape[0], 2560)
                    assert sel.shape == (fh.shape[0], 2051)
                    tok_sym = fh.shape[0].node.expr
                    for rp_bucket in (64, 96, 128, 256, 384, 512):
                        failed = [
                            str(g.expr)
                            for g in shape_env.guards
                            if tok_sym in g.expr.free_symbols
                            and not bool(g.expr.subs(tok_sym, rp_bucket))
                        ]
                        assert not failed, (
                            f"trace at {n_tok} specialized against RP bucket "
                            f"{rp_bucket}: {failed}"
                        )


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("head_exchange", [False, True])
def test_tp8_dcp2_token_shard_bind_pool_and_symbolic_trace(
    monkeypatch, fp8, head_exchange
):
    """Register `build_tp8_qsa_dcp_op` and `build_tp8_qsa_token_shard_dcp_op`
    via `bind_pool` under `VLLM_TPU_QSA_MAIN_KV_DCP=2` and symbolically trace
    both `return_selected=False` and `return_selected=True` across SP buckets."""
    from types import SimpleNamespace

    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv
    from vllm.forward_context import override_forward_context

    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter.custom_ops import qsa_op
    from vllm_torchtpu.models.vllm.qwen4_exp import qsa as qsa_mod
    from vllm_torchtpu.models.vllm.qwen4_exp.qsa import QSAMetadata

    class _FakeTPGroup:
        world_size = 8
        rank_in_group = 3

        def all_gather(self, x, dim=0):
            reps = [1] * x.ndim
            reps[dim] = 8
            return x.repeat(*reps)

    class _FakePairGroup:
        world_size = 2
        rank_in_group = 1

        def all_gather(self, x, dim=0):
            reps = [1] * x.ndim
            reps[dim] = 2
            return x.repeat(*reps)

    monkeypatch.setattr(envs, "VLLM_TPU_QSA_TP8", True)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_TP8_FP8", fp8)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_MAIN_KV_DCP", 2)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_COMPRESSED_DCP", False)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_DCP_HEAD_EXCHANGE", head_exchange)
    monkeypatch.setattr(envs, "QWEN4_EXP_PREFILL_SP", True)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_INDEXER_TOKEN_SHARD", True)
    qsa_op._tp8_dcp_ops.cache_clear()
    monkeypatch.setattr(
        qsa_op, "_all_gather_ranks", lambda x, g: g.all_gather(x.unsqueeze(0), dim=0)
    )
    monkeypatch.setattr(qsa_op, "_all_to_all", lambda x, g: x)

    import vllm.distributed as vdist

    monkeypatch.setattr(vdist, "get_tp_group", lambda: _FakeTPGroup())
    monkeypatch.setattr(qsa_mod, "main_kv_dcp_group", lambda dcp: _FakePairGroup())
    with torch.device("cpu"):
        layer = Qwen4ExpQSA(
            config=attention_config(),
            tp_size=8,
            tp_rank=3,
            max_model_len=262144,
            cache_dtype="fp8",
            pooled=True,
            prefix="model.layers.3.self_attn",
            max_query_len=4,
            max_num_seqs=32,
        )
        assert layer.main_kv_dcp == 2
        pool = torch.zeros((16, 512, 1, 4, 256), dtype=torch.float8_e4m3fn)
        layer.bind_pool(
            pool,
            compressed_owner=("g.comp", 1),
            main_owner=("g.main", 1),
        )
        assert layer._tp8_dcp_op is not None
        assert layer._tp8_token_shard_dcp_op is not None
        reqs = 32
        starts = torch.zeros(reqs + 1, dtype=torch.int32)
        starts[1:] = 1024
        ctx = torch.zeros(reqs, dtype=torch.int32)
        ring_bt = torch.zeros((reqs, 1), dtype=torch.int32)
        main_bt = torch.zeros((reqs, 258), dtype=torch.int32)
        comp_bt = torch.zeros((reqs, 515), dtype=torch.int32)
        attn_md = {
            "model.layers.3.self_attn.raw_ring": SimpleNamespace(block_tables=ring_bt),
            "g.main": SimpleNamespace(block_tables=main_bt),
            "g.comp": SimpleNamespace(block_tables=comp_bt),
        }
        qsa_md = QSAMetadata(
            query_start_loc=starts,
            context_lens=ctx,
            state_slots=ring_bt,
            main_block_table=main_bt,
            compressed_block_table=comp_bt,
        )
        with (
            torch.no_grad(),
            override_forward_context(SimpleNamespace(attn_metadata=attn_md)),
        ):
            for ret_sel in (False, True):
                for use_shard, n_tok in ((False, 16), (True, 1024), (True, 8192)):
                    ex_h = torch.zeros((n_tok, 2560), dtype=torch.bfloat16)
                    ex_p = torch.zeros((n_tok,), dtype=torch.int32)
                    shape_env = ShapeEnv()
                    with FakeTensorMode(
                        allow_non_fake_inputs=True, shape_env=shape_env
                    ) as fake_mode:
                        layer.cache_owners = (fake_mode.from_tensor(pool),)
                        layer.token_shard_index = fake_mode.from_tensor(
                            torch.tensor([3], dtype=torch.int32)
                        )
                        layer.dcp_rank = fake_mode.from_tensor(
                            torch.tensor([1], dtype=torch.int32)
                        )
                        fh = fake_mode.from_tensor(ex_h, static_shapes=False)
                        fp = fake_mode.from_tensor(ex_p, static_shapes=False)
                        out, sel = qsa_mod.Qwen4ExpQSA.forward_with_indices(
                            layer,
                            fh,
                            fp,
                            qsa_md,
                            reduce=False,
                            token_shard=use_shard,
                            write_sink=False,
                            return_selected=ret_sel,
                        )
                        assert out.dtype == torch.bfloat16
                        assert out.shape == (fh.shape[0], 2560)
                        if ret_sel:
                            assert sel.shape == (fh.shape[0], 2051)
                        else:
                            assert sel.shape == (0, 0)
