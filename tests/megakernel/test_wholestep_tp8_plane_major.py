# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""TP8 plane-major QSA prefill <-> whole-step decode megakernel parity tests (CPU)."""

from __future__ import annotations

import logging
import sys
import types
from types import SimpleNamespace

try:
    import vllm.logger  # noqa: F401
except ImportError:
    _vllm = types.ModuleType("vllm")
    _envs = types.ModuleType("vllm.envs")
    _envs.VLLM_KV_CACHE_LAYOUT = "NHD"
    _logger = types.ModuleType("vllm.logger")

    def _init_logger(name):
        log = logging.getLogger(name)
        log.warning_once = log.info_once = log.debug_once = log.warning
        return log

    _logger.init_logger = _init_logger
    _vllm.envs, _vllm.logger = _envs, _logger
    sys.modules.update({"vllm": _vllm, "vllm.envs": _envs, "vllm.logger": _logger})

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from vllm_torchtpu import envs
from vllm_torchtpu.kernels.qwen4_exp import pooled_qsa
from vllm_torchtpu.kernels.qwen4_exp.qsa import produce_kv
from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import attention as tp8_attn
from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import kv_prefill
from vllm_torchtpu.megakernel import planner, vmem
from vllm_torchtpu.megakernel.blocks.qsa_attn.block import MICRO, TILE, attend_row
from vllm_torchtpu.megakernel.exec_spec import ExecSpec
from vllm_torchtpu.megakernel.models import qwen38
from vllm_torchtpu.megakernel.wholestep import union_attn as ua
from vllm_torchtpu.megakernel.wholestep.spec import wholestep_spec
from vllm_torchtpu.megakernel_runtime.qwen38_gdn_state import Qwen38GdnPoolLayout
from vllm_torchtpu.megakernel_runtime.qwen38_wholestep_cache import (
    QSALayerCache,
    wholestep_qsa_writes,
)
from vllm_torchtpu.megakernel_runtime.qwen38_wholestep_inputs import ring_page_ids

PAGE_ROWS = 512
PER_PAGE = PAGE_ROWS // MICRO  # 128 groups per 512-token page
HEAD_DIM = 256
IDX_DIM = 128
ROTARY = 64
EPS = 1e-6


def _make_trig(max_pos: int = 2048) -> jax.Array:
    inv = 1.0 / (10_000_000.0 ** (np.arange(0, ROTARY, 2) / ROTARY))
    ang = np.arange(max_pos)[:, None] * inv[None]
    out = np.zeros((max_pos, 128), np.float32)
    out[:, : ROTARY // 2] = np.cos(ang)
    out[:, ROTARY // 2 : ROTARY] = np.sin(ang)
    return jnp.asarray(out.astype(ml_dtypes.bfloat16))


def _token_major_to_plane_major(pool_tm: np.ndarray) -> np.ndarray:
    """Convert `[pages, P, 1, 4, 256]` uint8/fp8 from token-major `[K0, V0, K1, V1]`
    per token row to MR !27 plane-major `[4_planes, P//4, 1, 4_tokens, 256]`."""
    pages, p, _, comp, d = pool_tm.shape
    assert (p, comp, d) == (PAGE_ROWS, 4, HEAD_DIM)
    grouped = pool_tm.reshape(pages, PER_PAGE, MICRO, 1, 4, d)
    return np.transpose(grouped, (0, 4, 1, 3, 2, 5)).reshape(pages, p, 1, 4, d)


@pytest.fixture
def pallas_interpret(monkeypatch):
    original = pl.pallas_call
    monkeypatch.setattr(
        pl, "pallas_call", lambda *a, **k: original(*a, **{**k, "interpret": True})
    )
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion.TPU_7X, 1)
    monkeypatch.setattr(pltpu, "get_tpu_info", lambda: info)


@pytest.mark.parametrize("off", [0, 1])
def test_plane_major_attend_row_parity(pallas_interpret, off: int):
    rng = np.random.default_rng(100 + off)
    num_pages = 8
    raw_u8 = rng.integers(
        0, 120, size=(num_pages, PAGE_ROWS, 1, 4, HEAD_DIM), dtype=np.uint8
    )
    pool_tm = jnp.asarray(raw_u8.view(ml_dtypes.float8_e4m3fn))
    pool_pm = jnp.asarray(
        _token_major_to_plane_major(raw_u8).view(ml_dtypes.float8_e4m3fn)
    )

    nrows, nh, budget = 4, 3, 128
    q = jnp.asarray(rng.standard_normal((nrows, nh, HEAD_DIM)) * 0.2, jnp.bfloat16)
    gate = jnp.asarray(rng.standard_normal((nrows, nh, HEAD_DIM)) * 0.2, jnp.bfloat16)
    table = jnp.asarray([[2, 5, 1, 6]], jnp.int32)
    sel = np.zeros((nrows, budget + 4), np.int32)
    for r in range(nrows):
        chosen = np.sort(rng.choice(4 * PER_PAGE, size=90, replace=False))
        sel[r, :90] = chosen
    pages = jnp.asarray(sel, jnp.int32)
    kv_len = jnp.asarray([90 * 4, 65 * 4, 0, 12 * 4], jnp.int32)
    rk = jnp.asarray(rng.standard_normal((8, HEAD_DIM)) * 0.5, jnp.float32)
    rv = jnp.asarray(rng.standard_normal((8, HEAD_DIM)) * 0.5, jnp.float32)

    def run(pool_arr: jax.Array, pm: bool) -> np.ndarray:
        ring_rows = 2 * (TILE // MICRO) if pm else TILE

        def kernel(
            tab_ref,
            pg_ref,
            kvl_ref,
            off_ref,
            pool_ref,
            q_ref,
            g_ref,
            rk_ref,
            rv_ref,
            out_ref,
            ring_ref,
            sems,
        ):
            g0, pre = jnp.int32(0), jnp.int32(0)
            srow = jax.lax.broadcasted_iota(jnp.int32, (1, 8), 1)
            scol = jax.lax.broadcasted_iota(jnp.int32, (8, 1), 0)
            ok_r = (srow < 3) | (srow == 4) | (srow == 5)
            ok_c = (scol < 3) | (scol == 4) | (scol == 5)
            for r in range(nrows):
                y, g0, pre = attend_row(
                    r,
                    g0,
                    pre,
                    nrows=nrows,
                    pool=pool_ref,
                    ring=ring_ref,
                    sems=sems,
                    pages=pg_ref,
                    kv_len=kvl_ref,
                    table=tab_ref,
                    rows_per_req=nrows,
                    table_row_base=0,
                    q=q_ref[r],
                    gate=g_ref[r],
                    off=off_ref[0],
                    scale_k=jnp.float32(0.5),
                    scale_v=jnp.float32(1.25),
                    sm_scale=HEAD_DIM**-0.5,
                    interpret=True,
                    recent=(rk_ref[...], rv_ref[...], ok_r, ok_c),
                    plane_major=pm,
                )
                out_ref[r] = y

        hbm = pl.BlockSpec(memory_space=pltpu.HBM)
        vmem_in = pl.BlockSpec(memory_space=pltpu.VMEM)
        res = pl.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=4,
                grid=(1,),
                in_specs=[hbm, vmem_in, vmem_in, vmem_in, vmem_in],
                out_specs=pl.BlockSpec((nrows, nh, HEAD_DIM), lambda *_: (0, 0, 0)),
                scratch_shapes=[
                    pltpu.VMEM((2, ring_rows, 1, 4, HEAD_DIM), pool_arr.dtype),
                    pltpu.SemaphoreType.DMA((2,)),
                ],
            ),
            out_shape=jax.ShapeDtypeStruct((nrows, nh, HEAD_DIM), jnp.float32),
            interpret=True,
        )(
            table,
            pages,
            kv_len,
            jnp.asarray([off], jnp.int32),
            pool_arr,
            q,
            gate,
            rk,
            rv,
        )
        return np.asarray(res)

    out_tm = run(pool_tm, False)
    out_pm = run(pool_pm, True)
    np.testing.assert_array_equal(out_pm, out_tm)


@pytest.mark.parametrize("off", [0, 1])
@pytest.mark.parametrize("phys", [False, True])
@pytest.mark.parametrize("split_cfg", [None, (1, 4)])
def test_plane_major_union_attend_request_parity(
    pallas_interpret, off: int, phys: bool, split_cfg
):
    rng = np.random.default_rng(200 + off * 10 + int(phys))
    num_pages = 6
    raw_u8 = rng.integers(
        0, 120, size=(num_pages, PAGE_ROWS, 1, 4, HEAD_DIM), dtype=np.uint8
    )
    pool_tm = jnp.asarray(raw_u8.view(ml_dtypes.float8_e4m3fn))
    pool_pm = jnp.asarray(
        _token_major_to_plane_major(raw_u8).view(ml_dtypes.float8_e4m3fn)
    )

    T, nh, ku = 4, 3, 256
    n_union = 70  # 2 tiles (64 + 6 groups)
    chosen = np.sort(rng.choice(3 * PER_PAGE, size=n_union, replace=False))
    ids_np = np.zeros((1, ku + 128), np.int32)
    ids_np[0, :n_union] = chosen
    codes_np = np.zeros((1, ku), np.int32)
    codes_np[0, :n_union] = rng.integers(1, 16, size=n_union, dtype=np.int32)
    table_np = np.zeros((1, 128), np.int32)
    table_np[0, :3] = [3, 5, 1]

    q = jnp.asarray(rng.standard_normal((T, nh, HEAD_DIM)) * 0.2, jnp.bfloat16)
    gate = jnp.asarray(rng.standard_normal((T, nh, HEAD_DIM)) * 0.2, jnp.bfloat16)
    rk = jnp.asarray(rng.standard_normal((8, HEAD_DIM)) * 0.4, jnp.float32)
    rv = jnp.asarray(rng.standard_normal((8, HEAD_DIM)) * 0.4, jnp.float32)

    def run(pool_arr: jax.Array, pm: bool):
        ids_in = jnp.asarray(ids_np, jnp.int32)
        tab_in = jnp.asarray(table_np, jnp.int32)
        if phys:
            phys_0 = ua.physical_ids(ids_in[:, :128], tab_in, PER_PAGE, plane_major=pm)
            phys_1 = ua.physical_ids(
                ids_in[:, 128:256], tab_in, PER_PAGE, plane_major=pm
            )
            tail_z = jnp.zeros((1, 128), jnp.int32)
            ids_in = jnp.concatenate([phys_0, phys_1, tail_z], axis=1)
        ring_rows = 2 * ua.GROUPS_PER_TILE if pm else TILE

        def kernel(
            ids_ref,
            tab_ref,
            nu_ref,
            off_ref,
            pool_ref,
            codes_ref,
            q_ref,
            g_ref,
            rk_ref,
            rv_ref,
            out_ref,
            lse_ref,
            ring_ref,
            sems,
        ):
            qs = [q_ref[t] for t in range(T)]
            gs = [g_ref[t] for t in range(T)]
            srow = jax.lax.broadcasted_iota(jnp.int32, (1, 8), 1)
            scol = jax.lax.broadcasted_iota(jnp.int32, (8, 1), 0)
            ok_r = [srow <= t + 2 for t in range(T)]
            ok_a = scol <= T + 1
            res = ua.attend_request(
                T=T,
                nh=nh,
                pool=pool_ref,
                ring=ring_ref,
                sems=sems,
                ids=ids_ref,
                codes=codes_ref,
                n_union=nu_ref[0],
                table=tab_ref,
                table_row=0,
                qs=qs,
                gates=gs,
                has=[jnp.bool_(True)] * T,
                off=off_ref[0],
                scale_k=jnp.float32(0.75),
                scale_v=jnp.float32(0.5),
                sm_scale=HEAD_DIM**-0.5,
                interpret=True,
                recent=(rk_ref[...], rv_ref[...], ok_r, ok_a),
                phys=phys,
                split=split_cfg,
                plane_major=pm,
            )
            for t in range(T):
                if split_cfg is not None:
                    out_ref[t] = res[t][0]
                    lse_ref[t] = jnp.broadcast_to(res[t][1], (nh, 128))
                else:
                    out_ref[t] = res[t]
                    lse_ref[t] = jnp.zeros((nh, 128), jnp.float32)

        hbm = pl.BlockSpec(memory_space=pltpu.HBM)
        vmem_in = pl.BlockSpec(memory_space=pltpu.VMEM)
        out, lse = pl.pallas_call(
            kernel,
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=4,
                grid=(1,),
                in_specs=[hbm, vmem_in, vmem_in, vmem_in, vmem_in, vmem_in],
                out_specs=[
                    pl.BlockSpec((T, nh, HEAD_DIM), lambda *_: (0, 0, 0)),
                    pl.BlockSpec((T, nh, 128), lambda *_: (0, 0, 0)),
                ],
                scratch_shapes=[
                    pltpu.VMEM((3, ring_rows, 1, 4, HEAD_DIM), pool_arr.dtype),
                    pltpu.SemaphoreType.DMA((3,)),
                ],
            ),
            out_shape=[
                jax.ShapeDtypeStruct((T, nh, HEAD_DIM), jnp.float32),
                jax.ShapeDtypeStruct((T, nh, 128), jnp.float32),
            ],
            interpret=True,
        )(
            ids_in,
            tab_in,
            jnp.asarray([n_union], jnp.int32),
            jnp.asarray([off], jnp.int32),
            pool_arr,
            jnp.asarray(codes_np, jnp.int32),
            q,
            gate,
            rk,
            rv,
        )
        return np.asarray(out), np.asarray(lse)

    out_tm, lse_tm = run(pool_tm, False)
    out_pm, lse_pm = run(pool_pm, True)
    np.testing.assert_array_equal(out_pm, out_tm)
    np.testing.assert_array_equal(lse_pm, lse_tm)


@pytest.mark.parametrize("stacked_flag", [True, False])
def test_wholestep_qsa_writes_plane_major_and_one_call_guard(
    pallas_interpret, monkeypatch, stacked_flag: bool
):
    """Under exp-711g77y4i0's ONE_CALL_QSA_WRITE=1 + STACKED_QSA_WRITES=1 + DCP=1,
    `wholestep_qsa_writes(token_packed_main=True)` must not leak into Token-Major
    `_verify_writes` / `write_step_cache`, and must leave the exact bytes per-layer
    `qsa_cache_writes(token_packed_main=True)` leaves across 2 verify steps with
    partial draft rejection and page-boundary crossings."""
    monkeypatch.setattr(envs, "VLLM_TPU_MK_STACKED_QSA_WRITES", stacked_flag)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_ONE_CALL_QSA_WRITE", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE", True)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_RING_SELECT", True)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_RING_DMA_BATCH", 4)

    rng = np.random.default_rng(303)
    layers = [
        QSALayerCache(
            compressed_slot=0, main_slot=0, k_scale=0.5, v_scale=1.5, main_group="g0"
        ),
        QSALayerCache(
            compressed_slot=1, main_slot=1, k_scale=0.75, v_scale=1.25, main_group="g0"
        ),
        QSALayerCache(
            compressed_slot=2, main_slot=0, k_scale=1.0, v_scale=0.5, main_group="g1"
        ),
        QSALayerCache(
            compressed_slot=3, main_slot=1, k_scale=0.25, v_scale=2.0, main_group="g1"
        ),
    ]
    L, nreq, T = len(layers), 4, 4
    num_pages = 44
    init_u8 = rng.integers(
        0, 100, size=(num_pages, PAGE_ROWS, 1, 4, HEAD_DIM), dtype=np.uint8
    )
    init_u8[0] = 0
    pool_init = jnp.asarray(init_u8.view(ml_dtypes.float8_e4m3fn))

    ring_tabs = [
        jnp.asarray(
            np.arange(1 + o * nreq, 1 + (o + 1) * nreq, dtype=np.int32).reshape(nreq, 1)
        )
        for o in range(L)
    ]
    main_g0 = jnp.asarray([[17, 18], [19, 20], [21, 22], [23, 24]], jnp.int32)
    main_g1 = jnp.asarray([[25, 26], [27, 28], [29, 30], [31, 32]], jnp.int32)
    comp_tab = jnp.asarray([[33, 34], [35, 36], [37, 38], [39, 40]], jnp.int32)
    tables = [
        (ring_tabs[0], main_g0, comp_tab),
        (ring_tabs[1], main_g0, comp_tab),
        (ring_tabs[2], main_g1, comp_tab),
        (ring_tabs[3], main_g1, comp_tab),
    ]
    norms = [
        (
            jnp.asarray(rng.standard_normal((HEAD_DIM,)) * 0.1, jnp.bfloat16),
            jnp.asarray(rng.standard_normal((IDX_DIM,)) * 0.1, jnp.bfloat16),
        )
        for _ in range(L)
    ]
    trig = _make_trig(1024)

    # mod 4 = 0, 1, 1 (crosses 512 page boundary), 3
    ctx_step1 = np.array([12, 25, 509, 63], dtype=np.int32)
    pool_seed = pool_init
    for q in range(nreq):
        c_end = int(ctx_step1[q])
        c_beg = max(0, c_end - 8)
        len_q = c_end - c_beg
        pos_q = jnp.arange(c_beg, c_end, dtype=jnp.int32)
        starts_q = jnp.asarray(
            [0 if i <= q else len_q for i in range(nreq + 1)], jnp.int32
        )
        ctx_q = jnp.asarray([c_beg if i == q else 0 for i in range(nreq)], jnp.int32)
        for o, lay in enumerate(layers):
            key_q = jnp.asarray(
                rng.standard_normal((len_q, HEAD_DIM)) * 0.3, jnp.bfloat16
            )
            val_q = jnp.asarray(
                rng.standard_normal((len_q, HEAD_DIM)) * 0.3, jnp.bfloat16
            )
            ik_q = jnp.asarray(
                rng.standard_normal((len_q, IDX_DIM)) * 0.3, jnp.bfloat16
            )
            nk, nik = norms[o]
            k, v = produce_kv(key_q, val_q, nk, pos_q, trig, EPS, ROTARY)
            pool_seed, _, _, _ = pooled_qsa.qsa_cache_writes(
                pool_seed,
                k,
                v,
                ik_q,
                pos_q,
                nik,
                trig,
                starts_q,
                ctx_q,
                tables[o][0][:, 0],
                tables[o][1],
                tables[o][2],
                compress_ratio=4,
                norm_eps=EPS,
                rotary_dim=ROTARY,
                k_scale=lay.k_scale,
                v_scale=lay.v_scale,
                compressed_slot=lay.compressed_slot,
                main_slot=lay.main_slot,
                max_query_len=len_q,
                token_packed_main=True,
            )

    # Step 1 verifies 4 tokens/req; Step 2 accepts [1, 3, 2, 1] (rejecting drafts).
    accepted = np.array([1, 3, 2, 1], dtype=np.int32)
    pool_mk = pool_seed
    pool_ref = pool_seed
    for step_idx, ctx_np in enumerate([ctx_step1, ctx_step1 + accepted]):
        context = jnp.asarray(ctx_np, jnp.int32)
        starts = jnp.arange(nreq + 1, dtype=jnp.int32) * T
        positions = jnp.asarray(
            [int(c) + t for c in ctx_np for t in range(T)], jnp.int32
        )
        rows = [
            (
                jnp.asarray(
                    rng.standard_normal((nreq * T, HEAD_DIM)) * 0.3, jnp.bfloat16
                ),
                jnp.asarray(
                    rng.standard_normal((nreq * T, HEAD_DIM)) * 0.3, jnp.bfloat16
                ),
                jnp.asarray(
                    rng.standard_normal((nreq * T, IDX_DIM)) * 0.3, jnp.bfloat16
                ),
            )
            for _ in range(L)
        ]
        from vllm_torchtpu.kernels.qwen4_exp.qsa_state import read_ring_and_tags

        rids = ring_page_ids([t[0].reshape(-1) for t in tables], nreq, nreq)
        ring_pre, tags_pre = read_ring_and_tags(
            pool_mk, rids.reshape(-1), 8 * IDX_DIM, 8 * 2
        )
        flat_tables = [
            (t[0].reshape(-1), t[1].reshape(-1), t[2].reshape(-1)) for t in tables
        ]
        pool_mk = wholestep_qsa_writes(
            pool_mk,
            rows,
            norms,
            flat_tables,
            layers,
            positions,
            trig,
            starts,
            context,
            compress_ratio=4,
            norm_eps=EPS,
            rotary_dim=ROTARY,
            max_query_len=T,
            num_requests=nreq,
            batched=True,
            ring_tags=(ring_pre, tags_pre),
            ring_ids=rids,
            trig_rows=trig[positions],
            uniform_rows=T,
            token_packed_main=True,
        )
        for o, lay in enumerate(layers):
            key, val, ik = rows[o]
            nk, nik = norms[o]
            k, v = produce_kv(key, val, nk, positions, trig, EPS, ROTARY)
            pool_ref, _, _, _ = pooled_qsa.qsa_cache_writes(
                pool_ref,
                k,
                v,
                ik,
                positions,
                nik,
                trig,
                starts,
                context,
                tables[o][0][:, 0],
                tables[o][1],
                tables[o][2],
                compress_ratio=4,
                norm_eps=EPS,
                rotary_dim=ROTARY,
                k_scale=lay.k_scale,
                v_scale=lay.v_scale,
                compressed_slot=lay.compressed_slot,
                main_slot=lay.main_slot,
                max_query_len=T,
                token_packed_main=True,
            )
        mk_bytes = np.asarray(pool_mk).view(np.uint8)
        ref_bytes = np.asarray(pool_ref).view(np.uint8)
        np.testing.assert_array_equal(
            mk_bytes, ref_bytes, err_msg=f"pool mismatch at step {step_idx}"
        )


def test_prefill_to_wholestep_decode_to_cached_prefill_roundtrip(
    pallas_interpret, monkeypatch
):
    """Cross-stage roundtrip:
    1) MR !27 `kv_prefill.project_and_write` writes a 518-token prompt (crossing page 0
       into page 1 with a 2-token partial group at 516..517) into paired plane-major;
    2) `wholestep_qsa_writes(token_packed_main=True)` appends a 4-token verify step
       (518..521) and a rolled-back 4-token verify step (accepting 3 -> 521..524);
    3) MR !27 follow-up turn (`project_and_write` + `packed_scores` + `tp8_attn.qsa`)
       hits the 525-token mixed prefix and matches a single-shot fresh reference."""
    monkeypatch.setattr(envs, "VLLM_TPU_MK_STACKED_QSA_WRITES", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_ONE_CALL_QSA_WRITE", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE", True)

    rng = np.random.default_rng(404)
    trig = _make_trig(1024)
    layers = [
        QSALayerCache(
            compressed_slot=0, main_slot=0, k_scale=0.5, v_scale=1.0, main_group="g0"
        ),
        QSALayerCache(
            compressed_slot=1, main_slot=1, k_scale=0.75, v_scale=0.5, main_group="g0"
        ),
    ]
    num_pages = 10
    pool_zero = jnp.zeros((num_pages, PAGE_ROWS, 1, 4, HEAD_DIM), jnp.float8_e4m3fn)
    main_tab = jnp.asarray([[3, 4]], jnp.int32)
    comp_tab = jnp.asarray([[5, 6]], jnp.int32)
    ring_ids = [jnp.asarray([1], jnp.int32), jnp.asarray([2], jnp.int32)]

    def rand_bf16(shape, scale):
        return jnp.asarray(rng.standard_normal(shape) * scale, jnp.bfloat16)

    wk = [rand_bf16((2560, HEAD_DIM), 0.04) for _ in range(2)]
    wv = [rand_bf16((2560, HEAD_DIM), 0.04) for _ in range(2)]
    wi = [rand_bf16((2560, 640), 0.04) for _ in range(2)]
    nk = [rand_bf16((HEAD_DIM,), 0.1) for _ in range(2)]
    niq = [rand_bf16((IDX_DIM,), 0.1) for _ in range(2)]
    nik = [rand_bf16((IDX_DIM,), 0.1) for _ in range(2)]

    # 518 prefill + 3 accepted decode1 + 4 accepted decode2 + 6 turn-2 tokens = 531.
    x_prefill = rand_bf16((518, 2560), 0.5)
    x_dec1 = rand_bf16((4, 2560), 0.5)
    x_dec2 = rand_bf16((4, 2560), 0.5)
    x_turn2 = rand_bf16((6, 2560), 0.5)

    pool_mixed = pool_zero
    for o, lay in enumerate(layers):
        kv_w = (wk[o], wv[o], wi[o], nk[o], niq[o], nik[o])
        pool_mixed, _, _, _ = kv_prefill.project_and_write(
            x_prefill,
            kv_w,
            jnp.arange(518, dtype=jnp.int32),
            trig,
            pool_mixed,
            jnp.asarray([0, 518], jnp.int32),
            jnp.asarray([0], jnp.int32),
            ring_ids[o],
            main_tab,
            comp_tab,
            k_scale=lay.k_scale,
            v_scale=lay.v_scale,
            compressed_slot=lay.compressed_slot,
            main_slot=lay.main_slot,
            max_query_len=518,
        )

    for ctx_val, x_step in ((518, x_dec1), (521, x_dec2)):
        pos_step = jnp.arange(ctx_val, ctx_val + 4, dtype=jnp.int32)
        rows_step = []
        for o in range(2):
            k_p = jnp.dot(x_step, wk[o], preferred_element_type=jnp.float32).astype(
                jnp.bfloat16
            )
            v_p = jnp.dot(x_step, wv[o], preferred_element_type=jnp.float32).astype(
                jnp.bfloat16
            )
            ik_p = jnp.dot(
                x_step, wi[o][:, 512:], preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            rows_step.append((k_p, v_p, ik_p))
        flat_tables = [
            (ring_ids[o], main_tab.reshape(-1), comp_tab.reshape(-1)) for o in range(2)
        ]
        pool_mixed = wholestep_qsa_writes(
            pool_mixed,
            rows_step,
            [(nk[0], nik[0]), (nk[1], nik[1])],
            flat_tables,
            layers,
            pos_step,
            trig,
            jnp.asarray([0, 4], jnp.int32),
            jnp.asarray([ctx_val], jnp.int32),
            compress_ratio=4,
            norm_eps=EPS,
            rotary_dim=ROTARY,
            max_query_len=4,
            num_requests=1,
            batched=True,
            uniform_rows=4,
            token_packed_main=True,
        )

    # Continuous single-shot reference over the exact 525 accepted tokens.
    x_accepted = jnp.concatenate([x_prefill, x_dec1[:3], x_dec2], axis=0)
    assert x_accepted.shape == (525, 2560)
    pool_clean = pool_zero
    for o, lay in enumerate(layers):
        kv_w = (wk[o], wv[o], wi[o], nk[o], niq[o], nik[o])
        pool_clean, _, _, _ = kv_prefill.project_and_write(
            x_accepted,
            kv_w,
            jnp.arange(525, dtype=jnp.int32),
            trig,
            pool_clean,
            jnp.asarray([0, 525], jnp.int32),
            jnp.asarray([0], jnp.int32),
            ring_ids[o],
            main_tab,
            comp_tab,
            k_scale=lay.k_scale,
            v_scale=lay.v_scale,
            compressed_slot=lay.compressed_slot,
            main_slot=lay.main_slot,
            max_query_len=525,
        )

    # Turn 2 cached prefill (positions 525..530) via `packed_scores` + `tp8_attn.qsa`.
    q_turn2 = rand_bf16((6, 3, HEAD_DIM), 0.2)
    g_turn2 = rand_bf16((6, 3, HEAD_DIM), 0.2)
    pos_turn2 = jnp.arange(525, 531, dtype=jnp.int32)
    starts_t2 = jnp.asarray([0, 6], jnp.int32)
    ctx_t2 = jnp.asarray([525], jnp.int32)

    for o, lay in enumerate(layers):
        kv_w = (wk[o], wv[o], wi[o], nk[o], niq[o], nik[o])
        outs_attn = []
        pools_after = []
        for candidate_pool in (pool_mixed, pool_clean):
            p_after, iq, req, lengths = kv_prefill.project_and_write(
                x_turn2,
                kv_w,
                pos_turn2,
                trig,
                candidate_pool,
                starts_t2,
                ctx_t2,
                ring_ids[o],
                main_tab,
                comp_tab,
                k_scale=lay.k_scale,
                v_scale=lay.v_scale,
                compressed_slot=lay.compressed_slot,
                main_slot=lay.main_slot,
                max_query_len=6,
            )
            pools_after.append(np.asarray(p_after).view(np.uint8))
            score_bits = kv_prefill.packed_scores(
                iq,
                p_after,
                comp_tab,
                starts_t2,
                ctx_t2,
                capacity=256,
                slot=lay.compressed_slot,
            )
            scores_f32 = jax.lax.bitcast_convert_type(score_bits, jnp.float32)
            order = jnp.argsort(-scores_f32, axis=-1)[:, :256]
            blocks = jnp.pad(order.astype(jnp.int32), ((0, 0), (0, 512 - 256)))
            heads = tp8_attn.qsa(
                q_turn2,
                g_turn2,
                blocks,
                lengths,
                main_tab[req],
                p_after,
                main_slot=lay.main_slot,
                k_scale=lay.k_scale,
                v_scale=lay.v_scale,
            )
            outs_attn.append(np.asarray(heads.astype(jnp.float32)))
        np.testing.assert_array_equal(
            pools_after[0],
            pools_after[1],
            err_msg=f"Turn-2 pool bytes diverged on layer {o}",
        )
        np.testing.assert_array_equal(
            outs_attn[0],
            outs_attn[1],
            err_msg=f"Turn-2 cached prefill output diverged on layer {o}",
        )


def test_tpu7x_wholestep_vmem_and_jaxpr_plane_major(monkeypatch):
    """Under exp-711g77y4i0's c32 Whole-Step flags + TP8 plane_major_kv=True:
    1) Every Whole-Step kernel bucket B in (4..64) passes VMEM budget with `qf_ring`
       halved from 2 MiB to 1 MiB;
    2) `build_wholestep_call` on an 8-device TPU7x abstract mesh builds cleanly."""
    from vllm_torchtpu.megakernel_runtime import qwen38_wholestep_call as wsc

    monkeypatch.setattr(envs, "VLLM_TPU_QSA_TP8", True)
    monkeypatch.setattr(envs, "VLLM_TPU_QSA_MAIN_KV_DCP", 0)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_WHOLE_L45", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_WHOLE_L47", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_ONE_CALL_QSA_WRITE", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_STACKED_QSA_WRITES", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_COMPRESSED_UNIQUE_WRITE", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_QSA_UNION_SPLIT", 4)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_QSA_XMERGE", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_WHOLE_SKIP_IDLE", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_DENSE_FP8", True)
    monkeypatch.setattr(envs, "VLLM_TPU_MK_HC_FP8", True)
    monkeypatch.setattr(wsc, "SHARD_INDEX", True)
    monkeypatch.setattr(wsc, "UNION_ATTN", True)
    monkeypatch.setattr(wsc, "UNION_PHYS", True)
    monkeypatch.setattr(wsc, "LOOP_REQUESTS", True)
    monkeypatch.setattr(wsc, "KEY_LANES", 128)
    monkeypatch.setattr(wsc, "KEY_SLOTS", wsc.KEY_SLOTS_AUTO)

    g = qwen38.FULL
    max_groups = 65536
    pps = max_groups * 4 // PAGE_ROWS
    for B in (4, 8, 16, 24, 32, 48, 64):
        tiles = wsc.wholestep_tiles(B, max_groups, flat_rows=4)
        ex = ExecSpec(R=8, B=B, T=4, ctx=128, tiles=tiles)
        idx_opts = {
            **wsc.indexed_options(B),
            "xreq_prefetch": wsc.xreq_prefetch_for(B),
        }
        spec_pm = wholestep_spec(
            g,
            8,
            L=45,
            first="qsa",
            pool_gdn=True,
            qsa=dict(budget=512, plane_major_kv=True),
            step=True,
            indexed=dict(
                max_groups=max_groups,
                pages_per_seq=pps,
                carrier="fp8",
                n_layers=12,
                **idx_opts,
                **wsc.main_call_options(),
            ),
            hc_fp8=True,
            dense_fp8=True,
        )
        plan_pm = planner.plan(spec_pm, ex)
        vmem.build_scratch(plan_pm)
        qf_ring_req = next(r for r in plan_pm.scratch if r.name == "qf_ring")
        assert tuple(qf_ring_req.ty.shape) == (8, 128, 1, 4, 256)

    # Build `build_wholestep_call` on an 8-chip abstract TPU7x mesh at L=8.
    abs_devs = [jax.sharding.AbstractDevice("TPU7x", i, "tpu") for i in range(8)]
    mesh = jax.sharding.AbstractMesh(
        (8,),
        ("tp",),
        axis_types=(jax.sharding.AxisType.Explicit,),
        abstract_device=abs_devs[0],
    )
    layout = Qwen38GdnPoolLayout(
        pool_shape=(128, PAGE_ROWS, 1, 4, HEAD_DIM), pool_dtype="float8_e4m3fn"
    )
    qsa_layers = [
        QSALayerCache(
            compressed_slot=0, main_slot=0, k_scale=1.0, v_scale=1.0, main_group="g0"
        ),
        QSALayerCache(
            compressed_slot=1, main_slot=1, k_scale=1.0, v_scale=1.0, main_group="g0"
        ),
    ]
    with jax.sharding.use_abstract_mesh(mesh):
        _, in_specs, _, _ = wsc.build_wholestep_call(
            SimpleNamespace(size=8, axis_names=("tp",)),
            g,
            16,
            layout,
            qsa_layers,
            L=8,
            budget=512,
            max_groups=max_groups,
            norm_eps=EPS,
            rotary_dim=ROTARY,
            write=True,
            row_io=True,
            plane_major_kv=True,
            pre_rows=(0, 6),
        )
        assert len(in_specs) > 10


def test_chunked_wholestep_and_draft_b96_b128_slicing():
    """Verify `_WholeKind._chunked` and `DraftKind._chunked` slice 64-row chunks
    (`96 -> 64 + 32`, `128 -> 64 + 64`), zero idle request contexts, shift
    `query_start_loc` to 0 per chunk, thread `pool` across chunks, and preserve 0
    symbolic guards under `make_fx(tracing_mode='symbolic')`."""
    import torch
    from torch.fx.experimental.proxy_tensor import make_fx

    from vllm_torchtpu.megakernel_runtime import qwen38_draft as wd
    from vllm_torchtpu.megakernel_runtime import qwen38_wholestep as ws

    qsa_meta = [
        QSALayerCache(compressed_slot=i % 8, main_slot=i % 2, main_group=f"g{i // 2}")
        for i in range(12)
    ]
    kind = ws._WholeKind(
        SimpleNamespace(size=8),
        qwen38.FULL,
        None,
        qsa_meta,
        budget=512,
        max_groups=65536,
        norm_eps=EPS,
        rotary_dim=ROTARY,
        write=True,
        tag="test_chunk_whole",
        L=45,
        pre_rows=(3, 36),
    )
    kind.pool_index = 2  # 2 dummy weights

    # 1) Symbolic trace must add ZERO token-count guards.
    gm = make_fx(lambda h, w0, w1, p: kind.op(h, [w0, w1, p]), tracing_mode="symbolic")(
        torch.zeros(16, 10240, dtype=torch.bfloat16),
        torch.zeros(4),
        torch.zeros(4),
        torch.zeros(8, 4),
    )
    for node in gm.graph.nodes:
        val = node.meta.get("val")
        if isinstance(val, (list, tuple)) and val and hasattr(val[0], "fake_mode"):
            guards = [str(g.expr) for g in val[0].fake_mode.shape_env.guards]
            assert not guards, f"unexpected symbolic guards: {guards}"

    # 2) Concrete B=96 with 18 live requests (72 tokens) + 14 padded slots (n_total=32).
    recorded = []

    def fake_callable(b: int):
        def call(h, w0, w1, pool, *rest):
            recorded.append((b, h.clone(), pool.clone(), rest))
            return (h + float(b), pool + 1.0)

        return call

    kind.callable_for = fake_callable  # type: ignore[method-assign]
    n_total = 32
    B = 96
    hidden = torch.arange(B * 4, dtype=torch.float32).reshape(B, 4)
    w0, w1 = torch.ones(2), torch.ones(2)
    pool0 = torch.zeros(4, 2)
    gdn_r = torch.arange(36 * 24, dtype=torch.int32).reshape(36, 24)
    gdn_w = torch.arange(36 * 24 * 4, dtype=torch.int32).reshape(36, 24, 4)
    gdn_h = torch.ones(36, 24, dtype=torch.int32)
    tables = [torch.arange(n_total * 4, dtype=torch.int32) + 100 * i for i in range(36)]
    positions = torch.arange(B, dtype=torch.int32) + 500
    qsl = torch.tensor([min(i, 18) * 4 for i in range(n_total + 1)], dtype=torch.int32)
    # Include non-zero stale values on idle slots >= 18 to test zeroing!
    ctx = torch.arange(100, 100 + n_total, dtype=torch.int32)
    rope = torch.zeros(1024, 128)
    norms = [torch.ones(16) for _ in range(24)]

    whole_args = [
        w0,
        w1,
        pool0,
        gdn_r,
        gdn_w,
        gdn_h,
        *tables,
        positions,
        qsl,
        ctx,
        rope,
        *norms,
    ]
    out_h, out_pool = kind.op(hidden, whole_args)
    assert len(recorded) == 2
    assert [r[0] for r in recorded] == [64, 32]
    assert torch.equal(out_pool, torch.full((4, 2), 2.0))
    assert torch.equal(out_h[:64], hidden[:64] + 64.0)
    assert torch.equal(out_h[64:], hidden[64:] + 32.0)

    # Chunk 0 (16 live requests): qsl 0..64, all 16 ctx preserved.
    _, _, p0, rest0 = recorded[0]
    assert torch.equal(p0, torch.zeros(4, 2))
    qsl0, ctx0 = rest0[3 + 36 + 1], rest0[3 + 36 + 2]
    assert torch.equal(qsl0, torch.arange(0, 65, 4, dtype=torch.int32))
    assert torch.equal(ctx0, ctx[:16])

    # Chunk 1 (requests 16..23 -> 2 live requests 16,17 + 6 idle requests 18..23):
    _, _, p1, rest1 = recorded[1]
    assert torch.equal(p1, torch.ones(4, 2))  # threaded from chunk 0!
    qsl1, ctx1 = rest1[3 + 36 + 1], rest1[3 + 36 + 2]
    assert torch.equal(
        qsl1, torch.tensor([0, 4, 8, 8, 8, 8, 8, 8, 8], dtype=torch.int32)
    )
    expected_ctx1 = torch.tensor([116, 117, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
    assert torch.equal(ctx1, expected_ctx1)

    # 3) DraftKind(T=4) chunking at B=128 with carry=(4, 16).
    dkind = wd.DraftKind(
        SimpleNamespace(size=8),
        qwen38.FULL,
        None,
        qsa_meta[0],
        4,
        carry=(4, 16),
        budget=512,
        max_groups=65536,
        norm_eps=EPS,
        rotary_dim=ROTARY,
        vocab_shard=1024,
    )
    dkind.pool_index = 1
    d_calls = []

    def fake_draft_callable(b: int):
        def call(h, w0, pool, ring, main, comp, pos, st, ct, rp, kn, ikn, cr):
            d_calls.append((b, st.clone(), ct.clone(), cr.clone()))
            ns = b // 4
            carried = torch.where(
                cr[:, None] >= 0,
                cr[:, None].expand(ns, 16) + 1000,
                torch.full((ns, 16), -1, dtype=torch.int32),
            )
            return (h + 1.0, pos + 10, pool + 1.0, carried)

        return call

    dkind.callable_for = fake_draft_callable  # type: ignore[method-assign]
    B128 = 128
    h128 = torch.zeros(B128, 4)
    pos128 = torch.arange(B128, dtype=torch.int32)
    qsl128 = torch.tensor(
        [min(i, 20) * 4 for i in range(n_total + 1)], dtype=torch.int32
    )
    carry_rows = torch.tensor(
        [i * 4 + 3 if i < 20 else -1 for i in range(n_total)], dtype=torch.int32
    )
    d_res, d_tok, d_pool, d_carried = dkind.op(
        h128,
        [
            w0,
            pool0,
            tables[0],
            tables[1],
            tables[2],
            pos128,
            qsl128,
            ctx,
            rope,
            norms[0],
            norms[1],
            carry_rows,
        ],
    )
    assert [c[0] for c in d_calls] == [64, 64]
    assert d_res.shape == (128, 4) and d_tok.shape == (128,)
    assert torch.equal(d_pool, torch.full((4, 2), 2.0))
    assert d_carried.shape == (n_total, 16)
    # Chunk 1 requests 16..19: global [67, 71, 75, 79] -> local [3, 7, 11, 15].
    assert torch.equal(
        d_calls[1][3],
        torch.tensor([3, 7, 11, 15] + [-1] * 12, dtype=torch.int32),
    )
