# SPDX-License-Identifier: Apache-2.0
"""Post-gather attention, tail DMA and projected TP8 partial results."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from ml_dtypes import bfloat16, float8_e4m3fn

from vllm_torchtpu.kernels.qwen4_exp.sparse_pipeline import (
    qsa_paged_prefill,
    qsa_sc_prefill,
)


def _emulate_mxu(monkeypatch):
    # TPU interpret mode lacks state discharge for the staged MXU primitives.
    # Substitute the registers and dot products during tracing. Pallas
    # runs the real program grid, ring replacement, DMA and tail addressing.
    staged = {}

    def push(rhs, index, mxu, transpose=False):
        staged[mxu, index] = rhs.T if transpose else rhs

    def multiply(acc, lhs, load_staged_rhs):
        rhs = staged[acc[0], load_staged_rhs].astype(lhs.dtype)
        acc[1] += jnp.dot(lhs, rhs, preferred_element_type=jnp.float32)

    def pop(acc):
        result, acc[1] = acc[1], 0
        return result

    # The interpreter also cannot apply a BitcastTransform to a DMA source.
    # Pack the same four FP8 bytes into a word at the HBM boundary instead.
    pallas_call = pl.pallas_call

    def interpret(*args, **kwargs):
        call = pallas_call(*args, **kwargs)

        def run(table, q, g, kv, pool, w):
            words = jax.lax.bitcast_convert_type(kv.swapaxes(-2, -1), jnp.uint32)
            return call(table, q, g, words.reshape(len(kv), 2, 1024, 128), pool, w)

        return run

    monkeypatch.setattr(pl, "pallas_call", interpret)
    monkeypatch.setattr(qsa_sc_prefill, "_words", lambda kv: kv)
    monkeypatch.setattr(qsa_sc_prefill, "_acc", lambda rows, mxu: [mxu, 0])
    monkeypatch.setattr(pltpu, "matmul_push_rhs", push)
    monkeypatch.setattr(pltpu, "matmul_acc_lhs", multiply)
    monkeypatch.setattr(pltpu, "matmul_pop", pop)


@pytest.mark.parametrize("start,slot", [(0, -1), (2032, 0), (2160, 1)])
def test_gathered_prefill(monkeypatch, start, slot):
    # Cross two block boundaries with small scratch. The second and third
    # cases also cross a non-contiguous physical page boundary.
    _emulate_mxu(monkeypatch)
    for module in (qsa_paged_prefill, qsa_sc_prefill):
        monkeypatch.setattr(module, "_ROWS", 16)
    rng = np.random.default_rng(42)
    tokens, page = 48, 128
    raw = rng.normal(size=(start + tokens, 2, 256)).astype(float8_e4m3fn)
    table = np.arange((len(raw) + page - 1) // page, 0, -1, dtype=np.int32)[None]
    pool = np.full((table.size + 1, page, 1, 4, 256), np.nan, float8_e4m3fn)
    for i in range(start, start + tokens):
        for side in range(2):
            row = (2 * max(slot, 0) + side) * (page // 4) + i % page // 4
            # The fourth lane can never be a partial-group token.
            if i % 4 < 3:
                pool[table[0, i // page], row, 0, i % 4] = raw[i, side]

    q, gate = (rng.normal(0, 0.5, (tokens, 3, 256)).astype(bfloat16) for _ in range(2))
    w = rng.normal(0, 0.03, (768, 2560)).astype(bfloat16)
    gathered = np.zeros((tokens, 2, 512, 4, 256), float8_e4m3fn)
    lengths = np.arange(start + 1, start + tokens + 1, dtype=np.int32)
    expected = []
    for i, n in enumerate(lengths):
        groups = rng.permutation(n // 4)[:512]
        selected = raw.reshape(-1, 4, 2, 256)[groups]
        gathered[i, :, : len(groups)] = selected.transpose(2, 0, 1, 3)
        kv = np.concatenate((selected.reshape(-1, 2, 256), raw[n // 4 * 4 : n]))
        k, v = kv.astype(np.float32).transpose(1, 0, 2)
        score = q[i].astype(np.float32) @ k.T * (0.75 / 16)
        p = np.exp(score - score.max(1, keepdims=True))
        y = p.astype(bfloat16).astype(np.float32) @ v * (0.5 / p.sum(1, keepdims=True))
        g = 1 / (1 + np.exp(-gate[i].astype(np.float32)))
        expected.append(y.astype(bfloat16) * g.astype(bfloat16))
    expected = np.asarray(expected, np.float32).reshape(-1, 768) @ w.astype(np.float32)
    opt = dict(start_position=start, main_slot=slot, k_scale=0.75, v_scale=0.5)
    args = list(map(jnp.asarray, (q, gate, gathered, table, pool, w)))
    with pltpu.force_tpu_interpret_mode():
        result = qsa_paged_prefill.qsa(
            args[0],
            args[1],
            args[2],
            jnp.asarray(lengths),
            args[3],
            args[4],
            o_proj_weight=args[5],
            **opt,
        )
    expected = expected.astype(bfloat16).astype(np.float32)
    np.testing.assert_allclose(
        np.asarray(result, np.float32), expected, rtol=0.025, atol=0.001
    )


def test_sc_prefill_8k_dma_and_mxu():
    def bf(*shape):
        return jax.ShapeDtypeStruct(shape, jnp.bfloat16)

    def fp8(*shape):
        return jax.ShapeDtypeStruct(shape, jnp.float8_e4m3fn)

    q = bf(8192, 3, 256)
    kv = fp8(8192, 2, 512, 4, 256)
    table = jax.ShapeDtypeStruct((1, 10), jnp.int32)
    pool = fp8(11, 3328, 1, 4, 256)
    opts = dict(start_position=24576, main_slot=1, k_scale=1.0, v_scale=1.0)

    def run(*args):
        return qsa_sc_prefill.qsa(*args, **opts)

    program = jax.make_jaxpr(run)(q, q, kv, table, pool, bf(768, 2560))
    calls = [e for e in program.jaxpr.eqns if e.primitive.name == "pallas_call"]
    assert len(calls) == 1
    assert program.out_avals[0].shape == (8192, 2560)
    body = str(calls[0].params["jaxpr"])
    assert "dma_start" in body and "dma_wait" in body
    assert "matmul_acc_lhs" in body
