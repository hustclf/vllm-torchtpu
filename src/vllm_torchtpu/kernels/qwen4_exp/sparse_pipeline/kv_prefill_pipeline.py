# SPDX-License-Identifier: Apache-2.0
"""BF16 TP8 KV + Indexer prefill on one v7x TensorCore."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ..qsa import quantize_kv
from .qg_prefill import gemma_norm, rotate_query

ROWS = 1024
HALF = ROWS // 2
STEPS = 2560 // 256


def _banks():
    # Each MXU owns half the rows and alternates two accumulator banks.
    shape = jax.ShapeDtypeStruct((HALF, 256), jnp.float32)
    return [
        [jax.empty_ref(shape, memory_space=pltpu.ACC(m)) for m in range(2)]
        for _ in range(2)
    ]


def run(
    tokens,
    past,
    buffers,
    *,
    k_scale,
    v_scale,
    inputs,
    wait_weights,
    transfer_state,
    transfer_scores,
    normalize_key,
    finish_ring,
):
    """Project 1024 rows, then score each 512-row half with both MXUs."""
    xb, wk, wv, wi, _, nq, ni, rope, keys, main, scores, counts, *_ = buffers
    banks = _banks()
    blocks = tokens // ROWS

    def scratch(shape, dtype):
        return jax.empty_ref(
            jax.ShapeDtypeStruct(shape, dtype), memory_space=pltpu.VMEM
        )

    queries = scratch((4, 2, HALF, 128), jnp.bfloat16)
    tail = scratch((8, 128), jnp.bfloat16)

    def compress(block, m, raw, angles):
        if m == 1:
            tail[...] = raw[-8:, :]
        # Group four adjacent rows into columns. Match the reference
        # sublane reduction (shift by 2, then 1) before BF16 rounding.
        rows4 = raw.astype(jnp.float32).reshape(HALF // 4, 512)
        a, b, c, d = jnp.split(rows4, 4, axis=1)
        mean = (((a + c) + (b + d)) * 0.25).astype(raw.dtype)
        first = (
            angles.astype(jnp.float32)
            .reshape(HALF // 4, 512)[:, :128]
            .astype(raw.dtype)
        )
        key = rotate_query(gemma_norm(mean, ni[...]), first, index=True)
        pos = (past + block * ROWS + m * HALF) // 8
        rows = pl.ds(pl.multiple_of(pos, HALF // 8), HALF // 8)
        keys[rows, :] = pltpu.bitcast(jnp.pad(key, ((0, 0), (0, 128))), jnp.uint32)

    def push_key(i):
        # One native cache row contains two BF16 keys.
        key = pltpu.bitcast(
            keys[pl.ds(pl.multiple_of(i * 128, 128), 128), :], jnp.bfloat16
        )
        for m in range(2):
            pltpu.matmul_push_rhs(key, 0, m, transpose=True)

    def project(block):
        slot = block % 2
        inputs(block, True)

        query_norm = nq[...]
        angles = rope[slot, :HALF, :], rope[slot, HALF:, :]

        def lhs(m, step):
            return xb[slot, pl.ds(m * HALF, HALF), pl.ds(step * 256, 256)]

        def rhs(p, step):
            if step == 0:
                wait_weights(block, p)
            # KI, QI01, QI23, K, V. Finish the ten KI partials first.
            rows = pl.ds(step * 256, 256)
            if p == 0:
                # Preserve two independent 128-wide products in a single
                # 256-wide instruction. Keep the HBM weight unpadded.
                z = wi[rows, 512:640]
                lo = jnp.pad(z[:128], ((0, 0), (0, 128)))
                hi = jnp.pad(z[128:], ((0, 0), (128, 0)))
                return jnp.concatenate((lo, hi), axis=0)
            if p < 3:
                return wi[rows, pl.ds((p - 1) * 256, 256)]
            return (wk if p == 3 else wv)[rows, :]

        # Trace-time handles to the BF16 results from both MXUs.
        query_panels = {}

        def finish_query(head):
            panel, side = divmod(head, 2)
            cols = slice(side * 128, (side + 1) * 128)
            # Interleave the two row halves in 256-row chunks to spread
            # the vector work over the remaining projection steps.
            for start in range(0, HALF, 256):
                rows = slice(start, start + 256)
                for m in range(2):
                    part = query_panels[panel, m][rows, cols]
                    normed = gemma_norm(part, query_norm)
                    queries[head, m, rows, :] = rotate_query(
                        normed, angles[m][rows, :], index=True
                    )

        def retire(p, m, acc):
            # Leave HBM bandwidth to the preceding score writes until K
            # starts. Fetch the next X and RoPE during the main projections.
            if p == 2 and m == 0:
                pl.when(block + 1 < blocks)(lambda: inputs(block + 1, False))
            z = acc.astype(jnp.bfloat16)
            if p == 0:
                compress(block, m, z, angles[m])
            elif p < 3:
                query_panels[p - 1, m] = z
                if m == 1:
                    # Only head 0 runs alongside QI23. Defer head 1 to
                    # share the longer K/V window with heads 2 and 3.
                    for head in (0,) if p == 1 else (1, 2, 3):
                        finish_query(head)
            elif p == 3:
                key = rotate_query(normalize_key(z), angles[m])
                main[slot, 0, pl.ds(m * HALF // 4, HALF // 4)] = quantize_kv(
                    key, k_scale
                ).reshape(-1, 4, 256)
            else:
                main[slot, 1, pl.ds(m * HALF // 4, HALF // 4)] = quantize_kv(
                    z, v_scale
                ).reshape(-1, 4, 256)

        def push(panel, step):
            # Wait for each weight tile once, then stage it on both MXUs.
            weight = rhs(panel, step)
            for m in range(2):
                pltpu.matmul_push_rhs(weight, step % 2, m, transpose=False)

        def accumulators(panel, step):
            # KI alternates banks per partial. QI01, QI23, K and V each
            # accumulate all ten steps in a single bank, starting at 0.
            return banks[step % 2 if panel == 0 else (panel - 1) % 2]

        partials = [None, None]

        def pop(panel, step=STEPS - 1):
            for m, acc in enumerate(accumulators(panel, step)):
                value = pltpu.matmul_pop(acc)
                if panel == 0:
                    # Match the reference KI reduction order before BF16 rounding.
                    pair = value[:, :128] + value[:, 128:]
                    value = pair if step == 0 else partials[m] + pair
                    partials[m] = value
                    if step < STEPS - 1:
                        continue
                retire(panel, m, value)

        push(0, 0)
        for panel in range(5):
            for step in range(STEPS):
                if step + 1 < STEPS:
                    push(panel, step + 1)
                elif panel < 4:
                    push(panel + 1, 0)
                else:
                    # V consumes slot 1, leaving slot 0 free for the first QK.
                    push_key(0)
                for m, acc in enumerate(accumulators(panel, step)):
                    pltpu.matmul_acc_lhs(acc, lhs(m, step), load_staged_rhs=step % 2)
                if panel and step == 0:
                    pop(panel - 1)
                elif panel == 0 and step:
                    pop(0, step - 1)

        # Issue the first QK pair before draining V.
        return lambda: pop(4)

    def score(block, half, pending=None):
        # Ten KI partials leave V in bank 1. The first QK pair uses bank 0.
        last = past // ROWS + block

        def issue(pair, side=half):
            for m in range(2):
                pltpu.matmul_acc_lhs(
                    banks[pair][m],
                    jnp.pad(queries[2 * m + pair, side], ((0, 0), (0, 128))),
                    load_staged_rhs=0 if pair == 0 else None,
                )

        def pop(pair):
            return [
                jnp.maximum(pltpu.matmul_pop(banks[pair][m]), 0.0) for m in range(2)
            ]

        def step(i, final):
            # Heads 0/2 have loaded the current RHS. Stage the next one,
            # issue 1/3, then overlap their pop with the next 0/2.
            if not final:
                push_key(i + 1)
            elif half == 0:
                # Restart at column zero for the second 512 rows. Stage
                # its first key before the current panel's last two heads.
                push_key(jnp.int32(0))
            issue(1)
            a, c = pop(0)
            if not final:
                issue(0)
            elif half == 0:
                issue(0, 1)
            b, d = pop(1)
            value = ((a + c) + (b + d)) * jnp.float32(128 ** (-0.5))
            if final:
                limit = (past + block * ROWS + half * HALF + jnp.arange(HALF) + 1) // 4
                keep = i * 256 + jnp.arange(256)[None, :] < limit[:, None]
                value = jnp.where(keep, value, -jnp.inf)
            scores[half, :, pl.ds(i * 256, 256)] = jax.lax.bitcast_convert_type(
                value, jnp.int32
            )

        # Project staged the first key. For half 1, heads 0/2 have
        # already issued in the final step of half 0.
        if pending is not None:
            issue(0)
            pending()

        @pl.loop(0, last)
        def full(i):
            step(i, False)

        step(last, True)

    @pl.loop(0, blocks)
    def tile(i):
        pl.when(i >= 2)(lambda: transfer_state(i - 2, True))
        pending = project(i)
        counts[i % 2] = (past + i * ROWS + jnp.arange(ROWS, dtype=jnp.int32) + 1) // 4
        pl.when(i > 0)(lambda: transfer_scores(2 * i - 2, True))
        score(i, 0, pending)
        transfer_scores(2 * i, False)
        transfer_state(i, False)
        pl.when(i > 0)(lambda: transfer_scores(2 * i - 1, True))
        score(i, 1)
        transfer_scores(2 * i + 1, False)

    finish_ring(tail[...])
    for i in range(blocks - 2, blocks):
        transfer_state(i, True)
    for i in range(2 * blocks - 2, 2 * blocks):
        transfer_scores(i, True)
