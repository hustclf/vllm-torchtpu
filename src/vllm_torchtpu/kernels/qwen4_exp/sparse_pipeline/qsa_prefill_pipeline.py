# SPDX-License-Identifier: Apache-2.0
"""TPU7x Dense/Mask prefill for three TP8 heads sharing one KV stream."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.lax import cond, switch

from .qsa_contiguous_prefill import FULL_PREFIX


def scratch_shapes(tiles):
    # Three FP32 heads need 3 MiB per KV tile. Above 12 tiles reuse
    # the same workspace for heads 0/1 and then head 2.
    panels = 6 if tiles <= 12 else 4
    shapes = [
        pltpu.VMEM((3, 512, 256), jnp.bfloat16),  # sigmoid, then gated heads
        pltpu.VMEM((tiles, panels, 256, 512), jnp.float32),  # scaled logits
        pltpu.VMEM((6, 256, 128), jnp.float32),  # maximum
        pltpu.VMEM((6, 256, 128), jnp.float32),  # partial sums, then PV scale
        pltpu.VMEM((6, 256, 512), jnp.bfloat16),  # current probabilities
    ]

    if panels == 4:
        # The second group needs the first group's ACC slots for QK.
        shapes.append(pltpu.VMEM((6, 256, 256), jnp.float32))
    return shapes


def make_banks():
    shape = jax.ShapeDtypeStruct((256, 256), jnp.float32)
    return [
        [jax.empty_ref(shape, memory_space=pltpu.ACC(m)) for m in range(2)]
        for _ in range(4)
    ]


def run(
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
    saved,
    maximum,
    mass,
    prob,
    *partial_pv,
    banks,
    current_ids,
    start_ids,
    ready_pv,
    advance,
    store_panel,
    base,
    block,
    blocks,
    dense,
):
    """Use one maximum and one denominator per query over all KV tiles.

    Visit the diagonal first, then history in ascending order. The first
    pass saves masked FP32 scores and finds 128 partial maxima per row.
    The second pass accumulates PV in the MXUs. During the last PV,
    prepare the reciprocal and sigmoid. Keep PV in ACC until the next
    diagonal QK starts, except when the split pass needs those slots.
    """
    panels = saved.shape[1]
    pv_slots = (1, 2, 3)
    diagonal = start // 512
    out_slots = ((0, 3), (1, 2))

    def push_key(t):
        # Each MXU consumes 256 keys. Flatten the two token axes as a
        # view. The RHS push performs the transpose for Q @ K.T.
        for m in range(2):
            key = keys[(base + t) % keys.shape[0], pl.ds(64 * m, 64)]
            pltpu.matmul_push_rhs(key.reshape(256, 256), 0, m, transpose=True)

    def push_value(t, k):
        # Both MXUs share V and compute different query halves of P @ V.
        value = values[(base + t) % values.shape[0], pl.ds(64 * k, 64)]
        for m in range(2):
            pltpu.matmul_push_rhs(value.reshape(256, 256), k, m)

    def push_o(panel, k):
        for m in range(2):
            w = weight[pl.ds(k * 256, 256), pl.ds(panel * 512 + 256 * m, 256)]
            pltpu.matmul_push_rhs(w, (3 * panel + k) % 2, m)

    def launch_qk(r, slot, start_head):
        x = q[r // 2, pl.ds(256 * (r % 2), 256), :]
        for m in range(2):
            pltpu.matmul_acc_lhs(
                banks[slot][m], x, load_staged_rhs=0 if r == 2 * start_head else None
            )

    def launch_pv(h, k, start_head):
        for m in range(2):
            x = prob[2 * h + m, :, pl.ds(k * 256, 256)]
            pltpu.matmul_acc_lhs(
                banks[pv_slots[h]][m], x, load_staged_rhs=k if h == start_head else None
            )

    def mask_for(t, first, dense):
        # All three heads share the same additive bias. Select once
        # per query half instead of selecting on each ACC pop.
        if dense:
            if not first:
                return None
            keep = jnp.arange(256)[None, :] <= jnp.arange(256)[:, None]
            return jnp.where(keep, 0.0, -jnp.inf)
        mask = []
        shift = 31 - jnp.arange(128)[None, :] // 4
        for m in range(2):
            width = 256 if first and m == 0 else 512
            keep = jnp.concatenate(
                [
                    (masks[0, t * 4 + i, pl.ds(256 * m, 256)][:, None] << shift) < 0
                    for i in range(width // 128)
                ],
                axis=1,
            )
            if first:
                keep &= jnp.arange(width)[None, :] <= (
                    jnp.arange(256)[:, None] + m * 256
                )
            mask.append(jnp.where(keep, 0.0, -jnp.inf))
        return mask

    def store_scores(r, slot, index, mask, first, dense):
        narrow = first and r % 2 == 0
        # Update the row maximum as each MXU returns its 256 columns.
        # Always release the second bank, even for the causal upper right.
        high = None if first else maximum[r]
        for m in range(2):
            score = pltpu.matmul_pop(banks[slot][m])
            if narrow and m:
                continue
            region = pl.ds(m * 256, 256)
            score *= scale[0]
            if not dense:
                score += mask[r % 2][:, region]
            elif first and m == r % 2:
                score += mask
            saved[index, r % panels, :, region] = score
            part = jnp.maximum(score[:, :128], score[:, 128:])
            high = part if high is None else jnp.maximum(high, part)
        maximum[r] = high

    def scores(
        t,
        first,
        dense,
        start_head,
        end_head,
        warm=False,
        *,
        staged=False,
        next_key=None,
    ):
        if (not first or start_head) and not staged:
            push_key(t)
        mask = mask_for(t, first, dense)
        index = 0 if first else t + 1
        # Masked history reuses each query half's bias across three
        # heads. Stagger the heads while keeping the ACC ring in issue
        # order. The diagonal must still release the previous PV in order.
        order = (
            (0, 2, 1, 4, 3, 5) if not first and not dense and panels == 6 else range(6)
        )

        def retire(step):
            store_scores(order[step], step % 4, index, mask, first, dense)

        for step in range(start_head * 2, end_head * 2):
            launch_qk(order[step], step % 4, start_head)
            # The first ACC latched K. Stage the next historical tile in
            # the same RHS slot while the remaining rows use the active K.
            if next_key is not None and step == 2:
                push_key(next_key)
            if first and not warm and step < 3:
                heads[step] = gate(step)
            if step >= 2 * start_head + 3:
                retire(step - 3)
        for step in range(max(2 * start_head, 2 * end_head - 3), 2 * end_head):
            retire(step)

    def diagonal_probability(r, dense):
        # All QK tiles have contributed to the same row maximum.
        narrow = r % 2 == 0
        width = 256 if narrow else 512
        high = jnp.broadcast_to(jnp.max(maximum[r], axis=1, keepdims=True), (256, 128))
        if not dense:
            high = jnp.where(jnp.isneginf(high), 0.0, high)
        maximum[r] = high
        score = saved[0, r % panels, :, :width]
        p = jnp.exp2(score - jnp.concatenate([high] * (width // 128), axis=1))
        total = p[:, :128] + p[:, 128:256]
        if not narrow:
            total += p[:, 256:384] + p[:, 384:]
        mass[r] = total
        if narrow:
            p = jnp.concatenate([p, jnp.zeros_like(p)], axis=1)
        prob[r] = p.astype(jnp.bfloat16)

    def history_probability(r, index, k):
        # The current PV has consumed this half of prob. Refill it
        # immediately while the other 256 columns are still live.
        cols = pl.ds(k * 256, 256)
        score = saved[index, r % panels, :, cols]
        high = maximum[r]
        p = jnp.exp2(score - jnp.concatenate([high] * 2, axis=1))
        prob[r, :, cols] = p.astype(jnp.bfloat16)
        mass[r] = mass[r] + (p[:, :128] + p[:, 128:])

    def head_group(dense, warm, start_head, end_head, count):
        scores(diagonal, True, dense, start_head, end_head, warm)

        def history(t):
            scores(t, False, dense, start_head, end_head)

        # With a single history tile, give QK three panels of the
        # previous output. Leave two panels for the first probability
        # tile. Longer histories benefit from an earlier return to QK.
        cut = 2
        if count == 0:
            cut = 0
        elif count == 1:
            cut = 3
        if not warm and cut:
            project(0, cut, pack_prefix=not dense)
            # Only the last Dense tile or a Mask tile can precede Mask.
            # The split-head path has a dynamic history count. It reuses
            # the finished bitmap in the second pass without reading IDs.
            if count is None or count + 1 == FULL_PREFIX // 512:
                start_ids()
        if count is None:
            pl.loop(0, diagonal)(history)
        else:
            for i in range(count):
                scores(
                    i,
                    False,
                    dense,
                    start_head,
                    end_head,
                    staged=i > 0,
                    next_key=i + 1 if i + 1 < count else None,
                )

        if warm:
            for r in range(start_head * 2, end_head * 2):
                diagonal_probability(r, dense)
        else:
            project(cut, 5, dense=dense)

        def previous(i):
            t = jnp.where(i == 0, diagonal, i - 1)
            for k in range(2):
                push_value(t, k)
                for h in range(start_head, end_head):
                    launch_pv(h, k, start_head)
                    for m in range(2):
                        history_probability(2 * h + m, i + 1, k)

        # A runtime loop keeps exp2 for the following tile next to PV.
        # Unrolling this loop hoists it into the output projection.
        if count != 0:
            pl.loop(0, diagonal)(previous)

        # The first QK only needs Q and K. Wait for V and Gate once,
        # before their first use, including when heads run in two passes.
        if warm and start_head == 0:
            ready_pv()

        # The old heads have been projected and the denominator is complete.
        # Reuse their buffers until the next tile consumes this Gate.
        for h in range(start_head, end_head):
            mass[pl.ds(2 * h, 2)] = pv_scale(h).reshape(2, 256, 128)
        last = jnp.maximum(diagonal - 1, 0)
        for k in range(2):
            push_value(last, k)
            for h in range(start_head, end_head):
                launch_pv(h, k, start_head)
                if k == 0:
                    heads[h] = jax.nn.sigmoid(g[h, ...].astype(jnp.float32)).astype(
                        jnp.bfloat16
                    )
        if panels == 4:
            for h in range(start_head, end_head):
                for m in range(2):
                    partial_pv[0][2 * h + m] = pltpu.matmul_pop(banks[pv_slots[h]][m])

    def all_tiles(dense, warm, count=None):
        head_group(dense, warm, 0, panels // 2, count)
        if panels == 4:
            head_group(dense, True, 2, 3, count)

    def dense_tiles():
        # Specialize QK for the short dense prefix. PV stays rolled.
        if panels == 4:
            return all_tiles(True, False)
        cases = min(FULL_PREFIX // 512, saved.shape[0])
        return switch(
            diagonal,
            [lambda i=i: all_tiles(True, False, i) for i in range(cases)],
        )

    def pv_scale(h):
        b = mass[pl.ds(2 * h, 2)].reshape(512, 128)
        b = jnp.broadcast_to(jnp.sum(b, axis=1, keepdims=True), (512, 128))
        return scale[1] / jnp.maximum(b, 1e-30)

    def gate(h):
        if panels == 4:
            a = partial_pv[0][pl.ds(2 * h, 2), :, :].reshape(512, 256)
        else:
            a = jnp.concatenate(
                [pltpu.matmul_pop(b) for b in banks[pv_slots[h]]], axis=0
            )
        factor = mass[pl.ds(2 * h, 2)].reshape(512, 128)
        y = (a * jnp.concatenate([factor] * 2, axis=1)).astype(jnp.bfloat16)
        return y * heads[h]

    def pop_o(panel):
        for r, slot in enumerate(out_slots[panel % 2]):
            for m in range(2):
                y = pltpu.matmul_pop(banks[slot][m])
                out[pl.ds(r * 256, 256), pl.ds(panel * 512 + m * 256, 256)] = y.astype(
                    jnp.bfloat16
                )

    def project(begin, end, *, dense=None, drain=False, pack_prefix=False):
        words = []
        ids = current_ids[...].T if pack_prefix else None
        push_o(begin, 0)
        # The drain has no new QK work to overlap with Gate.
        if drain:
            for h in range(3):
                heads[h] = gate(h)
        for panel in range(begin, end):
            for k in range(3):
                if k < 2:
                    push_o(panel, k + 1)
                elif panel + 1 < end:
                    push_o(panel + 1, 0)
                for r, slot in enumerate(out_slots[panel % 2]):
                    x = heads[k, pl.ds(256 * r, 256), :]
                    for m in range(2):
                        pltpu.matmul_acc_lhs(
                            banks[slot][m],
                            x,
                            load_staged_rhs=(3 * panel + k) % 2 if r == 0 else None,
                        )
                if dense is not None:
                    # Issue the wider second half of each head first
                    # to hide its extra exp2 work under the RHS loads.
                    step = 3 * (panel - begin) + k
                    for r in range(panels):
                        if step == (r ^ 1) * (3 * (end - begin)) // panels:
                            diagonal_probability(r, dense)
                if ids is not None:
                    # Groups 0..255 are complete for every Mask row. The
                    # implicit partial group belongs to a later word.
                    for i in range(8):
                        if i * (3 * end) // 8 == 3 * panel + k:
                            words.append(
                                jnp.sum(jnp.int32(1) << (ids - 32 * i), axis=0)
                            )
                if panel > begin and k == 0:
                    pop_o(panel - 1)
                    if drain:
                        store_panel(panel - 1)
        pop_o(end - 1)
        if pack_prefix:
            masks[0, :8, :] = jnp.stack(words)

    @pl.when(block < blocks)
    def compute():
        # Every branch starts with the same diagonal K. Stage it while
        # selecting the QK schedule, then latch it on the first ACC.
        push_key(diagonal)
        cond(
            block == 0,
            lambda: all_tiles(True, True, 0),
            lambda: cond(dense, dense_tiles, lambda: all_tiles(False, False)),
        )
        advance()

    @pl.when(block == blocks)
    def drain():
        project(0, 5, drain=True)
        store_panel(4)
