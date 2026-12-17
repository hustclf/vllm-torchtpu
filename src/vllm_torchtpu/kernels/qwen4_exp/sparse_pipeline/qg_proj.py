# SPDX-License-Identifier: Apache-2.0
"""Fused Q/G projection, query norm and rotary for one TP8 rank."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from .qg_prefill import gemma_norm, qg_prefill, rotate_query, supports_prefill


def _store_head(h, query, gate, norm, angles, scales, q, g):
    if scales is not None:
        query *= scales[pl.ds(h * 512, 256)][None, :]
        gate *= scales[pl.ds(h * 512 + 256, 256)][None, :]
    g[h] = gate.astype(jnp.bfloat16)
    z = gemma_norm(query.astype(jnp.bfloat16), norm[...])
    q[h] = rotate_query(z, angles[...].astype(jnp.float32))


def _resident(lhs, rhs, norm, angles, scales, q, g):
    pair = jax.lax.dot_general(
        lhs[...],
        rhs[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    for h in range(3):
        offset = h * 512
        _store_head(
            h,
            pair[:, offset : offset + 256],
            pair[:, offset + 256 : offset + 512],
            norm,
            angles,
            scales,
            q,
            g,
        )


def _resident_projection(x, weight, norm, angles, *, scale=None):
    """Return BF16 query and gate views of shape [tokens, 3, 256]."""
    tokens = len(x)
    block = min(256, pl.cdiv(tokens, 16) * 16)
    rows = pl.cdiv(tokens, block) * block
    if rows != tokens:
        pad = ((0, rows - tokens), (0, 0))
        x, angles = jnp.pad(x, pad), jnp.pad(angles, pad)
    # Keep tokens and channels minor. The transpose back to [T,3,256]
    # is a bitcast and avoids unpacking a flat [T,768] output twice.
    spec = pl.BlockSpec((3, block, 256), lambda i: (0, i, 0))
    out = jax.ShapeDtypeStruct((3, rows, 256), jnp.bfloat16)
    results = pl.pallas_call(
        _resident,
        grid=(rows // block,),
        in_specs=[
            pl.BlockSpec((block, 2560), lambda i: (i, 0)),
            pl.BlockSpec(weight.shape, lambda i: (0, 0)),
            pl.BlockSpec((256,), lambda i: (0,)),
            pl.BlockSpec((block, 128), lambda i: (i, 0)),
            pl.BlockSpec((1536,), lambda i: (0,)) if scale is not None else None,
        ],
        out_specs=(spec, spec),
        out_shape=(out, out),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        name="qsa_tp8_qg",
    )(x, weight, norm, angles, scale)
    return tuple(v[:, :tokens].transpose(1, 0, 2) for v in results)


def query_gate(x, weight, norm, positions, trig, *, scale=None):
    """Project three interleaved Q/G pairs.

    Pass positions=None for one preselected RoPE row per token. For mixed
    batches, positions can repeat or restart across request boundaries.
    """
    if weight.shape != (2560, 1536) or norm.shape != (256,):
        raise ValueError("Expected three Q/G pairs per rank")
    if weight.dtype != (jnp.bfloat16 if scale is None else jnp.float8_e4m3fn):
        raise ValueError("Expected BF16 or scaled E4M3 Q/G weights")
    if scale is not None and scale.shape != (1536,):
        raise ValueError("Expected a scale per Q/G column")
    tokens = len(x)
    # For indexed inputs the resident kernel wins on short batches.
    # Sliced RoPE can use the pipeline from the first full tile.
    if supports_prefill(tokens, trig.dtype) and (positions is None or tokens >= 3584):
        return qg_prefill(x, weight, norm, positions, trig, scale=scale)
    angles = trig if positions is None else trig[positions]
    if angles.shape != (tokens, 128):
        raise ValueError("Expected one 128-wide RoPE row per token")
    return _resident_projection(x, weight, norm, angles, scale=scale)
