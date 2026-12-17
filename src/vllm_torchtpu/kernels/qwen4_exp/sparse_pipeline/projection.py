# SPDX-License-Identifier: Apache-2.0
"""TP8 output partials and native E4M3 projection panels for prefill."""

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def project_output(heads, weight, scale):
    """Project three local heads. The caller reduces all eight partials once."""
    if heads.shape[1:] != (3, 256) or weight.shape != (768, 2560):
        raise ValueError("Expected three heads and a TP8 output weight shard")
    return project(heads.reshape(len(heads), 768), weight, scale)


def project_tile(x, weight, scale):
    """Scale the FP32 accumulator in VMEM before writing the BF16 result."""
    acc = jnp.dot(x, weight, preferred_element_type=jnp.float32)
    if scale is not None:
        acc *= scale[None, :]
    return acc.astype(jnp.bfloat16)


def project(x, weight, scale, *, interpret=False):
    """Stream one output panel per program and rescale the FP32 accumulator."""
    if scale is None:
        if weight.dtype != jnp.bfloat16:
            raise ValueError("FP8 projection requires column scales")
        return jnp.dot(x, weight, preferred_element_type=jnp.float32).astype(x.dtype)
    k, n = weight.shape
    if (
        x.dtype != jnp.bfloat16
        or weight.dtype != jnp.float8_e4m3fn
        or x.shape[1] != k
        or scale.shape != (n,)
        or scale.dtype != jnp.float32
        or n % 128
    ):
        raise ValueError("Expected BF16 input, E4M3 weights and FP32 scales per column")
    width = 512 if n % 512 == 0 else n
    # Mixed prefill may have an entire 8K scheduler bucket. Keep each
    # activation tile bounded independently of the number of live rows.
    rows = min(256, pl.cdiv(len(x), 16) * 16)
    padded = pl.cdiv(len(x), rows) * rows

    def kernel(lhs, rhs, scales, out):
        out[...] = project_tile(lhs[...], rhs[...], scales[...])

    return pl.pallas_call(
        kernel,
        grid=(padded // rows, n // width),
        in_specs=[
            pl.BlockSpec((rows, k), lambda i, j: (i, 0)),
            pl.BlockSpec((k, width), lambda i, j: (0, j)),
            pl.BlockSpec((width,), lambda i, j: (j,)),
        ],
        out_specs=pl.BlockSpec((rows, width), lambda i, j: (i, j)),
        out_shape=jax.ShapeDtypeStruct((padded, n), jnp.bfloat16),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel")
        ),
        interpret=interpret,
        name=f"qsa_fp8_{k}x{n}",
    )(jnp.pad(x, ((0, padded - len(x)), (0, 0))), weight, scale)[: len(x)]
