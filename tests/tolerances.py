"""Numerical tolerances, derived from the output dtype rather than tuned per test.

All implementations accumulate in float32 and round the result to the output dtype. For
16-bit inputs the Triton kernel also rounds the softmax weights to that dtype.

- float32: a tile step adds a few rounding errors of 6e-8 each. 1e-5 leaves room for
  that and still fails on any masking or normalisation mistake, which is above 1e-2.
- float16 and bfloat16: rounding the output costs up to half a machine epsilon, and
  rounding the weights a similar amount. The bound is two epsilons (2e-3 and 1.6e-2).
- logsumexp is always float32. Its error is relative to its own size, because the
  scores it sums may be large.

Gradient bounds use the relative Frobenius error, since individual entries can be near
zero while the tensor is not.
"""
from __future__ import annotations

import torch

from tests.reference import as_float64

_EPS = {torch.float16: 2.0**-10, torch.bfloat16: 2.0**-7}


def output_tolerance(dtype: torch.dtype) -> float:
    return 1e-5 if dtype == torch.float32 else 2 * _EPS[dtype]


def assert_output_close(actual, expected, dtype):
    tol = output_tolerance(dtype)
    actual = as_float64(actual)
    assert torch.isfinite(actual).all(), "output contains NaN or inf"
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


def assert_lse_close(actual, expected):
    assert actual.dtype == torch.float32
    actual = as_float64(actual)
    assert torch.isfinite(actual).all(), "logsumexp contains NaN or inf"
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def relative_error(actual, expected) -> float:
    actual = as_float64(actual)
    return float((actual - expected).norm() / expected.norm().clamp_min(1e-30))


def assert_gradient_close(actual, expected, dtype):
    assert relative_error(actual, expected) <= output_tolerance(dtype)
