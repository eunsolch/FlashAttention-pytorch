"""Checks shared by the CPU interpreter suite and the GPU suite."""
from __future__ import annotations

from flashattention_lab import flash_attention
from tests.inputs import make_qkv
from tests.reference import reference_forward
from tests.tolerances import assert_lse_close, assert_output_close


def check_forward(shape, *, variant, backend, device, dtype, causal, seed=0, inputs=None, v_scale=1.0, **options):
    """Run a Triton forward pass and compare output, LSE, shape, dtype and backend.

    The output is linear in ``v``, so for values multiplied by ``v_scale`` the comparison
    is made after dividing it out again. That keeps the usual tolerance meaningful.
    """
    q, k, v = make_qkv(shape, dtype=dtype, device=device, seed=seed) if inputs is None else inputs
    o, lse, info = flash_attention(
        q, k, v, variant=variant, causal=causal, backend=backend, return_info=True, **options
    )
    assert info.backend == backend and info.fallback_reason is None
    assert o.shape == q.shape and o.dtype == q.dtype and o.device == q.device
    assert lse.shape == q.shape[:-1]
    expected_o, expected_lse = reference_forward(
        q, k, v, causal=causal, softmax_scale=options.get("softmax_scale")
    )
    assert_output_close(o / v_scale, expected_o / v_scale, q.dtype)
    assert_lse_close(lse, expected_lse)
    return o, lse
