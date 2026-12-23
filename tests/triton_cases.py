"""Checks shared by the CPU interpreter suite and the GPU suite."""
from __future__ import annotations

import torch

from flashattention_lab import flash_attention
from tests.inputs import make_qkv
from tests.reference import reference_forward, reference_gradients
from tests.tolerances import assert_gradient_close, assert_lse_close, assert_output_close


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


def check_backward(shape, *, device, dtype, causal, tile=None, softmax_scale=None, use_lse=False, inputs=None):
    """Compare the experimental FA1 Triton backward pass with float64 autograd."""
    from flashattention_lab.fa1.triton.impl import fa1_backward_triton_experimental

    q, k, v = make_qkv(shape, dtype=dtype, device=device) if inputs is None else inputs
    do = make_qkv(tuple(q.shape), dtype=q.dtype, device=device, seed=1)[0]
    dlse = do[..., 0].float() if use_lse else None
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    o, lse = reference_forward(q, k, v, causal=causal, softmax_scale=scale)
    o, lse = o.to(q.dtype).to(device), lse.float().to(device)
    actual = fa1_backward_triton_experimental(
        q, k, v, o, do, lse, causal=causal, softmax_scale=scale, tile=tile, dlse=dlse
    )
    expected = reference_gradients(q, k, v, do, causal=causal, softmax_scale=scale, dlse=dlse)
    for grad, want in zip(actual, expected):
        assert grad.dtype == q.dtype and grad.shape == q.shape
        assert torch.isfinite(grad).all()
        # A gradient that is zero in exact arithmetic has no meaningful relative error.
        if want.norm() < 1e-6 * do.double().norm().cpu():
            assert float(grad.double().norm()) < 1e-3 * float(do.double().norm())
        else:
            assert_gradient_close(grad, want, q.dtype)
