"""Independent reference: dense attention in float64 on the CPU.

This module must not import anything from ``flashattention_lab``. It materialises the
full N x N score matrix, which is exactly what the tiled implementations avoid.
"""
from __future__ import annotations

import torch


def as_float64(t):
    """Copy to CPU first, then widen.

    A single ``mps_tensor.to(device="cpu", dtype=torch.float64)`` silently returns zeros
    in torch 2.14.1, because MPS has no float64.
    """
    return t.detach().cpu().double()


def _dense_attention(q, k, v, *, causal, softmax_scale=None):
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    scores = torch.einsum("...id,...jd->...ij", q, k) * scale
    if causal:
        rows, cols = scores.shape[-2:]
        future = torch.arange(cols)[None, :] > torch.arange(rows)[:, None]
        scores = scores.masked_fill(future, -torch.inf)
    return torch.einsum("...ij,...jd->...id", scores.softmax(-1), v), scores.logsumexp(-1)


def reference_forward(q, k, v, *, causal, softmax_scale=None):
    """Return ``(output, logsumexp)`` in float64 on the CPU for 3-D or 4-D inputs."""
    return _dense_attention(*map(as_float64, (q, k, v)), causal=causal, softmax_scale=softmax_scale)


def reference_gradients(q, k, v, do, *, causal, softmax_scale=None, dlse=None):
    """Return float64 ``(dq, dk, dv)`` from PyTorch autograd through the dense formula."""
    leaves = [as_float64(t).requires_grad_() for t in (q, k, v)]
    out, lse = _dense_attention(*leaves, causal=causal, softmax_scale=softmax_scale)
    loss = (out * as_float64(do)).sum()
    if dlse is not None:
        loss = loss + (lse * as_float64(dlse)).sum()
    return torch.autograd.grad(loss, leaves)
