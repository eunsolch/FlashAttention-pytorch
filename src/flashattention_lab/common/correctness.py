"""A dense float64 reference and error metrics, used to gate benchmarks.

The test suite has its own reference in ``tests/reference.py`` and checks this one.
"""
from __future__ import annotations

import torch


def dense_reference(q, k, v, *, causal, softmax_scale):
    """Exact attention in float64. Runs on the GPU for CUDA inputs and on the CPU otherwise.

    Works through one head at a time so that only one ``n x n`` matrix exists at once.
    """
    if not q.is_cuda:  # MPS has no float64
        q, k, v = q.cpu(), k.cpu(), v.cpu()
    n = q.shape[-2]
    o = torch.empty(q.shape, dtype=torch.float64, device=q.device)
    lse = torch.empty(q.shape[:-1], dtype=torch.float64, device=q.device)
    future = torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1) if causal else None
    heads = zip(*(t.reshape(-1, *t.shape[-2:]) for t in (q, k, v)))
    flat_o, flat_lse = o.view(-1, *o.shape[-2:]), lse.view(-1, n)
    for i, (qi, ki, vi) in enumerate(heads):
        scores = qi.double() @ ki.double().T * softmax_scale
        if causal:
            scores.masked_fill_(future, float("-inf"))
        flat_lse[i] = scores.logsumexp(-1)
        flat_o[i] = scores.softmax(-1) @ vi.double()
    return o, lse


def attention_error(actual, expected) -> dict[str, float]:
    """Largest absolute error, and the Frobenius norm of the error relative to ``expected``.

    The relative metric uses norms because element-wise ratios blow up near zero entries.
    Non-finite output counts as infinite error.
    """
    actual = actual.to(expected.device).double()
    if not torch.isfinite(actual).all():
        return {"max_abs_error": float("inf"), "relative_error": float("inf")}
    difference = actual - expected
    return {
        "max_abs_error": float(difference.abs().max()),
        "relative_error": float(difference.norm() / expected.norm().clamp_min(1e-30)),
    }
