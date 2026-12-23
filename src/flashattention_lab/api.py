"""The public entry point shared by every variant and backend."""
from __future__ import annotations

import importlib
import math
from dataclasses import dataclass

import torch

from . import backends
from .common.spec import TileSpec, pick_tiles, pick_triton_tiles, triton_spec

VARIANTS = ("fa1", "fa2", "fa3")
DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@dataclass(frozen=True)
class AttentionInfo:
    """What actually ran, for logs and benchmarks."""

    variant: str
    backend: str
    device: str
    dtype: str
    br: int
    bc: int
    precision: str  # "native" or "simulated-e4m3"
    fallback_reason: str | None  # why "auto" did not use Triton


def _validate(q, k, v):
    if q.dim() not in (3, 4):
        raise ValueError(f"q, k and v must be 3-D (batch*heads, n, d) or 4-D (batch, heads, n, d), got {q.dim()}-D")
    if not q.shape == k.shape == v.shape:
        raise ValueError(
            f"q, k and v must have the same shape, got {tuple(q.shape)}, {tuple(k.shape)} and {tuple(v.shape)}"
        )
    if q.numel() == 0:
        raise ValueError(f"q, k and v must not be empty, got shape {tuple(q.shape)}")
    if not q.dtype == k.dtype == v.dtype:
        raise TypeError(f"q, k and v must have the same dtype, got {q.dtype}, {k.dtype} and {v.dtype}")
    if q.dtype not in DTYPES:
        raise TypeError(f"inputs must be float32, float16 or bfloat16, got {q.dtype}")
    if not q.device == k.device == v.device:
        raise ValueError(f"q, k and v must be on the same device, got {q.device}, {k.device} and {v.device}")


def _tiles(q, tile, family) -> TileSpec:
    head_dim = q.shape[-1]
    if family != "triton":
        return pick_tiles(head_dim) if tile is None else TileSpec(*tile)
    if tile is not None:
        return triton_spec(*tile, head_dim)
    return pick_triton_tiles(head_dim, q.dtype, torch.cuda.get_device_capability(q.device) if q.is_cuda else None)


def flash_attention(
    q,
    k,
    v,
    *,
    variant="fa1",
    causal=False,
    softmax_scale=None,
    backend="auto",
    fp8=False,
    tile=None,
    return_info=False,
):
    """Exact attention, ``softmax(q @ k.T * softmax_scale) @ v``, computed tile by tile.

    Args:
        q, k, v: same shape, ``(batch, heads, n, d)`` or ``(batch * heads, n, d)``, in
            float32, float16 or bfloat16.
        variant: ``"fa1"``, ``"fa2"`` or ``"fa3"``. All three compute the same function.
        softmax_scale: defaults to ``d ** -0.5``.
        backend: ``"auto"``, ``"torch"``, ``"triton"``, ``"triton-interpreter"`` or ``"aten"``.
        fp8: FA3 only. Simulate E4M3 inputs, which makes the result approximate.
        tile: ``(br, bc)`` to override the default tile sizes, which depend on the backend.
        return_info: also return an :class:`AttentionInfo`.

    Returns:
        ``(output, lse)``: the output has the shape and dtype of ``q``; ``lse`` is the
        float32 log-sum-exp of each query's scores, shaped like ``q`` without its last axis.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose one of {', '.join(VARIANTS)}")
    if fp8 and variant != "fa3":
        raise ValueError("fp8 applies to variant='fa3' only")
    _validate(q, k, v)
    softmax_scale = q.shape[-1] ** -0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(softmax_scale):
        raise ValueError(f"softmax_scale must be finite, got {softmax_scale}")
    if tile is not None and not (len(tile) == 2 and all(isinstance(size, int) and size > 0 for size in tile)):
        raise ValueError(f"tile must be two positive integers (br, bc), got {tile!r}")

    needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))
    chosen, reason = backends.select_backend(
        backend,
        variant=variant,
        device_type=q.device.type,
        dtype=q.dtype,
        head_dim=q.shape[-1],
        needs_grad=needs_grad,
        fp8=fp8,
        tile=tile,
    )

    family = "triton" if chosen.startswith("triton") else chosen
    spec = _tiles(q, tile, family)
    run = getattr(importlib.import_module(f"flashattention_lab.{variant}.{family}.impl"), f"{variant}_{family}")
    flat = [t.flatten(0, 1) if t.dim() == 4 else t for t in (q, k, v)]
    options = (fp8,) if variant == "fa3" and family == "torch" else ()
    o, lse = run(*flat, causal, softmax_scale, spec, *options)
    o, lse = o.reshape(q.shape), lse.reshape(q.shape[:-1])

    if not return_info:
        return o, lse
    return o, lse, AttentionInfo(
        variant=variant,
        backend=chosen,
        device=str(q.device),
        dtype=str(q.dtype).removeprefix("torch."),
        br=spec.br,
        bc=spec.bc,
        precision="simulated-e4m3" if fp8 else "native",
        fallback_reason=reason,
    )
