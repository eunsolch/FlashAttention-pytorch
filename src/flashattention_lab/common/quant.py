"""Simulated FP8 (E4M3) inputs, following the block quantisation idea in FlashAttention-3.

This rounds values to what FP8 could represent and then computes in float32. It shows the
numerical effect of FP8 only: there is no 8-bit arithmetic, storage saving or speed-up.
"""
from __future__ import annotations

import torch

E4M3_MAX = 448.0


def round_to_e4m3(x):
    """Round float32 values to the nearest E4M3 value, ties to even, saturating at 448.

    Written on the float32 bits because MPS has no float8 dtype and its ``exp2`` is not
    exact. Matches PyTorch's CPU cast to ``torch.float8_e4m3fn`` bit for bit.
    """
    magnitude = x.float().abs()
    exponent = (magnitude.view(torch.int32) >> 23) - 127
    # 3 fraction bits; below 2**-6 the spacing stays constant (subnormals).
    step = ((exponent.clamp_min(-6) - 3 + 127) << 23).view(torch.float32)
    rounded = (torch.round(magnitude / step) * step).clamp_max(E4M3_MAX)
    return torch.copysign(rounded, x.float())


def quantize_blocks(x, block):
    """Round ``(batch, n, d)`` to E4M3 with one scale per batch entry and block of rows."""
    x = x.float()
    out = torch.empty_like(x)
    for start in range(0, x.shape[1], block):
        rows = x[:, start : start + block]
        scale = rows.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-30) / E4M3_MAX
        out[:, start : start + block] = round_to_e4m3(rows / scale) * scale
    return out


def hadamard_rotate(x, seed=0):
    """Flip channel signs at random, then apply an orthonormal Walsh-Hadamard transform.

    Applied to both q and k it leaves ``q @ k.T`` unchanged, while spreading an outlier
    channel over all channels so one large value no longer sets the scale of its block.
    The channel count must be a power of two. Signs are drawn on the CPU so that every
    device uses the same ones.
    """
    d = x.shape[-1]
    if d & (d - 1):
        raise ValueError(f"the Walsh-Hadamard transform needs a power-of-two head dimension, got {d}")
    signs = torch.randint(0, 2, (d,), generator=torch.Generator().manual_seed(seed)) * 2 - 1
    x = x.float() * signs.to(device=x.device, dtype=torch.float32)
    half = 1
    while half < d:
        # Butterfly on neighbouring groups of ``half`` channels, out of place.
        a, b = x.reshape(*x.shape[:-1], d // (2 * half), 2, half).unbind(-2)
        x = torch.stack((a + b, a - b), dim=-2).reshape(x.shape)
        half *= 2
    return x * d**-0.5
