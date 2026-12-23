"""Seeded test inputs."""
from __future__ import annotations

import pytest
import torch

SEQ_LENGTHS = [1, 16, 33, 63, 64, 65, 127, 128, 129, 256]
HEAD_DIMS = [32, 64, 128]
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
LOCAL_DEVICES = [
    "cpu",
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple MPS is not available"),
    ),
]


def make_qkv(shape, *, dtype=torch.float32, device="cpu", seed=0):
    """Draw on the CPU so every device and dtype starts from the same values."""
    generator = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(shape, generator=generator).to(device=device, dtype=dtype) for _ in range(3))
