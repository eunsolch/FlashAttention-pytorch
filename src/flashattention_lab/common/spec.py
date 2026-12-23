"""Tile sizes: how many queries (``br``) and keys (``bc``) are processed at once."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TileSpec:
    br: int
    bc: int
    num_warps: int = 4  # Triton only


def pick_tiles(head_dim: int) -> TileSpec:
    """Tiles for the PyTorch and C++ loops, where only the number of iterations matters."""
    return TileSpec(br=128, bc=128) if head_dim <= 64 else TileSpec(br=64, bc=128)


def pick_triton_tiles(head_dim: int, dtype: torch.dtype, capability: tuple[int, int] | None) -> TileSpec:
    """Tiles whose working set fits in one GPU thread block's shared memory.

    16-bit matmuls on compute capability 8.0 or later use tensor cores and keep little in
    shared memory. Triton lowers every other matmul to ordinary multiply-adds, which hold
    whole operands there, and a T4 (7.5) also has less of it: 64 KB per block against at
    least 99 KB. Sizes were chosen from the compiler's reported usage and are checked by
    ``tests/triton_compile``. ``capability`` is None in the CPU interpreter.
    """
    tensor_cores = dtype != torch.float32 and capability is not None and capability >= (8, 0)
    if tensor_cores:
        br, bc = (128, 128) if head_dim <= 64 else (64, 128) if head_dim <= 128 else (64, 64)
    else:
        size = 64 if head_dim <= 64 else 32 if head_dim <= 128 else 16
        br, bc = size, size
    return triton_spec(br, bc, head_dim)


def triton_spec(br: int, bc: int, head_dim: int) -> TileSpec:
    return TileSpec(br=br, bc=bc, num_warps=8 if br * head_dim >= 4096 else 4)
