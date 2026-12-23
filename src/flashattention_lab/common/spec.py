"""Tile sizes: how many queries (``br``) and keys (``bc``) are processed at once."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TileSpec:
    br: int
    bc: int
    # The rest applies to Triton only. See docs/performance.md for what they do and why.
    num_warps: int = 4
    chunk: int = 0  # split q @ k.T into pieces this wide along the head dimension; 0 is off
    widen: bool = False  # turn 16-bit inputs into float32 before the products

    def __str__(self) -> str:
        options = (f"-c{self.chunk}" if self.chunk else "") + ("-f32" if self.widen else "")
        return f"{self.br}x{self.bc}-w{self.num_warps}{options}"


def pick_tiles(head_dim: int) -> TileSpec:
    """Tiles for the PyTorch and C++ loops, where only the number of iterations matters."""
    return TileSpec(br=128, bc=128) if head_dim <= 64 else TileSpec(br=64, bc=128)


def pick_triton_tiles(head_dim: int, dtype: torch.dtype, capability: tuple[int, int] | None) -> TileSpec:
    """Tiles whose working set fits in one GPU thread block's shared memory.

    16-bit matmuls on compute capability 8.0 or later use tensor cores. Triton also fetches
    key tiles ahead of time there, which needs room for several of them. Versions from 3.3 on
    lower every other matmul to multiply-adds on float32 copies of the operands, and a T4
    (7.5) has only 64 KB per block, against at least 99 KB from 8.0 on. Sizes were chosen from the
    compiler's reported usage and are checked by ``tests/triton_compile``. ``capability`` is
    None in the CPU interpreter.
    """
    tensor_cores = dtype != torch.float32 and capability is not None and capability >= (8, 0)
    if tensor_cores:
        size = 128 if head_dim <= 64 else 64 if head_dim <= 128 else 32
    else:
        size = 64 if head_dim <= 64 else 32 if head_dim <= 128 else 16
    return triton_spec(size, size, head_dim)


def triton_spec(br: int, bc: int, head_dim: int) -> TileSpec:
    return TileSpec(br=br, bc=bc, num_warps=8 if br * head_dim >= 4096 else 4)


# What the verified Tesla T4 results in docs/results/t4-647a292 were measured with.
BASELINE_TILES = {64: TileSpec(64, 64, 8), 128: TileSpec(32, 32, 8)}

# Settings worth timing where Triton has no tensor-core path, chosen from the compiler
# tables in docs/performance. The best were 1.3 to 2.8 times faster on a T4 from length 2048
# on, but some lose on short inputs, so none is a default. See docs/performance.md.
CANDIDATE_TILES = {
    64: [
        TileSpec(64, 64, 8, widen=True),
        TileSpec(64, 32, 4, chunk=8, widen=True),
        TileSpec(64, 16, 4, widen=True),
        TileSpec(128, 32, 8, chunk=8, widen=True),
        TileSpec(128, 16, 4, chunk=8, widen=True),
        TileSpec(64, 16, 2, chunk=8, widen=True),
    ],
    128: [
        TileSpec(32, 32, 8, widen=True),
        TileSpec(32, 32, 4, chunk=8, widen=True),
        TileSpec(64, 16, 4, chunk=8, widen=True),
        TileSpec(64, 32, 8, chunk=8, widen=True),
        TileSpec(32, 16, 4, widen=True),
        TileSpec(32, 16, 2, chunk=8, widen=True),
    ],
}

# The same question where 16-bit products do use tensor cores. Widening would turn them off.
TENSOR_CORE_CANDIDATES = {
    64: [TileSpec(64, 64, 4), TileSpec(128, 64, 4), TileSpec(64, 128, 4), TileSpec(128, 128, 4)],
    128: [TileSpec(64, 32, 4), TileSpec(64, 64, 4), TileSpec(64, 64, 8), TileSpec(128, 32, 8)],
}
