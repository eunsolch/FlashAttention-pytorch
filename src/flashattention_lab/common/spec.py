"""Tile sizes: how many queries (``br``) and keys (``bc``) are processed at once."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TileSpec:
    br: int
    bc: int
    num_warps: int = 8  # Triton only


def pick_tiles(head_dim: int) -> TileSpec:
    """Wider heads use shorter query tiles so a tile still fits in GPU shared memory."""
    return TileSpec(br=128, bc=128) if head_dim <= 64 else TileSpec(br=64, bc=128)
