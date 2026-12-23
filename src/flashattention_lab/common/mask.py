"""Causal masking for one (query tile, key tile) pair."""
import torch


def tile_is_all_future(row_end, col_start):
    """True when no query in the tile may attend to any key at or after ``col_start``."""
    return col_start >= row_end


def mask_future_keys(scores, row_start, col_start):
    """Set scores of keys later than their query to -inf.

    ``scores`` is ``(..., rows, cols)`` and the offsets are the tile's position in the full
    matrix. Whether a tile needs masking depends on its last key and first query, not on
    how its corner sits relative to the diagonal, so tall and misaligned tiles work too.
    """
    rows, cols = scores.shape[-2:]
    if col_start + cols - 1 <= row_start:
        return scores
    r = torch.arange(row_start, row_start + rows, device=scores.device)[:, None]
    c = torch.arange(col_start, col_start + cols, device=scores.device)[None, :]
    return scores.masked_fill(c > r, float("-inf"))
