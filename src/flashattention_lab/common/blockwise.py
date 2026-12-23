"""Tiled exact attention in plain PyTorch, for any device PyTorch supports.

This is a readable reference for the algorithm, not a fused kernel: each tile issues
several separate PyTorch operations, and it is not meant to be fast.

All arithmetic is in float32 whatever the input dtype, including inside
``torch.autocast``. The output is rounded once, at the end, to the dtype of ``q``.
"""
from __future__ import annotations

import functools

import torch
from torch.autograd.function import once_differentiable

from .mask import mask_future_keys, tile_is_all_future


def without_autocast(fn):
    """Run ``fn(q, ...)`` with autocast off for ``q``'s device.

    Autocast would turn the float32 matmuls into 16-bit ones. The log-sum-exp would then be
    too coarse for the backward pass, which runs outside autocast, to rebuild the weights.
    """

    @functools.wraps(fn)
    def wrapper(q, *args, **kwargs):
        with torch.autocast(q.device.type, enabled=False):
            return fn(q, *args, **kwargs)

    return wrapper


@without_autocast
def blockwise_forward(q, k, v, *, causal, softmax_scale, br, bc, renorm_each_block):
    """Attention over ``(batch, n, d)`` tensors using ``br`` x ``bc`` tiles.

    Each query tile keeps a running row maximum ``m``, a running sum ``l`` of
    ``exp(score - m)`` and a running output. When a new key tile raises the maximum, the
    old terms are rescaled by ``exp(m_old - m_new)``. The result equals a softmax over the
    whole row, and no exponent is ever positive, so large scores cannot overflow.

    ``renorm_each_block`` selects the published recurrence:

    - True, FlashAttention Algorithm 1: divide the output by ``l`` after every key tile.
    - False, FlashAttention-2 Algorithm 1: keep it unscaled and divide once at the end.

    Returns the output in ``q``'s dtype and the float32 log-sum-exp of each row, which is
    all the backward pass needs in order to rebuild the attention weights.
    """
    batch, n, d = q.shape
    o = torch.empty_like(q, memory_format=torch.contiguous_format)
    lse = torch.empty((batch, n), device=q.device, dtype=torch.float32)

    for row_start in range(0, n, br):
        row_end = min(row_start + br, n)
        q_tile = q[:, row_start:row_end].float()
        m = torch.full((batch, row_end - row_start), float("-inf"), device=q.device)
        l = torch.zeros_like(m)
        out = torch.zeros_like(q_tile)

        for col_start in range(0, n, bc):
            if causal and tile_is_all_future(row_end, col_start):
                break
            k_tile = k[:, col_start : col_start + bc].float()
            v_tile = v[:, col_start : col_start + bc].float()

            scores = q_tile @ k_tile.transpose(1, 2) * softmax_scale
            if causal:
                scores = mask_future_keys(scores, row_start, col_start)

            m_new = torch.maximum(m, scores.amax(-1))
            p = torch.exp(scores - m_new[..., None])
            rescale = torch.exp(m - m_new)
            l_new = rescale * l + p.sum(-1)
            if renorm_each_block:
                # Scale each term before adding: the sum of the raw terms grows with n.
                out = (rescale * l / l_new)[..., None] * out + p @ v_tile / l_new[..., None]
            else:
                out = rescale[..., None] * out + p @ v_tile
            m, l = m_new, l_new

        o[:, row_start:row_end] = out if renorm_each_block else out / l[..., None]
        lse[:, row_start:row_end] = m + torch.log(l)

    return o, lse


@without_autocast
def blockwise_backward(q, k, v, o, do, lse, *, causal, softmax_scale, br, bc, dlse=None):
    """Gradients of ``sum(o * do) + sum(lse * dlse)`` with respect to ``q``, ``k`` and ``v``.

    The attention weights are recomputed tile by tile as ``exp(score - lse)``, so nothing
    quadratic in ``n`` is stored. For a row with output ``o`` and output gradient ``do``,

        d loss / d score = p * (do . v - do . o + dlse)

    where ``do . o`` is the softmax correction term.
    """
    n = q.shape[1]
    dq, dk, dv = (torch.zeros(t.shape, device=t.device, dtype=torch.float32) for t in (q, k, v))
    correction = (do.float() * o.float()).sum(-1)
    if dlse is not None:
        correction = correction - dlse.float()

    for row_start in range(0, n, br):
        row_end = min(row_start + br, n)
        q_tile = q[:, row_start:row_end].float()
        do_tile = do[:, row_start:row_end].float()
        for col_start in range(0, n, bc):
            if causal and tile_is_all_future(row_end, col_start):
                break
            cols = slice(col_start, col_start + bc)
            k_tile, v_tile = k[:, cols].float(), v[:, cols].float()

            scores = q_tile @ k_tile.transpose(1, 2) * softmax_scale
            if causal:
                scores = mask_future_keys(scores, row_start, col_start)
            p = torch.exp(scores - lse[:, row_start:row_end, None])
            dscore = p * (do_tile @ v_tile.transpose(1, 2) - correction[:, row_start:row_end, None])

            dq[:, row_start:row_end] += dscore @ k_tile * softmax_scale
            dk[:, cols] += dscore.transpose(1, 2) @ q_tile * softmax_scale
            dv[:, cols] += p.transpose(1, 2) @ do_tile

    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


class BlockwiseAttention(torch.autograd.Function):
    """``blockwise_forward`` with the recomputing backward pass attached.

    ``apply(q, k, v, causal, softmax_scale, br, bc, renorm_each_block)``. First-order
    gradients only.
    """

    @staticmethod
    def forward(ctx, q, k, v, causal, softmax_scale, br, bc, renorm_each_block):
        o, lse = blockwise_forward(
            q, k, v, causal=causal, softmax_scale=softmax_scale, br=br, bc=bc, renorm_each_block=renorm_each_block
        )
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.tiles = dict(causal=causal, softmax_scale=softmax_scale, br=br, bc=bc)
        return o, lse

    @staticmethod
    @once_differentiable
    def backward(ctx, do, dlse):
        return *blockwise_backward(*ctx.saved_tensors[:4], do, ctx.saved_tensors[4], dlse=dlse, **ctx.tiles), *[None] * 5
