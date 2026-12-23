"""Autograd wrapper around the optional C++ extension ``flashattention_lab._aten``."""
import torch
from torch.autograd.function import once_differentiable


class AtenAttention(torch.autograd.Function):
    """``apply(q, k, v, causal, softmax_scale, br, bc, renorm_each_block)``."""

    @staticmethod
    def forward(ctx, q, k, v, causal, softmax_scale, br, bc, renorm_each_block):
        from flashattention_lab import _aten

        o, lse = _aten.forward(q, k, v, causal, softmax_scale, br, bc, renorm_each_block)
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.options = causal, softmax_scale, br, bc
        return o, lse

    @staticmethod
    @once_differentiable
    def backward(ctx, do, dlse):
        from flashattention_lab import _aten

        q, k, v, o, lse = ctx.saved_tensors
        return *_aten.backward(q, k, v, o, do, lse, dlse, *ctx.options), *[None] * 5
