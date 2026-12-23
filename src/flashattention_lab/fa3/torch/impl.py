"""FlashAttention-3 in plain PyTorch: the FA2 recurrence, with optional simulated FP8.

None of FA3's Hopper features (asynchronous copies, warp specialisation, pipelining,
native FP8 matrix multiplies) can be expressed at this level.
"""
import torch

from ...common.blockwise import BlockwiseAttention, blockwise_forward
from ...common.quant import hadamard_rotate, quantize_blocks


def fa3_torch(q, k, v, causal, softmax_scale, spec, fp8=False):
    if not fp8:
        return BlockwiseAttention.apply(q, k, v, causal, softmax_scale, spec.br, spec.bc, False)
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)):
        raise NotImplementedError("simulated FP8 has no gradient: rounding is flat almost everywhere")
    dtype = q.dtype
    if q.shape[-1] & (q.shape[-1] - 1) == 0:
        q, k = hadamard_rotate(q), hadamard_rotate(k)
    q, k, v = quantize_blocks(q, spec.br), quantize_blocks(k, spec.bc), quantize_blocks(v, spec.bc)
    o, lse = blockwise_forward(
        q, k, v, causal=causal, softmax_scale=softmax_scale, br=spec.br, bc=spec.bc, renorm_each_block=False
    )
    return o.to(dtype), lse
