"""FlashAttention-2 recurrence in plain PyTorch. Differentiable, on any PyTorch device."""
from ...common.blockwise import BlockwiseAttention


def fa2_torch(q, k, v, causal, softmax_scale, spec):
    """``(o, lse)`` for ``(batch, n, d)`` inputs, with the output scaled once, after the last key tile."""
    return BlockwiseAttention.apply(q, k, v, causal, softmax_scale, spec.br, spec.bc, False)
