"""FlashAttention recurrence in plain PyTorch. Differentiable, on any PyTorch device."""
from ...common.blockwise import BlockwiseAttention


def fa1_torch(q, k, v, causal, softmax_scale, spec):
    """``(o, lse)`` for ``(batch, n, d)`` inputs, with the output renormalised after every key tile."""
    return BlockwiseAttention.apply(q, k, v, causal, softmax_scale, spec.br, spec.bc, True)
