"""FlashAttention-1 recurrence in the C++/ATen extension: host C++, not a CUDA kernel."""
from ...common.aten_ext import AtenAttention


def fa1_aten(q, k, v, causal, softmax_scale, spec):
    return AtenAttention.apply(q, k, v, causal, softmax_scale, spec.br, spec.bc, True)
