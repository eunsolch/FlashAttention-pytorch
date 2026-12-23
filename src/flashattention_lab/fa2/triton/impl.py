"""FlashAttention-2 recurrence on the fused Triton kernel: one division, after the last tile."""
from ...kernels.triton_fwd import attention_forward


def fa2_triton(q, k, v, causal, softmax_scale, spec):
    return attention_forward(
        q, k, v, causal=causal, softmax_scale=softmax_scale, spec=spec, renorm_each_block=False
    )
