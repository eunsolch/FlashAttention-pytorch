"""FlashAttention-1 on the fused Triton kernel, renormalising after every key tile."""
from ...kernels.triton_fwd import attention_forward


def fa1_triton(q, k, v, causal, softmax_scale, spec):
    return attention_forward(
        q, k, v, causal=causal, softmax_scale=softmax_scale, spec=spec, renorm_each_block=True
    )
