"""FlashAttention-3 API on the FlashAttention-2 kernel.

None of FA3's Hopper-specific parts are present: no asynchronous copies (TMA), no WGMMA, no
warp specialisation, no pipelining and no native FP8.
"""
from ...kernels.triton_fwd import attention_forward


def fa3_triton(q, k, v, causal, softmax_scale, spec):
    return attention_forward(
        q, k, v, causal=causal, softmax_scale=softmax_scale, spec=spec, renorm_each_block=False
    )
