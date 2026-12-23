"""FlashAttention-1 on the fused Triton kernel, renormalising after every key tile."""
from ...kernels.triton_fwd import attention_forward


def fa1_triton(q, k, v, causal, softmax_scale, spec):
    return attention_forward(
        q, k, v, causal=causal, softmax_scale=softmax_scale, spec=spec, renorm_each_block=True
    )


def fa1_backward_triton_experimental(q, k, v, o, do, lse, *, causal, softmax_scale, tile=None, dlse=None):
    """Experimental: gradients ``(dq, dk, dv)`` from the Triton backward kernel.

    Takes 3-D tensors and the forward pass's ``o`` and ``lse``. Not used by autograd.
    """
    from ...kernels.triton_bwd import attention_backward

    return attention_backward(
        q, k, v, o, do, lse, causal=causal, softmax_scale=softmax_scale, tile=tile, dlse=dlse
    )
