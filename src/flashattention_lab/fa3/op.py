"""FlashAttention-3 entry point. See :func:`flashattention_lab.flash_attention` for the arguments."""
from ..api import flash_attention


def fa3_attention(q, k, v, causal=False, softmax_scale=None, backend="auto", fp8=False, **options):
    return flash_attention(
        q, k, v, variant="fa3", causal=causal, softmax_scale=softmax_scale, backend=backend, fp8=fp8, **options
    )
