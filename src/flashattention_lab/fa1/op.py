"""FlashAttention-1 entry point. See :func:`flashattention_lab.flash_attention` for the arguments."""
from ..api import flash_attention


def fa1_attention(q, k, v, causal=False, softmax_scale=None, backend="auto", **options):
    return flash_attention(
        q, k, v, variant="fa1", causal=causal, softmax_scale=softmax_scale, backend=backend, **options
    )
