"""FlashAttention-2 entry point. See :func:`flashattention_lab.flash_attention` for the arguments."""
from ..api import flash_attention


def fa2_attention(q, k, v, causal=False, softmax_scale=None, backend="auto", **options):
    return flash_attention(
        q, k, v, variant="fa2", causal=causal, softmax_scale=softmax_scale, backend=backend, **options
    )
