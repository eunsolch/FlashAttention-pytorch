"""One small Triton call per variant against exact attention. Exits 1 if any fails.

    python -m benchmarks.quick_check
"""
from __future__ import annotations

import sys

import torch

from flashattention_lab import flash_attention
from flashattention_lab.common.correctness import attention_error, dense_reference


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    q, k, v = (torch.randn(1, 4, 129, 64, device=device, dtype=torch.float16) for _ in range(3))
    exact, _ = dense_reference(q, k, v, causal=True, softmax_scale=64**-0.5)
    failures = 0
    for variant in ("fa1", "fa2"):
        try:
            out, _, info = flash_attention(q, k, v, variant=variant, causal=True, backend="triton", return_info=True)
            error = attention_error(out, exact)
            good = error["relative_error"] <= 2 * torch.finfo(torch.float16).eps
            print(f"{variant}: {'ok' if good else 'WRONG'} on {info.backend}, {info.br}x{info.bc} tiles, {error}")
        except Exception as exc:  # report both variants whatever happens to the first
            good = False
            print(f"{variant}: FAILED, {type(exc).__name__}: {exc}")
        failures += not good
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
