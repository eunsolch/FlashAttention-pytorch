"""``pytest tests/gpu`` needs an NVIDIA GPU. Without one every test is skipped, which is not a pass."""
import os

import pytest
import torch

from flashattention_lab import backend_status


def pytest_collection_modifyitems(items):
    here = os.path.dirname(__file__)
    mine = [item for item in items if str(item.path).startswith(here)]
    if not torch.cuda.is_available():
        for item in mine:
            item.add_marker(pytest.mark.skip(reason="no CUDA GPU"))
        return
    # If Triton is missing on a GPU machine its tests fail instead of being skipped:
    # this suite exists to verify that backend.
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        for item in mine:
            if getattr(item, "callspec", None) and torch.bfloat16 in item.callspec.params.values():
                item.add_marker(pytest.mark.skip(reason="bfloat16 needs compute capability 8.0"))


def pytest_report_header():
    lines = [f"backend {name}: {'available' if s.available else s.reason}" for name, s in backend_status().items()]
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        lines.insert(0, f"GPU: {p.name}, compute capability {p.major}.{p.minor}, {p.total_memory / 2**30:.1f} GiB")
    return lines
