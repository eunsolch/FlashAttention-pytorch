"""The verified baseline is taken from Git history, not from a copy that could drift."""
import subprocess
from pathlib import Path

import pytest
import torch

from benchmarks.baseline import BASELINE_COMMIT, load_baseline
from tests.inputs import make_qkv

REPO = Path(__file__).resolve().parents[2]


def test_baseline_is_the_commit_that_was_measured_on_the_t4():
    import json

    measured = json.loads((REPO / "docs/results/t4-647a292/env.json").read_text())["benchmark"]["commit"]
    assert BASELINE_COMMIT == measured


def test_baseline_package_is_separate_from_the_current_one():
    import flashattention_lab

    baseline = load_baseline()
    assert baseline is load_baseline() and baseline is not flashattention_lab
    folder = Path(baseline.__file__).parent
    assert REPO not in folder.parents
    kernel = subprocess.run(
        ["git", "-C", str(REPO), "show", f"{BASELINE_COMMIT}:src/flashattention_lab/kernels/triton_fwd.py"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert (folder / "kernels" / "triton_fwd.py").read_text() == kernel
    q, k, v = make_qkv((1, 2, 65, 32))
    o, _, info = baseline.flash_attention(q, k, v, causal=True, return_info=True)
    assert type(info).__module__.startswith("flashattention_lab_baseline")
    torch.testing.assert_close(o, flashattention_lab.flash_attention(q, k, v, causal=True)[0])
