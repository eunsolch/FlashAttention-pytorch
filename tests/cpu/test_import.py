"""The package must import and run on a machine without Triton, CUDA or a compiler."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"

BLOCK_TRITON = textwrap.dedent(
    """
    import sys

    class Blocker:
        def find_spec(self, name, path=None, target=None):
            if name == "triton" or name.startswith("triton."):
                raise ModuleNotFoundError("triton is blocked in this test", name="triton")
            return None

    sys.meta_path.insert(0, Blocker())
    """
)


def run_without_triton(body: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", BLOCK_TRITON + textwrap.dedent(body)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(SRC)},
    )


@pytest.mark.parametrize(
    "module",
    ["flashattention_lab", "flashattention_lab.fa1.op", "flashattention_lab.fa2.op", "flashattention_lab.fa3.op"],
)
def test_imports_without_triton(module):
    result = run_without_triton(
        f"""
        import importlib
        importlib.import_module({module!r})
        assert "triton" not in sys.modules
        """
    )
    assert result.returncode == 0, result.stderr


def test_fa1_runs_without_triton():
    result = run_without_triton(
        """
        import torch
        from flashattention_lab.fa1.op import fa1_attention
        q = torch.randn(2, 16, 32)
        o, lse = fa1_attention(q, q, q, causal=True)
        assert o.shape == q.shape and lse.shape == (2, 16)
        """
    )
    assert result.returncode == 0, result.stderr
