"""Compile every default Triton kernel configuration to GPU code, without a GPU.

This catches what the interpreter cannot: Python that Triton has no translation for (the
original kernels used ``break`` and ``continue``) and tiles that need more shared memory
than the GPU has. It does not run anything, so it says nothing about results or speed.
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from benchmarks.baseline import BASELINE_COMMIT, load_baseline
from benchmarks.compile_report import SHARED_MEMORY, TYPE_NAMES, compile_forward, compile_kernel
from flashattention_lab.backends import TRITON_HEAD_DIMS
from flashattention_lab.common.spec import BASELINE_TILES, CANDIDATE_TILES, TENSOR_CORE_CANDIDATES, pick_triton_tiles

def supported(capability, dtype):
    return dtype != torch.bfloat16 or capability >= 80


@pytest.mark.parametrize("capability", SHARED_MEMORY, ids=["T4-sm75", "Ampere-sm80"])
@pytest.mark.parametrize("dtype", TYPE_NAMES, ids=str)
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("renorm", [True, False], ids=["fa1", "fa2"])
@pytest.mark.parametrize("head_dim", TRITON_HEAD_DIMS)
def test_forward_kernel_compiles_and_fits(head_dim, renorm, causal, dtype, capability):
    if not supported(capability, dtype):
        pytest.skip("bfloat16 needs compute capability 8.0")
    from flashattention_lab.kernels.triton_fwd import attention_fwd_kernel

    spec, t = pick_triton_tiles(head_dim, dtype, divmod(capability, 10)), TYPE_NAMES[dtype]
    compiled = compile_kernel(
        attention_fwd_kernel,
        capability,
        pointers={"Q": f"*{t}", "K": f"*{t}", "V": f"*{t}", "O": f"*{t}", "LSE": "*fp32"},
        scalars={"softmax_scale": "fp32", "n_ctx": "i32"},
        constexprs={"HEAD_DIM": head_dim, "BR": spec.br, "BC": spec.bc, "CAUSAL": causal, "RENORM": renorm, "CHUNK": spec.chunk, "WIDEN": spec.widen},
        num_warps=spec.num_warps,
    )
    print(f"sm_{capability} d={head_dim} {t} causal={causal} renorm={renorm}: shared={compiled.metadata.shared}")
    assert compiled.asm["ptx"]
    assert compiled.metadata.shared <= SHARED_MEMORY[capability]


@pytest.mark.parametrize("capability", SHARED_MEMORY, ids=["T4-sm75", "Ampere-sm80"])
@pytest.mark.parametrize("dtype", TYPE_NAMES, ids=str)
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("head_dim", [16, 32, 64, 128])
def test_backward_kernel_compiles_and_fits(head_dim, causal, dtype, capability):
    if not supported(capability, dtype):
        pytest.skip("bfloat16 needs compute capability 8.0")
    from flashattention_lab.kernels.triton_bwd import attention_bwd_kernel, pick_backward_tiles

    spec, t = pick_backward_tiles(head_dim), TYPE_NAMES[dtype]
    compiled = compile_kernel(
        attention_bwd_kernel,
        capability,
        pointers={**{name: f"*{t}" for name in ("Q", "K", "V", "DO", "DK", "DV")}, "LSE": "*fp32", "CORRECTION": "*fp32", "DQ": "*fp32"},
        scalars={"softmax_scale": "fp32", "n_ctx": "i32"},
        constexprs={"HEAD_DIM": head_dim, "BR": spec.br, "BC": spec.bc, "CAUSAL": causal},
        num_warps=spec.num_warps,
    )
    assert compiled.asm["ptx"]
    assert compiled.metadata.shared <= SHARED_MEMORY[capability]


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("head_dim,spec", [pytest.param(d, s, id=f"d{d}-{s}") for d, specs in TENSOR_CORE_CANDIDATES.items() for s in specs])
def test_tensor_core_candidates_compile_and_fit(head_dim, spec, causal):
    compiled = compile_forward(head_dim, spec, 80, causal=causal)
    assert "mma.sync" in compiled.asm["ptx"] and compiled.metadata.shared <= SHARED_MEMORY[80]


def instructions(ptx):
    """The instruction sequence, without comments, debug records or virtual register numbers."""
    lines = (re.sub(r"//.*", "", line).strip() for line in ptx.split(".section")[0].splitlines())
    skip = (".loc", ".file", "$L__tmp", ".reg")
    return [re.sub(r"%[a-z]+\d+", "%r", line) for line in lines if line and not line.startswith(skip)]


def has_baseline_commit():
    root = Path(__file__).resolve().parents[2]
    command = ["git", "-C", str(root), "cat-file", "-e", BASELINE_COMMIT]
    return shutil.which("git") is not None and subprocess.run(command, capture_output=True).returncode == 0


@pytest.mark.skipif(not has_baseline_commit(), reason="the baseline commit is not in this checkout")
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("dtype", ["fp16", "fp32"])
@pytest.mark.parametrize("head_dim", BASELINE_TILES)
def test_default_settings_still_generate_the_verified_code(head_dim, dtype, causal):
    """With the new options off, the GPU code is the code that passed on the Tesla T4."""
    import importlib

    kernel = importlib.import_module(f"{load_baseline().__name__}.kernels.triton_fwd").attention_fwd_kernel
    spec = BASELINE_TILES[head_dim]
    verified = compile_kernel(
        kernel, 75,
        pointers={**{name: f"*{dtype}" for name in ("Q", "K", "V", "O")}, "LSE": "*fp32"},
        scalars={"softmax_scale": "fp32", "n_ctx": "i32"},
        constexprs={"HEAD_DIM": head_dim, "BR": spec.br, "BC": spec.bc, "CAUSAL": causal, "RENORM": True},
        num_warps=spec.num_warps,
    )
    current = compile_forward(head_dim, spec, 75, dtype=dtype, causal=causal)
    assert instructions(current.asm["ptx"]) == instructions(verified.asm["ptx"])


@pytest.mark.parametrize("multiply", [True, False], ids=["product", "load"])
@pytest.mark.parametrize("head_dim,spec", [pytest.param(d, s, id=f"d{d}-{s}") for d, specs in CANDIDATE_TILES.items() for s in [BASELINE_TILES[d], *specs]])
def test_micro_kernels_compile_and_fit(head_dim, spec, multiply):
    from benchmarks.micro_kernels import score_sums_kernel

    compiled = compile_kernel(
        score_sums_kernel, 75,
        pointers={"Q": "*fp16", "K": "*fp16", "OUT": "*fp32"},
        scalars={"n_ctx": "i32"},
        constexprs={
            "HEAD_DIM": head_dim, "BR": spec.br, "BC": spec.bc, "CHUNK": spec.chunk, "WIDEN": spec.widen,
            "MULTIPLY": multiply,
        },
        num_warps=spec.num_warps,
    )
    assert compiled.metadata.shared <= SHARED_MEMORY[75]
    assert ("fma.rn.f32" in compiled.asm["ptx"]) == multiply
