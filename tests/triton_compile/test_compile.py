"""Compile every default Triton kernel configuration to GPU code, without a GPU.

This catches what the interpreter cannot: Python that Triton has no translation for (the
original kernels used ``break`` and ``continue``) and tiles that need more shared memory
than the GPU has. It does not run anything, so it says nothing about results or speed.
"""
import pytest
import torch

from flashattention_lab.backends import TRITON_HEAD_DIMS
from flashattention_lab.common.spec import pick_triton_tiles

# Compute capability -> shared memory available to one thread block, in bytes (CUDA C++
# Programming Guide 12.4, technical specifications per compute capability). Capability 8.0
# has 163 KB, but 8.6 and 8.9 have 99 KB and use the same tiles, so they set the limit.
SHARED_MEMORY = {75: 64 * 1024, 80: 99 * 1024}
TYPE_NAMES = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}


def compile_kernel(kernel, capability, pointers, scalars, constexprs, num_warps):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource

    signature = {**pointers, **scalars, **{name: "constexpr" for name in constexprs}}
    assert set(signature) == set(kernel.arg_names)
    source = ASTSource(fn=kernel, signature=signature, constexprs=constexprs)
    return triton.compile(source, target=GPUTarget("cuda", capability, 32), options={"num_warps": num_warps})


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
        constexprs={"HEAD_DIM": head_dim, "BR": spec.br, "BC": spec.bc, "CAUSAL": causal, "RENORM": renorm},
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
