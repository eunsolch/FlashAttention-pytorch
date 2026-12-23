"""Everything else that runs on CUDA tensors."""
import pytest
import torch

from flashattention_lab import backend_status, flash_attention
from tests.gpu.target import DEVICE
from tests.inputs import DTYPES, make_qkv
from tests.reference import reference_forward, reference_gradients
from tests.tolerances import assert_gradient_close, assert_lse_close, assert_output_close
from tests.triton_cases import check_backward

CAUSAL = pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
needs_extension = pytest.mark.skipif(not backend_status()["aten"].available, reason="the C++ extension is not built")


@CAUSAL
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("seq_len", [16, 65, 129])
@pytest.mark.parametrize("head_dim", [32, 64, 128])
def test_experimental_triton_backward(head_dim, seq_len, dtype, causal):
    check_backward((2, seq_len, head_dim), dtype=dtype, device=DEVICE, causal=causal)


@CAUSAL
def test_experimental_triton_backward_through_lse(causal):
    check_backward((2, 129, 32), dtype=torch.float32, device=DEVICE, causal=causal, use_lse=True)


@CAUSAL
@pytest.mark.parametrize("variant", ["fa1", "fa2", "fa3"])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("backend", ["torch", pytest.param("aten", marks=needs_extension)])
def test_block_wise_backends(backend, dtype, variant, causal):
    q, k, v = make_qkv((1, 2, 300, 32), dtype=dtype, device=DEVICE)
    o, lse, info = flash_attention(q, k, v, variant=variant, causal=causal, backend=backend, return_info=True)
    expected_o, expected_lse = reference_forward(q, k, v, causal=causal)
    assert info.backend == backend and o.device == q.device
    assert_output_close(o, expected_o, dtype)
    assert_lse_close(lse, expected_lse)


@CAUSAL
@pytest.mark.parametrize("variant", ["fa1", "fa2", "fa3"])
@pytest.mark.parametrize("backend", ["torch", pytest.param("aten", marks=needs_extension)])
def test_block_wise_gradients(backend, variant, causal):
    q, k, v = (t.requires_grad_() for t in make_qkv((2, 300, 32), device=DEVICE))
    do = make_qkv((2, 300, 32), device=DEVICE, seed=1)[0]
    o, _ = flash_attention(q, k, v, variant=variant, causal=causal, backend=backend)
    (o * do).sum().backward()
    for leaf, want in zip((q, k, v), reference_gradients(q, k, v, do, causal=causal)):
        assert_gradient_close(leaf.grad, want, torch.float32)


def test_simulated_fp8_matches_the_cpu():
    q, k, v = make_qkv((1, 129, 64))
    on_cpu, _ = flash_attention(q, k, v, variant="fa3", fp8=True)
    on_gpu, _ = flash_attention(*(t.to(DEVICE) for t in (q, k, v)), variant="fa3", fp8=True)
    torch.testing.assert_close(on_gpu.cpu(), on_cpu, atol=1e-5, rtol=1e-5)
