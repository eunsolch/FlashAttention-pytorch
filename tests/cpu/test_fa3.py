"""FlashAttention-3: simulated FP8 inputs, plus the shared exact path."""
import pytest
import torch

from flashattention_lab import flash_attention
from flashattention_lab.common.quant import hadamard_rotate, quantize_blocks, round_to_e4m3
from tests.inputs import DTYPES, LOCAL_DEVICES, make_qkv
from tests.reference import reference_forward
from tests.tolerances import relative_error


@pytest.mark.parametrize("d", [1, 2, 8, 64, 128])
def test_hadamard_transform_is_orthonormal(d):
    h = hadamard_rotate(torch.eye(d)[None])[0]
    torch.testing.assert_close(h @ h.T, torch.eye(d), atol=1e-6, rtol=0)
    # A Walsh-Hadamard matrix mixes every channel equally: each entry is +-1/sqrt(d).
    torch.testing.assert_close(h.abs(), torch.full((d, d), d**-0.5))


@pytest.mark.parametrize("device", LOCAL_DEVICES)
def test_rotating_q_and_k_leaves_scores_unchanged(device):
    q, k, _ = make_qkv((2, 33, 64), device=device)
    rotated = hadamard_rotate(q) @ hadamard_rotate(k).transpose(1, 2)
    torch.testing.assert_close(rotated, q @ k.transpose(1, 2), atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("device", LOCAL_DEVICES)
def test_e4m3_rounding_matches_pytorch(device):
    """Every finite float16 value and a wide float32 sample, against PyTorch's CPU cast."""
    every_half = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.float16).float()
    generator = torch.Generator().manual_seed(0)
    exponents = torch.randint(-20, 20, (100_000,), generator=generator)
    x = torch.cat([every_half[every_half.isfinite()], torch.randn(100_000, generator=generator) * 2.0**exponents])
    expected = x.to(torch.float8_e4m3fn).float()
    assert torch.equal(round_to_e4m3(x.to(device)).cpu(), expected)


def test_e4m3_known_values():
    x = torch.tensor([0.0, 1.0, 1.0625, 1.1875, 449.0, 1e30, -1e30, 2.0**-10, 2.0**-9])
    want = torch.tensor([0.0, 1.0, 1.0, 1.25, 448.0, 448.0, -448.0, 0.0, 2.0**-9])
    assert torch.equal(round_to_e4m3(x), want)
    assert round_to_e4m3(torch.tensor([float("nan")])).isnan().all()


def test_each_block_uses_its_own_scale():
    """One huge row must not flush the values of other blocks to zero."""
    x = torch.ones(1, 96, 32)
    x[:, 64:] = 1e6
    out = quantize_blocks(x, 32)
    torch.testing.assert_close(out, x, rtol=0.0626, atol=0)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("device", LOCAL_DEVICES)
def test_simulated_fp8_is_close_to_exact_but_not_equal(device, dtype, causal):
    """E4M3 has 4 significant bits, so each input moves by up to 1/17 of its value.

    The output error should be of that order: well above float32 rounding, which proves
    quantisation happened, and well below the error of a broken transform (about 1).
    """
    q, k, v = make_qkv((1, 2, 129, 64), dtype=dtype, device=device)
    o, _, info = flash_attention(q, k, v, variant="fa3", causal=causal, fp8=True, return_info=True)
    assert o.dtype == dtype and info.precision == "simulated-e4m3" and info.backend == "torch"
    error = relative_error(o, reference_forward(q, k, v, causal=causal)[0])
    assert 0.02 < error < 0.1


@pytest.mark.parametrize("dtype,magnitude", [(torch.float16, 1e4), (torch.float32, 1e6), (torch.bfloat16, 1e6)], ids=str)
def test_simulated_fp8_handles_large_inputs(dtype, magnitude):
    q, k, v = make_qkv((1, 65, 32), dtype=torch.float32)
    q, k, v = ((t.clamp(-3, 3) * magnitude).to(dtype) for t in (q, k, v))
    o, lse = flash_attention(q, k, v, variant="fa3", fp8=True)
    assert o.isfinite().all() and lse.isfinite().all()


def test_head_dim_that_is_not_a_power_of_two_skips_the_rotation():
    q, k, v = make_qkv((1, 65, 48))
    o, _ = flash_attention(q, k, v, variant="fa3", fp8=True)
    assert relative_error(o, reference_forward(q, k, v, causal=False)[0]) < 0.1


def test_simulated_fp8_is_forward_only_and_fa3_only():
    q = torch.randn(1, 16, 32)
    with pytest.raises(NotImplementedError, match="gradient"):
        flash_attention(q.clone().requires_grad_(), q, q, variant="fa3", fp8=True)
    with pytest.raises(ValueError, match="fa3"):
        flash_attention(q, q, q, variant="fa1", fp8=True)
