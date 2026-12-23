"""The experimental FA1 backward kernel in Triton's CPU interpreter. Not GPU validation."""
import pytest
import torch

from tests.triton_cases import check_backward

CAUSAL = pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])


@CAUSAL
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=str)
@pytest.mark.parametrize("seq_len", [16, 33, 64, 65, 129])
def test_gradients_match_autograd(seq_len, dtype, causal):
    check_backward((2, seq_len, 32), dtype=dtype, device="cpu", causal=causal, tile=(32, 32))


@CAUSAL
@pytest.mark.parametrize("tile", [(64, 32), (32, 64)], ids=str)
def test_unequal_tiles(tile, causal):
    check_backward((1, 129, 32), dtype=torch.float32, device="cpu", causal=causal, tile=tile)


def test_gradient_through_the_log_sum_exp():
    check_backward((1, 65, 32), dtype=torch.float32, device="cpu", causal=True, tile=(32, 32), use_lse=True)


def test_very_negative_scores_do_not_poison_padded_keys():
    """With every score at -100 the weight of a padded key would be exp(97) = inf."""
    q = torch.full((1, 33, 32), 1.0)
    v = torch.randn(1, 33, 32, generator=torch.Generator().manual_seed(0))
    check_backward(None, inputs=(q, -q, v), dtype=None, device="cpu", causal=False, softmax_scale=3.125, tile=(32, 32))


@pytest.mark.parametrize("head_dim", [16, 64, 128])
def test_default_tiles(head_dim):
    check_backward((1, 65, head_dim), dtype=torch.float32, device="cpu", causal=True)


@pytest.mark.parametrize("head_dim", [48, 256])
def test_unsupported_head_dims_are_refused(head_dim):
    with pytest.raises(ValueError, match="16, 32, 64, 128"):
        check_backward((1, 16, head_dim), dtype=torch.float32, device="cpu", causal=False)
