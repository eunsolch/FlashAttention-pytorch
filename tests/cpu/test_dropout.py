"""Standalone dropout helper. The attention backends do not implement dropout."""
import pytest
import torch

from flashattention_lab.common.dropout import apply_dropout


def test_dropping_everything_gives_zeros():
    out, mask = apply_dropout(torch.ones(4, 8), p=1.0)
    assert torch.equal(out, torch.zeros(4, 8)) and not mask.any()


def test_kept_values_are_scaled_so_the_mean_is_preserved():
    out, mask = apply_dropout(torch.ones(4, 8), p=0.75, generator=torch.Generator().manual_seed(0))
    assert torch.equal(out, mask * 4.0)


@pytest.mark.parametrize("p", [-0.1, 1.1])
def test_probability_outside_zero_to_one_is_rejected(p):
    with pytest.raises(ValueError, match="between 0 and 1"):
        apply_dropout(torch.ones(2), p=p)
