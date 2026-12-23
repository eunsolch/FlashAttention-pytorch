"""The dense reference and error metrics that the benchmarks use as a gate."""
import torch

from flashattention_lab.common.correctness import attention_error, dense_reference
from tests.inputs import make_qkv
from tests.reference import reference_forward


def test_dense_reference_matches_the_independent_one():
    for causal in (False, True):
        q, k, v = make_qkv((2, 3, 65, 32))
        o, lse = dense_reference(q, k, v, causal=causal, softmax_scale=0.3)
        want_o, want_lse = reference_forward(q, k, v, causal=causal, softmax_scale=0.3)
        assert o.dtype == torch.float64
        torch.testing.assert_close(o, want_o)
        torch.testing.assert_close(lse, want_lse)


def test_attention_error_values():
    expected = torch.tensor([3.0, 4.0], dtype=torch.float64)
    error = attention_error(torch.tensor([3.0, 4.5]), expected)
    assert error == {"max_abs_error": 0.5, "relative_error": 0.1}


def test_attention_error_flags_non_finite_output():
    expected = torch.ones(2, dtype=torch.float64)
    assert attention_error(torch.tensor([1.0, float("nan")]), expected)["max_abs_error"] == float("inf")
