"""The microbenchmark kernels must do the work they claim to time."""
import pytest
import torch

from flashattention_lab.common.spec import TileSpec
from tests.inputs import make_qkv


@pytest.mark.parametrize("spec", [TileSpec(32, 32, 4), TileSpec(32, 16, 4, chunk=8, widen=True)], ids=str)
@pytest.mark.parametrize("seq_len", [32, 65])
def test_product_kernel_multiplies_every_query_with_every_key(seq_len, spec):
    from benchmarks.micro_kernels import score_sums

    q, k, _ = make_qkv((2, seq_len, 32), dtype=torch.float16)
    expected = q.double() @ k.double().sum(1, keepdim=True).transpose(1, 2)
    torch.testing.assert_close(score_sums(q, k, spec, multiply=True).double(), expected[..., 0], atol=1e-2, rtol=1e-3)


def test_load_kernel_reads_every_key_once_per_query_tile():
    from benchmarks.micro_kernels import score_sums

    q, k, _ = make_qkv((2, 65, 32), dtype=torch.float16)
    total = k.double().sum((1, 2))
    out = score_sums(q, k, TileSpec(32, 32, 4), multiply=False).double()
    torch.testing.assert_close(out, total[:, None].expand(-1, 65), atol=1e-2, rtol=1e-3)
