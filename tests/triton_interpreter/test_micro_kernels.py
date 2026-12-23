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


@pytest.mark.parametrize("spec", [TileSpec(32, 32, 4), TileSpec(32, 16, 4, chunk=8, widen=True)], ids=str)
def test_load_kernel_reads_everything_the_product_kernel_reads(spec):
    """Keys once per query tile and, when chunked, the queries again for every key tile."""
    from benchmarks.micro_kernels import score_sums

    q, k, _ = make_qkv((2, 65, 32), dtype=torch.float16)
    expected = k.double().sum((1, 2))[:, None].expand(-1, 65)
    if spec.chunk:
        expected = expected + q.double().sum(2) * -(-65 // spec.bc)
    torch.testing.assert_close(score_sums(q, k, spec, multiply=False).double(), expected, atol=2e-2, rtol=1e-3)
