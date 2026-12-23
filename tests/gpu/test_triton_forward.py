"""The Triton forward kernels on a real GPU. This is the primary GPU validation."""
import pytest
import torch

from flashattention_lab import flash_attention
from flashattention_lab.common.spec import CANDIDATE_TILES, TENSOR_CORE_CANDIDATES
from tests.gpu.target import BACKEND, DEVICE
from tests.inputs import DTYPES, HEAD_DIMS, SEQ_LENGTHS, make_qkv
from tests.tolerances import assert_output_close, as_float64
from tests.triton_cases import check_forward

RUN = dict(backend=BACKEND, device=DEVICE)
CAUSAL = pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
DTYPE = pytest.mark.parametrize("dtype", DTYPES, ids=str)


@CAUSAL
@DTYPE
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
@pytest.mark.parametrize("seq_len", SEQ_LENGTHS)
def test_fa1_matches_reference(seq_len, head_dim, dtype, causal):
    check_forward((1, 2, seq_len, head_dim), variant="fa1", dtype=dtype, causal=causal, **RUN)


@CAUSAL
@DTYPE
@pytest.mark.parametrize("variant", ["fa2", "fa3"])
@pytest.mark.parametrize("seq_len", [1, 63, 64, 65, 129, 256])
def test_other_variants_match_reference(seq_len, variant, dtype, causal):
    check_forward((1, 2, seq_len, 64), variant=variant, dtype=dtype, causal=causal, **RUN)


@CAUSAL
@pytest.mark.parametrize("batch", [1, 2, 4])
@pytest.mark.parametrize("heads", [1, 4])
def test_batches_and_heads(heads, batch, causal):
    check_forward((batch, heads, 129, 32), variant="fa1", dtype=torch.float16, causal=causal, **RUN)


@CAUSAL
def test_flattened_input_gives_the_same_bits(causal):
    q, k, v = make_qkv((2, 4, 129, 64), dtype=torch.float16, device=DEVICE)
    o, lse = flash_attention(q, k, v, causal=causal, backend=BACKEND)
    flat_o, flat_lse = flash_attention(*(t.flatten(0, 1) for t in (q, k, v)), causal=causal, backend=BACKEND)
    assert torch.equal(flat_o, o.flatten(0, 1)) and torch.equal(flat_lse, lse.flatten(0, 1))


@CAUSAL
@pytest.mark.parametrize("tile", [(64, 32), (32, 64), (16, 64)], ids=str)
def test_unequal_tiles(tile, causal):
    check_forward((1, 2, 300, 32), variant="fa1", dtype=torch.float32, causal=causal, tile=tile, **RUN)


@CAUSAL
@pytest.mark.parametrize("head_dim", [64, 128])
def test_benchmark_sized_sequence(head_dim, causal):
    check_forward((1, 2, 2048, head_dim), variant="fa1", dtype=torch.float16, causal=causal, **RUN)


@pytest.mark.parametrize("scale", [0.0, 1e-3, 1.0])
def test_custom_softmax_scale(scale):
    check_forward((1, 2, 129, 32), variant="fa1", dtype=torch.float32, causal=True, softmax_scale=scale, **RUN)


@CAUSAL
@pytest.mark.parametrize("magnitude", [1e2, 1e4])
def test_scores_too_large_for_a_plain_exp(magnitude, causal):
    q, k, v = make_qkv((2, 129, 32), device=DEVICE)
    inputs = (q.sign() * magnitude, k.sign() * magnitude, v)
    check_forward(None, inputs=inputs, variant="fa1", dtype=None, causal=causal, softmax_scale=1.0, **RUN)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_output_above_the_float16_range(dtype):
    q, k, v = make_qkv((2, 129, 32), dtype=dtype, device=DEVICE)
    o, _ = check_forward(None, inputs=(q, k, v * 1e6), v_scale=1e6, variant="fa1", dtype=None, causal=True, **RUN)
    assert o.abs().max() > 65504


def test_non_contiguous_input():
    inputs = tuple(t.transpose(1, 2) for t in make_qkv((2, 129, 4, 32), dtype=torch.float16, device=DEVICE))
    assert not inputs[0].is_contiguous()
    check_forward(None, inputs=inputs, variant="fa1", dtype=None, causal=True, **RUN)


def test_gradients_are_refused_or_routed_to_pytorch():
    q, k, v = (t.requires_grad_() for t in make_qkv((1, 2, 65, 32), device=DEVICE))
    with pytest.raises(RuntimeError, match="forward-only"):
        flash_attention(q, k, v, backend=BACKEND)
    o, _, info = flash_attention(q, k, v, return_info=True)
    assert info.backend == "torch" and info.fallback_reason
    o.sum().backward()
    assert q.grad is not None


def test_unsupported_head_dim_names_the_supported_ones():
    q = torch.zeros(1, 16, 48, device=DEVICE)
    with pytest.raises(RuntimeError, match="16, 32, 64, 128, 256"):
        flash_attention(q, q, q, backend=BACKEND)


def test_agrees_with_pytorch_sdpa():
    q, k, v = make_qkv((2, 4, 129, 64), device=DEVICE)
    o, _ = flash_attention(q, k, v, causal=True, backend=BACKEND)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert_output_close(o, as_float64(expected), torch.float32)


def candidates():
    """The settings the tuner may pick on this GPU."""
    fast = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)
    table = TENSOR_CORE_CANDIDATES if fast else CANDIDATE_TILES
    return [pytest.param(d, s, id=f"d{d}-{s}") for d, specs in table.items() for s in specs]


@CAUSAL
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)  # what the tuner uses
@pytest.mark.parametrize("head_dim,spec", candidates())
def test_tuning_candidates_are_correct(head_dim, spec, dtype, causal):
    for seq_len in (33, 129, 300):
        check_forward((1, 2, seq_len, head_dim), variant="fa1", dtype=dtype, causal=causal, tile=spec, **RUN)
