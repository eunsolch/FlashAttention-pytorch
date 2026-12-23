"""Run the real Triton kernel source in Triton's CPU interpreter.

This checks indexing, masking and the softmax recurrence. It is not GPU validation: the
interpreter does not generate GPU code and accepts Python that the compiler rejects.
"""
import pytest
import torch

from flashattention_lab import flash_attention
from flashattention_lab.common.spec import CANDIDATE_TILES, TileSpec
from tests.inputs import make_qkv
from tests.triton_cases import check_forward

RUN = dict(backend="triton-interpreter", device="cpu")
VARIANT = pytest.mark.parametrize("variant", ["fa1", "fa2"])
CAUSAL = pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
DTYPE = pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=str)


@VARIANT
@CAUSAL
@DTYPE
@pytest.mark.parametrize("seq_len", [1, 16, 33, 63, 64, 65, 129])
def test_sequence_lengths_around_tile_edges(seq_len, dtype, causal, variant):
    check_forward((2, seq_len, 32), variant=variant, dtype=dtype, causal=causal, tile=(64, 64), **RUN)


@VARIANT
@CAUSAL
@pytest.mark.parametrize("tile", [(128, 32), (32, 128), (16, 64)], ids=str)
def test_unequal_tiles(tile, causal, variant):
    check_forward((1, 129, 32), variant=variant, dtype=torch.float32, causal=causal, tile=tile, **RUN)


@CAUSAL
@pytest.mark.parametrize("head_dim", [16, 64, 128])
def test_default_tiles_and_head_dims(head_dim, causal):
    check_forward((1, 2, 129, head_dim), variant="fa1", dtype=torch.float16, causal=causal, **RUN)


@CAUSAL
def test_fa3_uses_the_same_exact_kernel(causal):
    check_forward((1, 65, 32), variant="fa3", dtype=torch.float32, causal=causal, tile=(32, 32), **RUN)


@pytest.mark.parametrize("scale", [0.0, 1e-3, 1.0])
def test_custom_softmax_scale(scale):
    check_forward((1, 65, 32), variant="fa1", dtype=torch.float32, causal=True, softmax_scale=scale, tile=(32, 32), **RUN)


def test_scores_too_large_for_a_plain_exp():
    q, k, v = make_qkv((1, 65, 32))
    inputs = (q.sign() * 100, k.sign() * 100, v)
    check_forward(None, inputs=inputs, variant="fa1", dtype=None, causal=False, softmax_scale=1.0, tile=(32, 32), **RUN)


def test_float32_output_above_the_float16_range():
    q, k, v = make_qkv((1, 65, 32))
    o, _ = check_forward(
        None, inputs=(q, k, v * 1e6), v_scale=1e6, variant="fa1", dtype=None, causal=True, tile=(32, 32), **RUN
    )
    assert o.abs().max() > 65504


def test_non_contiguous_input():
    inputs = tuple(t.transpose(1, 2) for t in make_qkv((1, 65, 2, 32)))
    check_forward(None, inputs=inputs, variant="fa1", dtype=None, causal=True, tile=(32, 32), **RUN)


def test_inputs_that_need_gradients_are_refused():
    q = torch.randn(1, 16, 32, requires_grad=True)
    with pytest.raises(RuntimeError, match="forward-only"):
        flash_attention(q, q, q, backend="triton-interpreter")


@CAUSAL
@DTYPE
@pytest.mark.parametrize("head_dim,spec", [pytest.param(d, s, id=f"d{d}-{s}") for d, specs in CANDIDATE_TILES.items() for s in specs])
def test_tuning_candidates_are_correct(head_dim, spec, dtype, causal):
    for seq_len in (1, 33, 129):
        check_forward((1, seq_len, head_dim), variant="fa1", dtype=dtype, causal=causal, tile=spec, **RUN)


@CAUSAL
def test_widening_and_chunking_do_not_change_float32_results(causal):
    """For float32 inputs both options only reorganise the same multiply-adds."""
    q, k, v = make_qkv((1, 65, 64))
    plain, _ = flash_attention(q, k, v, causal=causal, tile=TileSpec(32, 32, 4), backend=RUN["backend"])
    spec = TileSpec(32, 32, 4, chunk=8, widen=True)
    chunked, _, info = flash_attention(q, k, v, causal=causal, tile=spec, backend=RUN["backend"], return_info=True)
    assert (info.num_warps, info.chunk, info.widen) == (4, 8, True)
    torch.testing.assert_close(chunked, plain, rtol=1e-5, atol=1e-5)
