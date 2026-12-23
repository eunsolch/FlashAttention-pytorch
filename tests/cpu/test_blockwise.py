"""The tiled forward and backward passes against a dense float64 reference."""
import pytest
import torch

from flashattention_lab.common.blockwise import BlockwiseAttention, blockwise_backward, blockwise_forward
from tests.inputs import DTYPES, HEAD_DIMS, LOCAL_DEVICES, SEQ_LENGTHS, make_qkv
from tests.reference import reference_forward, reference_gradients
from tests.tolerances import assert_gradient_close, assert_lse_close, assert_output_close

# (br, bc): query and key tile sizes. (128, 64) has tall tiles and (32, 48) never lines up.
TILES = [(128, 128), (64, 128), (128, 64), (32, 48)]
RECURRENCES = pytest.mark.parametrize("renorm", [True, False], ids=["fa1", "fa2"])
CAUSAL = pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])


def run_forward(q, k, v, *, causal, renorm, scale=None, tile=(64, 64)):
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    return blockwise_forward(
        q, k, v, causal=causal, softmax_scale=scale, br=tile[0], bc=tile[1], renorm_each_block=renorm
    )


@RECURRENCES
@CAUSAL
@pytest.mark.parametrize("device", LOCAL_DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
@pytest.mark.parametrize("seq_len", SEQ_LENGTHS)
def test_forward_matches_reference(seq_len, head_dim, dtype, device, causal, renorm):
    q, k, v = make_qkv((2, seq_len, head_dim), dtype=dtype, device=device)
    o, lse = run_forward(q, k, v, causal=causal, renorm=renorm)
    expected_o, expected_lse = reference_forward(q, k, v, causal=causal)
    assert o.dtype == dtype and o.shape == q.shape and lse.shape == q.shape[:-1]
    assert_output_close(o, expected_o, dtype)
    assert_lse_close(lse, expected_lse)


@RECURRENCES
@CAUSAL
@pytest.mark.parametrize("tile", TILES, ids=str)
@pytest.mark.parametrize("seq_len", [129, 300])
def test_forward_for_every_tile_geometry(seq_len, tile, causal, renorm):
    q, k, v = make_qkv((2, seq_len, 32))
    o, lse = run_forward(q, k, v, causal=causal, renorm=renorm, tile=tile)
    expected_o, expected_lse = reference_forward(q, k, v, causal=causal)
    assert_output_close(o, expected_o, q.dtype)
    assert_lse_close(lse, expected_lse)


@RECURRENCES
@CAUSAL
@pytest.mark.parametrize("scale", [0.0, 1e-3, 1.0, 10.0])
def test_custom_softmax_scale(scale, causal, renorm):
    q, k, v = make_qkv((2, 129, 32))
    # Scores grow with the scale, and with them the rounding error of a float32 score.
    q = q / max(scale, 1.0)
    o, lse = run_forward(q, k, v, causal=causal, renorm=renorm, scale=scale)
    expected_o, expected_lse = reference_forward(q, k, v, causal=causal, softmax_scale=scale)
    assert_output_close(o, expected_o, q.dtype)
    assert_lse_close(lse, expected_lse)


@RECURRENCES
@CAUSAL
@pytest.mark.parametrize("magnitude", [1e2, 1e4])
def test_large_scores_do_not_overflow(magnitude, causal, renorm):
    """exp() of the raw scores overflows float32 by thousands of orders of magnitude."""
    q, k, v = make_qkv((2, 129, 32))
    q, k = q.sign() * magnitude, k.sign() * magnitude  # exact scores in float32
    o, lse = run_forward(q, k, v, causal=causal, renorm=renorm, scale=1.0)
    expected_o, expected_lse = reference_forward(q, k, v, causal=causal, softmax_scale=1.0)
    assert_output_close(o, expected_o, q.dtype)
    assert_lse_close(lse, expected_lse)


def test_fa1_and_fa2_recurrences_differ_where_the_papers_say():
    """FA1 divides by the running sum at every tile; FA2 only once, after the last tile.

    With equal scores FA2's accumulator reaches n * v before the final division, so it
    overflows float32 where FA1's stays at v. Neither overflows at realistic magnitudes.
    """
    zeros, v = torch.zeros(1, 300, 32), torch.full((1, 300, 32), 2e36)
    fa1, _ = run_forward(zeros, zeros, v, causal=False, renorm=True, tile=(128, 128))
    fa2, _ = run_forward(zeros, zeros, v, causal=False, renorm=False, tile=(128, 128))
    torch.testing.assert_close(fa1, v)
    assert torch.isinf(fa2).all()


@RECURRENCES
def test_non_contiguous_inputs(renorm):
    q, k, v = (t.transpose(1, 2) for t in make_qkv((2, 32, 129)))
    assert not q.is_contiguous()
    o, lse = run_forward(q, k, v, causal=True, renorm=renorm)
    expected_o, expected_lse = reference_forward(q, k, v, causal=True)
    assert_output_close(o, expected_o, q.dtype)
    assert_lse_close(lse, expected_lse)


@CAUSAL
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("tile", TILES, ids=str)
@pytest.mark.parametrize("seq_len", [16, 129, 300])
def test_backward_matches_autograd(seq_len, tile, dtype, causal):
    q, k, v = make_qkv((2, seq_len, 32), dtype=dtype)
    do = make_qkv((2, seq_len, 32), dtype=dtype, seed=1)[0]
    scale = 32**-0.5
    tiles = dict(causal=causal, softmax_scale=scale, br=tile[0], bc=tile[1])
    o, lse = blockwise_forward(q, k, v, renorm_each_block=True, **tiles)
    actual = blockwise_backward(q, k, v, o, do, lse, **tiles)
    for grad, expected, leaf in zip(actual, reference_gradients(q, k, v, do, causal=causal), (q, k, v)):
        assert grad.dtype == dtype and grad.shape == leaf.shape
        assert_gradient_close(grad, expected, dtype)


def test_single_token_has_no_query_or_key_gradient():
    """softmax over one key is always 1, so only v can receive a gradient."""
    q, k, v = make_qkv((2, 1, 32))
    do = torch.ones_like(q)
    tiles = dict(causal=True, softmax_scale=32**-0.5, br=64, bc=64)
    o, lse = blockwise_forward(q, k, v, renorm_each_block=True, **tiles)
    dq, dk, dv = blockwise_backward(q, k, v, o, do, lse, **tiles)
    assert dq.abs().max() < 1e-5 and dk.abs().max() < 1e-5
    torch.testing.assert_close(dv, do)


@RECURRENCES
@CAUSAL
@pytest.mark.parametrize("device", LOCAL_DEVICES)
@pytest.mark.parametrize("use_lse", [False, True], ids=["output", "output+lse"])
def test_autograd_function_gradients(use_lse, device, causal, renorm):
    leaves = [t.requires_grad_() for t in make_qkv((2, 129, 32), device=device)]
    do = make_qkv((2, 129, 32), device=device, seed=1)[0]
    dlse = do[..., 0] if use_lse else None
    o, lse = BlockwiseAttention.apply(*leaves, causal, 32**-0.5, 64, 48, renorm)
    loss = (o * do).sum() + ((lse * dlse).sum() if use_lse else 0)
    loss.backward()
    expected = reference_gradients(*leaves, do, causal=causal, dlse=dlse)
    for leaf, want in zip(leaves, expected):
        assert_gradient_close(leaf.grad, want, torch.float32)


def test_autograd_saves_no_attention_matrix():
    """Backward recomputes each tile, so saved memory is linear in sequence length."""
    n = 256
    saved = []
    leaves = [t.requires_grad_() for t in make_qkv((1, n, 32))]
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t.numel()) or t, lambda t: t):
        BlockwiseAttention.apply(*leaves, False, 32**-0.5, 64, 64, True)
    assert saved and max(saved) <= n * 32


@pytest.mark.parametrize("autocast_dtype", [torch.bfloat16, torch.float16], ids=str)
def test_autocast_does_not_lower_the_internal_precision(autocast_dtype):
    """Mixed-precision training must not turn the float32 matmuls into 16-bit ones."""
    leaves = [t.requires_grad_() for t in make_qkv((2, 129, 32))]
    do = make_qkv((2, 129, 32), seed=1)[0]
    with torch.autocast("cpu", dtype=autocast_dtype):
        o, lse = BlockwiseAttention.apply(*leaves, True, 1.0, 64, 64, True)
        (o * do).sum().backward()
    expected_o, expected_lse = reference_forward(*leaves, causal=True, softmax_scale=1.0)
    assert_output_close(o, expected_o, torch.float32)
    assert_lse_close(lse, expected_lse)
    for leaf, want in zip(leaves, reference_gradients(*leaves, do, causal=True, softmax_scale=1.0)):
        assert_gradient_close(leaf.grad, want, torch.float32)
