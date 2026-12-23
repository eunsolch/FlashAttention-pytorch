"""The optional C++/ATen extension. Set FLASHATTENTION_REQUIRE_EXT=1 to fail if it is missing."""
import os

import pytest
import torch

from flashattention_lab import backend_status, flash_attention
from tests.inputs import DTYPES, LOCAL_DEVICES, make_qkv
from tests.reference import reference_forward, reference_gradients
from tests.tolerances import assert_gradient_close, assert_lse_close, assert_output_close

STATUS = backend_status()["aten"]
REQUIRED = os.environ.get("FLASHATTENTION_REQUIRE_EXT") == "1"
needs_extension = pytest.mark.skipif(not STATUS.available and not REQUIRED, reason="the C++ extension is not built")
CAUSAL = pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
TILES = [(64, 64), (128, 64), (64, 128), (32, 48)]


@needs_extension
@CAUSAL
@pytest.mark.parametrize("variant", ["fa1", "fa2", "fa3"])
@pytest.mark.parametrize("device", LOCAL_DEVICES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("seq_len", [1, 63, 64, 65, 129])
def test_forward_matches_reference(seq_len, dtype, device, variant, causal):
    q, k, v = make_qkv((1, 2, seq_len, 32), dtype=dtype, device=device)
    o, lse, info = flash_attention(
        q, k, v, variant=variant, causal=causal, backend="aten", tile=(64, 64), return_info=True
    )
    expected_o, expected_lse = reference_forward(q, k, v, causal=causal)
    assert info.backend == "aten" and o.device == q.device and o.dtype == dtype
    assert_output_close(o, expected_o, dtype)
    assert_lse_close(lse, expected_lse)


@needs_extension
@CAUSAL
@pytest.mark.parametrize("variant", ["fa1", "fa2"])
@pytest.mark.parametrize("tile", TILES, ids=str)
def test_forward_for_every_tile_geometry(tile, variant, causal):
    q, k, v = make_qkv((2, 300, 32))
    o, lse = flash_attention(q, k, v, variant=variant, causal=causal, backend="aten", tile=tile)
    expected_o, expected_lse = reference_forward(q, k, v, causal=causal)
    assert_output_close(o, expected_o, q.dtype)
    assert_lse_close(lse, expected_lse)


@needs_extension
@CAUSAL
@pytest.mark.parametrize("tile", TILES, ids=str)
@pytest.mark.parametrize("device", LOCAL_DEVICES)
@pytest.mark.parametrize("use_lse", [False, True], ids=["output", "output+lse"])
def test_gradients_match_autograd(use_lse, device, tile, causal):
    """n = 300 spans several tiles. The original causal backward was only right for one."""
    q, k, v = (t.requires_grad_() for t in make_qkv((2, 300, 32), device=device))
    do = make_qkv((2, 300, 32), device=device, seed=1)[0]
    dlse = do[..., 0] if use_lse else None
    o, lse = flash_attention(q, k, v, causal=causal, backend="aten", tile=tile)
    ((o * do).sum() + ((lse * dlse).sum() if use_lse else 0)).backward()
    for leaf, want in zip((q, k, v), reference_gradients(q, k, v, do, causal=causal, dlse=dlse)):
        assert_gradient_close(leaf.grad, want, torch.float32)


@needs_extension
def test_autocast_does_not_lower_the_internal_precision():
    q, k, v = (t.requires_grad_() for t in make_qkv((2, 129, 32)))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        o, lse = flash_attention(q, k, v, causal=True, softmax_scale=1.0, backend="aten")
        o.sum().backward()
    expected_o, expected_lse = reference_forward(q, k, v, causal=True, softmax_scale=1.0)
    assert_output_close(o, expected_o, torch.float32)
    assert_lse_close(lse, expected_lse)
    for leaf, want in zip((q, k, v), reference_gradients(q, k, v, torch.ones_like(q), causal=True, softmax_scale=1.0)):
        assert_gradient_close(leaf.grad, want, torch.float32)


@needs_extension
def test_the_extension_checks_its_own_arguments():
    from flashattention_lab import _aten

    q = torch.zeros(1, 16, 32)
    good = (q, q, q, False, 1.0, 8, 8, True)
    _aten.forward(*good)
    for position, bad, message in [(1, q[:, :8], "same shape"), (0, q[0], "3-D"), (5, 0, "positive"), (6, -1, "positive")]:
        args = list(good)
        args[position] = bad
        with pytest.raises(RuntimeError, match=message):
            _aten.forward(*args)


@pytest.mark.skipif(STATUS.available, reason="the C++ extension is built")
def test_missing_extension_says_how_to_get_it():
    q = torch.zeros(1, 16, 32)
    with pytest.raises(RuntimeError, match="not built.*README"):
        flash_attention(q, q, q, backend="aten")
