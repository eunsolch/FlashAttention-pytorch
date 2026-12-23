"""Public API: shapes, validation, backend selection and reporting."""
import sys
import types

import pytest
import torch

import flashattention_lab.backends as backends
from flashattention_lab import BackendUnavailableError, backend_status, flash_attention
from flashattention_lab.backends import select_backend
from flashattention_lab.common.spec import TileSpec
from flashattention_lab.fa1.op import fa1_attention
from flashattention_lab.fa2.op import fa2_attention
from flashattention_lab.fa3.op import fa3_attention
from tests.inputs import DTYPES, make_qkv
from tests.reference import reference_forward
from tests.tolerances import assert_lse_close, assert_output_close

VARIANTS = ["fa1", "fa2", "fa3"]


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("batch,heads", [(1, 1), (2, 4), (4, 2)])
def test_multi_head_input_keeps_its_shape(batch, heads, variant, dtype):
    q, k, v = make_qkv((batch, heads, 65, 32), dtype=dtype)
    o, lse = flash_attention(q, k, v, variant=variant, causal=True)
    expected_o, expected_lse = reference_forward(q, k, v, causal=True)
    assert o.shape == (batch, heads, 65, 32) and lse.shape == (batch, heads, 65)
    assert_output_close(o, expected_o, dtype)
    assert_lse_close(lse, expected_lse)


@pytest.mark.parametrize("attention", [fa1_attention, fa2_attention, fa3_attention])
def test_flattened_and_multi_head_inputs_agree(attention):
    q, k, v = make_qkv((2, 4, 65, 32))
    o, lse = attention(q, k, v, causal=True)
    flat_o, flat_lse = attention(*(t.flatten(0, 1) for t in (q, k, v)), causal=True)
    assert flat_o.shape == (8, 65, 32) and flat_lse.shape == (8, 65)
    assert torch.equal(flat_o, o.flatten(0, 1)) and torch.equal(flat_lse, lse.flatten(0, 1))


def test_transposed_head_layout_is_accepted():
    """(B, N, H, D).transpose(1, 2) is how most models produce heads, and is not contiguous."""
    q, k, v = (t.transpose(1, 2) for t in make_qkv((2, 65, 4, 32)))
    o, _ = flash_attention(q, k, v)
    assert_output_close(o, reference_forward(q, k, v, causal=False)[0], q.dtype)


def test_gradients_reach_multi_head_inputs():
    q, k, v = (t.requires_grad_() for t in make_qkv((1, 2, 65, 32)))
    flash_attention(q, k, v, causal=True)[0].sum().backward()
    assert all(t.grad is not None and t.grad.shape == t.shape for t in (q, k, v))


def _shapes(q, k=None, v=None):
    k, v = k or q, v or q
    return tuple(torch.zeros(s) for s in (q, k, v))


@pytest.mark.parametrize(
    "tensors,message",
    [
        (_shapes((2, 16, 32), k=(2, 8, 32), v=(2, 8, 32)), "same shape"),
        (_shapes((2, 16, 32), v=(2, 16, 64)), "same shape"),
        (_shapes((16, 32)), "3-D"),
        (_shapes((1, 1, 1, 16, 32)), "3-D"),
        (_shapes((2, 0, 32)), "empty"),
        (_shapes((0, 16, 32)), "empty"),
    ],
    ids=["short-keys", "value-dim", "2-D", "5-D", "zero-length", "zero-batch"],
)
def test_bad_shapes_are_rejected(tensors, message):
    with pytest.raises(ValueError, match=message):
        flash_attention(*tensors)


def test_bad_dtypes_devices_and_options_are_rejected():
    q = torch.zeros(1, 16, 32)
    for bad in (q.double(), q.long()):
        with pytest.raises(TypeError, match="float32, float16 or bfloat16"):
            flash_attention(bad, bad, bad)
    with pytest.raises(TypeError, match="same dtype"):
        flash_attention(q, q.half(), q)
    with pytest.raises(ValueError, match="same device"):
        flash_attention(q, q.to("meta"), q)
    with pytest.raises(ValueError, match="finite"):
        flash_attention(q, q, q, softmax_scale=float("nan"))
    with pytest.raises(ValueError, match="variant"):
        flash_attention(q, q, q, variant="fa4")
    with pytest.raises(ValueError, match="tile"):
        flash_attention(q, q, q, tile=(0, 64))


def test_info_reports_what_ran():
    q, k, v = make_qkv((1, 2, 65, 32), dtype=torch.bfloat16)
    _, _, info = flash_attention(q, k, v, variant="fa2", tile=(48, 32), return_info=True)
    assert (info.variant, info.backend, info.device, info.dtype) == ("fa2", "torch", "cpu", "bfloat16")
    assert (info.br, info.bc, info.precision) == (48, 32, "native")
    assert "CUDA" in info.fallback_reason


def test_explicit_torch_backend_has_no_fallback_reason():
    q = torch.zeros(1, 16, 32)
    assert flash_attention(q, q, q, backend="torch", return_info=True)[2].fallback_reason is None


def test_unavailable_backend_explains_itself():
    q = torch.zeros(1, 16, 32)
    with pytest.raises(BackendUnavailableError, match="needs CUDA tensors"):
        flash_attention(q, q, q, backend="triton")
    with pytest.raises(ValueError, match="no custom CUDA kernel.*triton.*aten"):
        flash_attention(q, q, q, backend="cuda")
    with pytest.raises(ValueError, match="unknown backend"):
        flash_attention(q, q, q, backend="tpu")


def test_status_lists_every_backend_with_a_reason():
    status = backend_status()
    assert set(status) == {"torch", "triton", "triton-interpreter", "aten"}
    assert status["torch"].available
    assert all(s.available or s.reason for s in status.values())


REQUEST = dict(variant="fa1", device_type="cuda", dtype=torch.float16, head_dim=64, needs_grad=False, fp8=False, tile=TileSpec(128, 128))


@pytest.fixture
def working_triton(monkeypatch):
    """Pretend a CUDA machine with Triton, so the selection rules can be tested anywhere."""
    monkeypatch.setattr(backends, "_triton_status", lambda: backends.BackendStatus(True))
    monkeypatch.setattr(backends, "_native_bf16", lambda: False)


def test_auto_prefers_triton_on_cuda(working_triton):
    assert select_backend("auto", **REQUEST) == ("triton", None)


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"needs_grad": True}, "forward-only"),
        ({"head_dim": 48}, "16, 32, 64, 128, 256"),
        ({"head_dim": 96}, "16, 32, 64, 128, 256"),
        ({"dtype": torch.bfloat16}, "bfloat16"),
        ({"tile": TileSpec(48, 64)}, "power of two"),
        ({"variant": "fa3", "fp8": True}, "FP8"),
    ],
    ids=["grad", "dim48", "dim96", "bf16", "tile", "fp8"],
)
def test_unsupported_triton_requests(working_triton, change, reason):
    """auto falls back and says why; an explicit request fails with the same reason."""
    request = {**REQUEST, **change}
    chosen, why = select_backend("auto", **request)
    assert chosen == "torch" and reason in why
    with pytest.raises((BackendUnavailableError, NotImplementedError), match=reason.replace("(", r"\(")):
        select_backend("triton", **request)


def test_auto_does_not_hide_a_failing_kernel(working_triton, monkeypatch):
    def broken_kernel(*args):
        raise RuntimeError("kernel bug")

    monkeypatch.setattr(backends, "select_backend", lambda *a, **k: ("triton", None))
    monkeypatch.setitem(
        sys.modules, "flashattention_lab.fa1.triton.impl", types.SimpleNamespace(fa1_triton=broken_kernel)
    )
    q = torch.zeros(1, 16, 32)
    with pytest.raises(RuntimeError, match="kernel bug"):
        flash_attention(q, q, q)


def test_environment_report_is_json_and_not_identifying():
    import getpass
    import json
    import socket

    from flashattention_lab.env import collect_environment

    text = json.dumps(collect_environment())
    assert {"python", "torch", "backends", "gpu"} <= set(json.loads(text))
    assert getpass.getuser() not in text and socket.gethostname() not in text


def test_everything_runs_on_the_device_of_the_inputs(monkeypatch):
    """Triton launches on PyTorch's *current* GPU, so that has to be the one holding q."""
    import contextlib

    events = []

    @contextlib.contextmanager
    def device_of(tensor):
        events.append("enter")
        yield
        events.append("exit")

    def fake_triton(*args):
        events.append("run")
        return torch.zeros(1, 16, 32), torch.zeros(1, 16)

    monkeypatch.setattr(torch.cuda, "device_of", device_of)
    monkeypatch.setattr(backends, "select_backend", lambda *a, **k: (events.append("select"), ("triton", None))[1])
    monkeypatch.setitem(sys.modules, "flashattention_lab.fa1.triton.impl", types.SimpleNamespace(fa1_triton=fake_triton))
    q = torch.zeros(1, 16, 32)
    flash_attention(q, q, q)
    assert events == ["enter", "select", "run", "exit"]


@pytest.mark.parametrize("value,expected", [("1", True), ("true", True), ("YES", True), ("on", True), ("0", False), ("", False), ("2", False)])
def test_interpreter_switch_is_read_the_way_triton_reads_it(monkeypatch, value, expected):
    """Otherwise TRITON_INTERPRET=true would run on the CPU and be reported as the GPU backend."""
    monkeypatch.setenv("TRITON_INTERPRET", value)
    assert backends.interpreter_requested() is expected


def test_a_learnable_softmax_scale_is_refused():
    q = torch.zeros(1, 16, 32)
    with pytest.raises(ValueError, match="softmax_scale is a constant"):
        flash_attention(q, q, q, softmax_scale=torch.tensor(0.5, requires_grad=True))
    flash_attention(q, q, q, softmax_scale=torch.tensor(0.5))


def test_tile_accepts_numpy_integers_and_explains_bad_values():
    import numpy as np

    q = torch.zeros(1, 16, 32)
    assert flash_attention(q, q, q, tile=(np.int64(8), np.int64(4)), return_info=True)[2].br == 8
    for bad in (64, (8,), (8.5, 8), ("8", 8)):
        with pytest.raises(ValueError, match="tile must be two positive integers"):
            flash_attention(q, q, q, tile=bad)


def test_environment_report_leaves_out_loader_paths(monkeypatch):
    """A stale extension fails with a message that contains its path, and so the user name."""
    from flashattention_lab.env import collect_environment

    def broken(name):
        if name == "flashattention_lab._aten":
            raise ImportError("dlopen(/home/alice/lab/_aten.so): symbol not found")
        return original(name)

    original = backends.importlib.import_module
    monkeypatch.setattr(backends.importlib, "import_module", broken)
    status = backend_status()["aten"]
    assert "rebuild" in status.reason and "alice" in status.error
    assert "alice" not in str(collect_environment())
    q = torch.zeros(1, 16, 32)
    with pytest.raises(BackendUnavailableError, match="symbol not found"):
        flash_attention(q, q, q, backend="aten")


def test_tile_spec_sets_warps_and_options():
    from flashattention_lab.common.spec import TileSpec

    q = torch.zeros(1, 16, 32)
    info = flash_attention(q, q, q, tile=TileSpec(8, 4, 2, chunk=8, widen=True), return_info=True)[2]
    assert (info.backend, info.br, info.bc) == ("torch", 8, 4)
    # The PyTorch loop has no such options, so it must not claim to have used them.
    assert (info.num_warps, info.chunk, info.widen) == (0, 0, False)


@pytest.mark.parametrize(
    "options,reason",
    [
        (dict(num_warps=3), "warps"),
        (dict(chunk=24), "chunk"),
        (dict(chunk=128), "chunk"),
        (dict(chunk=8, widen=False), "chunk"),
    ],
    ids=["warps", "not-a-divisor", "larger-than-head", "too-small-for-16-bit"],
)
def test_impossible_triton_specs_are_explained(working_triton, options, reason):
    from flashattention_lab.common.spec import TileSpec

    with pytest.raises(BackendUnavailableError, match=reason):
        select_backend("triton", **{**REQUEST, "tile": TileSpec(64, 64, **options)})


def test_default_triton_tiles_are_still_the_verified_ones():
    """Defaults change only after a GPU run has confirmed something better."""
    from flashattention_lab.common.spec import BASELINE_TILES, pick_triton_tiles

    for head_dim, spec in BASELINE_TILES.items():
        assert pick_triton_tiles(head_dim, torch.float16, (7, 5)) == spec
        assert spec.chunk == 0 and not spec.widen
    assert (BASELINE_TILES[64].br, BASELINE_TILES[64].bc, BASELINE_TILES[64].num_warps) == (64, 64, 8)
    assert (BASELINE_TILES[128].br, BASELINE_TILES[128].bc, BASELINE_TILES[128].num_warps) == (32, 32, 8)
