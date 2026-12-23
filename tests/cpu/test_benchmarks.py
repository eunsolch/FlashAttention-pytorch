"""The benchmark runner on the CPU: gating, resuming, statuses and plots. Timings are not checked."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from benchmarks import bench_utils as bu
from benchmarks import plotting, run

REPO = Path(__file__).resolve().parents[2]
TINY = [bu.Config(seq_len=n, head_dim=32, batch=1, heads=2, dtype="fp32", causal=c) for n in (16, 40) for c in (False, True)]
FAST = dict(device="cpu", warmup=1, samples=3, max_seconds=5.0)


def run_tiny(out, methods, configs=TINY, **changes):
    return run.run_benchmarks(configs, methods, out, **{**FAST, **changes})


def rows(out):
    return bu.ResultStore(out / "results.jsonl").latest()


def test_full_matrix_is_the_specified_one():
    configs = bu.matrix("full")
    assert len(configs) == len(set(configs)) == 5 * 2 * 2 * 2 * 2
    assert {c.seq_len for c in configs} == {128, 512, 1024, 2048, 4096}
    assert {c.head_dim for c in configs} == {64, 128} and {c.batch for c in configs} == {1, 4}
    assert {c.heads for c in configs} == {4} and {c.dtype for c in configs} == {"fp16", "bf16"}
    assert len(bu.matrix("smoke")) < 10


def test_measured_rows_have_the_required_fields(tmp_path):
    run_tiny(tmp_path, ["explicit", "sdpa", "fa1_torch"])
    results = rows(tmp_path)
    assert len(results) == len(TINY) * 3
    for r in results:
        assert r["status"] == "ok", r
        assert 0 < r["p25_ms"] <= r["median_ms"] <= r["p75_ms"] and len(r["samples_ms"]) == 3
        assert r["first_call_ms"] > 0 and r["compile_and_first_call_ms"] > 0 and r["stdev_ms"] >= 0
        assert r["max_abs_error"] < 1e-4 and r["relative_error"] < 1e-5
        assert r["ran_as"] and r["commit"] and r["torch"] == torch.__version__
    assert {r["ran_as"] for r in results if r["method"] == "fa1_torch"} == {"torch"}
    assert (tmp_path / "results.csv").exists() and (tmp_path / "env.json").exists()


def test_rerun_skips_finished_rows_and_survives_a_torn_line(tmp_path):
    """A Colab disconnect can cut the file in the middle of a line."""
    run_tiny(tmp_path, ["explicit"], configs=TINY[:2])
    path = tmp_path / "results.jsonl"
    text = path.read_text()
    path.write_text(text + text.splitlines()[0][:40])
    executed = run_tiny(tmp_path, ["explicit"])
    assert executed == 2  # only the two configurations that were missing
    assert len(rows(tmp_path)) == 4 and run_tiny(tmp_path, ["explicit"]) == 0


def test_different_settings_are_measured_again(tmp_path):
    run_tiny(tmp_path, ["explicit"], configs=TINY[:1])
    assert run_tiny(tmp_path, ["explicit"], configs=TINY[:1], samples=4) == 1


def fake_method(monkeypatch, name, fn, **options):
    monkeypatch.setitem(bu.METHODS, name, bu.Method(label=name, prepare=lambda config, device: fn, **options))


def test_wrong_method_is_never_timed_and_stays_stopped(tmp_path, monkeypatch):
    def leaks_the_future(q, k, v, causal, scale):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale), "fake"

    fake_method(monkeypatch, "leaky", leaks_the_future)
    causal_first = sorted(TINY, key=lambda c: not c.causal)
    run_tiny(tmp_path, ["leaky", "explicit"], configs=causal_first)
    leaky = [r for r in rows(tmp_path) if r["method"] == "leaky"]
    assert [r["status"] for r in leaky].count("incorrect") == 1
    assert {r["status"] for r in leaky} == {"incorrect", "skipped"}
    assert all(r.get("median_ms") is None for r in leaky)
    assert all(r["status"] == "ok" for r in rows(tmp_path) if r["method"] == "explicit")
    assert run_tiny(tmp_path, ["leaky"], configs=causal_first) == 0


def test_error_at_the_target_length_is_caught(tmp_path, monkeypatch):
    """Correct at the gate's short lengths, wrong at the benchmarked one."""

    def breaks_when_long(q, k, v, causal, scale):
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale)
        return (o * 1.5 if q.shape[-2] > 200 else o), "fake"

    fake_method(monkeypatch, "long", breaks_when_long)
    config = bu.Config(seq_len=256, head_dim=32, batch=1, heads=2, dtype="fp32", causal=False)
    run_tiny(tmp_path, ["long"], configs=[config])
    assert rows(tmp_path)[0]["status"] == "incorrect"


def test_out_of_memory_unsupported_and_error_are_recorded_separately(tmp_path, monkeypatch):
    def fail_with(exc):
        def fn(q, k, v, causal, scale):
            raise exc

        return fn

    fake_method(monkeypatch, "oom", fail_with(torch.OutOfMemoryError("CUDA out of memory")))
    fake_method(monkeypatch, "bug", fail_with(ValueError("bug")))
    run_tiny(tmp_path, ["oom", "bug", "fa1_triton"], configs=TINY[:1])
    status = {r["method"]: (r["status"], r["message"]) for r in rows(tmp_path)}
    assert status["oom"][0] == "oom" and status["bug"] == ("error", "ValueError: bug")
    assert status["fa1_triton"][0] == "unsupported" and "CUDA" in status["fa1_triton"][1]
    # Only the unexplained error is worth another attempt.
    assert run_tiny(tmp_path, ["oom", "bug", "fa1_triton"], configs=TINY[:1]) == 1


def test_methods_can_be_excluded_with_a_reason(tmp_path):
    run_tiny(tmp_path, ["explicit", "fa1_torch"], configs=TINY[:1], excluded={"fa1_torch": "GPU tests failed"})
    status = {r["method"]: (r["status"], r["message"]) for r in rows(tmp_path)}
    assert status["explicit"][0] == "ok" and status["fa1_torch"] == ("skipped", "GPU tests failed")


def test_sdpa_reports_the_kernel_it_used(tmp_path):
    run_tiny(tmp_path, ["sdpa", "sdpa_math"], configs=TINY[:1])
    ran = {r["method"]: r["ran_as"] for r in rows(tmp_path)}
    assert ran["sdpa_math"] == "math" and ran["sdpa"] in {"math", "flash", "mem_efficient"}


def record(method, seq_len, median, *, gpu="Test GPU", status="ok", batch=1, dtype="fp16"):
    config = bu.Config(seq_len=seq_len, head_dim=64, batch=batch, heads=4, dtype=dtype, causal=False)
    row = {**config.as_dict(), "method": method, "status": status, "message": "", "gpu": gpu, "key": f"{method}{config}"}
    if status == "ok":
        row |= dict(median_ms=median, p25_ms=median, p75_ms=median, incremental_bytes=1 << 20, max_abs_error=0.0, relative_error=0.0, ran_as="x")
    return row


def test_plot_series_never_mix_batches_or_dtypes():
    data = [record("explicit", 128, 1.0), record("explicit", 128, 9.0, batch=4), record("explicit", 128, 5.0, dtype="bf16")]
    series = plotting.series_for(data, "explicit", dtype="fp16", head_dim=64, batch=1, causal=False, metric="median_ms")
    assert series == [(128, 1.0)]


def test_plots_are_written_from_measured_rows_only(tmp_path):
    data = [record("explicit", 128, 1.0), record("explicit", 512, 2.0), record("fa1_triton", 128, 1.0), record("fa1_triton", 512, None, status="oom")]
    written = plotting.write_figures(data, tmp_path)
    assert written and all(p.stat().st_size > 5000 for p in written)
    assert plotting.missing_notes(data, ["explicit", "fa1_triton"], dtype="fp16", head_dim=64, batch=1, causal=False) == ["Triton FA1: out of memory at 512"]
    assert plotting.write_figures([record("explicit", 128, None, status="error")], tmp_path / "none") == []


def test_results_from_two_gpus_are_refused(tmp_path):
    with pytest.raises(ValueError, match="more than one GPU"):
        plotting.write_figures([record("explicit", 128, 1.0), record("explicit", 512, 1.0, gpu="Other")], tmp_path)


def test_importing_and_help_write_nothing(tmp_path):
    before = set((REPO / "benchmarks").iterdir())
    result = subprocess.run([sys.executable, "-m", "benchmarks.run", "--help"], cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0 and "--matrix" in result.stdout
    assert {p for p in (REPO / "benchmarks").iterdir() if p.name != "__pycache__"} <= before


def test_command_line_end_to_end(tmp_path):
    command = [sys.executable, "-m", "benchmarks.run", "--device", "cpu", "--matrix", "smoke", "--dtypes", "fp32", "--methods", "sdpa", "--samples", "2", "--warmup", "0", "--out", str(tmp_path)]
    result = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / "env.json").read_text())["torch"] == torch.__version__
    assert (tmp_path / "summary.md").read_text().count("|") > 10


@pytest.mark.parametrize(
    "message",
    ["No available kernel. Aborting execution.", "No viable backend for scaled_dot_product_attention was found."],
    ids=["cuda", "cpu"],
)
def test_a_missing_sdpa_kernel_is_unsupported_not_an_error(message):
    assert bu.classify_failure(RuntimeError(message)) == ("unsupported", message)


def test_reports_leave_out_rows_from_another_commit_or_gpu(tmp_path):
    """Results resumed from an older zip stay in the file but not in the tables or figures."""
    run_tiny(tmp_path, ["explicit"], configs=TINY[:1])
    old = {**rows(tmp_path)[0], "commit": "0" * 40, "key": "old", "median_ms": 123456.0}
    bu.ResultStore(tmp_path / "results.jsonl").append(old)
    assert run_tiny(tmp_path, ["explicit"], configs=TINY[:1]) == 0
    assert len(rows(tmp_path)) == 2 and len(bu.current_rows(tmp_path)) == 1
    assert "123456" not in (tmp_path / "summary.md").read_text() + (tmp_path / "results.csv").read_text()


def test_a_fatal_gpu_error_still_records_the_row_that_caused_it(tmp_path, monkeypatch):
    def fn(q, k, v, causal, scale):
        raise RuntimeError("illegal memory access")

    def release(device):
        raise RuntimeError("CUDA context is broken")

    fake_method(monkeypatch, "crash", fn)
    monkeypatch.setattr(run, "release", release)
    with pytest.raises(RuntimeError, match="crash.*--exclude"):
        run_tiny(tmp_path, ["crash", "explicit"], configs=TINY[:1])
    assert [r["method"] for r in rows(tmp_path)] == ["crash"]
    assert "illegal memory access" in (tmp_path / "summary.md").read_text()


def test_forced_sdpa_kernel_is_selected_outside_the_timed_call(tmp_path, monkeypatch):
    calls = []
    original = bu.sdpa_kernel

    def counting(backends):
        calls.append(backends)
        return original(backends)

    monkeypatch.setattr(bu, "sdpa_kernel", counting)
    run_tiny(tmp_path, ["sdpa_math"], configs=TINY[:1])
    assert rows(tmp_path)[0]["ran_as"] == "math" and len(calls) == 1


def test_quick_check_fails_when_triton_cannot_run():
    result = subprocess.run([sys.executable, "-m", "benchmarks.quick_check"], cwd=REPO, capture_output=True, text=True)
    if torch.cuda.is_available():
        pytest.skip("checks the path without a GPU")
    assert result.returncode == 1 and "needs CUDA tensors" in result.stdout
