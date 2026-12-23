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


def test_baseline_and_optimized_share_a_colour_but_not_a_line_style():
    styles = plotting.SERIES
    assert styles["fa1_triton_baseline"].color == styles["fa1_triton_opt"].color
    assert styles["fa1_triton_baseline"].dashed and not styles["fa1_triton_opt"].dashed


def record(method, seq_len, median, *, gpu="Test GPU", status="ok", batch=1, dtype="fp16", group="1"):
    config = bu.Config(seq_len=seq_len, head_dim=64, batch=batch, heads=4, dtype=dtype, causal=False)
    row = {**config.as_dict(), "method": method, "status": status, "message": "", "gpu": gpu, "key": f"{method}{config}", "group": group}
    if status == "ok":
        row |= dict(median_ms=median, p25_ms=median, p75_ms=median, incremental_bytes=1 << 20, max_abs_error=0.0, relative_error=0.0, ran_as="x")
    return row


def test_plot_series_never_mix_batches_or_dtypes():
    data = [record("explicit", 128, 1.0), record("explicit", 128, 9.0, batch=4), record("explicit", 128, 5.0, dtype="bf16")]
    series = plotting.series_for(data, "explicit", dtype="fp16", head_dim=64, batch=1, causal=False, metric="median_ms")
    assert series == [(128, 1.0)]


def test_comparison_puts_both_versions_next_to_pytorch(tmp_path):
    data = [record("fa1_triton_baseline", 512, 10.0), record("fa1_triton_opt", 512, 4.0), record("sdpa", 512, 1.0), record("explicit", 512, 2.0)]
    data += [record("fa1_triton_baseline", 128, 1.0), record("fa1_triton_opt", 128, None, status="incorrect")]
    bu.write_comparison(data, tmp_path / "comparison.md")
    lines = (tmp_path / "comparison.md").read_text().splitlines()
    row = next(line for line in lines if "n=512" in line)
    assert "| 10.000 | 4.000 | 2.50x | 1.000 | 4.0x slower | 2.000 |" in row
    assert "incorrect" in next(line for line in lines if "n=128" in line)
    assert any("Median speed-up" in line and "2.50x" in line for line in lines)


def test_comparison_ignores_pairs_that_were_not_sampled_together(tmp_path):
    data = [record("fa1_triton_baseline", 512, 10.0), record("fa1_triton_opt", 512, 4.0, group="2"), record("sdpa", 512, 1.0)]
    data += [record("fa1_triton_baseline", 2048, 10.0), record("fa1_triton_opt", 2048, 5.0)]
    bu.write_comparison(data, tmp_path / "comparison.md")
    text = (tmp_path / "comparison.md").read_text()
    assert "2.50x" not in text and "slower" not in text
    assert "2.00x, from 1 of 1 configurations" in text


def test_optimized_kernel_that_needs_more_memory_is_stopped_and_named_as_such(tmp_path, monkeypatch):
    """A memory regression is not a wrong result, and the measurement is kept."""
    fake_method(monkeypatch, "fa1_triton_baseline", bu.METHODS["explicit"].prepare(TINY[0], "cpu"))
    fake_method(monkeypatch, "fa1_triton_opt", bu.METHODS["explicit"].prepare(TINY[0], "cpu"))
    order = []

    def memory(call, device):
        order.append(len(order))
        return {"peak_bytes": 0, "incremental_bytes": 2**20 * (8 if len(order) % 2 else 10)}

    monkeypatch.setattr(bu, "measure_memory", memory)
    methods = ["fa1_triton_baseline", "fa1_triton_opt"]
    run_tiny(tmp_path, methods, configs=[TINY[0], TINY[2]])
    found = {(r["method"], r["seq_len"]): r for r in rows(tmp_path)}
    first = found["fa1_triton_opt", 16]
    assert first["status"] == "memory" and "2.00 MiB more" in first["message"] and first["median_ms"] > 0
    assert found["fa1_triton_opt", 40]["status"] == "skipped"
    assert run_tiny(tmp_path, methods, configs=[TINY[0], TINY[2]]) == 0  # still stopped after a resume


def test_unchecked_memory_is_said_so(tmp_path, monkeypatch):
    fake_method(monkeypatch, "fa1_triton_opt", bu.METHODS["explicit"].prepare(TINY[0], "cpu"))
    run_tiny(tmp_path, ["fa1_triton_opt"], configs=TINY[:1])
    assert "memory not compared" in rows(tmp_path)[0]["message"]


def test_explicit_attention_is_measured_first_so_its_mask_is_not_counted_for_others(tmp_path, monkeypatch):
    import gc
    import weakref

    masks, alive = [], []
    prepare = bu.METHODS["explicit"].prepare

    def tracked(config, device):
        fn = prepare(config, device)
        masks.extend(weakref.ref(c.cell_contents) for c in fn.__closure__ if isinstance(c.cell_contents, torch.Tensor))
        return fn

    monkeypatch.setitem(bu.METHODS, "explicit", bu.Method("Explicit PyTorch", tracked, strict=False))

    def memory(call, device):
        gc.collect()
        alive.append(any(ref() is not None for ref in masks))
        return {"peak_bytes": None, "incremental_bytes": None}

    monkeypatch.setattr(bu, "measure_memory", memory)
    run_tiny(tmp_path, ["sdpa", "explicit", "fa1_torch"], configs=[TINY[1]])  # causal, so there is a mask
    assert masks and alive == [True, False, False]


def test_a_finished_row_survives_a_rerun_that_excludes_its_method(tmp_path):
    run_tiny(tmp_path, ["fa1_torch"], configs=TINY[:1])
    run_tiny(tmp_path, ["fa1_torch", "explicit"], configs=TINY[:1], excluded={"fa1_torch": "excluded this time"})
    assert {r["method"]: r["status"] for r in rows(tmp_path)} == {"fa1_torch": "ok", "explicit": "ok"}


def test_a_fatal_error_while_sampling_names_the_first_method_that_failed(tmp_path, monkeypatch):
    calls = {"n": 0}

    def breaks_the_gpu(q, k, v, causal, scale):
        calls["n"] += 1
        if calls["n"] > 6:
            raise RuntimeError("illegal memory access")
        return bu.METHODS["explicit"].prepare(TINY[0], "cpu")(q, k, v, causal, scale)

    def release(device):
        if calls["n"] > 6:
            raise RuntimeError("CUDA context is broken")

    fake_method(monkeypatch, "culprit", breaks_the_gpu)
    monkeypatch.setattr(run, "release", release)
    with pytest.raises(RuntimeError, match="after running culprit on"):
        run_tiny(tmp_path, ["explicit", "culprit", "sdpa"], configs=TINY[:1])


def test_diagnostic_matrix_is_small():
    assert len(bu.matrix("diagnostic", ("fp16",))) == 8


def test_plots_are_written_from_measured_rows_only(tmp_path):
    data = [record("explicit", 128, 1.0), record("explicit", 512, 2.0), record("fa1_triton", 128, 1.0), record("fa1_triton", 512, None, status="oom")]
    written = plotting.write_figures(data, tmp_path)
    assert written and all(p.stat().st_size > 5000 for p in written)
    assert plotting.missing_notes(data, ["explicit", "fa1_triton"], dtype="fp16", head_dim=64, batch=1, causal=False) == ["Triton FA1: out of memory at 512"]
    assert plotting.write_figures([record("explicit", 128, None, status="error")], tmp_path / "none") == []


def test_speedups_use_only_pairs_that_were_sampled_together():
    data = [record("fa1_triton_baseline", 512, 3.0), record("fa1_triton_opt", 512, 4.0)]
    data += [record("fa1_triton_baseline", 2048, 10.0), record("fa1_triton_opt", 2048, 4.0)]
    data += [record("fa1_triton_baseline", 128, 9.0), record("fa1_triton_opt", 128, 1.0, group="2")]
    data += [record("fa1_triton_baseline", 1024, 9.0), record("fa1_triton_opt", 1024, None, status="error")]
    data += [record("fa1_triton_baseline", 512, 8.0, batch=4), record("fa1_triton_opt", 512, 4.0, batch=4)]
    panel = dict(dtype="fp16", head_dim=64, causal=False)
    assert plotting.speedups(data, batch=1, **panel) == [(512, 0.75), (2048, 2.5)]
    assert plotting.speedups(data, batch=4, **panel) == [(512, 2.0)]


def test_sample_figure_shows_every_sample_relative_to_sdpa_in_the_same_group():
    data = [record("sdpa", 512, 2.0), record("fa1_triton_opt", 512, 1.0), record("fa1_triton_baseline", 512, 9.0, group="2")]
    data[0]["samples_ms"], data[1]["samples_ms"], data[2]["samples_ms"] = [2.0, 1.0, 8.0], [1.0, 1.0, 3.0], [9.0]
    relative = plotting.relative_samples(data)
    assert [(str(c), found) for c, found in relative] == [
        ("n=512 d=64 b=1 h=4 fp16 full", {"sdpa": [1.0, 0.5, 4.0], "fa1_triton_opt": [0.5, 0.5, 1.5]})
    ]


def test_speedup_and_sample_figures_are_drawn_from_saved_results(tmp_path):
    data = [record(m, n, ms) for n in (512, 2048) for m, ms in (("sdpa", 1.0), ("fa1_triton_baseline", 4.0), ("fa1_triton_opt", 2.0))]
    for row in data:
        row["samples_ms"] = [row["median_ms"]] * 3
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in data))
    for figure in ("speedup", "samples"):
        plotting.main([str(tmp_path), "--figure", figure, "--title", "Test"])
        assert (tmp_path / f"{figure}_fp16.png").stat().st_size > 5000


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


def test_samples_are_interleaved_between_methods():
    """Clock and temperature drift must hit every method, not the one that happens to run last."""
    order = []
    jobs = {name: bu.Job(call=lambda name=name: order.append(name)) for name in ("a", "b", "c")}
    results, failures = bu.measure_interleaved(jobs, "cpu", warmup=0, samples=6, max_seconds=5.0, min_sample_ms=0.0)
    timed = order[-18:]  # one call per sample once calibration is done
    rounds = [timed[i : i + 3] for i in range(0, 18, 3)]
    assert all(sorted(r) == ["a", "b", "c"] for r in rounds)
    assert len({tuple(r) for r in rounds}) == 3  # the starting method rotates
    assert not failures and all(len(r["samples_ms"]) == 6 for r in results.values())


def test_one_failing_method_does_not_stop_the_others():
    calls = {"n": 0}

    def fails_later():
        calls["n"] += 1
        if calls["n"] > 3:
            raise torch.OutOfMemoryError("CUDA out of memory")

    jobs = {"good": bu.Job(call=lambda: None), "bad": bu.Job(call=fails_later)}
    results, failures = bu.measure_interleaved(jobs, "cpu", warmup=1, samples=5, max_seconds=5.0, min_sample_ms=0.0)
    assert set(results) == {"good"} and isinstance(failures["bad"], torch.OutOfMemoryError)
    assert failures["bad"].__traceback__ is None  # it would keep the failed call's tensors alive


def test_forced_sdpa_kernel_is_selected_outside_the_timed_region(monkeypatch):
    events = []

    class Context:
        def __enter__(self):
            events.append("enter")

        def __exit__(self, *args):
            events.append("exit")

    monkeypatch.setattr(bu, "timed_ms", lambda call, device, repeats=1: (events.append("time"), 1.0)[1])
    bu.measure_interleaved({"a": bu.Job(call=lambda: None, context=Context)}, "cpu", warmup=0, samples=2, max_seconds=1.0)
    assert events == ["enter", "time", "exit"] * (len(events) // 3) and len(events) == 9


def test_a_configuration_is_measured_again_as_a_whole(tmp_path):
    """Interleaving only helps if the methods being compared were sampled together."""
    run_tiny(tmp_path, ["explicit"], configs=TINY[:1])
    assert run_tiny(tmp_path, ["explicit", "fa1_torch"], configs=TINY[:1]) == 2
    groups = {r["method"]: r["group"] for r in rows(tmp_path)}
    assert groups["explicit"] == groups["fa1_torch"]
    assert run_tiny(tmp_path, ["explicit", "fa1_torch"], configs=TINY[:1]) == 0


def test_optimized_kernel_may_not_use_more_memory_than_the_baseline():
    base = {"incremental_bytes": 8 * 2**20}
    assert bu.memory_regression({"incremental_bytes": 9 * 2**20}, base) is None
    assert "more memory" in bu.memory_regression({"incremental_bytes": 9 * 2**20 + 1}, base)
    assert bu.memory_regression({"incremental_bytes": None}, base) is None


def timing(median, spread=0.01):
    return {"median_ms": median, "p25_ms": median * (1 - spread), "p75_ms": median * (1 + spread)}


@pytest.mark.parametrize(
    "candidates,expected",
    [
        ({"x": timing(5.0), "y": timing(4.0)}, "y"),
        ({"x": timing(9.6)}, None),  # under 5% faster
        ({"x": timing(8.0, spread=0.3)}, None),  # quartiles overlap with the baseline's
        ({"x": timing(11.0)}, None),
        ({}, None),
    ],
    ids=["fastest", "too-close", "too-noisy", "slower", "nothing-ran"],
)
def test_tuning_keeps_the_baseline_unless_the_gain_is_clear(candidates, expected):
    from benchmarks.tune import choose

    assert choose(timing(10.0), candidates) == expected


def test_tuning_goes_on_where_the_baseline_cannot_launch(monkeypatch):
    """The baseline's tiles at head dimension 128 are too big for some newer GPUs."""
    from benchmarks import tune
    from flashattention_lab.common.spec import pick_triton_tiles

    dense = bu.METHODS["explicit"].prepare(TINY[0], "cpu")

    def refuses(q, k, v, causal, scale):
        raise NotImplementedError("needs too much shared memory")

    fake_method(monkeypatch, "fa1_triton_baseline", refuses)
    monkeypatch.setattr(bu, "tile_method", lambda spec: bu.Method(str(spec), lambda config, device: dense))
    monkeypatch.setattr(tune, "collect_environment", lambda: {"triton": "3.8.0"})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 9))
    monkeypatch.setattr(tune, "SEQ_LEN", 40)
    monkeypatch.setattr(tune, "BATCH", 1)
    lines = []
    tiles, details = tune.tune(device="cpu", samples=3, max_seconds=1.0, log=lines.append)
    assert tiles[128, "fp16", False] == pick_triton_tiles(128, torch.float16, (8, 9))
    assert all("shared memory" in d["problems"]["baseline"] for d in details)
    assert any("baseline did not run" in line for line in lines)


def test_tuned_tiles_round_trip(tmp_path):
    from benchmarks.tune import load_tiles, save_tiles
    from flashattention_lab.common.spec import TileSpec

    tiles = {(64, "fp16", True): TileSpec(64, 32, 4, chunk=8, widen=True)}
    save_tiles(tmp_path / "tiles.json", tiles, {"gpu": "Test GPU"}, details=[])
    assert load_tiles(tmp_path / "tiles.json") == tiles


def test_optimized_method_needs_tuned_tiles(tmp_path):
    run_tiny(tmp_path, ["fa1_triton_opt", "fa1_triton_baseline"], configs=TINY[:1])
    status = {r["method"]: (r["status"], r["message"]) for r in rows(tmp_path)}
    assert status["fa1_triton_opt"][0] == "unsupported" and "benchmarks.tune" in status["fa1_triton_opt"][1]
    assert status["fa1_triton_baseline"][0] == "unsupported" and "CUDA" in status["fa1_triton_baseline"][1]


@pytest.mark.parametrize(
    "dtype,capability,triton,expected",
    [
        ("fp16", (7, 5), "3.8.0", False),
        ("fp16", (7, 5), "3.2.0", True),
        ("fp16", (8, 0), "3.8.0", True),
        ("bf16", (8, 9), "3.9.0", True),
        ("fp32", (8, 0), "3.8.0", False),
        ("fp16", (7, 0), "3.2.0", False),
    ],
)
def test_which_candidates_apply(dtype, capability, triton, expected):
    from benchmarks.tune import uses_tensor_cores

    assert uses_tensor_cores(dtype, capability, triton) is expected


def test_sdpa_probe_warnings_are_silenced():
    import warnings

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        bu.quiet_sdpa_warnings()
        warnings.warn("Memory Efficient attention has been runtime disabled. (Triggered internally at x)")
        warnings.warn("Flash attention only supports gpu architectures in the range [sm80, sm121].")
        warnings.warn("something else")
    assert [str(w.message) for w in seen] == ["something else"]


def test_quick_check_fails_when_triton_cannot_run():
    result = subprocess.run([sys.executable, "-m", "benchmarks.quick_check"], cwd=REPO, capture_output=True, text=True)
    if torch.cuda.is_available():
        pytest.skip("checks the path without a GPU")
    assert result.returncode == 1 and "needs CUDA tensors" in result.stdout
