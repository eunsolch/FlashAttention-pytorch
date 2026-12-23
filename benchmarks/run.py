"""Measure attention implementations under identical conditions.

    python -m benchmarks.run --matrix smoke --out results
    python -m benchmarks.run --matrix full --out results      # resumes if interrupted
    python -m benchmarks.run --matrix full --out results --tiles tune/tiles.json

For each configuration every method gets the same tensors, under ``inference_mode``, and
the methods are sampled in turn. A method is checked against a float64 reference before it
is timed, and a method that gives a wrong answer is not timed at all, for this or any later
configuration.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import tempfile
import time
from pathlib import Path

import torch

from flashattention_lab.common.correctness import attention_error, dense_reference
from flashattention_lab.env import collect_environment

from . import bench_utils as bu

# Two lengths that end inside a tile. The last one is a multiple of 16, like every benchmark
# length: Triton compiles separate code for those.
GATE_LENGTHS = (33, 129, 144)
FINAL = {"ok", "oom", "unsupported", "incorrect", "memory"}  # not worth measuring again
STOPPING = {"incorrect", "memory"}  # the method is not measured any further


class IncorrectResult(Exception):
    pass


def tolerance(method: bu.Method, dtype: str) -> float:
    """Bound on the relative Frobenius error. A wrong mask or normalisation gives above 0.1."""
    if not method.strict:
        return 0.05
    return 1e-5 if dtype == "fp32" else 2 * torch.finfo(bu.DTYPES[dtype]).eps


def check(method, dtype, output, expected, where) -> dict:
    error = attention_error(output, expected)
    limit = tolerance(method, dtype)
    if not error["relative_error"] <= limit:
        raise IncorrectResult(f"relative error {error['relative_error']:.1e} exceeds {limit:.1e} at {where}")
    return error


def run_gate(method, fn, config, device) -> float:
    """Check short sequences first. Returns the time of the first call at the last length, in ms.

    For a Triton kernel that includes compiling the variant that all benchmark lengths use.
    """
    scale = config.head_dim**-0.5
    for n in GATE_LENGTHS:
        q, k, v = bu.make_inputs(config, device, seq_len=n, batch=1)
        result = []
        elapsed = bu.timed_ms(lambda: result.append(fn(q, k, v, config.causal, scale)), device)
        expected, _ = dense_reference(q, k, v, causal=config.causal, softmax_scale=scale)
        check(method, config.dtype, result[0][0], expected, f"n={n}")
    return elapsed


def prepare_job(method, config, device, inputs, reference, gates) -> tuple[bu.Job, dict]:
    """Check one method at this configuration. Returns what to time, and what is already known."""
    with method.context():
        fn = method.prepare(config, device)
        gate = (method.label, config.head_dim, config.dtype, config.causal)
        if gate not in gates:
            gates[gate] = run_gate(method, fn, config, device)
        scale = config.head_dim**-0.5

        def call():
            return fn(*inputs, config.causal, scale)

        result = []
        first = bu.timed_ms(lambda: result.append(call()), device)
        output, ran_as = result.pop()
        if reference[0] is None:
            # Kept on the CPU, so that it does not count towards any method's peak GPU memory.
            reference[0] = dense_reference(*inputs, causal=config.causal, softmax_scale=scale)[0].cpu()
        error = check(method, config.dtype, output, reference[0], f"n={config.seq_len}")
        del output
        ran_as = ran_as or bu.identify_sdpa_kernel(call)
    facts = {
        "ran_as": ran_as,
        "compile_and_first_call_ms": gates[gate],  # at the last gate length, once per kernel
        "first_call_ms": first,  # at this length, already compiled
        **error,
    }
    return bu.Job(call, method.context), facts


def release(device: str) -> None:
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


@torch.inference_mode()
def run_benchmarks(
    configs, methods, out, *, device, warmup, samples, max_seconds, excluded=None, tiles=None, log=lambda text: None
) -> int:
    """Measure what is missing from ``out`` and return how many rows were attempted."""
    bu.TUNED_TILES.clear()
    bu.TUNED_TILES.update(tiles or {})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    environment = collect_environment()
    settings = dict(warmup=warmup, samples=samples, max_seconds=max_seconds)
    gpu = environment["gpu"]["name"] if device == "cuda" else device
    identity = {
        "commit": bu.git_commit(Path(__file__).resolve().parents[1]),
        "gpu": gpu,
        "torch": environment["torch"],
        "torch_cuda": environment["torch_cuda"],
        "triton": environment["triton"],
        "warmup": warmup,
        "samples_requested": samples,
        "max_seconds": max_seconds,
        "baseline_commit": bu.BASELINE_COMMIT,
        "tiles": {f"d{d} {t} {'causal' if c else 'full'}": str(spec) for (d, t, c), spec in sorted((tiles or {}).items())},
    }
    (out / "env.json").write_text(json.dumps({**environment, "benchmark": identity}, indent=2) + "\n", encoding="utf-8")

    store = bu.ResultStore(out / "results.jsonl")
    finished = {row["key"]: row for row in store.latest()}
    stopped = dict(excluded or {})
    for row in finished.values():
        if row["status"] in STOPPING and bu.matches(row, identity):
            stopped.setdefault(row["method"], f"stopped: {row['message']}")

    try:
        return _run_rows(configs, methods, store, finished, stopped, identity, device, settings, log)
    finally:  # also after a crash or an interruption, so the tables match the rows on disk
        rows = bu.current_rows(out)
        bu.write_csv(rows, out / "results.csv")
        bu.write_summary(rows, out / "summary.md")
        bu.write_comparison(rows, out / "comparison.md")


def _run_rows(configs, methods, store, finished, stopped, identity, device, settings, log) -> int:
    executed, gates = 0, {}
    for number, config in enumerate(configs, 1):
        keys = {name: store.key({**config.as_dict(), "method": name, **identity}) for name in methods}
        status = {name: finished.get(key, {}).get("status") for name, key in keys.items()}
        settled = {name for name in methods if status[name] in FINAL or (status[name] == "skipped" and name in stopped)}
        if settled == set(methods):
            continue
        # Methods are compared with each other, so they are sampled together: if one is
        # missing, the ones that already succeeded are measured again next to it.
        group = [n for n in methods if n not in settled or (status[n] == "ok" and n not in stopped)]
        group_id = str(time.time_ns())

        def record(name, state, message="", **values):
            row = {**config.as_dict(), "method": name, **identity, "key": keys[name], "group": group_id}
            row |= {"status": state, "message": message, **values}
            row["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            store.append(row)
            shown = f"{row['median_ms']:.3f} ms, {row['ran_as']}" if state == "ok" else (message.splitlines() or [""])[0]
            log(f"[{number}/{len(configs)}] {config} {name}: {state} ({shown[:150]})")
            return row

        inputs, reference, jobs, facts = None, [None], {}, {}
        for name in group:
            problem = bu.dtype_problem(config.dtype, device)
            if name in stopped:
                record(name, "skipped", stopped[name])
                continue
            if problem:
                record(name, "unsupported", problem)
                continue
            executed += 1
            try:
                if inputs is None:
                    inputs = bu.make_inputs(config, device)
                jobs[name], facts[name] = prepare_job(bu.METHODS[name], config, device, inputs, reference, gates)
                continue
            except IncorrectResult as exc:
                record(name, "incorrect", str(exc))
                stopped[name] = f"stopped: {exc}"
            except Exception as exc:  # recorded, never hidden: see the status and message
                record(name, *bu.classify_failure(exc))
            release_or_stop(device, name, config)

        before = bu.gpu_state(device)
        results, failures = bu.measure_interleaved(jobs, device, **settings)
        after = bu.gpu_state(device)
        measured = {}
        jobs = {name: jobs[name] for name in results}
        # Explicit attention goes first, so that its prebuilt mask is gone for the others.
        for name in sorted(results, key=lambda n: n != "explicit"):
            job = jobs.pop(name)
            try:
                with job.context():
                    measured[name] = {**facts[name], **results[name], **bu.measure_memory(job.call, device)}
            except Exception as exc:
                failures[name] = exc.with_traceback(None)
            job = None
        for name, exc in failures.items():
            record(name, *bu.classify_failure(exc))
        for name, values in measured.items():
            state, message = "ok", ""
            if name == "fa1_triton_opt":
                baseline = measured.get("fa1_triton_baseline")
                if baseline is None:
                    message = "memory not compared: the baseline was not measured here"
                elif problem := bu.memory_regression(values, baseline):
                    state, message = "memory", problem
                    stopped[name] = f"stopped: {problem}"
            record(name, state, message, gpu_before=before, gpu_after=after, **values)
        # Drop the closures first: they keep masks and inputs alive.
        del inputs, reference, jobs, facts, measured, results
        # Failures after the first may only be its consequence.
        release_or_stop(device, next(iter(failures), ", ".join(group)), config)
    return executed


def release_or_stop(device, name, config) -> None:
    """Free GPU memory. If even that fails, stop with a message that names the cause."""
    try:
        release(device)
    except RuntimeError as exc:
        raise RuntimeError(
            f"the GPU is unusable after running {name} on {config}: {exc}. "
            f"The rows were saved. To continue without a method, rerun with --exclude and its name"
        ) from exc


def parse_args(argv=None):
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix", choices=["smoke", "diagnostic", "full"], default="smoke")
    parser.add_argument("--out", type=Path, required=True, help="result directory; existing results are resumed")
    parser.add_argument("--device", choices=["cuda", "cpu", "mps"], default=default_device)
    parser.add_argument("--methods", nargs="+", choices=list(bu.METHODS), default=bu.DEFAULT_METHODS)
    parser.add_argument("--dtypes", nargs="+", choices=list(bu.DTYPES), default=["fp16", "bf16"])
    parser.add_argument("--tiles", type=Path, help="tiles.json from benchmarks.tune, for fa1_triton_opt")
    parser.add_argument("--exclude", nargs="+", default=[], choices=list(bu.METHODS), help="record these as skipped")
    parser.add_argument("--exclude-reason", default="excluded on the command line")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--max-seconds", type=float, default=10.0, help="sampling time limit per row")
    parser.add_argument("--plots", action="store_true", help="also draw figures (needs matplotlib)")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    # A fresh cache, so that the reported compile time is not a cache hit from the tests.
    os.environ.setdefault("TRITON_CACHE_DIR", tempfile.mkdtemp(prefix="triton-cache-"))
    bu.quiet_sdpa_warnings()
    from .tune import load_tiles

    executed = run_benchmarks(
        bu.matrix(args.matrix, args.dtypes),
        args.methods,
        args.out,
        device=args.device,
        warmup=args.warmup,
        samples=args.samples,
        max_seconds=args.max_seconds,
        excluded={name: args.exclude_reason for name in args.exclude},
        tiles=load_tiles(args.tiles) if args.tiles else None,
        log=lambda text: print(text, flush=True),
    )
    print(f"{executed} rows measured; results in {args.out}")
    if args.plots:
        from .plotting import write_figures

        for path in write_figures(bu.current_rows(args.out), args.out):
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
