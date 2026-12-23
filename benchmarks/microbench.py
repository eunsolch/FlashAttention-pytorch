"""Separate the parts of the kernel's running time on this GPU.

    python -m benchmarks.microbench --out results/micro

- product: ``q @ k.T`` alone, for the baseline tile and every candidate, against
  ``torch.matmul``. That also writes the whole score matrix, which the Triton kernel never
  does, so its rate is a lower bound for the product by itself.
- load: the reads the product kernel makes from GPU memory, without the multiplication, at
  the largest benchmark size. The rate counts the bytes the kernel asks for. Some come from
  the GPU's cache, so it can exceed the memory bandwidth.
- launch: attention over 16 tokens with the default settings, where almost nothing is computed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from flashattention_lab.common.spec import BASELINE_TILES, CANDIDATE_TILES, TENSOR_CORE_CANDIDATES
from flashattention_lab.env import collect_environment

from . import bench_utils as bu
from .tune import uses_tensor_cores

SEQ_LEN, HEADS = 2048, 4
LOAD_SEQ_LEN, LOAD_BATCH = 4096, 4


def timed(name, jobs, log, work=None) -> list[dict]:
    """Time a set of calls in turn. ``work`` maps a name to (amount, unit) per call."""
    results, failures = bu.measure_interleaved(jobs, "cuda", warmup=3, samples=15, max_seconds=3.0)
    rows = []
    for job, result in results.items():
        row = {"experiment": name, "case": job, **result}
        if work and job in work:
            amount, unit = work[job]
            row |= {"rate": amount / result["median_ms"] / 1e6, "unit": unit}
        rows.append(row)
        rate = f"  {row['rate']:8.0f} {row['unit']}" if "rate" in row else ""
        log(f"{name:14s} {job:26s} {result['median_ms']:9.3f} ms{rate}")
    for job, exc in failures.items():
        status, message = bu.classify_failure(exc)
        rows.append({"experiment": name, "case": job, "status": status, "message": message})
        log(f"{name:14s} {job:26s} {status}: {message.splitlines()[0][:90]}")
    return rows


def bytes_read(spec, batch, n, head_dim) -> int:
    """What the kernel reads in float16: all keys per query tile, and the queries again if chunked."""
    query_tiles, key_tiles = -(-n // spec.br), -(-n // spec.bc)
    keys = query_tiles * n * head_dim
    queries = key_tiles * n * head_dim if spec.chunk else n * head_dim
    return 2 * batch * (keys + queries)


@torch.inference_mode()
def microbench(log=print) -> list[dict]:
    from .micro_kernels import score_sums

    environment = collect_environment()
    fast = uses_tensor_cores("fp16", torch.cuda.get_device_capability(), environment["triton"])
    table = TENSOR_CORE_CANDIDATES if fast else CANDIDATE_TILES
    rows = []
    for head_dim, candidates in table.items():
        q, k, _ = (t[0] for t in bu.make_inputs(bu.Config(SEQ_LEN, head_dim, 1, HEADS, "fp16", False), "cuda"))
        specs = {str(spec): spec for spec in [BASELINE_TILES[head_dim], *candidates]}
        flops = 2 * HEADS * SEQ_LEN**2 * head_dim
        jobs = {name: bu.Job(lambda spec=spec: score_sums(q, k, spec, multiply=True)) for name, spec in specs.items()}
        jobs["torch.matmul"] = bu.Job(lambda: q @ k.transpose(1, 2))
        rows += timed(f"product d={head_dim}", jobs, log, {name: (flops, "GFLOP/s") for name in jobs})
        del q, k
        big = bu.make_inputs(bu.Config(LOAD_SEQ_LEN, head_dim, LOAD_BATCH, HEADS, "fp16", False), "cuda")
        bq, bk = (t.flatten(0, 1) for t in big[:2])
        jobs = {
            name: bu.Job(lambda spec=spec: score_sums(bq, bk, spec, multiply=False)) for name, spec in specs.items()
        }
        work = {name: (bytes_read(spec, *bk.shape), "GB/s") for name, spec in specs.items()}
        rows += timed(f"load d={head_dim}", jobs, log, work)
        log(f"{'':14s} keys: {bk.numel() * 2 / 2**20:.0f} MiB")
        del big, bq, bk
    config = bu.Config(16, 64, 1, HEADS, "fp16", False)
    inputs = bu.make_inputs(config, "cuda")
    jobs = {"PyTorch SDPA": bu.Job(lambda: F.scaled_dot_product_attention(*inputs))}
    for name, method in (("current API", "fa1_triton"), ("baseline API", "fa1_triton_baseline")):
        fn = bu.METHODS[method].prepare(config, "cuda")
        jobs[name] = bu.Job(lambda fn=fn: fn(*inputs, False, 0.125))
    rows += timed("launch n=16", jobs, log)
    return rows


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("the microbenchmarks need a CUDA GPU")
    rows = microbench(log=lambda text: print(text, flush=True))
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"environment": collect_environment(), "gpu_state": bu.gpu_state("cuda"), "rows": rows}
    (args.out / "microbench.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
