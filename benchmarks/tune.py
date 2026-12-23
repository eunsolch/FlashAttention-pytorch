"""Time the candidate tile settings on this GPU and pick one per configuration.

    python -m benchmarks.tune --out results/tune

Candidates come from ``common/spec.py``, where the compiler report justified them. A
candidate is checked against the float64 reference before it is timed, and is sampled in
turn with the verified baseline. The baseline stays unless a candidate is clearly faster.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from flashattention_lab.common.spec import CANDIDATE_TILES, TENSOR_CORE_CANDIDATES, TileSpec, pick_triton_tiles
from flashattention_lab.env import collect_environment

from . import bench_utils as bu

MINIMUM_GAIN = 0.05
# The size the README quotes. With less work the GPU's 40 SMs cannot be filled evenly, which
# puts tall tiles at a disadvantage that disappears at the sizes that matter.
SEQ_LEN, BATCH = 4096, 4


def uses_tensor_cores(dtype: str, capability: tuple[int, int], triton_version: str) -> bool:
    """Triton has done this from capability 8.0 on, and before version 3.3 from 7.5 on."""
    if dtype == "fp32":
        return False
    version = tuple(int(x) for x in re.findall(r"\d+", triton_version)[:2])
    return capability >= (8, 0) or (capability >= (7, 5) and version < (3, 3))


def choose(baseline: dict, candidates: dict[str, dict]) -> str | None:
    """The fastest candidate, if it beats the baseline by a margin that is not noise."""
    if not candidates:
        return None
    name = min(candidates, key=lambda c: candidates[c]["median_ms"])
    best = candidates[name]
    gain = 1 - best["median_ms"] / baseline["median_ms"]
    return name if gain > MINIMUM_GAIN and best["p75_ms"] < baseline["p25_ms"] else None


def save_tiles(path: Path, tiles: dict, environment: dict, details: list) -> None:
    choices = [
        {"head_dim": d, "dtype": t, "causal": c, "tile": asdict(spec)} for (d, t, c), spec in sorted(tiles.items())
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"environment": environment, "choices": choices, "details": details}, indent=2)
    path.write_text(text + "\n", encoding="utf-8")


def load_tiles(path: Path) -> dict[tuple[int, str, bool], TileSpec]:
    choices = json.loads(Path(path).read_text(encoding="utf-8"))["choices"]
    return {(c["head_dim"], c["dtype"], c["causal"]): TileSpec(**c["tile"]) for c in choices}


@torch.inference_mode()
def tune(device="cuda", samples=20, max_seconds=5.0, log=print) -> tuple[dict, list]:
    from .run import IncorrectResult, prepare_job, release

    environment = collect_environment()
    capability = torch.cuda.get_device_capability()
    tiles, details = {}, []
    dtypes = [t for t in ("fp16", "bf16") if bu.dtype_problem(t, device) is None]
    for dtype in dtypes:
        table = TENSOR_CORE_CANDIDATES if uses_tensor_cores(dtype, capability, environment["triton"]) else CANDIDATE_TILES
        for head_dim, candidates in table.items():
            for causal in (False, True):
                config = bu.Config(SEQ_LEN, head_dim, BATCH, 4, dtype, causal)
                inputs, reference = bu.make_inputs(config, device), [None]
                methods = {"baseline": bu.METHODS["fa1_triton_baseline"]}
                methods |= {str(spec): bu.tile_method(spec) for spec in candidates}
                jobs, problems = {}, {}
                for name, method in methods.items():
                    try:
                        jobs[name], _ = prepare_job(method, config, device, inputs, reference, {})
                    except IncorrectResult as exc:
                        problems[name] = f"incorrect: {exc}"
                    except Exception as exc:  # recorded in tiles.json
                        problems[name] = ": ".join(bu.classify_failure(exc))
                if "baseline" not in jobs:
                    raise RuntimeError(f"the baseline does not run on {config}: {problems['baseline']}")
                timings, failures = bu.measure_interleaved(
                    jobs, device, warmup=3, samples=samples, max_seconds=max_seconds
                )
                problems |= {name: ": ".join(bu.classify_failure(exc)) for name, exc in failures.items()}
                if "baseline" not in timings:
                    raise RuntimeError(f"the baseline failed while it was timed on {config}: {problems['baseline']}")
                baseline = timings.pop("baseline")
                chosen = choose(baseline, timings)
                default = pick_triton_tiles(head_dim, bu.DTYPES[dtype], capability)
                tiles[head_dim, dtype, causal] = next((s for s in candidates if str(s) == chosen), default)
                details.append({
                    **config.as_dict(), "chosen": chosen or "baseline", "baseline": baseline,
                    "candidates": timings, "problems": problems,
                })
                log(f"{config}: baseline {baseline['median_ms']:.2f} ms")
                for name, t in sorted(timings.items(), key=lambda item: item[1]["median_ms"]):
                    mark = " <- chosen" if name == chosen else ""
                    log(f"    {name:22s} {t['median_ms']:8.2f} ms  {baseline['median_ms'] / t['median_ms']:.2f}x{mark}")
                for name, problem in problems.items():
                    log(f"    {name:22s} {problem.splitlines()[0][:110]}")
                if chosen is None:
                    log("    no candidate is clearly faster; keeping the baseline tile")
                del inputs, reference, jobs
                release(device)
    return tiles, details


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=20)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("tuning needs a CUDA GPU")
    os.environ.setdefault("TRITON_CACHE_DIR", tempfile.mkdtemp(prefix="triton-cache-"))
    tiles, details = tune(samples=args.samples, log=lambda text: print(text, flush=True))
    save_tiles(args.out / "tiles.json", tiles, collect_environment(), details)
    print(f"wrote {args.out / 'tiles.json'}")


if __name__ == "__main__":
    main()
