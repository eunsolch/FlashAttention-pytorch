"""Benchmark matrix, methods, timing, memory measurement and result storage."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import os
import statistics
import subprocess
import time
import warnings
from collections import Counter
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from flashattention_lab import BackendUnavailableError, flash_attention

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


# --- Matrix -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    seq_len: int
    head_dim: int
    batch: int
    heads: int
    dtype: str
    causal: bool

    def as_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        mode = "causal" if self.causal else "full"
        return f"n={self.seq_len} d={self.head_dim} b={self.batch} h={self.heads} {self.dtype} {mode}"


def matrix(name: str, dtypes=("fp16", "bf16")) -> list[Config]:
    lengths, head_dims, batches = {
        "smoke": ((128, 512), (64,), (1,)),
        "full": ((128, 512, 1024, 2048, 4096), (64, 128), (1, 4)),
    }[name]
    return [
        Config(seq_len=n, head_dim=d, batch=b, heads=4, dtype=t, causal=c)
        for t, c, d, b, n in itertools.product(dtypes, (False, True), head_dims, batches, lengths)
    ]


def make_inputs(config: Config, device: str, seq_len=None, batch=None):
    """Seeded, contiguous ``(batch, heads, n, d)`` tensors, drawn on the CPU."""
    generator = torch.Generator().manual_seed(0)
    shape = (batch or config.batch, config.heads, seq_len or config.seq_len, config.head_dim)
    return tuple(torch.randn(shape, generator=generator).to(device, DTYPES[config.dtype]) for _ in range(3))


# --- Methods ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Method:
    """``prepare(config, device)`` returns ``fn(q, k, v, causal, scale) -> (output, ran_as)``.

    ``ran_as`` may be None when it has to be found with the profiler. ``context`` is entered
    once around the whole measurement, so its cost is not timed. ``strict`` methods
    must be accurate to the output dtype. PyTorch's own 16-bit paths round intermediate
    scores, so they are held to a looser bound that still catches a wrong mask.
    """

    label: str
    prepare: Callable
    strict: bool = True
    context: Callable = nullcontext


def _explicit(config, device):
    # The mask is built once, outside the timed call, as a model would do.
    future = torch.ones(config.seq_len, config.seq_len, dtype=torch.bool, device=device).triu(1) if config.causal else None

    def fn(q, k, v, causal, scale):
        n = q.shape[-2]
        scores = q @ k.transpose(-2, -1) * scale
        if causal:
            mask = future if n == config.seq_len else torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1)
            scores = scores.masked_fill(mask, float("-inf"))
        return scores.softmax(-1) @ v, "matmul+softmax+matmul"

    return fn


def _sdpa(config, device):
    def fn(q, k, v, causal, scale):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=scale), None

    return fn


def _forced_sdpa(label, backend) -> Method:
    return Method(label, _sdpa, strict=False, context=lambda: sdpa_kernel([backend]))


def _ours(variant, backend):
    def prepare(config, device):
        def fn(q, k, v, causal, scale):
            o, _, info = flash_attention(
                q, k, v, variant=variant, causal=causal, softmax_scale=scale, backend=backend, return_info=True
            )
            return o, info.backend

        return fn

    return prepare


METHODS = {
    "explicit": Method("Explicit PyTorch", _explicit, strict=False),
    "sdpa": Method("PyTorch SDPA", _sdpa, strict=False),
    "sdpa_math": _forced_sdpa("SDPA, math", SDPBackend.MATH),
    "sdpa_mem_efficient": _forced_sdpa("SDPA, memory-efficient", SDPBackend.EFFICIENT_ATTENTION),
    "sdpa_flash": _forced_sdpa("SDPA, flash", SDPBackend.FLASH_ATTENTION),
    "fa1_triton": Method("Triton FA1", _ours("fa1", "triton")),
    "fa2_triton": Method("Triton FA2", _ours("fa2", "triton")),
    "fa1_torch": Method("FA1 block-wise Python loop", _ours("fa1", "torch")),
    "fa1_aten": Method("FA1 block-wise C++/ATen loop", _ours("fa1", "aten")),
}
DEFAULT_METHODS = ["explicit", "sdpa", "sdpa_math", "sdpa_mem_efficient", "sdpa_flash", "fa1_triton", "fa2_triton"]

# Operator names that show which kernel scaled_dot_product_attention dispatched to.
_SDPA_KERNELS = {
    "_scaled_dot_product_flash_attention": "flash",
    "_scaled_dot_product_efficient_attention": "mem_efficient",
    "_scaled_dot_product_cudnn_attention": "cudnn",
    "_scaled_dot_product_attention_math": "math",
}


def identify_sdpa_kernel(call) -> str:
    """Run once under the profiler and name the kernel. Never do this inside a timed call."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        call()
    names = {event.key for event in profile.key_averages()}
    found = [label for op, label in _SDPA_KERNELS.items() if any(op in name for name in names)]
    return "+".join(found) if found else "unidentified"


# --- Failures ---------------------------------------------------------------------------


def classify_failure(exc: Exception) -> tuple[str, str]:
    """Map an exception to a row status. Only an unexplained one is an ``error``."""
    text = str(exc).strip() or type(exc).__name__
    if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in text.lower():
        return "oom", text.splitlines()[0]
    no_sdpa_kernel = "No available kernel" in text or "No viable backend" in text  # CUDA and CPU wording
    if isinstance(exc, (BackendUnavailableError, NotImplementedError)) or no_sdpa_kernel:
        return "unsupported", text.splitlines()[0]
    if type(exc).__name__ == "OutOfResources":  # Triton: the tile needs too much shared memory
        return "unsupported", text.splitlines()[0]
    return "error", f"{type(exc).__name__}: {text}"[:2000]


def dtype_problem(dtype: str, device: str) -> str | None:
    if device == "cuda" and dtype == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        return "this GPU has no native bfloat16"
    return None


# --- Measurement ------------------------------------------------------------------------


def synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def timed_ms(call, device: str, repeats: int = 1) -> float:
    """Wall time per call, with all queued GPU work finished before and after."""
    synchronize(device)
    start = time.perf_counter()
    for _ in range(repeats):
        call()
    synchronize(device)
    return (time.perf_counter() - start) * 1e3 / repeats


def measure_latency(call, device: str, *, warmup: int, samples: int, max_seconds: float) -> dict:
    """Median latency and its spread, after warm-up.

    Short calls are repeated so that each sample lasts at least about 2 ms, which keeps
    timer and synchronisation overhead small. Sampling stops after ``max_seconds``, but
    never before three samples.
    """
    for _ in range(warmup):
        call()
    repeats = max(1, min(1000, math.ceil(2.0 / max(timed_ms(call, device), 1e-3))))
    values, deadline = [], time.perf_counter() + max_seconds
    while len(values) < samples and (len(values) < 3 or time.perf_counter() < deadline):
        values.append(timed_ms(call, device, repeats))
    p25, median, p75 = statistics.quantiles(values, n=4, method="inclusive") if len(values) > 1 else values * 3
    return {
        "median_ms": median,
        "p25_ms": p25,
        "p75_ms": p75,
        "mean_ms": statistics.fmean(values),
        "stdev_ms": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min_ms": min(values),
        "calls_per_sample": repeats,
        "samples_ms": values,
    }


def measure_memory(call, device: str) -> dict:
    """PyTorch allocator peak during one call, in total and above what was allocated before.

    The total includes the inputs, and for explicit attention its prebuilt causal mask. This
    is allocated memory. It is not memory traffic, and it leaves out memory that the
    CUDA context and driver use.
    """
    if device != "cuda":
        return {"peak_bytes": None, "incremental_bytes": None}
    synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = call()
    synchronize(device)
    peak = torch.cuda.max_memory_allocated()
    del result
    return {"peak_bytes": peak, "incremental_bytes": peak - before}


# --- Storage ----------------------------------------------------------------------------


def git_commit(root: Path) -> str:
    """The checked-out commit, marked ``-dirty`` when tracked files have been edited."""

    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip()

    try:
        return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class ResultStore:
    """Append-only JSON lines, one per measured configuration. The last row for a key wins."""

    def __init__(self, path: Path):
        self.path = Path(path)

    @staticmethod
    def key(fields: dict) -> str:
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:20]

    def latest(self) -> list[dict]:
        rows = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    rows[row["key"]] = row
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue  # a line cut short when the runtime was disconnected
        return list(rows.values())

    def append(self, row: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        torn = self.path.exists() and self.path.stat().st_size and not self.path.read_bytes().endswith(b"\n")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(("\n" if torn else "") + json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())


def matches(row: dict, identity: dict) -> bool:
    return all(row.get(field) == value for field, value in identity.items())


def current_rows(out: Path) -> list[dict]:
    """Rows measured with the commit, GPU, versions and settings of the last run in ``out``.

    Rows from other runs stay in ``results.jsonl`` but are never tabulated or plotted together.
    """
    identity = json.loads((Path(out) / "env.json").read_text(encoding="utf-8"))["benchmark"]
    return [row for row in ResultStore(Path(out) / "results.jsonl").latest() if matches(row, identity)]


def write_csv(rows: list[dict], path: Path) -> None:
    columns = list(dict.fromkeys(c for r in rows for c in r if c not in ("samples_ms", "key")))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_summary(rows: list[dict], path: Path) -> None:
    """A Markdown table of every row, including the ones that did not produce a timing."""
    counts = Counter(r["status"] for r in rows)
    lines = [
        "Rows: " + ", ".join(f"{count} {status}" for status, count in sorted(counts.items())),
        "",
        "| Method | Ran as | Config | Status | Median ms | IQR ms | Extra memory MiB | Max abs error | Relative error |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        config = Config(**{f: r[f] for f in Config.__dataclass_fields__})
        cells = [METHODS[r["method"]].label if r["method"] in METHODS else r["method"], r.get("ran_as") or "", str(config)]
        if r["status"] == "ok":
            memory = r.get("incremental_bytes")
            cells += [
                "ok",
                f"{r['median_ms']:.3f}",
                f"{r['p25_ms']:.3f} to {r['p75_ms']:.3f}",
                "n/a" if memory is None else f"{memory / 2**20:.1f}",
                f"{r['max_abs_error']:.1e}",
                f"{r['relative_error']:.1e}",
            ]
        else:
            cells += [f"{r['status']}: {r['message'][:120]}".replace("|", "/").replace("\n", " "), *[""] * 5]
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def quiet_sdpa_warnings() -> None:
    """Forcing an unavailable SDPA kernel warns once per reason; the row records the failure."""
    warnings.filterwarnings("ignore", message=".*(kernel not used because|attention requires|does not support).*")
