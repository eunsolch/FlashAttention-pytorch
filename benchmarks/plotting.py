"""Draw figures from measured rows. Nothing here contains or accepts reference numbers.

    python -m benchmarks.plotting docs/results/t4-74d1111 --figure speedup --title "Triton 3.8"
"""
from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from .bench_utils import METHODS, Config


@dataclass(frozen=True)
class Style:
    color: str
    marker: str
    dashed: bool = False


# Three colours is the most that stay distinguishable for colour-blind readers across
# separate panels, so both versions of our kernel share one: the baseline is dashed with
# hollow markers. Other methods are in summary.md and results.csv.
SERIES = {
    "explicit": Style("#257de0", "o"),
    "sdpa": Style("#f47230", "s"),
    "fa1_triton": Style("#00b894", "^"),
    "fa1_triton_baseline": Style("#00b894", "v", dashed=True),
    "fa1_triton_opt": Style("#00b894", "^"),
}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
DTYPE_NAMES = {"fp16": "float16", "bf16": "bfloat16", "fp32": "float32"}
STATUS_TEXT = {
    "oom": "out of memory",
    "unsupported": "unsupported",
    "incorrect": "wrong result",
    "memory": "needs more memory than the baseline",
    "skipped": "not run",
    "error": "failed",
}


def _matching(rows, method, **panel):
    return [r for r in rows if r["method"] == method and all(r[field] == value for field, value in panel.items())]


def series_for(rows, method, *, metric, **panel) -> list[tuple[int, float]]:
    """Points for one line. ``panel`` fixes dtype, head_dim, batch and causal, so none are mixed."""
    points = [(r["seq_len"], r[metric]) for r in _matching(rows, method, **panel) if r["status"] == "ok" and r[metric]]
    return sorted(points)


def missing_notes(rows, methods, **panel) -> list[str]:
    """One note per method and status for configurations that have no measurement."""
    notes = []
    for method in methods:
        by_status = {}
        for r in _matching(rows, method, **panel):
            if r["status"] != "ok":
                by_status.setdefault(r["status"], []).append(r["seq_len"])
        for status, lengths in by_status.items():
            where = ", ".join(map(str, sorted(lengths)))
            notes.append(f"{METHODS[method].label}: {STATUS_TEXT[status]} at {where}")
    return notes


def _style(ax, lengths):
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(lengths[0] / 1.3, lengths[-1] * 1.3)
    ax.set_xticks(lengths, [str(n) for n in lengths])
    ax.minorticks_off()
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color(GRID)


def _figure(rows, dtype, metric, ylabel, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in rows if r["dtype"] == dtype and r["method"] in SERIES]
    if not any(r["status"] == "ok" and r.get(metric) for r in rows):
        return None
    lengths = sorted({r["seq_len"] for r in rows})
    columns = sorted({(r["head_dim"], r["batch"]) for r in rows})
    modes = sorted({r["causal"] for r in rows})
    fig, axes = plt.subplots(
        len(modes), len(columns), figsize=(3.3 * len(columns) + 0.6, 3.2 * len(modes) + 0.9),
        squeeze=False, sharex=True, sharey=True, layout="constrained", facecolor="white",
    )
    handles = {}
    for (i, causal), (j, (head_dim, batch)) in ((a, b) for a in enumerate(modes) for b in enumerate(columns)):
        ax, panel = axes[i][j], dict(dtype=dtype, head_dim=head_dim, batch=batch, causal=causal)
        _style(ax, lengths)
        for method, style in SERIES.items():
            points = series_for(rows, method, metric=metric, **panel)
            if not points:
                continue
            x, y = zip(*points)
            errors = None
            if metric == "median_ms":  # bars show the interquartile range
                low = [p for _, p in series_for(rows, method, metric="p25_ms", **panel)]
                high = [p for _, p in series_for(rows, method, metric="p75_ms", **panel)]
                errors = [[m - a for m, a in zip(y, low)], [b - m for m, b in zip(y, high)]]
            handles[method] = ax.errorbar(
                x, y, yerr=errors, color=style.color, marker=style.marker, markersize=6, linewidth=2,
                linestyle="--" if style.dashed else "-", markerfacecolor="white" if style.dashed else style.color,
                markeredgecolor=style.color if style.dashed else "white", markeredgewidth=1.2 if style.dashed else 0.8,
                elinewidth=1, capsize=2,
            )
        ax.set_title(
            f"{'Causal' if causal else 'Full'}, head dim {head_dim}, batch {batch}",
            fontsize=9, color=INK, loc="left",
        )
        notes = missing_notes(rows, SERIES, **panel)
        if notes:
            ax.text(0.03, 0.97, "\n".join(notes), transform=ax.transAxes, va="top", fontsize=6.5, color=MUTED, wrap=True)
        if i == len(modes) - 1:
            ax.set_xlabel("Sequence length", fontsize=8, color=MUTED)
        if j == 0:
            ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.legend(
        list(handles.values()), [METHODS[m].label for m in handles],
        loc="outside lower left", ncols=len(handles), frameon=False, fontsize=9, labelcolor=INK,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def write_figures(rows, out) -> list[Path]:
    """Write one latency and one memory figure per dtype, for a single GPU."""
    rows = list(rows)
    gpus = {r["gpu"] for r in rows}
    if len(gpus) > 1:
        raise ValueError(f"results come from more than one GPU ({', '.join(sorted(gpus))}); plot them separately")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for dtype in sorted({r["dtype"] for r in rows}):
        where = f"{DTYPE_NAMES[dtype]}, 4 heads, {next(iter(gpus))}"
        for metric, ylabel, name in (
            ("median_ms", "Median latency (ms)", "Forward latency"),
            ("incremental_bytes", "Extra allocated memory (bytes)", "Memory allocated by one forward call"),
        ):
            stem = "latency" if metric == "median_ms" else "memory"
            path = _figure(rows, dtype, metric, ylabel, f"{name}: {where}", out / f"{stem}_{dtype}.png")
            if path:
                written.append(path)
    return written


def _sampled_together(rows) -> list[tuple[Config, dict]]:
    """Successful rows by method, for each set of methods that was sampled in turn."""
    groups = {}
    for r in rows:
        if r["status"] == "ok":
            config = Config(**{f: r[f] for f in Config.__dataclass_fields__})
            groups.setdefault((config, r["group"]), {})[r["method"]] = r
    return [(config, found) for (config, _), found in groups.items()]


def speedups(rows, **panel) -> list[tuple[int, float]]:
    """Baseline time over optimized time, by sequence length. Above 1 the optimized kernel is faster."""
    return sorted(
        (config.seq_len, found["fa1_triton_baseline"]["median_ms"] / found["fa1_triton_opt"]["median_ms"])
        for config, found in _sampled_together(rows)
        if {"fa1_triton_baseline", "fa1_triton_opt"} <= set(found)
        and all(getattr(config, field) == value for field, value in panel.items())
    )


def relative_samples(rows) -> list[tuple[Config, dict[str, list[float]]]]:
    """Every sample of our kernels and SDPA, divided by the SDPA median of the same group."""
    methods = ("fa1_triton_baseline", "fa1_triton_opt", "sdpa")
    return [
        (config, {m: [x / found["sdpa"]["median_ms"] for x in found[m]["samples_ms"]] for m in methods if m in found})
        for config, found in _sampled_together(rows)
        if "sdpa" in found
    ]


def write_speedup_figure(rows, title, path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in rows if r["dtype"] == "fp16"]
    lengths = sorted({r["seq_len"] for r in rows})
    panels = sorted({(r["head_dim"], r["causal"]) for r in rows})
    # Batch size is an ordered quantity, so it gets two steps of one hue.
    batches = dict(zip(sorted({r["batch"] for r in rows}), (("#00b894", "o", "white"), ("#006b56", "s", "#006b56"))))
    fig, axes = plt.subplots(
        1, len(panels), figsize=(2.9 * len(panels) + 0.6, 3.7), squeeze=False, sharey=True,
        layout="constrained", facecolor="white",
    )
    ticks, handles = [0.7, 1, 1.5, 2, 3], {}
    for ax, (head_dim, causal) in zip(axes[0], panels):
        _style(ax, lengths)
        ax.set_yticks(ticks, [f"{t:g}x" for t in ticks])
        ax.set_ylim(0.65, 3.3)
        ax.axhspan(0.65, 1, color="#f1f1f1", zorder=0)
        ax.axhline(1, color=MUTED, linewidth=1, zorder=1)
        ends = {}
        for batch, (color, marker, fill) in batches.items():
            points = speedups(rows, head_dim=head_dim, causal=causal, batch=batch)
            if not points:
                continue
            x, y = zip(*points)
            (handles[batch],) = ax.plot(
                x, y, color=color, marker=marker, markersize=6, linewidth=2, markerfacecolor=fill, markeredgecolor=color,
                markeredgewidth=1.4,
            )
            ends[batch] = points[-1]
        highest = max(ends, key=lambda b: ends[b][1], default=None)
        for batch, (n, value) in ends.items():
            above = batch == highest
            ax.annotate(
                f"{value:.2f}x", (n, value), xytext=(2, 9 if above else -9), textcoords="offset points",
                ha="right", va="bottom" if above else "top", fontsize=8, color=INK,
            )
        ax.set_title(f"{'Causal' if causal else 'Full'}, head dim {head_dim}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Sequence length", fontsize=8, color=MUTED)
    axes[0][0].set_ylabel("Speed-up over the baseline kernel", fontsize=8, color=MUTED)
    axes[0][0].text(lengths[-1] * 1.2, 0.67, "slower than the baseline", fontsize=7.5, color=MUTED, va="bottom", ha="right")
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.legend(
        list(handles.values()), [f"Batch {b}" for b in handles], loc="outside lower left", ncols=len(handles),
        frameon=False, fontsize=9, labelcolor=INK,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def write_sample_figure(rows, title, path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = sorted(relative_samples(rows), key=lambda item: (item[0].head_dim, item[0].causal, item[0].seq_len))
    fig, ax = plt.subplots(figsize=(9.6, 0.72 * len(data) + 1.7), layout="constrained", facecolor="white")
    offsets, handles = {"fa1_triton_baseline": -0.27, "fa1_triton_opt": 0.0, "sdpa": 0.27}, {}
    for i, (_, found) in enumerate(data):
        for method, values in found.items():
            style, hollow = SERIES[method], SERIES[method].dashed
            # Samples run downwards in the order they were taken, so a change over time shows.
            y = [i + offsets[method] + 0.18 * (j / max(len(values) - 1, 1) - 0.5) for j in range(len(values))]
            handles[method] = ax.scatter(
                values, y, s=15, marker=style.marker, facecolor="white" if hollow else style.color,
                edgecolor=style.color, linewidth=0.8, zorder=3,
            )
            middle = statistics.median(values)
            ax.plot([middle, middle], [i + offsets[method] - 0.125, i + offsets[method] + 0.125], color=INK, linewidth=1.6, zorder=4)
    ax.axvline(1, color=MUTED, linewidth=1, zorder=1)
    names = [f"n={c.seq_len}, head dim {c.head_dim}, {'causal' if c.causal else 'full'}" for c, _ in data]
    ax.set_yticks(range(len(data)), names)
    ax.set_ylim(len(data) - 0.45, -0.55)
    ax.set_xlim(left=0)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(GRID)
    ax.set_xlabel("Latency relative to the SDPA median of the same configuration (lower is faster)", fontsize=8.5, color=MUTED)
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.legend(
        list(handles.values()), [METHODS[m].label for m in handles], loc="outside lower left", ncols=len(handles),
        frameon=False, fontsize=9, labelcolor=INK,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path, help="folder with results.jsonl; the figure is written there")
    parser.add_argument("--figure", choices=["speedup", "samples"], required=True)
    parser.add_argument("--title", required=True)
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in (args.results / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    draw = write_speedup_figure if args.figure == "speedup" else write_sample_figure
    print(f"wrote {draw(rows, args.title, args.results / f'{args.figure}_fp16.png')}")


if __name__ == "__main__":
    main()
