"""Draw figures from measured rows. Nothing here contains or accepts reference numbers."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .bench_utils import METHODS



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
