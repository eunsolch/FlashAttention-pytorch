"""Results kept under docs/results must be complete, reproducible from raw samples, and anonymous."""
import csv
import json
import re
import statistics
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "docs" / "results"
FOLDERS = sorted(p for p in RESULTS.iterdir() if p.is_dir()) if RESULTS.exists() else []
PRIVATE = re.compile(
    r"[\w.+-]+@[\w-]+\.\w+|/home/\w|/Users/\w|hostname=|GPU-[0-9a-f]{8}-|\b(?:\d{1,3}\.){3}\d{1,3}\b"
)


def load(folder):
    return [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]


def test_the_measured_runs_are_kept():
    assert {"t4-647a292", "t4-74d1111", "t4-74d1111-triton3.2"} <= {p.name for p in FOLDERS}


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda p: p.name)
def test_reported_statistics_come_from_the_raw_samples(folder):
    rows = load(folder)
    measured = [r for r in rows if r["status"] == "ok"]
    assert measured and len({r["key"] for r in rows}) == len(rows)
    assert len({r["commit"] for r in rows}) == 1 and len({r["gpu"] for r in rows}) == 1
    for r in measured:
        assert statistics.median(r["samples_ms"]) == pytest.approx(r["median_ms"], rel=1e-12)
    with (folder / "results.csv").open() as f:
        table = [float(r["median_ms"]) for r in csv.DictReader(f) if r["status"] == "ok"]
    assert sorted(table) == pytest.approx(sorted(r["median_ms"] for r in measured))


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda p: p.name)
def test_nothing_private_is_published(folder):
    for path in folder.rglob("*"):
        if path.suffix in {".json", ".jsonl", ".csv", ".md", ".xml", ".log", ".txt"}:
            assert not PRIVATE.search(path.read_text()), path.name


def test_baseline_figures_quoted_in_the_documentation():
    """The headline numbers, read from the raw file rather than from any table."""
    rows = {
        r["method"]: r
        for r in load(RESULTS / "t4-647a292")
        if r["status"] == "ok" and (r["seq_len"], r["head_dim"], r["batch"], r["causal"]) == (4096, 64, 4, False)
    }
    quoted = {"explicit": (18.46, 1032.0), "sdpa": (5.43, 8.0), "fa1_triton": (53.79, 8.25), "fa2_triton": (54.68, 8.25)}
    for method, (ms, mib) in quoted.items():
        assert round(statistics.median(rows[method]["samples_ms"]), 2) == ms
        assert rows[method]["incremental_bytes"] / 2**20 == pytest.approx(mib, abs=0.01)
    tests = ET.parse(RESULTS / "t4-647a292" / "gpu-tests.xml").iter("testcase")
    outcomes = Counter("skipped" if t.find("skipped") is not None else "failed" if len(t) else "passed" for t in tests)
    assert outcomes == {"passed": 249, "skipped": 113}


# --- The final run: the README's tables and main figures are computed here from raw data ---

BASELINE, OPTIMIZED = "fa1_triton_baseline", "fa1_triton_opt"


def by_config(name):
    """{(length, head dim, batch, causal): {method: row}}, with medians recomputed from the samples."""
    found = {}
    for r in load(RESULTS / name):
        if r["status"] == "ok":
            r["median"] = statistics.median(r["samples_ms"])
            found.setdefault((r["seq_len"], r["head_dim"], r["batch"], r["causal"]), {})[r["method"]] = r
    for methods in found.values():
        assert len({r["group"] for r in methods.values()}) == 1, "ratios need samples taken in turn"
    return found


def by_config_sequential(name):
    """Medians of the first run, which timed one method after another and so has no groups."""
    found = {}
    for r in load(RESULTS / name):
        if r["status"] == "ok":
            config = (r["seq_len"], r["head_dim"], r["batch"], r["causal"])
            found.setdefault(config, {})[r["method"]] = statistics.median(r["samples_ms"])
    return found


def ratios(configs, over, under, keep=lambda config: True):
    return {c: m[over]["median"] / m[under]["median"] for c, m in configs.items() if keep(c)}


@pytest.fixture(scope="module")
def supported():
    return by_config("t4-74d1111")


@pytest.fixture(scope="module")
def diagnostic():
    return by_config("t4-74d1111-triton3.2")


@pytest.fixture(scope="module")
def readme():
    return (REPO / "README.md").read_text(encoding="utf-8")


def long(config):
    return config[0] >= 2048


def test_readme_test_counts():
    text = (REPO / "README.md").read_text(encoding="utf-8")
    cases = list(ET.parse(RESULTS / "t4-74d1111" / "gpu-tests.xml").iter("testcase"))
    skips = Counter(t.find("skipped").get("message") for t in cases if t.find("skipped") is not None)
    assert all(t.find("failure") is None and t.find("error") is None for t in cases)
    passed = len(cases) - sum(skips.values())
    assert (passed, sorted(skips.values())) == (285, [24, 133])
    assert "285 passed, 0 failed, 157 skipped" in text
    log = (RESULTS / "t4-74d1111" / "extension-tests.txt").read_text()
    assert "142 passed, 113 skipped" in log and "142 passed, 113 skipped" in text


def test_readme_speedups(supported, readme):
    gains = ratios(supported, BASELINE, OPTIMIZED, long)
    assert len(gains) == 16 and min(gains.values()) > 1
    assert f"**{statistics.median(gains.values()):.2f}x**" == "**2.05x**" and "**2.05x**" in readme
    for head_dim in (64, 128):
        found = [g for c, g in gains.items() if c[1] == head_dim]
        assert f"{min(found):.2f}x to {max(found):.2f}x at head dimension {head_dim}" in readme
    best = max(gains, key=gains.get)
    means = statistics.mean(supported[best][BASELINE]["samples_ms"]) / statistics.mean(supported[best][OPTIMIZED]["samples_ms"])
    assert f"{gains[best]:.2f}x" == "2.83x" and f"{means:.2f}x" == "2.63x" and "2.63x" in readme


def test_readme_regressions(supported, readme):
    """The settings that lose are in the README too."""
    slower = {c: g for c, g in ratios(supported, BASELINE, OPTIMIZED).items() if g < 1}
    assert len(slower) == 6 and all(n <= 1024 and d == 64 for n, d, _, _ in slower)
    for (n, d, batch, causal), gain in slower.items():
        row = supported[n, d, batch, causal]
        faster = sum(o < b for o, b in zip(row[OPTIMIZED]["samples_ms"], row[BASELINE]["samples_ms"]))
        assert (
            f"| {n} | {batch} | {'causal' if causal else 'full'} | {row[BASELINE]['median']:.3f} | "
            f"{row[OPTIMIZED]['median']:.3f} | {gain:.2f}x | {faster} of 30 |"
        ) in readme


def test_readme_latency_table(supported, readme):
    for (n, d, batch, causal), m in supported.items():
        if long((n,)) and batch == 4:
            base, best, sdpa, explicit = (m[x]["median"] for x in (BASELINE, OPTIMIZED, "sdpa", "explicit"))
            assert (
                f"| {n} | {d} | {'causal' if causal else 'full'} | {base:.2f} | {best:.2f} | {base / best:.2f}x | "
                f"{sdpa:.2f} | {explicit:.2f} | {best / sdpa:.1f}x slower |"
            ) in readme


def test_readme_gap_to_pytorch(supported, readme):
    gap = ratios(supported, OPTIMIZED, "sdpa", long).values()
    assert f"{min(gap):.1f} to {max(gap):.1f} times slower than SDPA" in readme
    default = ratios(supported, BASELINE, "sdpa", lambda c: c[0] >= 1024).values()
    assert f"{min(default):.1f} to {max(default):.1f} times slower" in readme
    losses = sum(g > 1 for g in ratios(supported, OPTIMIZED, "explicit").values())
    assert f"slower than explicit attention in {losses} of 40" in readme


def test_readme_memory(supported, diagnostic, readme):
    for configs in (supported, diagnostic):
        for m in configs.values():
            assert m[OPTIMIZED]["incremental_bytes"] == m[BASELINE]["incremental_bytes"]
    saved = max(1 - m[OPTIMIZED]["incremental_bytes"] / m["explicit"]["incremental_bytes"] for m in supported.values())
    assert f"{saved:.1%}" == "99.2%" and "99.2%" in readme
    for head_dim in (64, 128):
        m = supported[4096, head_dim, 4, False]
        mib = [m[x]["incremental_bytes"] / 2**20 for x in ("explicit", "sdpa", BASELINE, OPTIMIZED)]
        assert f"| {head_dim} | {mib[0]:.0f} MiB | {mib[1]:.2f} MiB | {mib[2]:.2f} MiB | {mib[3]:.2f} MiB |" in readme


def test_readme_accuracy(supported, readme):
    worst = {x: max(m[x]["relative_error"] for m in supported.values()) for x in (BASELINE, OPTIMIZED)}
    assert max(worst.values()) < 2 * 2**-10
    assert f"{worst[BASELINE]:.1e}" in readme and f"{worst[OPTIMIZED]:.1e}" in readme


def test_readme_settings_are_the_measured_ones(supported, readme):
    for (n, d, batch, causal), m in supported.items():
        if (n, batch) == (4096, 4):
            tile = m[OPTIMIZED]["ran_as"].removeprefix("triton ")
            br, bc, warps, chunk = re.fullmatch(r"(\d+)x(\d+)-w(\d+)-c(\d+)-f32", tile).groups()
            setting = f"TileSpec({br}, {bc}, num_warps={warps}, chunk={chunk}, widen=True)"
            assert f"| {d} | {'causal' if causal else 'full'} | `{setting}` |" in readme


def test_readme_diagnostic_table(supported, diagnostic, readme):
    """Triton 3.2 is compared with SDPA from its own run only, and the drift of SDPA is stated."""
    assert {r["triton"] for m in diagnostic.values() for r in m.values()} == {"3.2.0"}
    assert {r["triton"] for m in supported.values() for r in m.values()} == {"3.8.0"}
    for (n, d, batch, causal), m in diagnostic.items():
        base, best, sdpa = (m[x]["median"] for x in (BASELINE, OPTIMIZED, "sdpa"))
        assert (
            f"| {n} | {d} | {'causal' if causal else 'full'} | {base:.2f} | {best:.2f} | {sdpa:.2f} | {sdpa / best:.2f}x |"
        ) in readme
    lead = ratios(diagnostic, "sdpa", OPTIMIZED).values()
    assert len(lead) == 8 and f"{min(lead):.2f}x to {max(lead):.2f}x" in readme
    drift = [m["sdpa"]["median"] / supported[c]["sdpa"]["median"] for c, m in diagnostic.items()]
    assert f"{min(drift):.2f} to {max(drift):.2f} times slower" in readme
    compiler = [supported[c][BASELINE]["median"] / m[BASELINE]["median"] for c, m in diagnostic.items()]
    assert f"{min(compiler):.1f} to {max(compiler):.1f} times faster" in readme
    wins = sum(m[OPTIMIZED]["median"] < supported[c]["sdpa"]["median"] for c, m in diagnostic.items())
    assert wins == 3 and "3 of 8" in readme


def test_readme_drift_between_sessions(supported, diagnostic, readme):
    first = by_config_sequential("t4-647a292")
    drift = [first[c]["sdpa"] / m["sdpa"]["median"] for c, m in supported.items() if long(c)]
    assert f"up to {max(max(drift), 1 / min(drift)):.1f} times at length 2048" in readme
    pytorch = [m[x]["median"] / supported[c][x]["median"] for c, m in diagnostic.items() for x in ("sdpa", "explicit")]
    assert min(pytorch) > 1 and f"at most {max(pytorch):.2f} times" in readme


def test_tuning_table_in_the_performance_analysis():
    page = (REPO / "docs" / "performance.md").read_text(encoding="utf-8")
    details = json.loads((RESULTS / "t4-74d1111" / "tiles.json").read_text())["details"]
    timed = {}
    for d in details:
        for name, samples in {"baseline": d["baseline"], **d["candidates"]}.items():
            timed[d["head_dim"], d["causal"], name] = statistics.median(samples["samples_ms"])
    with (REPO / "docs" / "performance" / "compile_sm75_triton3.8.0_candidates.csv").open() as f:
        blocks = {(int(r["head_dim"]), r["tile"]): r["blocks_per_sm"] for r in csv.DictReader(f)}
    settings = {(d, name) for d, _, name in timed}
    assert len(settings) == 14
    for head_dim, name in settings:
        full, causal = timed[head_dim, False, name], timed[head_dim, True, name]
        if name == "baseline":
            tile = {64: "64x64-w8", 128: "32x32-w8"}[head_dim]
            row = f"| {head_dim} | baseline {tile} | {blocks[head_dim, tile]} | {full:.2f} | | {causal:.2f} | |"
        else:
            gains = [timed[head_dim, mask, "baseline"] / ms for mask, ms in ((False, full), (True, causal))]
            row = f"| {head_dim} | {name} | {blocks[head_dim, name]} | {full:.2f} | {gains[0]:.2f}x | {causal:.2f} | {gains[1]:.2f}x |"
        assert row in page


def after_sdpa(methods):
    """[(sample, whether it was taken directly after SDPA)] for both kernels.

    Round i runs explicit, SDPA, baseline, optimized as a cycle that starts at method i % 4. So
    the baseline follows SDPA except when it starts a round, and the optimized kernel follows
    SDPA only when it starts one.
    """
    follows = {BASELINE: lambda i: i % 4 != 2, OPTIMIZED: lambda i: i % 4 == 3}
    return {m: [(x, follows[m](i)) for i, x in enumerate(methods[m]["samples_ms"])] for m in follows}


def test_statements_about_the_sampling_order(supported, readme):
    page = (REPO / "docs" / "performance.md").read_text(encoding="utf-8")
    best = (4096, 128, 4, True)
    split = after_sdpa(supported[best])
    assert [sum(after for _, after in split[m]) for m in (BASELINE, OPTIMIZED)] == [23, 7]
    assert "23 of 30 samples" in page and "7 of 30" in page and "7 of 30" in readme

    def gain(config, wanted):
        found = after_sdpa(supported[config])
        return statistics.median(x for x, a in found[BASELINE] if a == wanted) / statistics.median(
            x for x, a in found[OPTIMIZED] if a == wanted
        )

    without, only = (statistics.median(gain(c, w) for c in supported if long(c)) for w in (False, True))
    for text in (page, readme):
        assert f"{without:.2f}x" == "2.02x" and "2.02x" in text
        assert f"{only:.2f}x" == "1.82x" and "1.82x" in text
        assert f"2.83x to {gain(best, True):.2f}x" in text
    longer = []
    for config, m in supported.items():
        if (config[0], config[2]) == (4096, 4):
            found = after_sdpa(m)[OPTIMIZED]
            longer.append(statistics.median(x for x, a in found if a) / statistics.median(x for x, a in found if not a))
    assert f"{min(longer):.2f} to {max(longer):.2f} times longer" in page


def test_readme_statements_outside_the_tables(supported, readme):
    assert readme.count("**2.05x**") == 2 and readme.count("285 passed, 0 failed, 157 skipped") == 2
    wins = [c for c, m in supported.items() if m[OPTIMIZED]["median"] < m["explicit"]["median"]]
    assert len(wins) == 7 and all(c[3] for c in wins) and "The seven it wins are all causal" in readme
    extra = {
        round((m[OPTIMIZED]["incremental_bytes"] - m["sdpa"]["incremental_bytes"]) / 2**20, 2)
        for c, m in supported.items() if (c[0], c[2]) == (4096, 4)
    }
    assert extra == {0.25} and "The extra 0.25 MiB" in readme


def test_slow_first_samples_of_the_diagnostic_are_explained(supported, diagnostic, readme):
    note = (RESULTS / "t4-74d1111-triton3.2" / "README.md").read_text(encoding="utf-8")
    for (n, *_), m in diagnostic.items():
        assert {r["gpu_before"]["sm_clock_mhz"] for r in m.values()} == {585.0 if n == 2048 else 1590.0}
        if n == 2048:
            samples = m["sdpa"]["samples_ms"]
            slow = [i for i, x in enumerate(samples) if x > 1.4 * m["sdpa"]["min_ms"]]
            assert slow == list(range(len(slow))) and 4 <= len(slow) <= 13
    for text in (readme, note):
        assert "585 MHz" in text and "1590 MHz" in text and "first 4 to 13 samples" in text
    clocks = [(m["sdpa"]["gpu_after"]["sm_clock_mhz"], supported[c]["sdpa"]["gpu_after"]["sm_clock_mhz"]) for c, m in diagnostic.items()]
    drift = [m["sdpa"]["median"] / supported[c]["sdpa"]["median"] for c, m in diagnostic.items()]
    assert sum(here < there for here, there in clocks) == 7
    assert sum(d > there / here for d, (here, there) in zip(drift, clocks)) == 5
    assert "in seven of the eight configurations, but in five of the eight SDPA slowed down by more" in readme


def test_fa1_and_fa2_comparison_names_its_length():
    first = by_config_sequential("t4-647a292")
    difference = [abs(m["fa2_triton"] / m["fa1_triton"] - 1) for c, m in first.items() if c[0] == 4096]
    assert max(difference) < 0.02
    assert "At length 4096, FA1 and FA2 differed by less than 2%" in (REPO / "docs" / "performance.md").read_text(encoding="utf-8")


def test_the_diagram_avoids_words_reserved_by_mermaid():
    """GitHub shows an error instead of the diagram if a node is called `call`, `end` or similar."""
    diagram = re.search(r"```mermaid\n(.*?)```", (REPO / "README.md").read_text(encoding="utf-8"), re.S).group(1)
    nodes = set(re.findall(r"^\s*(\w+)(?=\[| -->)", diagram, re.M))
    assert nodes and not nodes & {"call", "end", "click", "href", "style", "class", "graph", "subgraph", "default"}


def test_only_the_verified_tiles_are_defaults_on_a_t4():
    """The faster settings lose on short inputs, so they stay a choice."""
    import torch

    from flashattention_lab.common.spec import BASELINE_TILES, pick_triton_tiles

    for head_dim, tile in BASELINE_TILES.items():
        assert pick_triton_tiles(head_dim, torch.float16, (7, 5)) == tile
