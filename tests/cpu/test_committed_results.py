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
