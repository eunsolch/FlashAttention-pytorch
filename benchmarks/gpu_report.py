"""Summarise a pytest JUnit report and decide which methods may be benchmarked.

    python -m benchmarks.gpu_report report.xml
"""
from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

TRITON_METHODS = ["fa1_triton", "fa2_triton", "fa1_triton_baseline", "fa1_triton_opt"]


def summarize(path: Path) -> dict:
    """Count passed, failed and skipped tests separately.

    Triton is excluded from the benchmarks unless at least one of its forward tests ran
    and none failed. A missing report, or a suite that was skipped, is not evidence. A
    wrong tuning candidate excludes only the optimized method.
    """
    counts, reasons, forward, candidates = Counter(), Counter(), Counter(), Counter()
    failed_tests = []
    if Path(path).exists():
        for case in ET.parse(path).iter("testcase"):
            if case.find("failure") is not None or case.find("error") is not None:
                outcome = "failed"
                failed_tests.append(f"{case.get('classname')}::{case.get('name')}")
            elif (skip := case.find("skipped")) is not None:
                outcome = "skipped"
                reasons[skip.get("message", "")] += 1
            else:
                outcome = "passed"
            counts[outcome] += 1
            if case.get("name", "").startswith("test_tuning_candidates"):
                candidates[outcome] += 1
            elif "test_triton_forward" in f"{case.get('classname')}{case.get('name')}":
                forward[outcome] += 1
    if not forward["passed"] or forward["failed"]:
        exclude = TRITON_METHODS
    else:
        exclude = ["fa1_triton_opt"] if candidates["failed"] else []
    return {
        "passed": counts["passed"],
        "failed": counts["failed"],
        "skipped": counts["skipped"],
        "skip_reasons": dict(reasons),
        "failed_tests": failed_tests,
        "exclude": exclude,
    }


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
