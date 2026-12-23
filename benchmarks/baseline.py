"""The implementation that was verified on a Tesla T4, loaded next to the current one.

It comes from Git history, under another package name, so both versions can be timed in one
process and there is no second copy in the repository to keep in step.
"""
from __future__ import annotations

import functools
import importlib
import io
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

BASELINE_COMMIT = "647a292944fe6105aac5af2ad476ec3c70d2a05b"
NAME = "flashattention_lab_baseline"


@functools.cache
def load_baseline():
    """Import the package as it was at ``BASELINE_COMMIT``. Needs that commit in the clone."""
    root = Path(__file__).resolve().parents[1]
    archive = subprocess.run(
        ["git", "-C", str(root), "archive", BASELINE_COMMIT, "src/flashattention_lab"], capture_output=True
    )
    if archive.returncode:
        raise RuntimeError(f"cannot read the baseline commit from Git: {archive.stderr.decode().strip()}")
    folder = Path(tempfile.mkdtemp(prefix="flashattention-baseline-"))
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(folder, filter="data")
    package = (folder / "src" / "flashattention_lab").rename(folder / NAME)
    for path in package.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        renamed = re.sub(r"\bflashattention_lab\b", NAME, source)
        if renamed != source:
            path.write_text(renamed, encoding="utf-8")
    sys.path.insert(0, str(folder))
    return importlib.import_module(NAME)
