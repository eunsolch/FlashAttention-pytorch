"""Record the hardware and software a result was produced on.

``python -m flashattention_lab.env --json env.json``. The report deliberately leaves out
the user name and host name, so it can be published next to the results.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
from importlib import metadata

import torch

from .backends import backend_status


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def _driver_version() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.splitlines()[0].strip() if out.stdout.strip() else None


def _gpu() -> dict | None:
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(0)
    return {
        "name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "memory_bytes": props.total_memory,
        "native_bfloat16": torch.cuda.is_bf16_supported(including_emulation=False),
        "driver": _driver_version(),
    }


def collect_environment() -> dict:
    return {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": _version("triton"),
        "numpy": _version("numpy"),
        "flashattention_lab": _version("flashattention-lab"),
        "gpu": _gpu(),
        "mps": torch.backends.mps.is_available(),
        # Not the exception text: a loader error contains the full path of the file.
        "backends": {n: {"available": s.available, "reason": s.reason} for n, s in backend_status().items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", help="write the report to this file as well as printing it")
    args = parser.parse_args()
    text = json.dumps(collect_environment(), indent=2)
    print(text)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
