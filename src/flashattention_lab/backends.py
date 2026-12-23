"""Which backends exist, whether they can run here, and which one a call should use.

Every check happens before a kernel starts. Nothing in this package catches an exception
raised while a backend is running, so a bug or a numerical failure is never hidden by a
silent fallback.
"""
from __future__ import annotations

import importlib
import os
from dataclasses import dataclass

import torch

BACKENDS = ("torch", "triton", "triton-interpreter", "aten")
TRITON_HEAD_DIMS = (16, 32, 64, 128, 256)


class BackendUnavailableError(RuntimeError):
    """An explicitly requested backend cannot run this call on this machine."""


@dataclass(frozen=True)
class BackendStatus:
    available: bool
    reason: str = ""
    error: str = ""  # the exception text, which may contain local paths

    @property
    def explanation(self) -> str:
        return f"{self.reason} ({self.error})" if self.error else self.reason


def _import_status(module: str, hint: str) -> BackendStatus:
    try:
        importlib.import_module(module)
    except Exception as exc:  # a broken install can raise more than ImportError
        return BackendStatus(False, hint, f"{type(exc).__name__}: {exc}")
    return BackendStatus(True)


def interpreter_requested() -> bool:
    """Whether Triton will interpret kernels on the CPU, by the same rule as Triton itself."""
    return os.environ.get("TRITON_INTERPRET", "").lower() in {"1", "true", "yes", "on", "y"}


def _triton_status() -> BackendStatus:
    if not torch.cuda.is_available():
        return BackendStatus(False, "PyTorch sees no CUDA device")
    if interpreter_requested():
        return BackendStatus(
            False, "TRITON_INTERPRET is set, which runs kernels on the CPU; use the triton-interpreter backend"
        )
    return _import_status("triton", "Triton cannot be imported")


def _interpreter_status() -> BackendStatus:
    if not interpreter_requested():
        return BackendStatus(
            False, "set TRITON_INTERPRET=1 before starting Python to interpret Triton kernels on the CPU"
        )
    return _import_status("triton", "Triton cannot be imported; it has Linux wheels only")


def _aten_status() -> BackendStatus:
    status = _import_status(
        "flashattention_lab._aten", "the C++ extension is not built; see 'Optional C++ extension' in the README"
    )
    if status.available or status.error.startswith("ModuleNotFoundError"):
        return status
    return BackendStatus(
        False, "the C++ extension is built but does not load with this PyTorch; rebuild it", status.error
    )


def _native_bf16() -> bool:
    # The default argument also accepts emulation, which returns True on GPUs whose
    # instruction set has no bfloat16, such as the T4.
    return torch.cuda.is_bf16_supported(including_emulation=False)


def backend_status() -> dict[str, BackendStatus]:
    """Report every backend, with the reason for each one that is unavailable."""
    return {
        "torch": BackendStatus(True),
        "triton": _triton_status(),
        "triton-interpreter": _interpreter_status(),
        "aten": _aten_status(),
    }


def _is_power_of_two(x: int) -> bool:
    return x > 0 and x & (x - 1) == 0


def _kernel_limits(*, dtype, head_dim, needs_grad, fp8, tile, on_gpu) -> str | None:
    """Why the Triton kernel does not support this call, or None if it does."""
    if fp8:
        return "FP8 is only simulated, and only by the torch backend"
    if needs_grad:
        return "the Triton backend is forward-only; use backend='torch', detach the inputs, or torch.no_grad()"
    if head_dim not in TRITON_HEAD_DIMS:
        return f"head dimension {head_dim} is not supported; Triton needs one of {', '.join(map(str, TRITON_HEAD_DIMS))}"
    if tile is not None:
        if any(size < 16 or not _is_power_of_two(size) for size in (tile.br, tile.bc)):
            return f"tile {tile.br}x{tile.bc} is not supported; Triton needs a power of two of at least 16"
        if not _is_power_of_two(tile.num_warps) or tile.num_warps > 32:
            return f"{tile.num_warps} warps are not supported; Triton needs a power of two up to 32"
        smallest = 8 if tile.widen or dtype == torch.float32 else 16  # Triton's limit for tl.dot
        if tile.chunk and not (_is_power_of_two(tile.chunk) and smallest <= tile.chunk <= head_dim):
            return f"chunk {tile.chunk} is not supported; it must be a power of two from {smallest} to {head_dim}"
    if dtype == torch.bfloat16 and not on_gpu:
        return "the Triton interpreter has no bfloat16"
    if dtype == torch.bfloat16 and not _native_bf16():
        return "this GPU has no native bfloat16 (compute capability 8.0 or later is needed)"
    return None


def _problem(backend, *, device_type, fp8, needs_grad, **call) -> str | None:
    if backend == "torch":
        return None
    if backend == "triton":
        if device_type != "cuda":
            return f"the Triton backend needs CUDA tensors, got {device_type}"
        return _triton_status().explanation or _kernel_limits(fp8=fp8, needs_grad=needs_grad, on_gpu=True, **call)
    if backend == "triton-interpreter":
        if device_type != "cpu":
            return f"the Triton interpreter needs CPU tensors, got {device_type}"
        return _interpreter_status().explanation or _kernel_limits(fp8=fp8, needs_grad=needs_grad, on_gpu=False, **call)
    return "FP8 is only simulated, and only by the torch backend" if fp8 else _aten_status().explanation or None


def select_backend(
    requested, *, variant, device_type, dtype, head_dim, needs_grad, fp8, tile
) -> tuple[str, str | None]:
    """Return ``(backend, reason_for_falling_back)``.

    ``"auto"`` uses Triton for CUDA tensors when the kernel supports the call, and the
    PyTorch implementation otherwise. Any other name is used as given or raises.
    """
    call = dict(device_type=device_type, dtype=dtype, head_dim=head_dim, needs_grad=needs_grad, fp8=fp8, tile=tile)
    if requested == "auto":
        reason = _problem("triton", **call)
        return ("triton", None) if reason is None else ("torch", reason)
    if requested == "cuda":
        raise ValueError(
            "there is no custom CUDA kernel in this project; use backend='triton' for a fused GPU kernel "
            "or backend='aten' for the C++ extension"
        )
    if requested not in BACKENDS:
        raise ValueError(f"unknown backend {requested!r}; choose 'auto' or one of {', '.join(BACKENDS)}")
    reason = _problem(requested, **call)
    if reason is not None:
        error = NotImplementedError if fp8 else BackendUnavailableError
        raise error(f"backend {requested!r} cannot run this call: {reason}")
    return requested, None
