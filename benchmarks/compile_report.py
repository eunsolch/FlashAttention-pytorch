"""What Triton and ptxas produce for a kernel configuration, without running it.

    python -m benchmarks.compile_report --out docs/performance

Needs Triton (Linux) but no GPU. Everything here is a static property of the generated
code: it explains timings and narrows down what is worth timing. It is not a timing.
"""
from __future__ import annotations

import argparse
import csv
import inspect
import math
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import torch

from flashattention_lab.common.spec import BASELINE_TILES, CANDIDATE_TILES, TileSpec

# Compute capability -> shared memory available to one thread block, in bytes (CUDA C++
# Programming Guide 12.4, technical specifications per compute capability). Capability 8.0
# has 163 KB, but 8.6 and 8.9 have 99 KB and use the same tiles, so they set the limit.
SHARED_MEMORY = {75: 64 * 1024, 80: 99 * 1024}
TYPE_NAMES = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}

# The same table for one Turing SM: 64 KB of shared memory, 65536 registers, 32 warps.
SM_SHARED_BYTES, SM_REGISTERS, SM_WARPS = 64 * 1024, 65536, 32


def compile_kernel(kernel, capability, pointers, scalars, constexprs, num_warps):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource

    signature = {**pointers, **scalars, **{name: "constexpr" for name in constexprs}}
    assert set(signature) == set(kernel.arg_names)
    # A launch also tells the compiler which pointers and integers are multiples of 16, which
    # is true for PyTorch allocations and for the benchmark's sequence lengths. It changes
    # the generated code, so the report has to do the same.
    aligned = [i for i, name in enumerate(kernel.arg_names) if name in pointers or scalars.get(name) == "i32"]
    if "constexprs" in inspect.signature(ASTSource).parameters:
        extra = {"constexprs": constexprs, "attrs": {(i,): [["tt.divisibility", 16]] for i in aligned}}
    else:  # Triton 3.2, which one diagnostic still uses
        from triton.backends.compiler import AttrsDescriptor

        extra = {"constants": constexprs, "attrs": AttrsDescriptor.from_hints({i: 16 for i in aligned})}
    source = ASTSource(fn=kernel, signature=signature, **extra)
    return triton.compile(source, target=GPUTarget("cuda", capability, 32), options={"num_warps": num_warps})


def compile_forward(head_dim: int, spec: TileSpec, capability: int, dtype="fp16", causal=False, renorm=True):
    from flashattention_lab.kernels.triton_fwd import attention_fwd_kernel

    return compile_kernel(
        attention_fwd_kernel,
        capability,
        pointers={**{name: f"*{dtype}" for name in ("Q", "K", "V", "O")}, "LSE": "*fp32"},
        scalars={"softmax_scale": "fp32", "n_ctx": "i32"},
        constexprs={
            "HEAD_DIM": head_dim, "BR": spec.br, "BC": spec.bc, "CAUSAL": causal, "RENORM": renorm,
            "CHUNK": spec.chunk, "WIDEN": spec.widen,
        },
        num_warps=spec.num_warps,
    )


def find_loops(ptx: str) -> list[list[str]]:
    """The lines of every loop, longest first. The longest is the one over key tiles."""
    lines = ptx.splitlines()
    labels = {m.group(1): i for i, line in enumerate(lines) if (m := re.match(r"(\$L__BB\d+_\d+):", line))}
    spans = {
        (labels[m.group(1)], i)
        for i, line in enumerate(lines)
        if (m := re.search(r"\bbra\S*\s+(\$L__BB\d+_\d+);", line)) and labels.get(m.group(1), i) < i
    }
    return [lines[start : end + 1] for start, end in sorted(spans, key=lambda s: s[0] - s[1])]


def count_one_key_tile(ptx: str, pieces: int) -> Counter:
    """Instructions one thread runs for one key tile, with the loop over chunks counted in full."""
    main, *others = find_loops(ptx)
    counts = count_instructions(main)
    if pieces > 1:
        inner = next(loop for loop in others if "\n".join(loop) in "\n".join(main))
        for name, number in count_instructions(inner).items():
            counts[name] += number * (pieces - 1)
    return counts


def count_instructions(lines: list[str]) -> Counter:
    """Per-thread counts for a stretch of PTX. Vector memory operations count every byte."""
    counts = Counter()
    for line in lines:
        text = re.sub(r"^\s*(@!?%p\d+\s+)?", "", line)
        if m := re.match(r"(ld|st)\.(shared|global)(?:\.v(\d))?\.[a-z]+(\d+)", text):
            counts[f"{m[1]}_{m[2]}_bytes"] += int(m[3] or 1) * int(m[4]) // 8
        elif text.startswith("fma.rn.f32"):
            counts["fma"] += 1
        elif text.startswith("mma.sync"):
            counts["mma"] += 1
        elif text.startswith(("bar.sync", "barrier")):
            counts["barriers"] += 1
    return counts


def ptxas_resources(ptx: str, capability: int) -> dict:
    """Registers and spilled bytes per thread, as printed by ``ptxas -v``."""
    import triton

    ptxas = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "ptxas"
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "kernel.ptx"
        source.write_text(ptx)
        run = subprocess.run(
            [str(ptxas), "-v", f"--gpu-name=sm_{capability}", str(source), "-o", str(Path(folder) / "kernel.o")],
            capture_output=True, text=True, check=True,
        )
    text = run.stderr + run.stdout

    def number(pattern):
        found = re.search(pattern, text)
        return int(found.group(1)) if found else 0

    return {
        "registers": number(r"[Uu]sed (\d+) (?:registers|gprs)"),
        "spill_store_bytes": number(r"(\d+) bytes spill stores"),
        "spill_load_bytes": number(r"(\d+) bytes spill loads"),
    }


def analyze(head_dim: int, spec: TileSpec, capability: int, dtype="fp16", causal=False, renorm=True) -> dict:
    """Compile one configuration and describe the code for one pass of the key-tile loop."""
    compiled = compile_forward(head_dim, spec, capability, dtype, causal, renorm)
    ptx = compiled.asm["ptx"]
    counts = count_one_key_tile(ptx, head_dim // spec.chunk if spec.chunk else 1)
    resources = ptxas_resources(ptx, capability)
    threads, shared = spec.num_warps * 32, compiled.metadata.shared
    row = {
        "head_dim": head_dim, "tile": str(spec),
        "dtype": dtype, "capability": capability, "causal": causal,
        "shared_kib": shared / 1024,
        "fits": shared <= SHARED_MEMORY[capability],
        **resources,
        "mma": counts["mma"],
        "fma_per_thread": counts["fma"],
        "shared_load_bytes_per_thread": counts["ld_shared_bytes"],
        "global_bytes_per_thread": counts["ld_global_bytes"],
        "barriers": counts["barriers"],
        # Blocks that fit on one SM at once, if shared memory, registers and warps allow it.
        "blocks_per_sm": min(
            SM_SHARED_BYTES // max(shared, 1),
            SM_REGISTERS // (threads * 8 * math.ceil(max(resources["registers"], 1) / 8)),
            SM_WARPS // spec.num_warps,
        ),
    }
    work = 2 * spec.br * spec.bc * head_dim
    # Tensor-core operands are loaded in another form, which this count does not cover.
    row["shared_bytes_per_fma"] = None if counts["mma"] else counts["ld_shared_bytes"] * threads / work
    row["global_bytes_per_fma"] = counts["ld_global_bytes"] * threads / work
    return row


# Settings that were considered and dropped: fewer warps, or a taller tile, on their own.
REJECTED_TILES = {
    64: [TileSpec(64, 64, 4), TileSpec(64, 64, 2), TileSpec(64, 64, 1), TileSpec(128, 32, 8), TileSpec(128, 16, 4)],
    128: [TileSpec(32, 32, 4), TileSpec(32, 32, 2), TileSpec(64, 32, 8), TileSpec(64, 32, 4)],
}
TILE_SETS = {
    "candidates": CANDIDATE_TILES,
    "rejected": REJECTED_TILES,
    "baseline": {head_dim: [] for head_dim in BASELINE_TILES},
}

COLUMNS = {
    "head_dim": "Head dim", "tile": "Tile", "shared_kib": "Shared KiB", "registers": "Registers",
    "spill_store_bytes": "Spill stores (bytes)", "spill_load_bytes": "Spill loads (bytes)", "blocks_per_sm": "Blocks per SM", "shared_bytes_per_fma": "Shared B/FMA",
    "global_bytes_per_fma": "Global B/FMA", "mma": "Tensor-core instructions",
}


def write_report(rows: list[dict], out: Path, stem: str, title: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{stem}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def cell(value):
        return "n/a" if value is None else f"{value:.3g}" if isinstance(value, float) else str(value)

    lines = [title, "", "| " + " | ".join(COLUMNS.values()) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(cell(row[c]) for c in COLUMNS) + " |" for row in rows]
    (out / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    import triton

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capability", type=int, choices=list(SHARED_MEMORY), default=75)
    parser.add_argument("--tiles", choices=list(TILE_SETS), default="candidates", help="what to list after the baseline")
    args = parser.parse_args(argv)
    rows = []
    for head_dim, others in TILE_SETS[args.tiles].items():
        for spec in [BASELINE_TILES[head_dim], *others]:
            rows.append(analyze(head_dim, spec, args.capability))
            print(rows[-1], flush=True)
    title = (
        f"Forward kernel, float16, sm_{args.capability}, compiled by Triton {triton.__version__}. "
        "Per thread and key tile. Properties of the generated code, not timings. "
        "Compiled as a launch would, for lengths that are a multiple of 16. "
        "The first row for each head dimension is the measured baseline."
    )
    write_report(rows, args.out, f"compile_sm{args.capability}_triton{triton.__version__}_{args.tiles}", title)


if __name__ == "__main__":
    main()
