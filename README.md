# FlashAttention Lab

[![CI](https://github.com/eunsolch/FlashAttention-pytorch/actions/workflows/ci.yml/badge.svg)](https://github.com/eunsolch/FlashAttention-pytorch/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eunsolch/FlashAttention-pytorch/blob/t4-performance/notebooks/flashattention_colab.ipynb)

Implementations of the FlashAttention algorithms, built to be checked rather than believed. The centre of the project is a fused **Triton GPU kernel for FlashAttention-1**. Around it are a readable PyTorch version, an optional C++ extension, an independent float64 reference, and a benchmark runner that refuses to time a kernel that gives a wrong answer.

This is a learning and engineering project. It is not a replacement for the [official FlashAttention library](https://github.com/Dao-AILab/flash-attention) or for PyTorch's `scaled_dot_product_attention`, and it does not claim to be faster than either.

## Status

| Component | Forward | Backward | How far it has been checked |
|---|---|---|---|
| FA1, Triton | yes | experimental, not in autograd | **verified on a Tesla T4** in float16 and float32 |
| FA2, Triton | yes | no | verified on a Tesla T4 in float16 and float32 |
| FA3, Triton | same kernel as FA2 | no | verified on a Tesla T4 in float16 and float32 |
| FA1, Triton, optimized settings | yes | no | CPU interpreter; compiles for sm_75 and sm_80; **not yet timed on a GPU** |
| FA1, FA2, FA3, PyTorch | yes | yes | tested on CPU, Apple MPS and a Tesla T4 (FA1) |
| FA3 with simulated FP8, PyTorch | yes | no | tested on CPU, Apple MPS and a Tesla T4 |
| FA1, FA2, FA3, C++/ATen | yes | yes | tested on CPU, Apple MPS and a Tesla T4 (FA1) |

There is **no hand-written CUDA kernel** in this repository. The C++ extension is host code that calls ATen operations.

| dtype | CPU | Apple MPS | Triton on NVIDIA |
|---|---|---|---|
| float32 | yes | yes | yes |
| float16 | yes | yes | yes |
| bfloat16 | yes | yes | compute capability 8.0 or later; not yet run on such a GPU |

Triton officially supports compute capability 8.0 and later. The free Colab tier usually provides a T4, which is 7.5. The kernels are correct there, but Triton does not use the T4's tensor cores.

## GPU results

Measured on a Tesla T4 (PyTorch 2.14.1, Triton 3.8.0) at commit `647a292`. The GPU suite gave 249 passed, 0 failed and 113 skipped, 105 of those because the T4 has no bfloat16. Median forward latency in ms, float16, sequence length 4096, batch 4, 4 heads:

| Head dim | Mask | Explicit PyTorch | PyTorch SDPA | Triton FA1 | Triton FA2 | FA1 against SDPA |
|---|---|---|---|---|---|---|
| 64 | full | 18.46 | **5.43** | 53.79 | 54.68 | 9.9x slower |
| 64 | causal | 30.28 | **2.99** | 30.34 | 30.55 | 10.2x slower |
| 128 | full | 20.76 | **11.01** | 180.29 | 178.76 | 16.4x slower |
| 128 | causal | 33.24 | **6.17** | 91.47 | 90.88 | 14.8x slower |

Memory allocated by one forward call, same configuration, full attention:

| Head dim | Explicit PyTorch | PyTorch SDPA | Triton FA1 and FA2 |
|---|---|---|---|
| 64 | 1032 MiB | 8.00 MiB | 8.25 MiB |
| 128 | 1040 MiB | 16.00 MiB | 16.25 MiB |

**What this shows.** The kernel does what FlashAttention is meant to do for memory: it needs 125 times less than explicit attention at head dimension 64, and as little as SDPA. It is not fast on this GPU. **Use SDPA in practice.** The extra 0.25 MiB is the log-sum-exp, which only the Triton kernels return.

![Forward latency against sequence length on a Tesla T4](docs/performance/baseline_latency_fp16.png)

This run timed the methods one after another. Two sets of rows that ran the same SDPA kernel differ by up to 1.6 times below length 4096 and by less than 7% at 4096, possibly because of clock changes, which were not recorded. Later runs sample the methods in turn.

**Why it is slow, and what is being done.** SDPA reaches 12.6 TFLOP/s on this card and the Triton kernel 1.3 at best, so the GPU is not the limit. [docs/performance.md](docs/performance.md) examines the likely causes: the compiler no longer uses a T4's tensor cores, and with the current settings only one block of threads fits on each of the GPU's processors. Settings that let several blocks share a processor are implemented and checked for correctness, but have not been timed yet, so they are not the default.

Raw samples, environment and test report: [docs/results/t4-647a292](docs/results/t4-647a292). Numbers in [docs/paper_notes.md](docs/paper_notes.md) come from the original papers, not from this code.

## How it works

Standard attention builds an `n x n` score matrix, writes it to GPU memory, and reads it back for the softmax and again for the product with `V`. For long sequences that traffic costs more than the arithmetic. FlashAttention computes the same result without ever storing the matrix.

**Tiling.** Queries are split into tiles of `br` rows and keys into tiles of `bc` columns. One tile pair at a time fits in the GPU's fast on-chip memory.

**Online softmax.** A softmax needs the maximum and the sum of a whole row, but a tile shows only part of it. Each row therefore keeps a running maximum `m`, a running sum `l` and a running output `o`. When a new tile raises the maximum, the old terms are rescaled:

```
m' = max(m, max(scores))
p  = exp(scores - m')
l' = exp(m - m') * l + sum(p)

FlashAttention:    o' = (exp(m - m') * l * o + p @ v) / l'      divide after every tile
FlashAttention-2:  o' =  exp(m - m') * o + p @ v                divide by l once, at the end
```

The result is exact, and no exponent is ever positive, so large scores cannot overflow. The final `m + log(l)` is the row's log-sum-exp. With it the backward pass can rebuild any tile of attention weights, so nothing quadratic is saved.

[docs/design.md](docs/design.md) covers masking, precision, tile sizes and what is missing compared with the official kernels.

## Install

Python 3.11 or later and PyTorch 2.14 or later.

```bash
git clone https://github.com/eunsolch/FlashAttention-pytorch.git
cd FlashAttention-pytorch
pip install -e ".[test]"
```

This needs no GPU, Triton, CUDA toolkit or compiler. On Linux with an NVIDIA GPU, PyTorch's CUDA wheels already install the matching Triton; otherwise use `pip install -e ".[triton]"`.

**Optional C++ extension.** It is compiled against the PyTorch you already have, so build isolation must be off:

```bash
FLASHATTENTION_BUILD_EXT=1 pip install --no-build-isolation -e .
```

## Use

```python
import torch
from flashattention_lab import backend_status, flash_attention

q = k = v = torch.randn(1, 4, 1024, 64)          # (batch, heads, n, d) or (batch * heads, n, d)
out, lse, info = flash_attention(q, k, v, variant="fa1", causal=True, return_info=True)

print(info.backend, info.fallback_reason)         # what ran, and why it was not Triton
print(backend_status())                           # every backend, with the reason if unavailable
```

`backend="auto"` uses Triton for CUDA tensors when the kernel supports the call, and PyTorch otherwise. It decides before running anything, so an error inside a kernel is always raised. Naming a backend that cannot run the call raises an error that says why.

```
src/flashattention_lab/
  api.py, backends.py    validation, backend selection, reporting
  common/                tiled algorithm in PyTorch, FP8 simulation, tile sizes, float64 reference
  kernels/               Triton kernels (forward; experimental backward)
  fa1/ fa2/ fa3/         thin wrappers that select a recurrence and a backend
csrc/                    C++/ATen extension
benchmarks/              benchmark runner and plots
tests/                   cpu/  triton_interpreter/  triton_compile/  gpu/
experimental/            unmaintained notebook export, not part of the package
```

## Verify

```bash
python -m pytest                                              # CPU, and MPS if available
TRITON_INTERPRET=1 python -m pytest tests/triton_interpreter  # Linux, no GPU needed
python -m pytest tests/triton_compile                         # Linux, no GPU needed
python -m pytest tests/gpu                                    # NVIDIA GPU
```

Each level catches something different:

| Suite | Shows | Does not show |
|---|---|---|
| `cpu` | The algorithm matches dense float64 attention, forward and backward | anything about GPU kernels |
| `triton_interpreter` | The Triton source indexes, masks and accumulates correctly | that it compiles, or GPU behaviour |
| `triton_compile` | Every default tile configuration compiles for T4 and Ampere and fits in shared memory | that results are right |
| `gpu` | The compiled kernel is correct on a real GPU | speed |

A skipped GPU test is not a pass. Tolerances come from the output dtype: `1e-5` for float32 and two machine epsilons for 16-bit types ([tests/tolerances.py](tests/tolerances.py)).

## Benchmark

```bash
python -m benchmarks.tune --out benchmarks/results/tune                    # pick tile settings on this GPU
python -m benchmarks.run --matrix smoke --out benchmarks/results/smoke --tiles benchmarks/results/tune/tiles.json
python -m benchmarks.run --matrix full  --out benchmarks/results/full  --tiles benchmarks/results/tune/tiles.json --plots
python -m benchmarks.microbench --out benchmarks/results/micro             # where the time goes
python -m benchmarks.compile_report --out benchmarks/results/compile       # generated code; needs Triton, not a GPU
```

On a GPU, use the [Colab notebook](notebooks/flashattention_colab.ipynb), which runs the GPU tests first.

- **Compared:** the Triton FA1 kernel as verified at `647a292`, read from Git history; the current kernel with tuned settings; explicit PyTorch attention; and SDPA. Forced SDPA kernels, FA2 and the block-wise versions can be added with `--methods`. All get the same tensors under `inference_mode`.
- **Matrix:** sequence lengths 128 to 4096, head dimensions 64 and 128, batch sizes 1 and 4, 4 heads, float16 and bfloat16, with and without a causal mask.
- **Correctness first:** a method is compared with a float64 reference before it is timed, and is dropped if it is wrong.
- **Timing:** median and interquartile range of synchronised samples after warm-up. From the run after `647a292` on, methods are sampled in turn, so clock and temperature drift affect all of them. Compilation is timed separately.
- **Memory:** the allocator's peak during one call, in total and above what was allocated before it. This is not memory traffic, which is what FlashAttention reduces and which this project does not measure.
- **Record keeping:** the commit, GPU, driver and library versions are saved. Unsupported, out-of-memory, incorrect and failed configurations are kept as rows. Interrupted runs resume.

The Triton kernels also return the log-sum-exp, which the other methods do not compute.

## Limitations

- On a Tesla T4 the Triton kernels are 6 to 19 times slower than SDPA for sequences of 1024 and more.
- They have not been run on a GPU with compute capability 8.0 or later, or in bfloat16.
- The Triton backend is forward-only. Under `backend="auto"`, inputs that need gradients use PyTorch instead.
- Head dimensions for Triton: 16, 32, 64, 128 or 256 (up to 128 for the experimental backward kernel).
- `q`, `k` and `v` must have the same shape. There is no dropout, padding mask or KV cache.
- The PyTorch and C++ versions show the algorithm. They launch many small operations per tile and are not meant to be fast.
- FP8 is simulated: inputs are rounded to E4M3 and the computation runs in float32.
- None of FlashAttention-3's Hopper features are implemented.

**Historical note.** An earlier version of this README mentioned A100 experiments on Colab. No results, logs or settings from them were kept, so they cannot be reproduced and nothing here relies on them.

## References

- T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135). 2022.
- T. Dao. [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691). 2023.
- J. Shah, G. Bikshandi, Y. Zhang, V. Thakkar, P. Ramani, T. Dao. [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608). 2024.
- [Official implementation](https://github.com/Dao-AILab/flash-attention) and [Triton](https://github.com/triton-lang/triton).

The code is under the [MIT License](LICENSE). The paper figures in `assets/` belong to their authors and are not covered by it.
