# FlashAttention Lab

[![CI](https://github.com/eunsolch/FlashAttention-pytorch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/eunsolch/FlashAttention-pytorch/actions/workflows/ci.yml?query=branch%3Amain)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eunsolch/FlashAttention-pytorch/blob/main/notebooks/flashattention_colab.ipynb)

A fused **Triton GPU kernel for FlashAttention-1**, built from the paper, checked against exact float64 attention, measured on a Tesla T4, and then optimized from what the measurements and the generated code showed. Around it are a readable PyTorch version, an optional C++ extension, and a benchmark runner that refuses to time a kernel that gives a wrong answer.

This is a learning and engineering project. It does not replace the [official FlashAttention library](https://github.com/Dao-AILab/flash-attention) or PyTorch's `scaled_dot_product_attention` (SDPA). **SDPA is faster on the tested GPU with the supported Triton version, and it is what you should use in practice.**

## Results at a glance

One Tesla T4 in one free Colab session: forward pass, float16, 4 heads, PyTorch 2.14.1, Triton 3.8.0.

| | Measured | What to know |
|---|---|---|
| **Correctness** | GPU suite: 285 passed, 0 failed, 157 skipped | 133 of the skipped tests need bfloat16, which a T4 lacks. 24 need the C++ extension, which was built afterwards and tested separately |
| **Speed-up** | **2.05x** median over 16 configurations of length 2048 and 4096 | Against this project's own first kernel, not PyTorch. The faster settings are opt-in |
| **Memory** | Up to 99.2% less than explicit attention, the same saving as SDPA | *Explicit* means `softmax(q @ k.T) @ v` written in PyTorch, which stores the whole score matrix. This saves memory, not time: the kernel is usually slower than explicit attention too |
| **Against SDPA** | 7.3 to 8.9 times slower than SDPA at length 2048 and 4096 | Mostly a compiler limit. The likely main reason is that Triton 3.8 does not use this GPU's tensor cores, its matrix-multiply units. See the [analysis](docs/performance.md) and an [experiment with an older Triton](#experiment-the-same-kernel-with-triton-32) |

The result tables and the main figures in this README are recomputed from the committed raw data by [a test](tests/cpu/test_committed_results.py). Raw data: [docs/results/t4-74d1111](docs/results/t4-74d1111).

## Architecture

```mermaid
flowchart TB
    entry["flash_attention(q, k, v, variant, causal, backend, tile)"]
    entry --> api["api.py<br/>check shapes, dtypes and tiles"]
    api --> select["backends.py<br/>choose a backend and record why"]
    select -->|"NVIDIA GPU, no gradients"| triton["Triton: one fused GPU kernel per call"]
    select -->|"CPU, Apple GPU, or gradients needed"| torch["PyTorch: tiled loop, forward and backward"]
    select -->|"only if asked for"| aten["C++ extension: the same loop over ATen"]
    triton --> result["output, log-sum-exp of each row, and which backend ran"]
    torch --> result
    aten --> result
```

Standard attention builds an `n x n` score matrix, writes it to GPU memory, and reads it back for the softmax and again for the product with `V`. FlashAttention computes the same result without ever storing the matrix.

**Tiling.** Queries are split into tiles of `br` rows and keys into tiles of `bc` columns. One tile pair at a time fits in the GPU's fast on-chip memory. One group of threads handles one query tile and walks over all key tiles.

**Online softmax.** A softmax needs the maximum and the sum of a whole row, but a tile shows only part of it. Each row therefore keeps a running maximum `m`, a running sum `l` and a running output `o`. When a new tile raises the maximum, the old terms are rescaled:

```
m' = max(m, max(scores))
p  = exp(scores - m')
l' = exp(m - m') * l + sum(p)

FlashAttention:    o' = (exp(m - m') * l * o + p @ v) / l'      divide after every tile
FlashAttention-2:  o' =  exp(m - m') * o + p @ v                divide by l once, at the end
```

Both run in FlashAttention-2's loop order here, with query tiles outside, so they differ only in the divisions. The method is exact up to rounding, and no exponent is ever positive, so large scores cannot overflow. The final `m + log(l)` is the row's log-sum-exp. With it the backward pass can rebuild any tile of attention weights, so nothing quadratic is saved.

| Component | Forward | Backward | Checked on |
|---|---|---|---|
| FA1, Triton | yes | experimental, not in autograd | Tesla T4 in float16 and float32 |
| FA2, Triton | yes | no | Tesla T4 in float16 and float32 |
| FA3, Triton (same kernel as FA2) | yes | no | Tesla T4 in float16 and float32 |
| FA1, FA2, FA3, PyTorch | yes | yes | CPU, Apple GPU, Tesla T4 |
| FA1, FA2, FA3, C++/ATen | yes | yes | CPU, Apple GPU, Tesla T4 |
| FA3 with simulated FP8, PyTorch | yes | no | CPU, Apple GPU, Tesla T4 |

There is **no hand-written CUDA kernel** here. The C++ extension is host code that calls ATen operations. [docs/design.md](docs/design.md) covers masking, precision, tile sizes, and what is missing compared with the official kernels.

## Numerical validation

Results are compared with dense attention in float64. The allowed error comes from the output dtype and was never adjusted to make a test pass: `1e-5` for float32 and two machine epsilons for 16-bit types ([tests/tolerances.py](tests/tolerances.py)).

| Suite | Shows | Does not show |
|---|---|---|
| `tests/cpu` | The algorithm matches dense float64 attention, forward and backward | anything about GPU kernels |
| `tests/triton_interpreter` | The Triton source indexes, masks and accumulates correctly | that it compiles, or GPU behaviour |
| `tests/triton_compile` | Default and candidate settings compile for real GPU targets and fit in on-chip memory | that results are right |
| `tests/gpu` | The compiled kernel is correct on a real GPU | speed |

On the T4:

- **GPU suite:** 285 passed, 0 failed, 157 skipped. It covers lengths that end inside a tile, causal masks, very large scores, non-contiguous inputs, and every setting the tuner could choose. A skipped test is not a pass.
- **C++ extension:** 142 passed, 113 skipped. Of those that passed, 124 ran on the CPU and 18 on GPU tensors.
- **Benchmarked kernels:** each was checked against float64 again before it was timed. The largest relative error is 2.8e-04 for the baseline and 2.1e-04 for the optimized settings. The limit is 2.0e-03.

## Optimization

The first kernel was correct but slow. The work since then followed one loop:

1. **Measure.** The first T4 run is kept as the [baseline](docs/results/t4-647a292), commit `647a292`.
2. **Look at the generated code.** A [report](docs/performance) counts registers, spills, on-chip memory and tensor-core instructions for each setting, without a GPU.
3. **Form candidates.** Six settings per head dimension fit a T4 and do not spill registers.
4. **Gate, then time.** Each candidate must match float64 attention. Then it is timed in turn with the baseline, and replaces it only if the gain is above 5% and the middle halves of the timings do not overlap.
5. **Measure again.** The chosen settings are timed next to the original kernel (read from Git history), explicit PyTorch attention and SDPA.

Two kernel options came out of this, both off by default. `chunk` splits `q @ k.T` along the head dimension, so a thread holds fewer values at once. `widen` converts float16 inputs to float32 before the products. Together with tile and warp counts these are the settings that were measured:

| Head dim | Mask | Setting |
|---|---|---|
| 64 | full | `TileSpec(128, 16, num_warps=4, chunk=8, widen=True)` |
| 64 | causal | `TileSpec(128, 16, num_warps=4, chunk=8, widen=True)` |
| 128 | full | `TileSpec(64, 32, num_warps=8, chunk=8, widen=True)` |
| 128 | causal | `TileSpec(32, 32, num_warps=4, chunk=8, widen=True)` |

```python
import torch
from flashattention_lab import flash_attention
from flashattention_lab.common.spec import TileSpec

# Needs an NVIDIA GPU. This setting was measured on a T4 in float16 at head dimension 64.
q = k = v = torch.randn(4, 4, 4096, 64, device="cuda", dtype=torch.float16)
fast = TileSpec(128, 16, num_warps=4, chunk=8, widen=True)
out, lse = flash_attention(q, k, v, variant="fa1", backend="triton", tile=fast)
```

**Use them for** sequences of 2048 and more in float16 on a T4 with Triton 3.8. **Do not use them** for short sequences, where they can be slower, or on newer GPUs, where `widen` would turn tensor cores off. They are not the default for those reasons. On another GPU, run `python -m benchmarks.tune`.

[docs/performance.md](docs/performance.md) goes through each suspected cause of the slowness and says whether the measurements support it.

## Results with Triton 3.8

Median of 30 samples in ms, batch size 4. *Baseline* is this project's first kernel.

| Length | Head dim | Mask | Baseline | Optimized | Speed-up | PyTorch SDPA | Explicit PyTorch | Optimized against SDPA |
|---|---|---|---|---|---|---|---|---|
| 2048 | 64 | full | 14.49 | 9.55 | 1.52x | 1.10 | 4.13 | 8.7x slower |
| 4096 | 64 | full | 59.22 | 34.76 | 1.70x | 4.17 | 17.02 | 8.3x slower |
| 2048 | 64 | causal | 8.51 | 5.86 | 1.45x | 0.70 | 6.89 | 8.4x slower |
| 4096 | 64 | causal | 34.30 | 20.95 | 1.64x | 2.51 | 28.81 | 8.4x slower |
| 2048 | 128 | full | 47.51 | 17.50 | 2.72x | 2.10 | 4.28 | 8.3x slower |
| 4096 | 128 | full | 195.88 | 72.14 | 2.72x | 9.12 | 18.41 | 7.9x slower |
| 2048 | 128 | causal | 26.22 | 9.83 | 2.67x | 1.23 | 7.04 | 8.0x slower |
| 4096 | 128 | causal | 105.35 | 37.23 | 2.83x | 5.11 | 31.32 | 7.3x slower |

![Speed-up of the optimized settings over the baseline kernel, by sequence length, for four combinations of mask and head dimension. Values below 1x are shaded.](docs/results/t4-74d1111/speedup_fp16.png)

With batch size 1 included, the 16 configurations of length 2048 and 4096 give a median of **2.05x**. They fall into two groups: 1.30x to 1.70x at head dimension 64, and 2.39x to 2.83x at head dimension 128.

Memory allocated by one forward call at length 4096, batch 4, full attention:

| Head dim | Explicit PyTorch | PyTorch SDPA | Baseline | Optimized |
|---|---|---|---|---|
| 64 | 1032 MiB | 8.00 MiB | 8.25 MiB | 8.25 MiB |
| 128 | 1040 MiB | 16.00 MiB | 16.25 MiB | 16.25 MiB |

The extra 0.25 MiB is the log-sum-exp, which only the Triton kernels return. Optimizing the kernel added no allocated memory in any configuration.

### Trade-offs

- **Short sequences can get slower.** Six of the 24 configurations up to length 1024 come out below 1x, all at head dimension 64. Four are clear losses. The other two are ties:

  | Length | Batch | Mask | Baseline ms | Optimized ms | Speed-up | Optimized was faster in |
  |---|---|---|---|---|---|---|
  | 128 | 1 | full | 0.153 | 0.193 | 0.79x | 0 of 30 |
  | 128 | 1 | causal | 0.169 | 0.196 | 0.86x | 2 of 30 |
  | 512 | 1 | causal | 0.572 | 0.737 | 0.78x | 0 of 30 |
  | 1024 | 1 | causal | 0.674 | 0.726 | 0.93x | 1 of 30 |
  | 512 | 1 | full | 0.664 | 0.666 | 1.00x | 7 of 30 |
  | 128 | 4 | full | 0.134 | 0.139 | 0.96x | 17 of 30 |

- **The kernel saves memory, not time, against explicit attention.** With optimized settings it is still slower than explicit attention in 33 of 40 configurations. The seven it wins are all causal.
- **The default is the slower setting.** Without `tile=`, the kernel is 6.2 to 22.7 times slower than SDPA from length 1024 on.
- **The maximum depends on the statistic.** 2.83x is a ratio of medians. By means it is 2.63x. The order of the methods matters too: the optimized kernel came directly after SDPA in only 7 of 30 samples, and was slower in those, while the baseline did so in 23. Comparing only samples taken after SDPA, the best configuration drops from 2.83x to 2.06x and the median over all 16 to 1.82x. Without those samples, the median is 2.02x.
- **The settings were chosen on part of the test set:** length 4096 and batch 4, which is 4 of the 16 configurations. They were then timed again.

## Experiment: the same kernel with Triton 3.2

> **This is a diagnostic, not a supported setup.** This project needs Triton 3.8 or later. The experiment covers 8 configurations in one session on one T4, and does not show that this kernel is faster than PyTorch in general.

NVIDIA [rates a T4](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf) at 8.1 TFLOP/s in float32, and at 65 in mixed precision with its tensor cores. Triton 3.3 and later no longer use them on this GPU. Triton 3.2 still did, so the same source was compiled with both. With the same tiles, the baseline kernel ran **7.7 to 9.5 times faster** when Triton 3.2 compiled it. The compiler version, not the algorithm, accounts for most of the distance to SDPA. (This one figure compares two sessions a few minutes apart, between which the PyTorch methods changed by at most 1.43 times.)

Median of 30 samples in ms, float16, batch size 4. Here *optimized* means different tile and warp counts only; `chunk` and `widen` are off.

| Length | Head dim | Mask | Baseline | Optimized | PyTorch SDPA | SDPA time / optimized time |
|---|---|---|---|---|---|---|
| 2048 | 64 | full | 1.87 | 1.14 | 1.56 | 1.37x |
| 4096 | 64 | full | 6.63 | 4.21 | 5.67 | 1.35x |
| 2048 | 64 | causal | 1.02 | 0.74 | 0.84 | 1.13x |
| 4096 | 64 | causal | 3.60 | 2.38 | 2.85 | 1.20x |
| 2048 | 128 | full | 5.69 | 2.47 | 2.81 | 1.14x |
| 4096 | 128 | full | 22.62 | 8.79 | 11.25 | 1.28x |
| 2048 | 128 | causal | 3.23 | 1.53 | 1.60 | 1.05x |
| 4096 | 128 | causal | 12.01 | 5.02 | 5.67 | 1.13x |

![All 30 latency samples of the baseline kernel, the optimized kernel and SDPA for eight configurations, relative to the SDPA median.](docs/results/t4-74d1111-triton3.2/samples_fp16.png)

In the rows of length 2048, the separate group on the right is almost entirely the first 4 to 13 samples of each method. They were 1.7 to 1.9 times slower for all three. The GPU's clock read 585 MHz just before those four configurations and 1590 MHz before the others, so it was probably still speeding up. The medians fall in the faster group.

**What this shows.** Sampled in turn in one session, the optimized kernel had a lower median than SDPA in all 8 configurations, by 1.05x to 1.37x.

**What it does not show:**

- **It is not a general win over SDPA.** SDPA itself ran 1.11 to 1.43 times slower in this session than in the Triton 3.8 session a few minutes earlier. The cause was not recorded. The clock read after sampling was lower in seven of the eight configurations, but in five of the eight SDPA slowed down by more than the clock did. Against those earlier SDPA times the kernel would win only 3 of 8. Neither session settles which is faster at a fixed clock.
- **The kernel was tuned for this test, and SDPA was not.** Its settings were picked in the same session at length 4096 and batch 4, which is 4 of these 8 configurations, and then timed again.
- **SDPA was not at its best on this card.** On a T4 it uses its memory-efficient kernel. Its FlashAttention kernel needs a newer GPU.
- **Correctness was checked less widely.** The benchmark compared every kernel with float64 attention before timing it, but the GPU test suite was not run with Triton 3.2.
- **Other cases were not measured:** batch size 1, shorter sequences, other dtypes and other GPUs.

Raw data: [docs/results/t4-74d1111-triton3.2](docs/results/t4-74d1111-triton3.2).

## Install

Python 3.11 or later and PyTorch 2.14 or later.

```bash
git clone https://github.com/eunsolch/FlashAttention-pytorch.git
cd FlashAttention-pytorch
pip install -e ".[test]"
```

This needs no GPU, Triton, CUDA toolkit or compiler. On Linux with an NVIDIA GPU, PyTorch's CUDA wheels already install the matching Triton; otherwise use `pip install -e ".[triton]"`. Use a full clone, not `--depth 1` or a ZIP: the tests and benchmarks read the baseline kernel from Git history.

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
benchmarks/              runner, tuner, micro benchmark, compile report, figures
tests/                   cpu/  triton_interpreter/  triton_compile/  gpu/
docs/                    design, performance analysis, paper notes, measured results
experimental/            unmaintained notebook export, not part of the package
```

## Reproduce

**On a free GPU:** open the [notebook in Colab](https://colab.research.google.com/github/eunsolch/FlashAttention-pytorch/blob/main/notebooks/flashattention_colab.ipynb), choose *Runtime > Change runtime type > T4 GPU*, then *Runtime > Run all*. It tests the kernels first, then tunes, benchmarks and downloads a zip with every result. To run the measured commit again, follow the [notes beside the data](docs/results/t4-74d1111). Timings, and settings that were nearly tied, can differ.

**Tests:**

```bash
python -m pytest                                              # CPU, and the Apple GPU if there is one
TRITON_INTERPRET=1 python -m pytest tests/triton_interpreter  # Linux, no GPU needed
python -m pytest tests/triton_compile                         # Linux, no GPU needed
python -m pytest tests/gpu                                    # NVIDIA GPU
```

**Benchmarks:**

```bash
python -m benchmarks.tune --out benchmarks/results/tune                    # pick settings on this GPU
python -m benchmarks.run --matrix full --out benchmarks/results/full --tiles benchmarks/results/tune/tiles.json --plots
python -m benchmarks.microbench --out benchmarks/results/micro             # where the time goes
python -m benchmarks.compile_report --out benchmarks/results/compile       # generated code; needs Triton, not a GPU
```

How the runner measures:

- **Same conditions:** all methods get the same tensors under `inference_mode` and are sampled in turn, so a slow change of clock or temperature affects all of them. The order is fixed apart from its starting point, so what one method does to the next one does not average out.
- **Correctness first:** a method that differs from the float64 reference is recorded as incorrect and never timed.
- **Timing:** median and interquartile range of 30 synchronised samples after warm-up. Compilation is timed separately.
- **Memory:** what PyTorch's allocator needed during one call, above what was allocated before it. This is not memory traffic, which is what FlashAttention reduces and which this project does not measure.
- **Record keeping:** commit, GPU, driver, library versions, clocks and temperature are saved. Unsupported, out-of-memory, incorrect and failed configurations stay in the results as rows.

## Limitations

- **One GPU, one session.** The final numbers come from a single Tesla T4. Between the first run and the final run, the same SDPA call differed by up to 1.6 times at length 2048 and more. Speed-ups are therefore quoted within one session, with one declared exception: the effect of the Triton version.
- **Not run:** GPUs with compute capability 8.0 or later (Ampere and newer), and bfloat16. The kernels only compile for them. Triton officially supports 8.0 and later; a T4 is 7.5.
- **Forward only.** The Triton backend has no gradients. Under `backend="auto"`, inputs that need gradients use PyTorch instead.
- **Head dimensions** for Triton: 16, 32, 64, 128 or 256 (up to 128 for the experimental backward kernel).
- **Shapes:** `q`, `k` and `v` must have the same shape. There is no dropout, padding mask or KV cache.
- **PyTorch and C++ versions** show the algorithm. They launch many small operations per tile and are not meant to be fast.
- **FA3 is the algorithm only.** FP8 is simulated in float32, and none of FlashAttention-3's Hopper features are implemented.

**Historical note.** An earlier version of this README mentioned A100 experiments on Colab. No results, logs or settings from them were kept, so they cannot be reproduced and nothing here relies on them.

## References

- T. Dao, D. Y. Fu, S. Ermon, A. Rudra, C. Ré. [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135). 2022.
- T. Dao. [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691). 2023.
- J. Shah, G. Bikshandi, Y. Zhang, V. Thakkar, P. Ramani, T. Dao. [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608). 2024.
- [Official implementation](https://github.com/Dao-AILab/flash-attention) and [Triton](https://github.com/triton-lang/triton).

[docs/paper_notes.md](docs/paper_notes.md) summarises the first paper. Its numbers are the authors', not measurements of this code.

## License

Copyright (c) 2025 Eunsol Choi. The code is under the [MIT License](LICENSE). The paper figures in `assets/` belong to their authors and are not covered by it.
