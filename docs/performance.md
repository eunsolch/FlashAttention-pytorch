# Performance analysis

The first GPU run verified the Triton FlashAttention-1 kernel and showed that it is slow: 10 to 16 times slower than PyTorch SDPA at sequence length 4096 on a Tesla T4. This page lists what could explain that, what does not, and what has been changed. Which cause costs how much time has not been measured yet.

It separates three kinds of evidence:

- **Measured:** timed on the T4. Raw data is in [results/t4-647a292](results/t4-647a292).
- **Generated code:** counted in the PTX and `ptxas` output for a T4, compiled as a launch would compile it, without running it. The tables are the [candidates](performance/compile_sm75_triton3.8.0_candidates.md), the [rejected settings](performance/compile_sm75_triton3.8.0_rejected.md) and the [same kernel with Triton 3.2](performance/compile_sm75_triton3.2.0_baseline.md).
- **Estimated:** arithmetic from tile sizes and data-sheet figures.

## The gap

Throughput of the two matrix products, float16, sequence length 4096, batch 4, 4 heads, full attention (measured):

| | Head dim 64 | Head dim 128 |
|---|---|---|
| PyTorch SDPA (memory-efficient kernel) | 12.6 TFLOP/s | 12.5 TFLOP/s |
| Explicit PyTorch | 3.7 TFLOP/s | 6.6 TFLOP/s |
| Triton FA1 | 1.28 TFLOP/s | 0.76 TFLOP/s |

NVIDIA rates the T4 at [8.1 TFLOP/s in float32 and 65 with tensor cores](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf). SDPA exceeds the float32 rate, so it does not do its products in float32. The Triton kernel reaches 16% and 9% of that rate. **The GPU is not the limit.**

## Likely causes

### 1. The compiler does not use the T4's tensor cores

Triton 3.8 [stops at compute capability below 8.0](https://github.com/triton-lang/triton/blob/v3.8.0/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp) and falls back to ordinary multiply-adds. Triton 3.2 did not. Compiling the same kernel source for the same T4 target, head dimension 64 with the baseline tile, gives (generated code):

| Compiler | Tensor-core instructions | Registers | Spill stores and loads | Blocks per SM |
|---|---|---|---|---|
| Triton 3.8.0 | 0 | 255 | 388 and 304 bytes | 1 |
| Triton 3.2.0 | 128 | 128 | none | 2 |

This is a limit of the software, not of the hardware or the kernel. How much time it costs is not known yet. The notebook runs the kernel with both compilers to find out.

### 2. One block fills a whole SM

The baseline uses 256 threads per block. With 255 registers per thread at head dimension 64, and 202 at 128, one block takes most of an SM's register file and a second does not fit. While that block waits for memory, the SM has nothing else to run (generated code; the cost in time is not measured).

At head dimension 64 the kernel also spills registers. At 128 it does not, so spills cannot explain the larger gap there.

Fewer warps per block lower the shared-memory traffic, but on their own they bring heavy spilling: up to 10.8 KB of stores and 22.9 KB of loads per thread.

### 3. float16 inputs are widened before shared memory

On the same path Triton converts float16 operands to float32 *before* it writes them to shared memory. That doubles the space and the traffic. The pass that would move the conversion [applies only to loops that contain a tensor-core product](https://github.com/triton-lang/triton/blob/v3.8.0/lib/Dialect/TritonGPU/Transforms/RemoveLayoutConversions.cpp). No clean way was found to avoid this from the kernel source.

### 4. Small tiles read the keys and values too often

Every query tile reads all keys and values once. With 32-row tiles at head dimension 128 that is 4.3 GB per call at the largest size, or at least 13 ms at [320 GB/s](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-product-brief.pdf). SDPA finishes the whole call in 11 ms (estimated against measured).

## What is not a cause

- **FlashAttention-1's extra divisions.** FA1 and FA2 differ by less than 2% at length 4096 (measured).
- **Causal masking.** Causal attention takes 0.51 to 0.56 of the time of full attention at length 4096. Skipping future tiles works (measured).
- **Extra arithmetic.** The loop contains exactly the multiply-adds that the two products need (generated code).

Launch overhead matters only for short sequences: at length 128 the kernel takes 0.12 to 0.25 ms and SDPA 0.03 to 0.05 (measured). The Python layer of this package accounts for about 0.013 ms on a laptop CPU. The rest is not explained yet; the notebook measures it.

## What was changed

Two kernel options, set through `TileSpec`:

- **`widen`** passes float32 operands to both products explicitly. For `q @ k.T` the arithmetic does not change, since Triton widens anyway. The softmax weights are no longer rounded to float16 before the product with `V`, so outputs differ in the last bits and are slightly more accurate. The generated code needs about half the registers and does not spill. Shared memory for the same tile rises from 32 to 48 KB.
- **`chunk`** splits `q @ k.T` along the head dimension. Fewer values are alive at once, so a block needs less shared memory and can have fewer warps without spilling, and several blocks share an SM. The price is that queries are read again for every key tile.

For head dimension 64 (generated code):

| Setting | Registers | Spill stores and loads | Blocks per SM | Shared-memory bytes per multiply-add | Global-memory bytes per multiply-add |
|---|---|---|---|---|---|
| Baseline, 64x64, 8 warps | 255 | 388 and 304 bytes | 1 | 2.02 | 0.031 |
| Same tile, `widen` | 112 | none | 1 | 2.02 | 0.031 |
| 64x32, 4 warps, `widen`, `chunk` 8 | 160 | none | 3 | 1.78 | 0.063 |

**These numbers describe the code. They do not show that it is faster.** Six candidates per head dimension go to the GPU, where a tuner checks each one against exact attention and times it next to the baseline. The defaults stay as they were until then. A test confirms that with both options off, the compiler still produces, instruction for instruction, the code that was verified on the T4.

Two ideas were dropped. Tall tiles on their own were expected to help, because they read the keys less often, but a 128-row tile keeps so much of `q` in shared memory that only one block fits, and it spills. Fewer warps on their own cause the spills described above.

## What the next run measures

1. The product and the memory reads separately, for every candidate.
2. The baseline, the optimized kernel, explicit attention and SDPA, sampled in turn on one GPU. In the first run the methods were timed one after another.
3. The same kernel compiled by Triton 3.2, to separate the compiler's share of the gap from the kernel's.

Requirements that do not move: the numerical tolerances, and no more than 1 MiB of memory above the baseline.
