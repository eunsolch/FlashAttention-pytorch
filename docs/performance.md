# Performance analysis

The first GPU run verified the Triton FlashAttention-1 kernel and showed that it is slow: 10 to 16 times slower than PyTorch SDPA at sequence length 4096 on a Tesla T4. This page explains where the time goes, what is not the cause, and what has been changed.

It separates three kinds of evidence:

- **Measured:** timed on the T4. Raw data is in [results/t4-647a292](results/t4-647a292).
- **Generated code:** counted in the PTX and `ptxas` output for a T4, without running it. The table is [performance/compile_sm75_triton3.8.0.md](performance/compile_sm75_triton3.8.0.md).
- **Estimated:** arithmetic from tile sizes and data-sheet figures.

## The gap

Throughput of the two matrix products, float16, sequence length 4096, batch 4, 4 heads, full attention (measured):

| | Head dim 64 | Head dim 128 |
|---|---|---|
| PyTorch SDPA (memory-efficient kernel) | 12.7 TFLOP/s | 12.5 TFLOP/s |
| Explicit PyTorch | 3.7 TFLOP/s | 6.6 TFLOP/s |
| Triton FA1 | 1.28 TFLOP/s | 0.76 TFLOP/s |

NVIDIA rates the T4 at [8.1 TFLOP/s in float32 and 65 with tensor cores](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf). SDPA exceeds the float32 rate, so it does not do its products in float32. The Triton kernel reaches 16% and 9% of that rate. **The GPU is not the limit.**

## Causes

### 1. The compiler does not use the T4's tensor cores

Triton 3.8 [stops at compute capability below 8.0](https://github.com/triton-lang/triton/blob/v3.8.0/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp) and falls back to ordinary multiply-adds. Triton 3.2 did not. Compiling the same kernel source for the same T4 target gives (generated code):

| Compiler | Tile | Tensor-core instructions | Spilled registers |
|---|---|---|---|
| Triton 3.8.0 | 64x64, 8 warps | 0 | 984 bytes |
| Triton 3.2.0 | 64x64, 8 warps | 128 | 0 |

This is a limit of the software, not of the hardware or the kernel. How much time it costs is not known yet. The notebook runs the kernel with both compilers to find out.

### 2. Registers spill, and one block fills a whole SM

On the multiply-add path each thread loads the entire inner dimension of its rows and columns before it multiplies anything. The baseline uses all 255 registers and spills. With 256 threads per block, it also fills the register file of an SM, so only one block runs there at a time. When that block waits for memory, nothing else can run (generated code).

Fewer warps per block lower the memory traffic, as expected, but on their own they make the spills far worse: up to 85 KB per thread.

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

- **`widen`** passes float32 operands to the products explicitly. The arithmetic is the same, since Triton widens anyway, but the generated code no longer spills, even with the baseline tile.
- **`chunk`** splits `q @ k.T` along the head dimension. Fewer values are alive at once, so a block needs fewer registers and less shared memory, and several blocks share an SM. The price is that queries are read again for every key tile.

For head dimension 64 (generated code):

| Setting | Registers | Spilled bytes | Blocks per SM | Shared-memory bytes per multiply-add | Global-memory bytes per multiply-add |
|---|---|---|---|---|---|
| Baseline, 64x64, 8 warps | 255 | 984 | 1 | 2.02 | 0.031 |
| Same tile, `widen` | 128 | 0 | 1 | 2.02 | 0.031 |
| 64x32, 4 warps, `widen`, `chunk` 8 | 168 | 0 | 3 | 1.78 | 0.063 |

**These numbers explain the code. They do not show that it is faster.** Six candidates per head dimension go to the GPU, where a tuner checks each one against exact attention and times it next to the baseline. The defaults stay as they were until then. A test confirms that with both options off, the compiler still produces, instruction for instruction, the code that was verified on the T4.

Two ideas were dropped. Tall tiles alone were expected to help, but a 128-row tile keeps so much of `q` in shared memory that only one block fits. Fewer warps alone cause the spills described above.

## What the next run measures

1. The product and the memory reads separately, for every candidate.
2. The baseline, the optimized kernel, explicit attention and SDPA, sampled in turn on one GPU.
3. The same kernel compiled by Triton 3.2, to separate the compiler's share of the gap from the kernel's.

Requirements that do not move: the numerical tolerances, and no more than 1 MiB of memory above the baseline.
