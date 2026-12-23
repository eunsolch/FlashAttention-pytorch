# Performance analysis

The Triton FlashAttention-1 kernel was correct from its first GPU run, and slow. This page lists what was suspected, what was changed, and what a second run on a Tesla T4 showed. Several suspicions did not hold up.

It separates three kinds of evidence:

- **Measured:** timed on the T4. Unless stated otherwise, from [results/t4-74d1111](results/t4-74d1111) with Triton 3.8.0. The first run is in [results/t4-647a292](results/t4-647a292) and the Triton 3.2 diagnostic in [results/t4-74d1111-triton3.2](results/t4-74d1111-triton3.2).
- **Generated code:** counted in the PTX and `ptxas` output for a T4, compiled as a launch would compile it, without running it. The tables are the [candidates](performance/compile_sm75_triton3.8.0_candidates.md), the [rejected settings](performance/compile_sm75_triton3.8.0_rejected.md) and the [baseline with Triton 3.2](performance/compile_sm75_triton3.2.0_baseline.md).
- **Estimated:** arithmetic from other numbers.

## Summary

| Suspected cause | Verdict | Main evidence |
|---|---|---|
| The compiler does not use the T4's tensor cores | **Likely the main cause.** The compiler version is the largest factor measured | The same kernel and tiles run 7.7 to 9.5 times faster when Triton 3.2 compiles them, across two sessions. Registers, spills and shared memory change too |
| Too many values held in registers at once (`chunk` and fewer warps) | **The change helps; the reason is not isolated** | 1.6x at head dimension 64, on one tile only; 2.2x to 2.6x at 128 |
| Register spills | **Minor** | Removing them gains 1.08x to 1.10x at head dimension 64. There are none at 128 |
| One block of threads fills a whole processor (SM) | **Not needed for the gain at 128, open at 64** | The fastest setting at 128 (full mask) still fits only one block |
| Small tiles read keys and values too often | **Did not limit the baseline** | Those reads take about 2% of its time at 64 and 6% at 128 |
| float16 is widened before shared memory | **Open** | No setting isolates it |
| FlashAttention-1's extra divisions | **Not a cause of the gap** | At length 4096, FA1 and FA2 differed by less than 2% in the first run. Methods were not sampled in turn there and identical SDPA calls drifted by up to 7%, so this rules out a large effect only |

## The gap

Rate of the two matrix products at length 4096, batch 4, full attention (measured):

| | Head dim 64 | Head dim 128 |
|---|---|---|
| PyTorch SDPA (memory-efficient kernel) | 16.5 TFLOP/s | 15.1 TFLOP/s |
| Explicit PyTorch | 4.0 TFLOP/s | 7.5 TFLOP/s |
| Triton FA1, baseline | 1.2 TFLOP/s | 0.7 TFLOP/s |
| Triton FA1, optimized | 2.0 TFLOP/s | 1.9 TFLOP/s |

NVIDIA rates the T4 at [8.1 TFLOP/s in float32 and 65 with tensor cores](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet.pdf). SDPA runs far above the float32 rate, so the GPU is not the limit.

## 1. The compiler version

Triton 3.8 [stops at compute capability below 8.0](https://github.com/triton-lang/triton/blob/v3.8.0/lib/Dialect/TritonGPU/Transforms/AccelerateMatmul.cpp) and falls back to ordinary multiply-adds. Triton 3.2 did not. For the baseline kernel at head dimension 64 (generated code):

| Compiler | Tensor-core instructions | Registers | Spill stores and loads | Blocks per SM |
|---|---|---|---|---|
| Triton 3.8.0 | 0 | 255 | 388 and 304 bytes | 1 |
| Triton 3.2.0 | 128 | 128 | none | 2 |

The same source with the same tiles took 59.2 ms with Triton 3.8 and 6.6 ms with 3.2 at head dimension 64, and 195.9 and 22.6 ms at 128 (measured, length 4096, batch 4, full mask). Over the eight shared configurations the factor is 7.7 to 9.5.

Two cautions:

- **It is the compiler version that was swapped, not tensor cores alone.** Registers, spills and shared memory change with it. Tensor cores are the likely main reason, because they are the largest difference in the generated code.
- **The two compilers ran in separate sessions**, a few minutes apart. SDPA was 1.11 to 1.43 times slower in the second one. That is far less than the factor above, and it works against Triton 3.2.

With Triton 3.2, the baseline is 1.2 to 1.3 times slower than SDPA at head dimension 64 and 2.0 to 2.1 times at 128. That remaining gap is the kernel's own.

## 2. The settings

Two kernel options were added, set through `TileSpec` and off by default. A test confirms that with both off, the compiler still produces, instruction for instruction, the code that was verified first.

- **`widen`** passes float32 operands to both products. For `q @ k.T` the arithmetic does not change, since this compiler widens anyway. The softmax weights are no longer rounded to float16 before the product with `V`, so results are slightly more accurate. The code needs about half the registers and does not spill. Shared memory for the same tile rises from 32 to 48 KB.
- **`chunk`** splits `q @ k.T` along the head dimension, so fewer values are alive at once and a block can have fewer warps without spilling. The price is that queries are read again for every key tile.

Median of 20 samples in turn at length 4096, batch 4 (measured by the tuner). `w` is the number of warps, `c8` is `chunk=8`, `f32` is `widen`. Blocks per SM come from the generated code.

| Head dim | Setting | Blocks per SM | Full, ms | Speed-up | Causal, ms | Speed-up |
|---|---|---|---|---|---|---|
| 64 | baseline 64x64-w8 | 1 | 56.12 | | 28.74 | |
| 64 | 64x64-w8-f32 | 1 | 51.10 | 1.10x | 26.69 | 1.08x |
| 64 | 64x32-w4-c8-f32 | 3 | 50.10 | 1.12x | 26.11 | 1.10x |
| 64 | 64x16-w4-f32 | 2 | 55.60 | 1.01x | 28.29 | 1.02x |
| 64 | 128x32-w8-c8-f32 | 1 | 50.90 | 1.10x | 27.04 | 1.06x |
| 64 | 128x16-w4-c8-f32 | 2 | 32.88 | 1.71x | 17.42 | 1.65x |
| 64 | 64x16-w2-c8-f32 | 4 | 34.28 | 1.64x | 17.48 | 1.64x |
| 128 | baseline 32x32-w8 | 1 | 189.31 | | 98.64 | |
| 128 | 32x32-w8-f32 | 1 | 182.35 | 1.04x | 93.16 | 1.06x |
| 128 | 32x32-w4-c8-f32 | 3 | 73.60 | 2.57x | 36.26 | 2.72x |
| 128 | 64x16-w4-c8-f32 | 2 | 78.81 | 2.40x | 42.79 | 2.31x |
| 128 | 64x32-w8-c8-f32 | 1 | 73.02 | 2.59x | 39.79 | 2.48x |
| 128 | 32x16-w4-f32 | 2 | 184.08 | 1.03x | 95.43 | 1.03x |
| 128 | 32x16-w2-c8-f32 | 4 | 82.02 | 2.31x | 40.25 | 2.45x |

What follows from this table:

- **`widen` alone gains little:** 1.08x to 1.10x at head dimension 64, where it also removes all spills, and 1.04x to 1.06x at 128. So spills were a minor cost.
- **`chunk` with half the warps gives most of the gain at 128, and at 64 only with 16-key tiles.** On the same tile it gives 2.2x to 2.6x at head dimension 128 (32x32 and 32x16) and 1.6x at 64 (64x16). `chunk` and the warp count were always changed together on the same tile, so neither can be credited alone.
- **At head dimension 64, two other settings with `chunk` gain little:** 64x32-w4-c8-f32 and 128x32-w8-c8-f32 gain 1.06x to 1.12x, about the same as `widen` alone. Those tiles were not timed without `chunk`, so the reason is open.
- **Blocks per SM do not explain the result at 128.** The fastest setting for full attention fits one block, like the baseline, and settings with two blocks and no `chunk` gain 1.03x. This was the leading suspicion before the run.
- **Some choices are ties.** At head dimension 128, 73.02 against 73.60 ms is not a meaningful difference, and nor is 17.42 against 17.48 ms at 64.

The micro benchmark points the same way: `q @ k.T` on its own speeds up by 1.4x at head dimension 64 and 2.5x to 2.8x at 128 with the chosen settings.

## 3. Reading keys and values

Every query tile reads all keys and values once. Before the run this was estimated to cost at least 13 ms per call at head dimension 128. Timed on their own, the reads for `q @ k.T` take 0.69 ms at head dimension 64 and 5.5 ms at 128. Doubled to include the values, that is about 2% and 6% of the baseline's time (estimated from measured parts). The bytes requested arrived faster than the GPU's [320 GB/s](https://nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-product-brief.pdf), so some of them probably came from its cache.

For the optimized settings the share is larger, about a fifth, because `chunk` reads the queries repeatedly and everything else is faster.

With Triton 3.2 the picture changes at head dimension 128. There, going from 32 to 128 query rows per tile cuts those reads to a quarter and the time from 21.4 to 8.3 ms. That is consistent with reads becoming important once the arithmetic is fast. Other things change with the tile too, so it is not proof.

## 4. Short sequences

At head dimension 64 and batch size 1, the optimized settings lose up to 29% at lengths up to 1024, which is at most 0.17 ms. This is consistent with their taller tile: 128 rows instead of 64 means half as many blocks, and at these sizes there are fewer blocks than the T4 has processors (40). No other setting was timed at short lengths, so this is an explanation, not a finding.

Launch overhead is a separate matter. Attention over 16 tokens takes 0.21 ms through this package and 0.05 ms with SDPA. The baseline package takes 0.20 ms, so the new code path did not make launching slower. The optimized settings were not part of that measurement. Where the 0.15 ms go was not broken down.

## 5. What is not a cause

- **Causal masking.** At length 4096, causal attention takes 0.54 to 0.58 of the time of full attention for the baseline. Skipping future tiles works (measured).
- **Extra arithmetic.** The loop contains only 1% to 4% more multiply-adds than the two products need (generated code).

## Limits of these measurements

- **One GPU, one session per compiler.** Clocks were read before and after each configuration, not during it. Power limits were not recorded.
- **The order of methods is fixed.** The starting method rotates, but the cycle stays the same, so each one mostly follows the same neighbour. At length 4096 and batch 4, the optimized kernel took 1.05 to 1.37 times longer in the 7 of 30 samples directly after SDPA. Medians hide this, because the baseline followed SDPA in 23 of 30 samples and the optimized kernel in only 7. Comparing only samples that did not follow SDPA, the median speed-up over the 16 long configurations is 2.02x instead of 2.05x. Comparing only samples that did, it is 1.82x, and the best configuration falls from 2.83x to 2.06x.
- **The micro benchmark times separate kernels.** The product is measured at length 2048 and batch 1, the reads at length 4096 and batch 4, so they cannot be subtracted from each other or from the full kernel. Its first few samples ran at a lower clock.
- **There are no hardware counters,** so stalls, real occupancy and shared-memory traffic are unknown.
- **The Triton 3.2 candidates** have no compile report beyond a test that they fit a T4 and use tensor cores.

## What was dropped

On the multiply-add path, tall tiles with neither option keep so much of `q` in shared memory that only one block fits, and they spill. Fewer warps with neither option spill up to 11.9 KB of stores and 22.9 KB of loads per thread (generated code). None of these settings was timed with Triton 3.8.

The work stops here. On a T4 with a supported Triton version, better settings are unlikely to close a gap of 7 to 9 times. That would take a compiler that uses this GPU's tensor cores, or a newer GPU, where Triton already does. Neither has been measured with a supported version.
