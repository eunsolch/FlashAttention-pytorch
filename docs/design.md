# Design notes

## FlashAttention-1 and FlashAttention-2

Both papers compute the same function. In this repository they are one implementation with one flag, `renorm_each_block`, because that is the only algorithmic difference that is implemented.

| | FlashAttention | FlashAttention-2 | Here |
|---|---|---|---|
| Running output | divided by the running sum after every key tile | divided once, after the last | both, selected by the flag |
| Loop order | key tiles outside, query tiles inside | query tiles outside | query tiles outside, for both |
| Saved for backward | row maximum and row sum | row log-sum-exp | row log-sum-exp, for both |
| Parallel over sequence length | no | yes | yes, one work-group per query tile |
| Splitting work between warps | by key | by query | left to the Triton compiler |

The loop order, saved statistics and parallelism rows mean that the FA1 kernel here is FlashAttention's recurrence inside FlashAttention-2's loop structure. A benchmark of FA1 against FA2 in this repository measures the cost of the extra divisions and nothing else. It does not reproduce the speed-up reported in the FlashAttention-2 paper.

One detail matters numerically. The FA1 update is written as `(e*l/l')*o + (p @ v)/l'` rather than `(e*l*o + p @ v)/l'`. They are equal on paper, but in the second form the numerator grows with the sequence length.

## Masking

- **Missing keys.** The last key tile usually extends past the sequence. Loading zeros there is not enough: a zero key scores 0, and `exp(0)` still takes a share of the softmax. Those scores are set to `-inf`.
- **Missing queries.** Rows past the end are loaded as zeros and stay finite. Their results are never stored. Setting them to `-inf` as well would turn them into NaN.
- **Causal tiles.** A tile needs masking when its last key is later than its first query. Testing where the tile's corner sits relative to the diagonal works only when query tiles are no taller than key tiles and line up with them.
- **First tile.** Key 0 is visible to every query, so the running maximum is finite after the first tile. Later tiles that are fully masked then contribute exactly zero.
- **Backward.** Missing keys need the mask there too. When all real scores are very negative, `exp(0 - lse)` overflows, and `inf * 0` puts NaN in the gradient.

Triton has no `break` or `continue`. The causal early exit is therefore part of the loop bound.

## Precision

- Scores, the running statistics and the output accumulate in float32, and the result is rounded to the input dtype. This holds inside `torch.autocast` too.
- In the Triton kernel, unless `widen` is set, 16-bit inputs are multiplied in their own dtype with float32 accumulation, so Triton can use tensor cores where it supports them (compute capability 8.0 and later; not on a T4). For the product with `V` the softmax weights are first rounded to that dtype. The running sum uses the unrounded weights. The PyTorch and C++ versions multiply in float32 throughout.
- For float32 inputs Triton's default is TF32, which keeps 10 fraction bits. The kernels request IEEE products instead.
- Element offsets are 64-bit. In float16, 2^31 elements is only 4 GB.

## Tile sizes

On compute capability 8.0 and later, 16-bit products use tensor cores, and Triton fetches key tiles ahead of time, which needs shared memory for several of them. Triton 3.3 and later lower every other product to multiply-adds on float32 copies of the operands. A thread block can use 64 KB of shared memory on a T4, 163 KB on capability 8.0, and 99 KB on 8.6 and 8.9. The last figure sets the limit for newer GPUs here.

Shared memory reported by the compiler for the forward kernel (Triton 3.8.0, compiled as a launch would):

| Target | dtype | Head dim | 128x128 | 64x64 | 32x32 | Shipped |
|---|---|---|---|---|---|---|
| sm_75 | float16 | 64 | 96 KB, does not fit | 32 KB | 16 KB | 64x64 |
| sm_75 | float32 | 64 | 128 KB, does not fit | 48 KB | 24 KB | 64x64 |
| sm_75 | float16 | 128 | 128 KB, does not fit | 64 KB | 32 KB | 32x32 |
| sm_80 | float16 | 64 | 80 KB | 40 KB | 22 KB | 128x128 |
| sm_80 | float16 | 128 | 160 KB, does not fit | 88 KB | 42 KB | 64x64 |

`tests/triton_compile` compiles every default configuration, for each supported head dimension, dtype and mask, and fails if one no longer fits. The experimental backward kernel needs more memory per tile. It uses smaller tiles and stops at head dimension 128, because 256 does not fit even with 16x16.

These sizes were chosen to fit, not for speed. Faster settings for float16 on a T4 were measured later at head dimensions 64 and 128. They are listed in the [README](../README.md#optimization) and are not the default, because they lose on some short sequences. The sizes for compute capability 8.0 and later have only been compiled.

## What the official kernels have and this does not

**FlashAttention-2:** hand-written CUDA, explicit work partitioning between warps, multi-query attention, variable-length batches, and a tuned backward pass.

**FlashAttention-3:** everything that depends on Hopper hardware.

| Feature | Present? |
|---|---|
| Asynchronous copies with the Tensor Memory Accelerator (TMA) | no |
| Asynchronous matrix products (WGMMA) | no |
| Producer and consumer warp specialisation | no |
| Pipelining of the softmax with the next product | no |
| Native FP8 matrix products | no |
| Random-sign Hadamard rotation and block scaling before quantisation | simulated, in PyTorch |

The FA3 Triton backend is the FA2 kernel under another name, kept so that the three APIs match. The FP8 simulation rounds `q`, `k` and `v` to E4M3 with one scale per tile and then computes in float32. It shows the size of the rounding error. It is not faster and saves no memory. The rotation needs a head dimension that is a power of two; for others it is skipped and only the block scaling applies.

## Backends

| Name | What it is |
|---|---|
| `triton` | One fused GPU kernel per call, compiled by Triton |
| `triton-interpreter` | The same source run on the CPU by Triton, for tests |
| `aten` | C++ that loops over tiles and calls ATen operations; no CUDA code |
| `torch` | The same loop in Python |
