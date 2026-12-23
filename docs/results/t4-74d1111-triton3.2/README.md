# Tesla T4, commit 74d1111, diagnostic with Triton 3.2.0

**An experiment, not a supported setup.** This project needs Triton 3.8 or later. Triton 3.2 was the last release to use the tensor cores of a T4, so the same source was compiled with it to see how much of the slowness is the compiler's.

It ran at the end of the [main run](../t4-74d1111), on the same GPU, in a separate process: 8 configurations (length 2048 and 4096, head dimension 64 and 128, full and causal, batch 4, 4 heads, float16), 4 methods each, 30 samples per row.

## What may be concluded

- With the same tiles, the baseline kernel ran 7.7 to 9.5 times faster than in the main run a few minutes earlier.
- In this session, the optimized kernel had a lower median than SDPA in all 8 configurations, by 1.05x to 1.37x.

## What may not be concluded

- **That the kernel is faster than SDPA in general.** SDPA ran 1.11 to 1.43 times slower here than in the main run. Against those earlier times, the kernel would be faster in only 3 of 8. The GPU's clock was lower after sampling here (1065 to 1275 MHz) than in seven of the eight matching configurations of the main run (1350 to 1575 MHz). That is consistent with the card reaching its power limit, but the reason was not recorded.
- **That tensor cores alone explain the difference.** The compilers also differ in registers, spills and shared memory.
- **Anything about other cases:** batch size 1, shorter sequences, other dtypes, other GPUs, or SDPA's FlashAttention kernel, which a T4 cannot run.

The GPU test suite was not run with Triton 3.2. The benchmark compared each kernel with float64 attention before timing it. The largest relative error was 2.8e-04.

## Files

`results.jsonl` holds every sample. `results.csv`, `summary.md`, `comparison.md`, `env.json` and `tiles.json` have the same meaning as in the main run. `samples_fp16.png` was drawn later from `results.jsonl` with `python -m benchmarks.plotting`. "Optimized" means other tile and warp counts here; `chunk` and `widen` are off, because `widen` would turn tensor cores off.

The files come unchanged from the archive described in the main run.
