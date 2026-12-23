Forward kernel, float16, sm_75, compiled by Triton 3.8.0. Per thread and key tile. Properties of the generated code, not timings. Compiled as a launch would, for lengths that are a multiple of 16. The first row for each head dimension is the measured baseline.

| Head dim | Tile | Shared KiB | Registers | Spill stores (bytes) | Spill loads (bytes) | Blocks per SM | Shared B/FMA | Global B/FMA | Tensor-core instructions |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 64x64-w8 | 32 | 255 | 388 | 304 | 1 | 2.02 | 0.0312 | 0 |
| 64 | 64x64-w4 | 32 | 168 | 2108 | 1936 | 2 | 1.5 | 0.0312 | 0 |
| 64 | 64x64-w2 | 32 | 64 | 10816 | 22856 | 2 | 1.25 | 0.0312 | 0 |
| 64 | 64x64-w1 | 32 | 255 | 11880 | 13728 | 2 | 1.12 | 0.0312 | 0 |
| 64 | 128x32-w8 | 48 | 255 | 520 | 368 | 1 | 1.79 | 0.0156 | 0 |
| 64 | 128x16-w4 | 40 | 255 | 832 | 560 | 1 | 1.7 | 0.0156 | 0 |
| 128 | 32x32-w8 | 32 | 202 | 0 | 0 | 1 | 3.08 | 0.0625 | 0 |
| 128 | 32x32-w4 | 32 | 64 | 1484 | 1328 | 2 | 2.28 | 0.0625 | 0 |
| 128 | 32x32-w2 | 32 | 72 | 4800 | 4640 | 2 | 1.67 | 0.0625 | 0 |
| 128 | 64x32-w8 | 48 | 255 | 556 | 408 | 1 | 2.28 | 0.0312 | 0 |
| 128 | 64x32-w4 | 48 | 72 | 4724 | 4620 | 1 | 1.67 | 0.0312 | 0 |
