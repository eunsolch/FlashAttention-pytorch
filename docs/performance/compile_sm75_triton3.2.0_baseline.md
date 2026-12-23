Forward kernel, float16, sm_75, compiled by Triton 3.2.0. Per thread and key tile. Properties of the generated code, not timings. Compiled as a launch would, for lengths that are a multiple of 16. The first row for each head dimension is the measured baseline.

| Head dim | Tile | Shared KiB | Registers | Spill stores (bytes) | Spill loads (bytes) | Blocks per SM | Shared B/FMA | Global B/FMA | Tensor-core instructions |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 64x64-w8 | 24 | 128 | 0 | 0 | 2 | n/a | 0.0312 | 128 |
| 128 | 32x32-w8 | 24 | 118 | 0 | 0 | 2 | n/a | 0.0625 | 48 |
