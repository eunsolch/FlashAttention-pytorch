Forward kernel, float16, sm_75, compiled by Triton 3.8.0. Per thread and key tile. Properties of the generated code, not timings. Compiled as a launch would, for lengths that are a multiple of 16. The first row for each head dimension is the measured baseline.

| Head dim | Tile | Shared KiB | Registers | Spill stores (bytes) | Spill loads (bytes) | Blocks per SM | Shared B/FMA | Global B/FMA | Tensor-core instructions |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 64x64-w8 | 32 | 255 | 388 | 304 | 1 | 2.02 | 0.0312 | 0 |
| 64 | 64x64-w8-f32 | 48 | 112 | 0 | 0 | 1 | 2.02 | 0.0312 | 0 |
| 64 | 64x32-w4-c8-f32 | 16 | 160 | 0 | 0 | 3 | 1.78 | 0.0625 | 0 |
| 64 | 64x16-w4-f32 | 24 | 152 | 0 | 0 | 2 | 2.29 | 0.0312 | 0 |
| 64 | 128x32-w8-c8-f32 | 24 | 158 | 0 | 0 | 1 | 1.78 | 0.0469 | 0 |
| 64 | 128x16-w4-c8-f32 | 12 | 227 | 0 | 0 | 2 | 1.69 | 0.0781 | 0 |
| 64 | 64x16-w2-c8-f32 | 8 | 228 | 0 | 0 | 4 | 1.69 | 0.0938 | 0 |
| 128 | 32x32-w8 | 32 | 202 | 0 | 0 | 1 | 3.08 | 0.0625 | 0 |
| 128 | 32x32-w8-f32 | 48 | 96 | 0 | 0 | 1 | 3.08 | 0.0625 | 0 |
| 128 | 32x32-w4-c8-f32 | 20 | 160 | 0 | 0 | 3 | 2.25 | 0.0938 | 0 |
| 128 | 64x16-w4-c8-f32 | 12 | 229 | 0 | 0 | 2 | 2.19 | 0.0938 | 0 |
| 128 | 64x32-w8-c8-f32 | 24 | 156 | 0 | 0 | 1 | 2.25 | 0.0625 | 0 |
| 128 | 32x16-w4-f32 | 32 | 128 | 0 | 0 | 2 | 2.89 | 0.0625 | 0 |
| 128 | 32x16-w2-c8-f32 | 10 | 231 | 0 | 0 | 4 | 2.19 | 0.125 | 0 |
