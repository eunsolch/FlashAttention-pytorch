| Config | Baseline ms | Optimized ms | Speed-up | SDPA ms | Optimized against SDPA | Explicit ms | Optimized tile |
|---|---|---|---|---|---|---|---|
| n=2048 d=64 b=4 h=4 fp16 full | 1.874 | 1.139 | 1.65x | 1.563 | 1.4x faster | 4.165 | 64x64-w4 |
| n=4096 d=64 b=4 h=4 fp16 full | 6.630 | 4.206 | 1.58x | 5.670 | 1.3x faster | 19.247 | 64x64-w4 |
| n=2048 d=128 b=4 h=4 fp16 full | 5.690 | 2.475 | 2.30x | 2.812 | 1.1x faster | 4.391 | 128x32-w8 |
| n=4096 d=128 b=4 h=4 fp16 full | 22.616 | 8.787 | 2.57x | 11.247 | 1.3x faster | 20.508 | 128x32-w8 |
| n=2048 d=64 b=4 h=4 fp16 causal | 1.018 | 0.741 | 1.37x | 0.836 | 1.1x faster | 6.969 | 128x64-w4 |
| n=4096 d=64 b=4 h=4 fp16 causal | 3.604 | 2.380 | 1.51x | 2.846 | 1.2x faster | 30.609 | 128x64-w4 |
| n=2048 d=128 b=4 h=4 fp16 causal | 3.231 | 1.532 | 2.11x | 1.601 | 1.0x faster | 7.209 | 128x32-w8 |
| n=4096 d=128 b=4 h=4 fp16 causal | 12.015 | 5.015 | 2.40x | 5.669 | 1.1x faster | 32.662 | 128x32-w8 |

Median speed-up over the baseline for n >= 2048: 1.88x, from 8 of 8 configurations.
