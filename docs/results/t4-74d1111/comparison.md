| Config | Baseline ms | Optimized ms | Speed-up | SDPA ms | Optimized against SDPA | Explicit ms | Optimized tile |
|---|---|---|---|---|---|---|---|
| n=128 d=64 b=1 h=4 fp16 full | 0.153 | 0.193 | 0.79x | 0.038 | 5.0x slower | 0.116 | 128x16-w4-c8-f32 |
| n=512 d=64 b=1 h=4 fp16 full | 0.664 | 0.666 | 1.00x | 0.098 | 6.8x slower | 0.147 | 128x16-w4-c8-f32 |
| n=1024 d=64 b=1 h=4 fp16 full | 1.353 | 0.970 | 1.39x | 0.127 | 7.7x slower | 0.278 | 128x16-w4-c8-f32 |
| n=2048 d=64 b=1 h=4 fp16 full | 3.989 | 2.818 | 1.42x | 0.374 | 7.5x slower | 1.059 | 128x16-w4-c8-f32 |
| n=4096 d=64 b=1 h=4 fp16 full | 14.943 | 10.632 | 1.41x | 1.193 | 8.9x slower | 4.324 | 128x16-w4-c8-f32 |
| n=128 d=64 b=4 h=4 fp16 full | 0.134 | 0.139 | 0.96x | 0.038 | 3.7x slower | 0.121 | 128x16-w4-c8-f32 |
| n=512 d=64 b=4 h=4 fp16 full | 1.165 | 0.726 | 1.61x | 0.105 | 6.9x slower | 0.283 | 128x16-w4-c8-f32 |
| n=1024 d=64 b=4 h=4 fp16 full | 4.044 | 2.877 | 1.41x | 0.331 | 8.7x slower | 1.061 | 128x16-w4-c8-f32 |
| n=2048 d=64 b=4 h=4 fp16 full | 14.492 | 9.548 | 1.52x | 1.096 | 8.7x slower | 4.134 | 128x16-w4-c8-f32 |
| n=4096 d=64 b=4 h=4 fp16 full | 59.222 | 34.759 | 1.70x | 4.171 | 8.3x slower | 17.023 | 128x16-w4-c8-f32 |
| n=128 d=128 b=1 h=4 fp16 full | 0.195 | 0.182 | 1.07x | 0.038 | 4.8x slower | 0.119 | 64x32-w8-c8-f32 |
| n=512 d=128 b=1 h=4 fp16 full | 1.858 | 0.701 | 2.65x | 0.091 | 7.7x slower | 0.128 | 64x32-w8-c8-f32 |
| n=1024 d=128 b=1 h=4 fp16 full | 3.910 | 1.533 | 2.55x | 0.181 | 8.5x slower | 0.287 | 64x32-w8-c8-f32 |
| n=2048 d=128 b=1 h=4 fp16 full | 12.879 | 5.204 | 2.47x | 0.624 | 8.3x slower | 1.117 | 64x32-w8-c8-f32 |
| n=4096 d=128 b=1 h=4 fp16 full | 46.903 | 18.734 | 2.50x | 2.329 | 8.0x slower | 4.610 | 64x32-w8-c8-f32 |
| n=128 d=128 b=4 h=4 fp16 full | 0.262 | 0.188 | 1.40x | 0.055 | 3.4x slower | 0.163 | 64x32-w8-c8-f32 |
| n=512 d=128 b=4 h=4 fp16 full | 3.599 | 1.636 | 2.20x | 0.184 | 8.9x slower | 0.310 | 64x32-w8-c8-f32 |
| n=1024 d=128 b=4 h=4 fp16 full | 12.306 | 5.059 | 2.43x | 0.588 | 8.6x slower | 1.138 | 64x32-w8-c8-f32 |
| n=2048 d=128 b=4 h=4 fp16 full | 47.509 | 17.497 | 2.72x | 2.097 | 8.3x slower | 4.277 | 64x32-w8-c8-f32 |
| n=4096 d=128 b=4 h=4 fp16 full | 195.881 | 72.140 | 2.72x | 9.119 | 7.9x slower | 18.414 | 64x32-w8-c8-f32 |
| n=128 d=64 b=1 h=4 fp16 causal | 0.169 | 0.196 | 0.86x | 0.043 | 4.5x slower | 0.201 | 128x16-w4-c8-f32 |
| n=512 d=64 b=1 h=4 fp16 causal | 0.572 | 0.737 | 0.78x | 0.105 | 7.0x slower | 0.197 | 128x16-w4-c8-f32 |
| n=1024 d=64 b=1 h=4 fp16 causal | 0.674 | 0.726 | 0.93x | 0.109 | 6.7x slower | 0.461 | 128x16-w4-c8-f32 |
| n=2048 d=64 b=1 h=4 fp16 causal | 2.366 | 1.823 | 1.30x | 0.241 | 7.6x slower | 1.753 | 128x16-w4-c8-f32 |
| n=4096 d=64 b=1 h=4 fp16 causal | 8.584 | 5.910 | 1.45x | 0.779 | 7.6x slower | 7.310 | 128x16-w4-c8-f32 |
| n=128 d=64 b=4 h=4 fp16 causal | 0.128 | 0.126 | 1.02x | 0.037 | 3.4x slower | 0.172 | 128x16-w4-c8-f32 |
| n=512 d=64 b=4 h=4 fp16 causal | 0.671 | 0.529 | 1.27x | 0.071 | 7.5x slower | 0.451 | 128x16-w4-c8-f32 |
| n=1024 d=64 b=4 h=4 fp16 causal | 2.372 | 1.837 | 1.29x | 0.212 | 8.7x slower | 1.697 | 128x16-w4-c8-f32 |
| n=2048 d=64 b=4 h=4 fp16 causal | 8.511 | 5.859 | 1.45x | 0.698 | 8.4x slower | 6.889 | 128x16-w4-c8-f32 |
| n=4096 d=64 b=4 h=4 fp16 causal | 34.297 | 20.951 | 1.64x | 2.505 | 8.4x slower | 28.812 | 128x16-w4-c8-f32 |
| n=128 d=128 b=1 h=4 fp16 causal | 0.237 | 0.210 | 1.13x | 0.057 | 3.7x slower | 0.239 | 32x32-w4-c8-f32 |
| n=512 d=128 b=1 h=4 fp16 causal | 1.176 | 0.539 | 2.18x | 0.085 | 6.3x slower | 0.180 | 32x32-w4-c8-f32 |
| n=1024 d=128 b=1 h=4 fp16 causal | 2.275 | 1.071 | 2.12x | 0.135 | 7.9x slower | 0.468 | 32x32-w4-c8-f32 |
| n=2048 d=128 b=1 h=4 fp16 causal | 6.795 | 2.844 | 2.39x | 0.354 | 8.0x slower | 1.786 | 32x32-w4-c8-f32 |
| n=4096 d=128 b=1 h=4 fp16 causal | 25.741 | 9.980 | 2.58x | 1.209 | 8.3x slower | 7.494 | 32x32-w4-c8-f32 |
| n=128 d=128 b=4 h=4 fp16 causal | 0.181 | 0.141 | 1.28x | 0.044 | 3.2x slower | 0.205 | 32x32-w4-c8-f32 |
| n=512 d=128 b=4 h=4 fp16 causal | 1.868 | 0.771 | 2.42x | 0.115 | 6.7x slower | 0.468 | 32x32-w4-c8-f32 |
| n=1024 d=128 b=4 h=4 fp16 causal | 7.011 | 2.854 | 2.46x | 0.350 | 8.2x slower | 1.743 | 32x32-w4-c8-f32 |
| n=2048 d=128 b=4 h=4 fp16 causal | 26.219 | 9.835 | 2.67x | 1.226 | 8.0x slower | 7.038 | 32x32-w4-c8-f32 |
| n=4096 d=128 b=4 h=4 fp16 causal | 105.350 | 37.233 | 2.83x | 5.110 | 7.3x slower | 31.316 | 32x32-w4-c8-f32 |
| n=128 d=64 b=1 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=512 d=64 b=1 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=1024 d=64 b=1 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=2048 d=64 b=1 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=4096 d=64 b=1 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=128 d=64 b=4 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=512 d=64 b=4 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=1024 d=64 b=4 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=2048 d=64 b=4 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=4096 d=64 b=4 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=128 d=128 b=1 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=512 d=128 b=1 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=1024 d=128 b=1 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=2048 d=128 b=1 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=4096 d=128 b=1 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=128 d=128 b=4 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=512 d=128 b=4 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=1024 d=128 b=4 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=2048 d=128 b=4 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=4096 d=128 b=4 h=4 bf16 full | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=128 d=64 b=1 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=512 d=64 b=1 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=1024 d=64 b=1 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=2048 d=64 b=1 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=4096 d=64 b=1 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=128 d=64 b=4 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=512 d=64 b=4 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=1024 d=64 b=4 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=2048 d=64 b=4 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=4096 d=64 b=4 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=128 d=128 b=1 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=512 d=128 b=1 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=1024 d=128 b=1 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=2048 d=128 b=1 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=4096 d=128 b=1 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=128 d=128 b=4 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=512 d=128 b=4 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=1024 d=128 b=4 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=2048 d=128 b=4 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |
| n=4096 d=128 b=4 h=4 bf16 causal | unsupported | unsupported |  | unsupported |  | unsupported |  |

Median speed-up over the baseline for n >= 2048: 2.05x, from 16 of 16 configurations.
