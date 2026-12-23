Rows: 160 ok, 160 unsupported

| Method | Ran as | Config | Status | Median ms | IQR ms | Extra memory MiB | Max abs error | Relative error |
|---|---|---|---|---|---|---|---|---|
| Explicit PyTorch | matmul+softmax+matmul | n=128 d=64 b=1 h=4 fp16 full | ok | 0.116 | 0.114 to 0.121 | 0.3 | 8.7e-04 | 5.3e-04 |
| PyTorch SDPA | mem_efficient | n=128 d=64 b=1 h=4 fp16 full | ok | 0.038 | 0.038 to 0.040 | 0.1 | 2.5e-04 | 2.7e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=128 d=64 b=1 h=4 fp16 full | ok | 0.153 | 0.148 to 0.159 | 0.1 | 2.5e-04 | 2.7e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=128 d=64 b=1 h=4 fp16 full | ok | 0.193 | 0.191 to 0.197 | 0.1 | 2.4e-04 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=512 d=64 b=1 h=4 fp16 full | ok | 0.147 | 0.141 to 0.161 | 4.2 | 5.0e-04 | 5.2e-04 |
| PyTorch SDPA | mem_efficient | n=512 d=64 b=1 h=4 fp16 full | ok | 0.098 | 0.073 to 0.099 | 0.3 | 1.5e-04 | 2.7e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=512 d=64 b=1 h=4 fp16 full | ok | 0.664 | 0.485 to 0.668 | 0.3 | 1.5e-04 | 2.7e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=512 d=64 b=1 h=4 fp16 full | ok | 0.666 | 0.489 to 0.671 | 0.3 | 1.2e-04 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=1024 d=64 b=1 h=4 fp16 full | ok | 0.278 | 0.277 to 0.289 | 16.5 | 6.9e-04 | 5.6e-04 |
| PyTorch SDPA | mem_efficient | n=1024 d=64 b=1 h=4 fp16 full | ok | 0.127 | 0.125 to 0.155 | 0.5 | 1.2e-04 | 2.8e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=1024 d=64 b=1 h=4 fp16 full | ok | 1.353 | 1.345 to 1.590 | 0.5 | 1.2e-04 | 2.8e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=1024 d=64 b=1 h=4 fp16 full | ok | 0.970 | 0.960 to 1.178 | 0.5 | 1.2e-04 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=64 b=1 h=4 fp16 full | ok | 1.059 | 1.055 to 1.066 | 65.0 | 5.7e-04 | 5.7e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=64 b=1 h=4 fp16 full | ok | 0.374 | 0.371 to 0.376 | 1.0 | 7.9e-05 | 2.8e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=2048 d=64 b=1 h=4 fp16 full | ok | 3.989 | 3.947 to 4.072 | 1.0 | 7.9e-05 | 2.8e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=2048 d=64 b=1 h=4 fp16 full | ok | 2.818 | 2.791 to 2.831 | 1.0 | 7.9e-05 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=64 b=1 h=4 fp16 full | ok | 4.324 | 4.302 to 4.349 | 258.0 | 2.1e-04 | 5.6e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=64 b=1 h=4 fp16 full | ok | 1.193 | 1.167 to 1.211 | 2.0 | 6.8e-05 | 2.8e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=4096 d=64 b=1 h=4 fp16 full | ok | 14.943 | 14.662 to 15.086 | 2.1 | 6.8e-05 | 2.8e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=4096 d=64 b=1 h=4 fp16 full | ok | 10.632 | 10.508 to 10.710 | 2.1 | 5.7e-05 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=128 d=64 b=4 h=4 fp16 full | ok | 0.121 | 0.117 to 0.127 | 1.2 | 9.3e-04 | 5.0e-04 |
| PyTorch SDPA | mem_efficient | n=128 d=64 b=4 h=4 fp16 full | ok | 0.038 | 0.037 to 0.039 | 0.3 | 3.0e-04 | 2.7e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=128 d=64 b=4 h=4 fp16 full | ok | 0.134 | 0.130 to 0.147 | 0.3 | 3.0e-04 | 2.7e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=128 d=64 b=4 h=4 fp16 full | ok | 0.139 | 0.130 to 0.145 | 0.3 | 2.4e-04 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=512 d=64 b=4 h=4 fp16 full | ok | 0.283 | 0.282 to 0.284 | 17.0 | 7.0e-04 | 5.5e-04 |
| PyTorch SDPA | mem_efficient | n=512 d=64 b=4 h=4 fp16 full | ok | 0.105 | 0.105 to 0.106 | 1.0 | 2.3e-04 | 2.7e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=512 d=64 b=4 h=4 fp16 full | ok | 1.165 | 1.136 to 1.180 | 1.0 | 2.3e-04 | 2.7e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=512 d=64 b=4 h=4 fp16 full | ok | 0.726 | 0.718 to 0.739 | 1.0 | 2.3e-04 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=1024 d=64 b=4 h=4 fp16 full | ok | 1.061 | 1.060 to 1.065 | 66.0 | 4.7e-04 | 5.5e-04 |
| PyTorch SDPA | mem_efficient | n=1024 d=64 b=4 h=4 fp16 full | ok | 0.331 | 0.326 to 0.334 | 2.0 | 1.3e-04 | 2.8e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=1024 d=64 b=4 h=4 fp16 full | ok | 4.044 | 4.008 to 4.093 | 2.1 | 1.3e-04 | 2.8e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=1024 d=64 b=4 h=4 fp16 full | ok | 2.877 | 2.844 to 2.913 | 2.1 | 1.2e-04 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=64 b=4 h=4 fp16 full | ok | 4.134 | 4.117 to 4.178 | 260.0 | 4.3e-04 | 5.6e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=64 b=4 h=4 fp16 full | ok | 1.096 | 1.076 to 1.104 | 4.0 | 8.2e-05 | 2.8e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=2048 d=64 b=4 h=4 fp16 full | ok | 14.492 | 14.289 to 14.903 | 4.1 | 8.2e-05 | 2.8e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=2048 d=64 b=4 h=4 fp16 full | ok | 9.548 | 9.392 to 9.696 | 4.1 | 6.1e-05 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=64 b=4 h=4 fp16 full | ok | 17.023 | 16.871 to 17.156 | 1032.0 | 2.5e-04 | 5.6e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=64 b=4 h=4 fp16 full | ok | 4.171 | 4.064 to 4.304 | 8.0 | 6.6e-05 | 2.8e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=4096 d=64 b=4 h=4 fp16 full | ok | 59.222 | 56.757 to 61.074 | 8.2 | 6.6e-05 | 2.8e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=4096 d=64 b=4 h=4 fp16 full | ok | 34.759 | 34.554 to 35.142 | 8.2 | 6.0e-05 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=128 d=128 b=1 h=4 fp16 full | ok | 0.119 | 0.116 to 0.125 | 0.4 | 1.0e-03 | 6.6e-04 |
| PyTorch SDPA | mem_efficient | n=128 d=128 b=1 h=4 fp16 full | ok | 0.038 | 0.037 to 0.040 | 0.1 | 2.7e-04 | 2.7e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=128 d=128 b=1 h=4 fp16 full | ok | 0.195 | 0.193 to 0.196 | 0.1 | 2.7e-04 | 2.6e-04 |
| Triton FA1, optimized | triton 64x32-w8-c8-f32 | n=128 d=128 b=1 h=4 fp16 full | ok | 0.182 | 0.180 to 0.186 | 0.1 | 2.4e-04 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=512 d=128 b=1 h=4 fp16 full | ok | 0.128 | 0.116 to 0.132 | 4.5 | 8.2e-04 | 7.1e-04 |
| PyTorch SDPA | mem_efficient | n=512 d=128 b=1 h=4 fp16 full | ok | 0.091 | 0.090 to 0.117 | 0.5 | 1.5e-04 | 2.8e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=512 d=128 b=1 h=4 fp16 full | ok | 1.858 | 1.850 to 2.429 | 0.5 | 1.5e-04 | 2.7e-04 |
| Triton FA1, optimized | triton 64x32-w8-c8-f32 | n=512 d=128 b=1 h=4 fp16 full | ok | 0.701 | 0.694 to 0.907 | 0.5 | 1.2e-04 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=1024 d=128 b=1 h=4 fp16 full | ok | 0.287 | 0.284 to 0.312 | 17.0 | 4.3e-04 | 7.2e-04 |
| PyTorch SDPA | mem_efficient | n=1024 d=128 b=1 h=4 fp16 full | ok | 0.181 | 0.176 to 0.263 | 1.0 | 1.1e-04 | 2.8e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=1024 d=128 b=1 h=4 fp16 full | ok | 3.910 | 3.827 to 5.757 | 1.0 | 1.1e-04 | 2.8e-04 |
| Triton FA1, optimized | triton 64x32-w8-c8-f32 | n=1024 d=128 b=1 h=4 fp16 full | ok | 1.533 | 1.511 to 2.209 | 1.0 | 1.1e-04 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=128 b=1 h=4 fp16 full | ok | 1.117 | 1.109 to 1.128 | 66.0 | 3.1e-04 | 7.2e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=128 b=1 h=4 fp16 full | ok | 0.624 | 0.617 to 0.638 | 2.0 | 7.5e-05 | 2.8e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=2048 d=128 b=1 h=4 fp16 full | ok | 12.879 | 12.682 to 13.075 | 2.0 | 7.5e-05 | 2.8e-04 |
| Triton FA1, optimized | triton 64x32-w8-c8-f32 | n=2048 d=128 b=1 h=4 fp16 full | ok | 5.204 | 5.152 to 5.381 | 2.0 | 6.1e-05 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=128 b=1 h=4 fp16 full | ok | 4.610 | 4.589 to 4.658 | 260.0 | 5.5e-04 | 7.3e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=128 b=1 h=4 fp16 full | ok | 2.329 | 2.301 to 2.374 | 4.0 | 6.7e-05 | 2.8e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=4096 d=128 b=1 h=4 fp16 full | ok | 46.903 | 46.485 to 48.250 | 4.1 | 6.7e-05 | 2.8e-04 |
| Triton FA1, optimized | triton 64x32-w8-c8-f32 | n=4096 d=128 b=1 h=4 fp16 full | ok | 18.734 | 18.621 to 18.858 | 4.1 | 6.0e-05 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=128 d=128 b=4 h=4 fp16 full | ok | 0.163 | 0.159 to 0.168 | 1.5 | 1.9e-03 | 6.6e-04 |
| PyTorch SDPA | mem_efficient | n=128 d=128 b=4 h=4 fp16 full | ok | 0.055 | 0.053 to 0.057 | 0.5 | 3.8e-04 | 2.7e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=128 d=128 b=4 h=4 fp16 full | ok | 0.262 | 0.260 to 0.263 | 0.5 | 3.5e-04 | 2.6e-04 |
| Triton FA1, optimized | triton 64x32-w8-c8-f32 | n=128 d=128 b=4 h=4 fp16 full | ok | 0.188 | 0.183 to 0.192 | 0.5 | 2.4e-04 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=512 d=128 b=4 h=4 fp16 full | ok | 0.310 | 0.309 to 0.311 | 18.0 | 1.1e-03 | 7.1e-04 |
| PyTorch SDPA | mem_efficient | n=512 d=128 b=4 h=4 fp16 full | ok | 0.184 | 0.182 to 0.186 | 2.0 | 2.1e-04 | 2.8e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=512 d=128 b=4 h=4 fp16 full | ok | 3.599 | 3.541 to 3.654 | 2.0 | 2.1e-04 | 2.7e-04 |
| Triton FA1, optimized | triton 64x32-w8-c8-f32 | n=512 d=128 b=4 h=4 fp16 full | ok | 1.636 | 1.621 to 1.659 | 2.0 | 2.1e-04 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=1024 d=128 b=4 h=4 fp16 full | ok | 1.138 | 1.125 to 1.145 | 68.0 | 6.4e-04 | 7.2e-04 |
| PyTorch SDPA | mem_efficient | n=1024 d=128 b=4 h=4 fp16 full | ok | 0.588 | 0.571 to 0.600 | 4.0 | 1.2e-04 | 2.8e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=1024 d=128 b=4 h=4 fp16 full | ok | 12.306 | 12.057 to 12.632 | 4.1 | 1.3e-04 | 2.8e-04 |
| Triton FA1, optimized | triton 64x32-w8-c8-f32 | n=1024 d=128 b=4 h=4 fp16 full | ok | 5.059 | 4.959 to 5.168 | 4.1 | 1.2e-04 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=128 b=4 h=4 fp16 full | ok | 4.277 | 4.240 to 4.304 | 264.0 | 4.9e-04 | 7.3e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=128 b=4 h=4 fp16 full | ok | 2.097 | 2.068 to 2.202 | 8.0 | 8.1e-05 | 2.8e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=2048 d=128 b=4 h=4 fp16 full | ok | 47.509 | 46.857 to 48.922 | 8.1 | 8.1e-05 | 2.8e-04 |
| Triton FA1, optimized | triton 64x32-w8-c8-f32 | n=2048 d=128 b=4 h=4 fp16 full | ok | 17.497 | 17.375 to 17.651 | 8.1 | 6.1e-05 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=128 b=4 h=4 fp16 full | ok | 18.414 | 18.202 to 18.471 | 1040.0 | 5.0e-04 | 7.3e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=128 b=4 h=4 fp16 full | ok | 9.119 | 8.928 to 9.367 | 16.0 | 7.2e-05 | 2.8e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=4096 d=128 b=4 h=4 fp16 full | ok | 195.881 | 191.070 to 197.717 | 16.2 | 7.2e-05 | 2.8e-04 |
| Triton FA1, optimized | triton 64x32-w8-c8-f32 | n=4096 d=128 b=4 h=4 fp16 full | ok | 72.140 | 71.823 to 72.496 | 16.2 | 6.1e-05 | 2.1e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=128 d=64 b=1 h=4 fp16 causal | ok | 0.201 | 0.193 to 0.225 | 0.3 | 1.3e-03 | 3.9e-04 |
| PyTorch SDPA | mem_efficient | n=128 d=64 b=1 h=4 fp16 causal | ok | 0.043 | 0.041 to 0.047 | 0.1 | 5.9e-04 | 2.3e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=128 d=64 b=1 h=4 fp16 causal | ok | 0.169 | 0.162 to 0.180 | 0.1 | 5.9e-04 | 2.3e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=128 d=64 b=1 h=4 fp16 causal | ok | 0.196 | 0.195 to 0.202 | 0.1 | 4.9e-04 | 1.9e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=512 d=64 b=1 h=4 fp16 causal | ok | 0.197 | 0.190 to 0.201 | 4.2 | 1.3e-03 | 4.3e-04 |
| PyTorch SDPA | mem_efficient | n=512 d=64 b=1 h=4 fp16 causal | ok | 0.105 | 0.105 to 0.106 | 0.3 | 6.9e-04 | 2.5e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=512 d=64 b=1 h=4 fp16 causal | ok | 0.572 | 0.568 to 0.574 | 0.3 | 6.9e-04 | 2.5e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=512 d=64 b=1 h=4 fp16 causal | ok | 0.737 | 0.732 to 0.741 | 0.3 | 6.9e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=1024 d=64 b=1 h=4 fp16 causal | ok | 0.461 | 0.453 to 0.468 | 16.5 | 1.3e-03 | 4.6e-04 |
| PyTorch SDPA | mem_efficient | n=1024 d=64 b=1 h=4 fp16 causal | ok | 0.109 | 0.091 to 0.113 | 0.5 | 9.6e-04 | 2.5e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=1024 d=64 b=1 h=4 fp16 causal | ok | 0.674 | 0.664 to 0.810 | 0.5 | 9.6e-04 | 2.5e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=1024 d=64 b=1 h=4 fp16 causal | ok | 0.726 | 0.709 to 0.868 | 0.5 | 9.6e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=64 b=1 h=4 fp16 causal | ok | 1.753 | 1.745 to 1.755 | 65.0 | 9.8e-04 | 4.6e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=64 b=1 h=4 fp16 causal | ok | 0.241 | 0.238 to 0.243 | 1.0 | 5.8e-04 | 2.5e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=2048 d=64 b=1 h=4 fp16 causal | ok | 2.366 | 2.344 to 2.395 | 1.0 | 5.8e-04 | 2.5e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=2048 d=64 b=1 h=4 fp16 causal | ok | 1.823 | 1.797 to 1.865 | 1.0 | 5.3e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=64 b=1 h=4 fp16 causal | ok | 7.310 | 7.271 to 7.360 | 258.0 | 1.3e-03 | 4.8e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=64 b=1 h=4 fp16 causal | ok | 0.779 | 0.755 to 0.810 | 2.0 | 7.9e-04 | 2.5e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=4096 d=64 b=1 h=4 fp16 causal | ok | 8.584 | 8.358 to 8.687 | 2.1 | 7.9e-04 | 2.5e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=4096 d=64 b=1 h=4 fp16 causal | ok | 5.910 | 5.814 to 6.068 | 2.1 | 7.9e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=128 d=64 b=4 h=4 fp16 causal | ok | 0.172 | 0.167 to 0.179 | 1.2 | 1.3e-03 | 3.9e-04 |
| PyTorch SDPA | mem_efficient | n=128 d=64 b=4 h=4 fp16 causal | ok | 0.037 | 0.036 to 0.038 | 0.3 | 1.1e-03 | 2.4e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=128 d=64 b=4 h=4 fp16 causal | ok | 0.128 | 0.125 to 0.136 | 0.3 | 1.1e-03 | 2.4e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=128 d=64 b=4 h=4 fp16 causal | ok | 0.126 | 0.122 to 0.131 | 0.3 | 9.0e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=512 d=64 b=4 h=4 fp16 causal | ok | 0.451 | 0.449 to 0.455 | 17.0 | 1.6e-03 | 4.4e-04 |
| PyTorch SDPA | mem_efficient | n=512 d=64 b=4 h=4 fp16 causal | ok | 0.071 | 0.070 to 0.072 | 1.0 | 1.0e-03 | 2.5e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=512 d=64 b=4 h=4 fp16 causal | ok | 0.671 | 0.663 to 0.682 | 1.0 | 1.0e-03 | 2.5e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=512 d=64 b=4 h=4 fp16 causal | ok | 0.529 | 0.519 to 0.534 | 1.0 | 9.6e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=1024 d=64 b=4 h=4 fp16 causal | ok | 1.697 | 1.693 to 1.707 | 66.0 | 2.7e-03 | 4.5e-04 |
| PyTorch SDPA | mem_efficient | n=1024 d=64 b=4 h=4 fp16 causal | ok | 0.212 | 0.209 to 0.213 | 2.0 | 9.7e-04 | 2.5e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=1024 d=64 b=4 h=4 fp16 causal | ok | 2.372 | 2.353 to 2.404 | 2.1 | 9.7e-04 | 2.5e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=1024 d=64 b=4 h=4 fp16 causal | ok | 1.837 | 1.822 to 1.852 | 2.1 | 9.7e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=64 b=4 h=4 fp16 causal | ok | 6.889 | 6.857 to 6.907 | 260.0 | 2.4e-03 | 4.6e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=64 b=4 h=4 fp16 causal | ok | 0.698 | 0.664 to 0.707 | 4.0 | 1.0e-03 | 2.5e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=2048 d=64 b=4 h=4 fp16 causal | ok | 8.511 | 8.357 to 8.864 | 4.1 | 1.0e-03 | 2.5e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=2048 d=64 b=4 h=4 fp16 causal | ok | 5.859 | 5.699 to 5.960 | 4.1 | 9.5e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=64 b=4 h=4 fp16 causal | ok | 28.812 | 28.659 to 29.043 | 1032.0 | 2.1e-03 | 4.7e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=64 b=4 h=4 fp16 causal | ok | 2.505 | 2.403 to 2.579 | 8.0 | 9.1e-04 | 2.5e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=4096 d=64 b=4 h=4 fp16 causal | ok | 34.297 | 31.942 to 34.986 | 8.2 | 9.1e-04 | 2.5e-04 |
| Triton FA1, optimized | triton 128x16-w4-c8-f32 | n=4096 d=64 b=4 h=4 fp16 causal | ok | 20.951 | 20.090 to 21.340 | 8.2 | 9.1e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=128 d=128 b=1 h=4 fp16 causal | ok | 0.239 | 0.212 to 0.301 | 0.4 | 1.9e-03 | 4.7e-04 |
| PyTorch SDPA | mem_efficient | n=128 d=128 b=1 h=4 fp16 causal | ok | 0.057 | 0.053 to 0.060 | 0.1 | 9.3e-04 | 2.4e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=128 d=128 b=1 h=4 fp16 causal | ok | 0.237 | 0.211 to 0.268 | 0.1 | 9.3e-04 | 2.4e-04 |
| Triton FA1, optimized | triton 32x32-w4-c8-f32 | n=128 d=128 b=1 h=4 fp16 causal | ok | 0.210 | 0.191 to 0.249 | 0.1 | 9.3e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=512 d=128 b=1 h=4 fp16 causal | ok | 0.180 | 0.174 to 0.198 | 4.5 | 2.2e-03 | 5.5e-04 |
| PyTorch SDPA | mem_efficient | n=512 d=128 b=1 h=4 fp16 causal | ok | 0.085 | 0.085 to 0.091 | 0.5 | 9.8e-04 | 2.5e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=512 d=128 b=1 h=4 fp16 causal | ok | 1.176 | 1.163 to 1.258 | 0.5 | 9.8e-04 | 2.4e-04 |
| Triton FA1, optimized | triton 32x32-w4-c8-f32 | n=512 d=128 b=1 h=4 fp16 causal | ok | 0.539 | 0.533 to 0.572 | 0.5 | 9.8e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=1024 d=128 b=1 h=4 fp16 causal | ok | 0.468 | 0.459 to 0.471 | 17.0 | 1.9e-03 | 5.7e-04 |
| PyTorch SDPA | mem_efficient | n=1024 d=128 b=1 h=4 fp16 causal | ok | 0.135 | 0.119 to 0.136 | 1.0 | 8.8e-04 | 2.5e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=1024 d=128 b=1 h=4 fp16 causal | ok | 2.275 | 2.034 to 2.286 | 1.0 | 8.8e-04 | 2.5e-04 |
| Triton FA1, optimized | triton 32x32-w4-c8-f32 | n=1024 d=128 b=1 h=4 fp16 causal | ok | 1.071 | 0.964 to 1.079 | 1.0 | 8.8e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=128 b=1 h=4 fp16 causal | ok | 1.786 | 1.779 to 1.794 | 66.0 | 1.6e-03 | 5.9e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=128 b=1 h=4 fp16 causal | ok | 0.354 | 0.348 to 0.363 | 2.0 | 9.4e-04 | 2.6e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=2048 d=128 b=1 h=4 fp16 causal | ok | 6.795 | 6.720 to 6.868 | 2.0 | 9.4e-04 | 2.5e-04 |
| Triton FA1, optimized | triton 32x32-w4-c8-f32 | n=2048 d=128 b=1 h=4 fp16 causal | ok | 2.844 | 2.817 to 2.905 | 2.0 | 9.4e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=128 b=1 h=4 fp16 causal | ok | 7.494 | 7.441 to 7.608 | 260.0 | 1.8e-03 | 6.0e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=128 b=1 h=4 fp16 causal | ok | 1.209 | 1.175 to 1.273 | 4.0 | 7.2e-04 | 2.6e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=4096 d=128 b=1 h=4 fp16 causal | ok | 25.741 | 24.966 to 27.621 | 4.1 | 7.2e-04 | 2.6e-04 |
| Triton FA1, optimized | triton 32x32-w4-c8-f32 | n=4096 d=128 b=1 h=4 fp16 causal | ok | 9.980 | 9.860 to 10.100 | 4.1 | 7.2e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=128 d=128 b=4 h=4 fp16 causal | ok | 0.205 | 0.193 to 0.220 | 1.5 | 2.2e-03 | 4.8e-04 |
| PyTorch SDPA | mem_efficient | n=128 d=128 b=4 h=4 fp16 causal | ok | 0.044 | 0.039 to 0.050 | 0.5 | 9.8e-04 | 2.4e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=128 d=128 b=4 h=4 fp16 causal | ok | 0.181 | 0.176 to 0.190 | 0.5 | 9.8e-04 | 2.4e-04 |
| Triton FA1, optimized | triton 32x32-w4-c8-f32 | n=128 d=128 b=4 h=4 fp16 causal | ok | 0.141 | 0.134 to 0.152 | 0.5 | 9.8e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=512 d=128 b=4 h=4 fp16 causal | ok | 0.468 | 0.466 to 0.471 | 18.0 | 2.4e-03 | 5.4e-04 |
| PyTorch SDPA | mem_efficient | n=512 d=128 b=4 h=4 fp16 causal | ok | 0.115 | 0.113 to 0.117 | 2.0 | 9.7e-04 | 2.5e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=512 d=128 b=4 h=4 fp16 causal | ok | 1.868 | 1.829 to 1.892 | 2.0 | 9.7e-04 | 2.5e-04 |
| Triton FA1, optimized | triton 32x32-w4-c8-f32 | n=512 d=128 b=4 h=4 fp16 causal | ok | 0.771 | 0.750 to 0.778 | 2.0 | 9.7e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=1024 d=128 b=4 h=4 fp16 causal | ok | 1.743 | 1.733 to 1.750 | 68.0 | 2.3e-03 | 5.6e-04 |
| PyTorch SDPA | mem_efficient | n=1024 d=128 b=4 h=4 fp16 causal | ok | 0.350 | 0.346 to 0.359 | 4.0 | 9.5e-04 | 2.5e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=1024 d=128 b=4 h=4 fp16 causal | ok | 7.011 | 6.930 to 7.141 | 4.1 | 9.5e-04 | 2.5e-04 |
| Triton FA1, optimized | triton 32x32-w4-c8-f32 | n=1024 d=128 b=4 h=4 fp16 causal | ok | 2.854 | 2.833 to 2.926 | 4.1 | 9.5e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=128 b=4 h=4 fp16 causal | ok | 7.038 | 6.996 to 7.069 | 264.0 | 2.8e-03 | 5.9e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=128 b=4 h=4 fp16 causal | ok | 1.226 | 1.173 to 1.304 | 8.0 | 9.8e-04 | 2.5e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=2048 d=128 b=4 h=4 fp16 causal | ok | 26.219 | 25.616 to 28.307 | 8.1 | 9.8e-04 | 2.5e-04 |
| Triton FA1, optimized | triton 32x32-w4-c8-f32 | n=2048 d=128 b=4 h=4 fp16 causal | ok | 9.835 | 9.694 to 9.918 | 8.1 | 9.8e-04 | 2.0e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=128 b=4 h=4 fp16 causal | ok | 31.316 | 30.807 to 31.570 | 1040.0 | 1.8e-03 | 6.0e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=128 b=4 h=4 fp16 causal | ok | 5.110 | 4.977 to 5.377 | 16.0 | 9.4e-04 | 2.6e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=4096 d=128 b=4 h=4 fp16 causal | ok | 105.350 | 103.784 to 106.790 | 16.2 | 9.4e-04 | 2.5e-04 |
| Triton FA1, optimized | triton 32x32-w4-c8-f32 | n=4096 d=128 b=4 h=4 fp16 causal | ok | 37.233 | 36.851 to 37.531 | 16.2 | 9.4e-04 | 2.0e-04 |
| Explicit PyTorch |  | n=128 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=128 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=128 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=128 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=512 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=512 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=512 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=512 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=1024 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=1024 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=1024 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=1024 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=2048 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=2048 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=2048 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=2048 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=4096 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=4096 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=4096 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=4096 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=128 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=128 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=128 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=128 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=512 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=512 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=512 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=512 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=1024 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=1024 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=1024 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=1024 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=2048 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=2048 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=2048 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=2048 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=4096 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=4096 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=4096 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=4096 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=128 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=128 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=128 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=128 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=512 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=512 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=512 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=512 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=1024 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=1024 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=1024 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=1024 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=2048 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=2048 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=2048 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=2048 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=4096 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=4096 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=4096 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=4096 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=128 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=128 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=128 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=128 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=512 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=512 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=512 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=512 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=1024 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=1024 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=1024 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=1024 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=2048 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=2048 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=2048 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=2048 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=4096 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=4096 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=4096 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=4096 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=128 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=128 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=128 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=128 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=512 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=512 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=512 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=512 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=1024 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=1024 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=1024 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=1024 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=2048 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=2048 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=2048 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=2048 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=4096 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=4096 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=4096 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=4096 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=128 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=128 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=128 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=128 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=512 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=512 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=512 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=512 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=1024 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=1024 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=1024 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=1024 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=2048 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=2048 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=2048 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=2048 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=4096 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=4096 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=4096 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=4096 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=128 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=128 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=128 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=128 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=512 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=512 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=512 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=512 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=1024 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=1024 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=1024 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=1024 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=2048 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=2048 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=2048 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=2048 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=4096 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=4096 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=4096 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=4096 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=128 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=128 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=128 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=128 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=512 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=512 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=512 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=512 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=1024 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=1024 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=1024 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=1024 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=2048 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=2048 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=2048 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=2048 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=4096 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=4096 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, baseline |  | n=4096 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1, optimized |  | n=4096 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
