Rows: 32 ok

| Method | Ran as | Config | Status | Median ms | IQR ms | Extra memory MiB | Max abs error | Relative error |
|---|---|---|---|---|---|---|---|---|
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=64 b=4 h=4 fp16 full | ok | 4.165 | 4.145 to 4.889 | 260.0 | 4.3e-04 | 5.6e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=64 b=4 h=4 fp16 full | ok | 1.563 | 1.511 to 2.584 | 4.0 | 8.2e-05 | 2.8e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=2048 d=64 b=4 h=4 fp16 full | ok | 1.874 | 1.772 to 2.944 | 4.1 | 8.2e-05 | 2.8e-04 |
| Triton FA1, optimized | triton 64x64-w4 | n=2048 d=64 b=4 h=4 fp16 full | ok | 1.139 | 1.076 to 1.813 | 4.1 | 8.2e-05 | 2.8e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=64 b=4 h=4 fp16 full | ok | 19.247 | 19.142 to 19.521 | 1032.0 | 2.5e-04 | 5.6e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=64 b=4 h=4 fp16 full | ok | 5.670 | 5.565 to 5.771 | 8.0 | 6.6e-05 | 2.8e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=4096 d=64 b=4 h=4 fp16 full | ok | 6.630 | 6.494 to 6.792 | 8.2 | 6.6e-05 | 2.8e-04 |
| Triton FA1, optimized | triton 64x64-w4 | n=4096 d=64 b=4 h=4 fp16 full | ok | 4.206 | 4.052 to 4.321 | 8.2 | 6.6e-05 | 2.8e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=128 b=4 h=4 fp16 full | ok | 4.391 | 4.380 to 4.419 | 264.0 | 4.9e-04 | 7.3e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=128 b=4 h=4 fp16 full | ok | 2.812 | 2.781 to 2.877 | 8.0 | 8.1e-05 | 2.8e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=2048 d=128 b=4 h=4 fp16 full | ok | 5.690 | 5.645 to 5.811 | 8.1 | 8.1e-05 | 2.8e-04 |
| Triton FA1, optimized | triton 128x32-w8 | n=2048 d=128 b=4 h=4 fp16 full | ok | 2.475 | 2.446 to 2.529 | 8.1 | 8.1e-05 | 2.8e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=128 b=4 h=4 fp16 full | ok | 20.508 | 20.404 to 20.647 | 1040.0 | 5.0e-04 | 7.3e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=128 b=4 h=4 fp16 full | ok | 11.247 | 11.153 to 11.444 | 16.0 | 7.2e-05 | 2.8e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=4096 d=128 b=4 h=4 fp16 full | ok | 22.616 | 22.473 to 22.956 | 16.2 | 7.2e-05 | 2.8e-04 |
| Triton FA1, optimized | triton 128x32-w8 | n=4096 d=128 b=4 h=4 fp16 full | ok | 8.787 | 8.693 to 8.925 | 16.2 | 7.2e-05 | 2.8e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=64 b=4 h=4 fp16 causal | ok | 6.969 | 6.935 to 7.055 | 260.0 | 2.4e-03 | 4.6e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=64 b=4 h=4 fp16 causal | ok | 0.836 | 0.823 to 0.882 | 4.0 | 1.0e-03 | 2.5e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=2048 d=64 b=4 h=4 fp16 causal | ok | 1.018 | 1.001 to 1.059 | 4.1 | 1.0e-03 | 2.5e-04 |
| Triton FA1, optimized | triton 128x64-w4 | n=2048 d=64 b=4 h=4 fp16 causal | ok | 0.741 | 0.723 to 0.768 | 4.1 | 1.0e-03 | 2.5e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=64 b=4 h=4 fp16 causal | ok | 30.609 | 30.271 to 30.986 | 1032.0 | 2.1e-03 | 4.7e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=64 b=4 h=4 fp16 causal | ok | 2.846 | 2.786 to 2.926 | 8.0 | 9.1e-04 | 2.5e-04 |
| Triton FA1, baseline | triton 64x64, commit 647a292 | n=4096 d=64 b=4 h=4 fp16 causal | ok | 3.604 | 3.465 to 3.677 | 8.2 | 9.1e-04 | 2.5e-04 |
| Triton FA1, optimized | triton 128x64-w4 | n=4096 d=64 b=4 h=4 fp16 causal | ok | 2.380 | 2.311 to 2.423 | 8.2 | 9.1e-04 | 2.5e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=128 b=4 h=4 fp16 causal | ok | 7.209 | 7.190 to 7.267 | 264.0 | 2.8e-03 | 5.9e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=128 b=4 h=4 fp16 causal | ok | 1.601 | 1.566 to 1.668 | 8.0 | 9.8e-04 | 2.5e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=2048 d=128 b=4 h=4 fp16 causal | ok | 3.231 | 3.200 to 3.376 | 8.1 | 9.8e-04 | 2.5e-04 |
| Triton FA1, optimized | triton 128x32-w8 | n=2048 d=128 b=4 h=4 fp16 causal | ok | 1.532 | 1.505 to 1.566 | 8.1 | 9.8e-04 | 2.5e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=128 b=4 h=4 fp16 causal | ok | 32.662 | 32.137 to 32.933 | 1040.0 | 1.8e-03 | 6.0e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=128 b=4 h=4 fp16 causal | ok | 5.669 | 5.569 to 5.769 | 16.0 | 9.4e-04 | 2.6e-04 |
| Triton FA1, baseline | triton 32x32, commit 647a292 | n=4096 d=128 b=4 h=4 fp16 causal | ok | 12.015 | 11.538 to 12.268 | 16.2 | 9.4e-04 | 2.5e-04 |
| Triton FA1, optimized | triton 128x32-w8 | n=4096 d=128 b=4 h=4 fp16 causal | ok | 5.015 | 4.917 to 5.178 | 16.2 | 9.4e-04 | 2.5e-04 |
