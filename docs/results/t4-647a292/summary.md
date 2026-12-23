Rows: 240 ok, 320 unsupported

| Method | Ran as | Config | Status | Median ms | IQR ms | Extra memory MiB | Max abs error | Relative error |
|---|---|---|---|---|---|---|---|---|
| Explicit PyTorch | matmul+softmax+matmul | n=128 d=64 b=1 h=4 fp16 full | ok | 0.226 | 0.209 to 0.247 | 0.3 | 8.7e-04 | 5.3e-04 |
| PyTorch SDPA | mem_efficient | n=128 d=64 b=1 h=4 fp16 full | ok | 0.037 | 0.037 to 0.037 | 0.1 | 2.5e-04 | 2.7e-04 |
| SDPA, math | math | n=128 d=64 b=1 h=4 fp16 full | ok | 0.244 | 0.241 to 0.259 | 1.1 | 2.4e-04 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=128 d=64 b=1 h=4 fp16 full | ok | 0.037 | 0.037 to 0.037 | 0.1 | 2.5e-04 | 2.7e-04 |
| SDPA, flash |  | n=128 d=64 b=1 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=128 d=64 b=1 h=4 fp16 full | ok | 0.180 | 0.177 to 0.185 | 0.1 | 2.5e-04 | 2.7e-04 |
| Triton FA2 | triton | n=128 d=64 b=1 h=4 fp16 full | ok | 0.129 | 0.121 to 0.136 | 0.1 | 2.5e-04 | 2.7e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=512 d=64 b=1 h=4 fp16 full | ok | 0.119 | 0.118 to 0.124 | 4.2 | 5.0e-04 | 5.2e-04 |
| PyTorch SDPA | mem_efficient | n=512 d=64 b=1 h=4 fp16 full | ok | 0.103 | 0.103 to 0.104 | 0.3 | 1.5e-04 | 2.7e-04 |
| SDPA, math | math | n=512 d=64 b=1 h=4 fp16 full | ok | 0.437 | 0.436 to 0.441 | 11.0 | 1.2e-04 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=512 d=64 b=1 h=4 fp16 full | ok | 0.106 | 0.103 to 0.109 | 0.3 | 1.5e-04 | 2.7e-04 |
| SDPA, flash |  | n=512 d=64 b=1 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=512 d=64 b=1 h=4 fp16 full | ok | 0.724 | 0.719 to 0.730 | 0.3 | 1.5e-04 | 2.7e-04 |
| Triton FA2 | triton | n=512 d=64 b=1 h=4 fp16 full | ok | 0.735 | 0.729 to 0.742 | 0.3 | 1.5e-04 | 2.7e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=1024 d=64 b=1 h=4 fp16 full | ok | 0.360 | 0.358 to 0.361 | 16.5 | 6.9e-04 | 5.6e-04 |
| PyTorch SDPA | mem_efficient | n=1024 d=64 b=1 h=4 fp16 full | ok | 0.251 | 0.250 to 0.253 | 0.5 | 1.2e-04 | 2.8e-04 |
| SDPA, math | math | n=1024 d=64 b=1 h=4 fp16 full | ok | 1.450 | 1.412 to 1.459 | 40.0 | 1.2e-04 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=1024 d=64 b=1 h=4 fp16 full | ok | 0.224 | 0.223 to 0.226 | 0.5 | 1.2e-04 | 2.8e-04 |
| SDPA, flash |  | n=1024 d=64 b=1 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=1024 d=64 b=1 h=4 fp16 full | ok | 2.481 | 2.469 to 2.499 | 0.5 | 1.2e-04 | 2.8e-04 |
| Triton FA2 | triton | n=1024 d=64 b=1 h=4 fp16 full | ok | 2.255 | 2.247 to 2.265 | 0.5 | 1.2e-04 | 2.8e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=64 b=1 h=4 fp16 full | ok | 1.139 | 1.131 to 1.182 | 65.0 | 5.7e-04 | 5.7e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=64 b=1 h=4 fp16 full | ok | 0.608 | 0.604 to 0.614 | 1.0 | 7.9e-05 | 2.8e-04 |
| SDPA, math | math | n=2048 d=64 b=1 h=4 fp16 full | ok | 3.529 | 3.512 to 3.539 | 152.0 | 7.9e-05 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=2048 d=64 b=1 h=4 fp16 full | ok | 0.370 | 0.365 to 0.395 | 1.0 | 7.9e-05 | 2.8e-04 |
| SDPA, flash |  | n=2048 d=64 b=1 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=2048 d=64 b=1 h=4 fp16 full | ok | 3.959 | 3.884 to 4.290 | 1.0 | 7.9e-05 | 2.8e-04 |
| Triton FA2 | triton | n=2048 d=64 b=1 h=4 fp16 full | ok | 4.057 | 3.708 to 4.094 | 1.0 | 7.9e-05 | 2.8e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=64 b=1 h=4 fp16 full | ok | 4.725 | 4.663 to 4.763 | 258.0 | 2.1e-04 | 5.6e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=64 b=1 h=4 fp16 full | ok | 1.399 | 1.222 to 1.478 | 2.0 | 6.8e-05 | 2.8e-04 |
| SDPA, math | math | n=4096 d=64 b=1 h=4 fp16 full | ok | 12.529 | 12.495 to 12.567 | 592.0 | 5.7e-05 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=4096 d=64 b=1 h=4 fp16 full | ok | 1.430 | 1.240 to 1.472 | 2.0 | 6.8e-05 | 2.8e-04 |
| SDPA, flash |  | n=4096 d=64 b=1 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=4096 d=64 b=1 h=4 fp16 full | ok | 13.943 | 13.842 to 13.975 | 2.1 | 6.8e-05 | 2.8e-04 |
| Triton FA2 | triton | n=4096 d=64 b=1 h=4 fp16 full | ok | 14.094 | 14.066 to 14.153 | 2.1 | 6.8e-05 | 2.8e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=128 d=64 b=4 h=4 fp16 full | ok | 0.109 | 0.108 to 0.116 | 1.2 | 9.3e-04 | 5.0e-04 |
| PyTorch SDPA | mem_efficient | n=128 d=64 b=4 h=4 fp16 full | ok | 0.033 | 0.032 to 0.035 | 0.3 | 3.0e-04 | 2.7e-04 |
| SDPA, math | math | n=128 d=64 b=4 h=4 fp16 full | ok | 0.269 | 0.248 to 0.335 | 4.3 | 2.4e-04 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=128 d=64 b=4 h=4 fp16 full | ok | 0.034 | 0.032 to 0.035 | 0.3 | 3.0e-04 | 2.7e-04 |
| SDPA, flash |  | n=128 d=64 b=4 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=128 d=64 b=4 h=4 fp16 full | ok | 0.116 | 0.114 to 0.122 | 0.3 | 3.0e-04 | 2.7e-04 |
| Triton FA2 | triton | n=128 d=64 b=4 h=4 fp16 full | ok | 0.114 | 0.113 to 0.120 | 0.3 | 3.0e-04 | 2.7e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=512 d=64 b=4 h=4 fp16 full | ok | 0.280 | 0.278 to 0.282 | 17.0 | 7.0e-04 | 5.5e-04 |
| PyTorch SDPA | mem_efficient | n=512 d=64 b=4 h=4 fp16 full | ok | 0.096 | 0.095 to 0.104 | 1.0 | 2.3e-04 | 2.7e-04 |
| SDPA, math | math | n=512 d=64 b=4 h=4 fp16 full | ok | 0.901 | 0.890 to 0.919 | 44.0 | 2.3e-04 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=512 d=64 b=4 h=4 fp16 full | ok | 0.097 | 0.096 to 0.108 | 1.0 | 2.3e-04 | 2.7e-04 |
| SDPA, flash |  | n=512 d=64 b=4 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=512 d=64 b=4 h=4 fp16 full | ok | 1.336 | 1.291 to 1.385 | 1.0 | 2.3e-04 | 2.7e-04 |
| Triton FA2 | triton | n=512 d=64 b=4 h=4 fp16 full | ok | 1.461 | 1.456 to 1.468 | 1.0 | 2.3e-04 | 2.7e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=1024 d=64 b=4 h=4 fp16 full | ok | 1.078 | 1.075 to 1.080 | 66.0 | 4.7e-04 | 5.5e-04 |
| PyTorch SDPA | mem_efficient | n=1024 d=64 b=4 h=4 fp16 full | ok | 0.355 | 0.354 to 0.362 | 2.0 | 1.3e-04 | 2.8e-04 |
| SDPA, math | math | n=1024 d=64 b=4 h=4 fp16 full | ok | 3.401 | 3.341 to 3.409 | 160.0 | 1.2e-04 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=1024 d=64 b=4 h=4 fp16 full | ok | 0.310 | 0.307 to 0.362 | 2.0 | 1.3e-04 | 2.8e-04 |
| SDPA, flash |  | n=1024 d=64 b=4 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=1024 d=64 b=4 h=4 fp16 full | ok | 3.788 | 3.772 to 3.797 | 2.1 | 1.3e-04 | 2.8e-04 |
| Triton FA2 | triton | n=1024 d=64 b=4 h=4 fp16 full | ok | 3.723 | 3.713 to 3.747 | 2.1 | 1.3e-04 | 2.8e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=64 b=4 h=4 fp16 full | ok | 4.187 | 4.122 to 4.228 | 260.0 | 4.3e-04 | 5.6e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=64 b=4 h=4 fp16 full | ok | 1.283 | 0.995 to 1.503 | 4.0 | 8.2e-05 | 2.8e-04 |
| SDPA, math | math | n=2048 d=64 b=4 h=4 fp16 full | ok | 12.860 | 12.831 to 12.893 | 608.0 | 6.1e-05 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=2048 d=64 b=4 h=4 fp16 full | ok | 1.283 | 0.988 to 1.486 | 4.0 | 8.2e-05 | 2.8e-04 |
| SDPA, flash |  | n=2048 d=64 b=4 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=2048 d=64 b=4 h=4 fp16 full | ok | 13.410 | 13.309 to 15.081 | 4.1 | 8.2e-05 | 2.8e-04 |
| Triton FA2 | triton | n=2048 d=64 b=4 h=4 fp16 full | ok | 13.495 | 13.468 to 13.584 | 4.1 | 8.2e-05 | 2.8e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=64 b=4 h=4 fp16 full | ok | 18.461 | 18.263 to 18.727 | 1032.0 | 2.5e-04 | 5.6e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=64 b=4 h=4 fp16 full | ok | 5.434 | 5.285 to 5.581 | 8.0 | 6.6e-05 | 2.8e-04 |
| SDPA, math | math | n=4096 d=64 b=4 h=4 fp16 full | ok | 50.380 | 50.110 to 51.090 | 2368.1 | 6.0e-05 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=4096 d=64 b=4 h=4 fp16 full | ok | 5.303 | 5.278 to 5.687 | 8.0 | 6.6e-05 | 2.8e-04 |
| SDPA, flash |  | n=4096 d=64 b=4 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=4096 d=64 b=4 h=4 fp16 full | ok | 53.786 | 53.584 to 54.036 | 8.2 | 6.6e-05 | 2.8e-04 |
| Triton FA2 | triton | n=4096 d=64 b=4 h=4 fp16 full | ok | 54.677 | 54.601 to 54.803 | 8.2 | 6.6e-05 | 2.8e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=128 d=128 b=1 h=4 fp16 full | ok | 0.234 | 0.224 to 0.247 | 0.4 | 1.0e-03 | 6.6e-04 |
| PyTorch SDPA | mem_efficient | n=128 d=128 b=1 h=4 fp16 full | ok | 0.035 | 0.033 to 0.036 | 0.1 | 2.7e-04 | 2.7e-04 |
| SDPA, math | math | n=128 d=128 b=1 h=4 fp16 full | ok | 0.274 | 0.257 to 0.291 | 1.8 | 2.4e-04 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=128 d=128 b=1 h=4 fp16 full | ok | 0.035 | 0.034 to 0.036 | 0.1 | 2.7e-04 | 2.7e-04 |
| SDPA, flash |  | n=128 d=128 b=1 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=128 d=128 b=1 h=4 fp16 full | ok | 0.184 | 0.183 to 0.185 | 0.1 | 2.7e-04 | 2.6e-04 |
| Triton FA2 | triton | n=128 d=128 b=1 h=4 fp16 full | ok | 0.183 | 0.182 to 0.185 | 0.1 | 2.7e-04 | 2.6e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=512 d=128 b=1 h=4 fp16 full | ok | 0.128 | 0.128 to 0.129 | 4.5 | 8.2e-04 | 7.1e-04 |
| PyTorch SDPA | mem_efficient | n=512 d=128 b=1 h=4 fp16 full | ok | 0.121 | 0.120 to 0.122 | 0.5 | 1.5e-04 | 2.8e-04 |
| SDPA, math | math | n=512 d=128 b=1 h=4 fp16 full | ok | 0.643 | 0.636 to 0.650 | 13.0 | 1.2e-04 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=512 d=128 b=1 h=4 fp16 full | ok | 0.120 | 0.120 to 0.122 | 0.5 | 1.5e-04 | 2.8e-04 |
| SDPA, flash |  | n=512 d=128 b=1 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=512 d=128 b=1 h=4 fp16 full | ok | 2.544 | 2.535 to 2.555 | 0.5 | 1.5e-04 | 2.7e-04 |
| Triton FA2 | triton | n=512 d=128 b=1 h=4 fp16 full | ok | 2.247 | 2.237 to 2.260 | 0.5 | 1.5e-04 | 2.7e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=1024 d=128 b=1 h=4 fp16 full | ok | 0.368 | 0.365 to 0.373 | 17.0 | 4.3e-04 | 7.2e-04 |
| PyTorch SDPA | mem_efficient | n=1024 d=128 b=1 h=4 fp16 full | ok | 0.376 | 0.373 to 0.378 | 1.0 | 1.1e-04 | 2.8e-04 |
| SDPA, math | math | n=1024 d=128 b=1 h=4 fp16 full | ok | 1.542 | 1.540 to 1.545 | 44.0 | 1.1e-04 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=1024 d=128 b=1 h=4 fp16 full | ok | 0.374 | 0.374 to 0.377 | 1.0 | 1.1e-04 | 2.8e-04 |
| SDPA, flash |  | n=1024 d=128 b=1 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=1024 d=128 b=1 h=4 fp16 full | ok | 4.464 | 4.448 to 8.528 | 1.0 | 1.1e-04 | 2.8e-04 |
| Triton FA2 | triton | n=1024 d=128 b=1 h=4 fp16 full | ok | 4.136 | 4.105 to 4.154 | 1.0 | 1.1e-04 | 2.8e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=128 b=1 h=4 fp16 full | ok | 1.120 | 1.100 to 1.146 | 66.0 | 3.1e-04 | 7.2e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=128 b=1 h=4 fp16 full | ok | 0.667 | 0.617 to 0.764 | 2.0 | 7.5e-05 | 2.8e-04 |
| SDPA, math | math | n=2048 d=128 b=1 h=4 fp16 full | ok | 4.371 | 4.357 to 4.402 | 160.0 | 6.1e-05 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=2048 d=128 b=1 h=4 fp16 full | ok | 0.769 | 0.662 to 0.779 | 2.0 | 7.5e-05 | 2.8e-04 |
| SDPA, flash |  | n=2048 d=128 b=1 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=2048 d=128 b=1 h=4 fp16 full | ok | 12.367 | 12.346 to 12.435 | 2.0 | 7.5e-05 | 2.8e-04 |
| Triton FA2 | triton | n=2048 d=128 b=1 h=4 fp16 full | ok | 12.271 | 12.266 to 12.282 | 2.0 | 7.5e-05 | 2.8e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=128 b=1 h=4 fp16 full | ok | 5.312 | 5.273 to 5.364 | 260.0 | 5.5e-04 | 7.3e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=128 b=1 h=4 fp16 full | ok | 2.880 | 2.565 to 2.901 | 4.0 | 6.7e-05 | 2.8e-04 |
| SDPA, math | math | n=4096 d=128 b=1 h=4 fp16 full | ok | 16.661 | 16.451 to 16.826 | 608.0 | 6.0e-05 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=4096 d=128 b=1 h=4 fp16 full | ok | 2.846 | 2.439 to 2.964 | 4.0 | 6.7e-05 | 2.8e-04 |
| SDPA, flash |  | n=4096 d=128 b=1 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=4096 d=128 b=1 h=4 fp16 full | ok | 45.308 | 45.292 to 45.321 | 4.1 | 6.7e-05 | 2.8e-04 |
| Triton FA2 | triton | n=4096 d=128 b=1 h=4 fp16 full | ok | 45.121 | 45.110 to 45.138 | 4.1 | 6.7e-05 | 2.8e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=128 d=128 b=4 h=4 fp16 full | ok | 0.109 | 0.107 to 0.113 | 1.5 | 1.9e-03 | 6.6e-04 |
| PyTorch SDPA | mem_efficient | n=128 d=128 b=4 h=4 fp16 full | ok | 0.038 | 0.034 to 0.050 | 0.5 | 3.8e-04 | 2.7e-04 |
| SDPA, math | math | n=128 d=128 b=4 h=4 fp16 full | ok | 0.311 | 0.263 to 0.422 | 7.0 | 2.4e-04 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=128 d=128 b=4 h=4 fp16 full | ok | 0.033 | 0.032 to 0.034 | 0.5 | 3.8e-04 | 2.7e-04 |
| SDPA, flash |  | n=128 d=128 b=4 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=128 d=128 b=4 h=4 fp16 full | ok | 0.243 | 0.242 to 0.245 | 0.5 | 3.5e-04 | 2.6e-04 |
| Triton FA2 | triton | n=128 d=128 b=4 h=4 fp16 full | ok | 0.241 | 0.240 to 0.245 | 0.5 | 3.5e-04 | 2.6e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=512 d=128 b=4 h=4 fp16 full | ok | 0.304 | 0.301 to 0.311 | 18.0 | 1.1e-03 | 7.1e-04 |
| PyTorch SDPA | mem_efficient | n=512 d=128 b=4 h=4 fp16 full | ok | 0.190 | 0.170 to 0.194 | 2.0 | 2.1e-04 | 2.8e-04 |
| SDPA, math | math | n=512 d=128 b=4 h=4 fp16 full | ok | 1.184 | 1.112 to 1.291 | 52.0 | 2.1e-04 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=512 d=128 b=4 h=4 fp16 full | ok | 0.200 | 0.197 to 0.209 | 2.0 | 2.1e-04 | 2.8e-04 |
| SDPA, flash |  | n=512 d=128 b=4 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=512 d=128 b=4 h=4 fp16 full | ok | 4.130 | 4.110 to 4.171 | 2.0 | 2.1e-04 | 2.7e-04 |
| Triton FA2 | triton | n=512 d=128 b=4 h=4 fp16 full | ok | 3.220 | 3.193 to 3.280 | 2.0 | 2.1e-04 | 2.7e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=1024 d=128 b=4 h=4 fp16 full | ok | 1.127 | 1.103 to 1.143 | 68.0 | 6.4e-04 | 7.2e-04 |
| PyTorch SDPA | mem_efficient | n=1024 d=128 b=4 h=4 fp16 full | ok | 0.662 | 0.565 to 0.801 | 4.0 | 1.2e-04 | 2.8e-04 |
| SDPA, math | math | n=1024 d=128 b=4 h=4 fp16 full | ok | 4.521 | 4.426 to 4.551 | 176.0 | 1.2e-04 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=1024 d=128 b=4 h=4 fp16 full | ok | 0.699 | 0.610 to 0.768 | 4.0 | 1.2e-04 | 2.8e-04 |
| SDPA, flash |  | n=1024 d=128 b=4 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=1024 d=128 b=4 h=4 fp16 full | ok | 11.587 | 11.469 to 12.995 | 4.1 | 1.3e-04 | 2.8e-04 |
| Triton FA2 | triton | n=1024 d=128 b=4 h=4 fp16 full | ok | 11.410 | 11.401 to 11.418 | 4.1 | 1.3e-04 | 2.8e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=128 b=4 h=4 fp16 full | ok | 4.480 | 4.382 to 4.536 | 264.0 | 4.9e-04 | 7.3e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=128 b=4 h=4 fp16 full | ok | 2.742 | 2.133 to 3.001 | 8.0 | 8.1e-05 | 2.8e-04 |
| SDPA, math | math | n=2048 d=128 b=4 h=4 fp16 full | ok | 16.866 | 16.758 to 17.090 | 640.0 | 6.1e-05 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=2048 d=128 b=4 h=4 fp16 full | ok | 2.779 | 2.221 to 3.000 | 8.0 | 8.1e-05 | 2.8e-04 |
| SDPA, flash |  | n=2048 d=128 b=4 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=2048 d=128 b=4 h=4 fp16 full | ok | 45.279 | 45.238 to 45.321 | 8.1 | 8.1e-05 | 2.8e-04 |
| Triton FA2 | triton | n=2048 d=128 b=4 h=4 fp16 full | ok | 44.969 | 44.947 to 44.989 | 8.1 | 8.1e-05 | 2.8e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=128 b=4 h=4 fp16 full | ok | 20.758 | 20.533 to 21.001 | 1040.0 | 5.0e-04 | 7.3e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=128 b=4 h=4 fp16 full | ok | 11.012 | 10.935 to 11.134 | 16.0 | 7.2e-05 | 2.8e-04 |
| SDPA, math | math | n=4096 d=128 b=4 h=4 fp16 full | ok | 69.055 | 68.387 to 70.342 | 2432.1 | 6.1e-05 | 2.1e-04 |
| SDPA, memory-efficient | mem_efficient | n=4096 d=128 b=4 h=4 fp16 full | ok | 11.017 | 10.899 to 11.248 | 16.0 | 7.2e-05 | 2.8e-04 |
| SDPA, flash |  | n=4096 d=128 b=4 h=4 fp16 full | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=4096 d=128 b=4 h=4 fp16 full | ok | 180.291 | 180.249 to 180.335 | 16.2 | 7.2e-05 | 2.8e-04 |
| Triton FA2 | triton | n=4096 d=128 b=4 h=4 fp16 full | ok | 178.764 | 178.712 to 179.051 | 16.2 | 7.2e-05 | 2.8e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=128 d=64 b=1 h=4 fp16 causal | ok | 0.217 | 0.210 to 0.233 | 0.3 | 1.3e-03 | 3.9e-04 |
| PyTorch SDPA | mem_efficient | n=128 d=64 b=1 h=4 fp16 causal | ok | 0.048 | 0.047 to 0.049 | 0.1 | 5.9e-04 | 2.3e-04 |
| SDPA, math | math | n=128 d=64 b=1 h=4 fp16 causal | ok | 0.428 | 0.424 to 0.434 | 1.1 | 4.9e-04 | 1.9e-04 |
| SDPA, memory-efficient | mem_efficient | n=128 d=64 b=1 h=4 fp16 causal | ok | 0.047 | 0.047 to 0.048 | 0.1 | 5.9e-04 | 2.3e-04 |
| SDPA, flash |  | n=128 d=64 b=1 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=128 d=64 b=1 h=4 fp16 causal | ok | 0.124 | 0.120 to 0.133 | 0.1 | 5.9e-04 | 2.3e-04 |
| Triton FA2 | triton | n=128 d=64 b=1 h=4 fp16 causal | ok | 0.122 | 0.120 to 0.127 | 0.1 | 5.9e-04 | 2.3e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=512 d=64 b=1 h=4 fp16 causal | ok | 0.175 | 0.174 to 0.176 | 4.2 | 1.3e-03 | 4.3e-04 |
| PyTorch SDPA | mem_efficient | n=512 d=64 b=1 h=4 fp16 causal | ok | 0.102 | 0.101 to 0.103 | 0.3 | 6.9e-04 | 2.5e-04 |
| SDPA, math | math | n=512 d=64 b=1 h=4 fp16 causal | ok | 0.521 | 0.520 to 0.530 | 12.0 | 6.9e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=512 d=64 b=1 h=4 fp16 causal | ok | 0.101 | 0.101 to 0.102 | 0.3 | 6.9e-04 | 2.5e-04 |
| SDPA, flash |  | n=512 d=64 b=1 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=512 d=64 b=1 h=4 fp16 causal | ok | 0.554 | 0.552 to 0.563 | 0.3 | 6.9e-04 | 2.5e-04 |
| Triton FA2 | triton | n=512 d=64 b=1 h=4 fp16 causal | ok | 0.547 | 0.543 to 0.550 | 0.3 | 6.9e-04 | 2.5e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=1024 d=64 b=1 h=4 fp16 causal | ok | 0.600 | 0.598 to 0.605 | 16.5 | 1.3e-03 | 4.6e-04 |
| PyTorch SDPA | mem_efficient | n=1024 d=64 b=1 h=4 fp16 causal | ok | 0.177 | 0.176 to 0.178 | 0.5 | 9.6e-04 | 2.5e-04 |
| SDPA, math | math | n=1024 d=64 b=1 h=4 fp16 causal | ok | 1.512 | 1.509 to 1.521 | 44.0 | 9.6e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=1024 d=64 b=1 h=4 fp16 causal | ok | 0.140 | 0.139 to 0.141 | 0.5 | 9.6e-04 | 2.5e-04 |
| SDPA, flash |  | n=1024 d=64 b=1 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=1024 d=64 b=1 h=4 fp16 causal | ok | 1.070 | 1.050 to 1.082 | 0.5 | 9.6e-04 | 2.5e-04 |
| Triton FA2 | triton | n=1024 d=64 b=1 h=4 fp16 causal | ok | 1.025 | 1.023 to 1.037 | 0.5 | 9.6e-04 | 2.5e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=64 b=1 h=4 fp16 causal | ok | 1.904 | 1.887 to 1.917 | 65.0 | 9.8e-04 | 4.6e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=64 b=1 h=4 fp16 causal | ok | 0.325 | 0.323 to 0.327 | 1.0 | 5.8e-04 | 2.5e-04 |
| SDPA, math | math | n=2048 d=64 b=1 h=4 fp16 causal | ok | 4.334 | 4.327 to 4.340 | 168.0 | 5.3e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=2048 d=64 b=1 h=4 fp16 causal | ok | 0.229 | 0.214 to 0.234 | 1.0 | 5.8e-04 | 2.5e-04 |
| SDPA, flash |  | n=2048 d=64 b=1 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=2048 d=64 b=1 h=4 fp16 causal | ok | 2.081 | 2.072 to 2.096 | 1.0 | 5.8e-04 | 2.5e-04 |
| Triton FA2 | triton | n=2048 d=64 b=1 h=4 fp16 causal | ok | 2.095 | 2.090 to 2.111 | 1.0 | 5.8e-04 | 2.5e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=64 b=1 h=4 fp16 causal | ok | 7.725 | 7.659 to 7.756 | 258.0 | 1.3e-03 | 4.8e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=64 b=1 h=4 fp16 causal | ok | 0.759 | 0.654 to 0.864 | 2.0 | 7.9e-04 | 2.5e-04 |
| SDPA, math | math | n=4096 d=64 b=1 h=4 fp16 causal | ok | 16.593 | 16.552 to 16.664 | 656.0 | 7.9e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=4096 d=64 b=1 h=4 fp16 causal | ok | 0.746 | 0.666 to 0.887 | 2.0 | 7.9e-04 | 2.5e-04 |
| SDPA, flash |  | n=4096 d=64 b=1 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=4096 d=64 b=1 h=4 fp16 causal | ok | 7.760 | 7.693 to 7.814 | 2.1 | 7.9e-04 | 2.5e-04 |
| Triton FA2 | triton | n=4096 d=64 b=1 h=4 fp16 causal | ok | 7.815 | 7.756 to 7.870 | 2.1 | 7.9e-04 | 2.5e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=128 d=64 b=4 h=4 fp16 causal | ok | 0.197 | 0.194 to 0.207 | 1.2 | 1.3e-03 | 3.9e-04 |
| PyTorch SDPA | mem_efficient | n=128 d=64 b=4 h=4 fp16 causal | ok | 0.048 | 0.047 to 0.049 | 0.3 | 1.1e-03 | 2.4e-04 |
| SDPA, math | math | n=128 d=64 b=4 h=4 fp16 causal | ok | 0.558 | 0.488 to 0.628 | 4.3 | 9.0e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=128 d=64 b=4 h=4 fp16 causal | ok | 0.048 | 0.047 to 0.049 | 0.3 | 1.1e-03 | 2.4e-04 |
| SDPA, flash |  | n=128 d=64 b=4 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=128 d=64 b=4 h=4 fp16 causal | ok | 0.253 | 0.135 to 0.268 | 0.3 | 1.1e-03 | 2.4e-04 |
| Triton FA2 | triton | n=128 d=64 b=4 h=4 fp16 causal | ok | 0.116 | 0.112 to 0.124 | 0.3 | 1.1e-03 | 2.4e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=512 d=64 b=4 h=4 fp16 causal | ok | 0.442 | 0.436 to 0.455 | 17.0 | 1.6e-03 | 4.4e-04 |
| PyTorch SDPA | mem_efficient | n=512 d=64 b=4 h=4 fp16 causal | ok | 0.064 | 0.064 to 0.065 | 1.0 | 1.0e-03 | 2.5e-04 |
| SDPA, math | math | n=512 d=64 b=4 h=4 fp16 causal | ok | 1.099 | 1.090 to 1.116 | 45.0 | 9.6e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=512 d=64 b=4 h=4 fp16 causal | ok | 0.077 | 0.075 to 0.079 | 1.0 | 1.0e-03 | 2.5e-04 |
| SDPA, flash |  | n=512 d=64 b=4 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=512 d=64 b=4 h=4 fp16 causal | ok | 0.726 | 0.723 to 0.732 | 1.0 | 1.0e-03 | 2.5e-04 |
| Triton FA2 | triton | n=512 d=64 b=4 h=4 fp16 causal | ok | 0.744 | 0.738 to 0.751 | 1.0 | 1.0e-03 | 2.5e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=1024 d=64 b=4 h=4 fp16 causal | ok | 1.714 | 1.702 to 1.723 | 66.0 | 2.7e-03 | 4.5e-04 |
| PyTorch SDPA | mem_efficient | n=1024 d=64 b=4 h=4 fp16 causal | ok | 0.217 | 0.213 to 0.230 | 2.0 | 9.7e-04 | 2.5e-04 |
| SDPA, math | math | n=1024 d=64 b=4 h=4 fp16 causal | ok | 4.267 | 4.221 to 4.285 | 164.0 | 9.7e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=1024 d=64 b=4 h=4 fp16 causal | ok | 0.183 | 0.182 to 0.227 | 2.0 | 9.7e-04 | 2.5e-04 |
| SDPA, flash |  | n=1024 d=64 b=4 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=1024 d=64 b=4 h=4 fp16 causal | ok | 2.047 | 2.030 to 2.089 | 2.1 | 9.7e-04 | 2.5e-04 |
| Triton FA2 | triton | n=1024 d=64 b=4 h=4 fp16 causal | ok | 2.054 | 2.010 to 2.081 | 2.1 | 9.7e-04 | 2.5e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=64 b=4 h=4 fp16 causal | ok | 7.030 | 7.005 to 7.059 | 260.0 | 2.4e-03 | 4.6e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=64 b=4 h=4 fp16 causal | ok | 0.742 | 0.579 to 0.826 | 4.0 | 1.0e-03 | 2.5e-04 |
| SDPA, math | math | n=2048 d=64 b=4 h=4 fp16 causal | ok | 16.238 | 16.184 to 16.275 | 624.0 | 9.5e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=2048 d=64 b=4 h=4 fp16 causal | ok | 0.818 | 0.663 to 0.850 | 4.0 | 1.0e-03 | 2.5e-04 |
| SDPA, flash |  | n=2048 d=64 b=4 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=2048 d=64 b=4 h=4 fp16 causal | ok | 7.768 | 7.698 to 7.827 | 4.1 | 1.0e-03 | 2.5e-04 |
| Triton FA2 | triton | n=2048 d=64 b=4 h=4 fp16 causal | ok | 7.811 | 7.741 to 7.839 | 4.1 | 1.0e-03 | 2.5e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=64 b=4 h=4 fp16 causal | ok | 30.285 | 30.097 to 30.515 | 1032.0 | 2.1e-03 | 4.7e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=64 b=4 h=4 fp16 causal | ok | 2.988 | 2.584 to 3.297 | 8.0 | 9.1e-04 | 2.5e-04 |
| SDPA, math | math | n=4096 d=64 b=4 h=4 fp16 causal | ok | 64.912 | 64.656 to 65.173 | 2432.1 | 9.1e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=4096 d=64 b=4 h=4 fp16 causal | ok | 3.190 | 2.671 to 3.300 | 8.0 | 9.1e-04 | 2.5e-04 |
| SDPA, flash |  | n=4096 d=64 b=4 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=4096 d=64 b=4 h=4 fp16 causal | ok | 30.337 | 30.209 to 30.429 | 8.2 | 9.1e-04 | 2.5e-04 |
| Triton FA2 | triton | n=4096 d=64 b=4 h=4 fp16 causal | ok | 30.555 | 30.463 to 30.727 | 8.2 | 9.1e-04 | 2.5e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=128 d=128 b=1 h=4 fp16 causal | ok | 0.163 | 0.159 to 0.168 | 0.4 | 1.9e-03 | 4.7e-04 |
| PyTorch SDPA | mem_efficient | n=128 d=128 b=1 h=4 fp16 causal | ok | 0.034 | 0.032 to 0.035 | 0.1 | 9.3e-04 | 2.4e-04 |
| SDPA, math | math | n=128 d=128 b=1 h=4 fp16 causal | ok | 0.473 | 0.362 to 0.544 | 1.8 | 9.3e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=128 d=128 b=1 h=4 fp16 causal | ok | 0.037 | 0.035 to 0.038 | 0.1 | 9.3e-04 | 2.4e-04 |
| SDPA, flash |  | n=128 d=128 b=1 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=128 d=128 b=1 h=4 fp16 causal | ok | 0.185 | 0.184 to 0.189 | 0.1 | 9.3e-04 | 2.4e-04 |
| Triton FA2 | triton | n=128 d=128 b=1 h=4 fp16 causal | ok | 0.186 | 0.182 to 0.190 | 0.1 | 9.3e-04 | 2.4e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=512 d=128 b=1 h=4 fp16 causal | ok | 0.184 | 0.184 to 0.185 | 4.5 | 2.2e-03 | 5.5e-04 |
| PyTorch SDPA | mem_efficient | n=512 d=128 b=1 h=4 fp16 causal | ok | 0.099 | 0.098 to 0.099 | 0.5 | 9.8e-04 | 2.5e-04 |
| SDPA, math | math | n=512 d=128 b=1 h=4 fp16 causal | ok | 0.728 | 0.724 to 0.750 | 14.0 | 9.8e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=512 d=128 b=1 h=4 fp16 causal | ok | 0.099 | 0.099 to 0.101 | 0.5 | 9.8e-04 | 2.5e-04 |
| SDPA, flash |  | n=512 d=128 b=1 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=512 d=128 b=1 h=4 fp16 causal | ok | 1.372 | 1.366 to 1.379 | 0.5 | 9.8e-04 | 2.4e-04 |
| Triton FA2 | triton | n=512 d=128 b=1 h=4 fp16 causal | ok | 1.235 | 1.233 to 1.244 | 0.5 | 9.8e-04 | 2.4e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=1024 d=128 b=1 h=4 fp16 causal | ok | 0.598 | 0.596 to 0.601 | 17.0 | 1.9e-03 | 5.7e-04 |
| PyTorch SDPA | mem_efficient | n=1024 d=128 b=1 h=4 fp16 causal | ok | 0.223 | 0.223 to 0.225 | 1.0 | 8.8e-04 | 2.5e-04 |
| SDPA, math | math | n=1024 d=128 b=1 h=4 fp16 causal | ok | 1.766 | 1.738 to 1.799 | 48.0 | 8.8e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=1024 d=128 b=1 h=4 fp16 causal | ok | 0.224 | 0.223 to 0.226 | 1.0 | 8.8e-04 | 2.5e-04 |
| SDPA, flash |  | n=1024 d=128 b=1 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=1024 d=128 b=1 h=4 fp16 causal | ok | 3.772 | 3.765 to 3.785 | 1.0 | 8.8e-04 | 2.5e-04 |
| Triton FA2 | triton | n=1024 d=128 b=1 h=4 fp16 causal | ok | 2.202 | 2.197 to 2.231 | 1.0 | 8.8e-04 | 2.5e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=128 b=1 h=4 fp16 causal | ok | 1.870 | 1.853 to 1.887 | 66.0 | 1.6e-03 | 5.9e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=128 b=1 h=4 fp16 causal | ok | 0.371 | 0.339 to 0.436 | 2.0 | 9.4e-04 | 2.6e-04 |
| SDPA, math | math | n=2048 d=128 b=1 h=4 fp16 causal | ok | 5.395 | 5.357 to 5.466 | 176.0 | 9.4e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=2048 d=128 b=1 h=4 fp16 causal | ok | 0.399 | 0.341 to 0.423 | 2.0 | 9.4e-04 | 2.6e-04 |
| SDPA, flash |  | n=2048 d=128 b=1 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=2048 d=128 b=1 h=4 fp16 causal | ok | 6.251 | 6.237 to 6.265 | 2.0 | 9.4e-04 | 2.5e-04 |
| Triton FA2 | triton | n=2048 d=128 b=1 h=4 fp16 causal | ok | 6.210 | 6.200 to 6.224 | 2.0 | 9.4e-04 | 2.5e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=128 b=1 h=4 fp16 causal | ok | 8.309 | 8.285 to 8.347 | 260.0 | 1.8e-03 | 6.0e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=128 b=1 h=4 fp16 causal | ok | 1.602 | 1.301 to 1.671 | 4.0 | 7.2e-04 | 2.6e-04 |
| SDPA, math | math | n=4096 d=128 b=1 h=4 fp16 causal | ok | 20.138 | 20.055 to 20.221 | 672.0 | 7.2e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=4096 d=128 b=1 h=4 fp16 causal | ok | 1.510 | 1.155 to 1.710 | 4.0 | 7.2e-04 | 2.6e-04 |
| SDPA, flash |  | n=4096 d=128 b=1 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=4096 d=128 b=1 h=4 fp16 causal | ok | 23.523 | 23.512 to 23.546 | 4.1 | 7.2e-04 | 2.6e-04 |
| Triton FA2 | triton | n=4096 d=128 b=1 h=4 fp16 causal | ok | 23.393 | 23.388 to 23.401 | 4.1 | 7.2e-04 | 2.6e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=128 d=128 b=4 h=4 fp16 causal | ok | 0.159 | 0.157 to 0.166 | 1.5 | 2.2e-03 | 4.8e-04 |
| PyTorch SDPA | mem_efficient | n=128 d=128 b=4 h=4 fp16 causal | ok | 0.032 | 0.031 to 0.034 | 0.5 | 9.8e-04 | 2.4e-04 |
| SDPA, math | math | n=128 d=128 b=4 h=4 fp16 causal | ok | 0.333 | 0.328 to 0.347 | 7.1 | 9.8e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=128 d=128 b=4 h=4 fp16 causal | ok | 0.032 | 0.031 to 0.034 | 0.5 | 9.8e-04 | 2.4e-04 |
| SDPA, flash |  | n=128 d=128 b=4 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=128 d=128 b=4 h=4 fp16 causal | ok | 0.172 | 0.171 to 0.173 | 0.5 | 9.8e-04 | 2.4e-04 |
| Triton FA2 | triton | n=128 d=128 b=4 h=4 fp16 causal | ok | 0.169 | 0.168 to 0.171 | 0.5 | 9.8e-04 | 2.4e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=512 d=128 b=4 h=4 fp16 causal | ok | 0.465 | 0.462 to 0.486 | 18.0 | 2.4e-03 | 5.4e-04 |
| PyTorch SDPA | mem_efficient | n=512 d=128 b=4 h=4 fp16 causal | ok | 0.116 | 0.101 to 0.118 | 2.0 | 9.7e-04 | 2.5e-04 |
| SDPA, math | math | n=512 d=128 b=4 h=4 fp16 causal | ok | 1.410 | 1.302 to 1.490 | 53.0 | 9.7e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=512 d=128 b=4 h=4 fp16 causal | ok | 0.107 | 0.106 to 0.107 | 2.0 | 9.7e-04 | 2.5e-04 |
| SDPA, flash |  | n=512 d=128 b=4 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=512 d=128 b=4 h=4 fp16 causal | ok | 1.753 | 1.745 to 1.763 | 2.0 | 9.7e-04 | 2.5e-04 |
| Triton FA2 | triton | n=512 d=128 b=4 h=4 fp16 causal | ok | 1.738 | 1.729 to 1.743 | 2.0 | 9.7e-04 | 2.5e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=1024 d=128 b=4 h=4 fp16 causal | ok | 1.831 | 1.774 to 1.855 | 68.0 | 2.3e-03 | 5.6e-04 |
| PyTorch SDPA | mem_efficient | n=1024 d=128 b=4 h=4 fp16 causal | ok | 0.363 | 0.346 to 0.453 | 4.0 | 9.5e-04 | 2.5e-04 |
| SDPA, math | math | n=1024 d=128 b=4 h=4 fp16 causal | ok | 5.453 | 5.407 to 5.478 | 180.0 | 9.5e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=1024 d=128 b=4 h=4 fp16 causal | ok | 0.327 | 0.311 to 0.440 | 4.0 | 9.5e-04 | 2.5e-04 |
| SDPA, flash |  | n=1024 d=128 b=4 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=1024 d=128 b=4 h=4 fp16 causal | ok | 6.152 | 6.115 to 6.176 | 4.1 | 9.5e-04 | 2.5e-04 |
| Triton FA2 | triton | n=1024 d=128 b=4 h=4 fp16 causal | ok | 6.070 | 6.051 to 6.079 | 4.1 | 9.5e-04 | 2.5e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=2048 d=128 b=4 h=4 fp16 causal | ok | 7.380 | 7.325 to 7.433 | 264.0 | 2.8e-03 | 5.9e-04 |
| PyTorch SDPA | mem_efficient | n=2048 d=128 b=4 h=4 fp16 causal | ok | 1.555 | 1.124 to 1.760 | 8.0 | 9.8e-04 | 2.5e-04 |
| SDPA, math | math | n=2048 d=128 b=4 h=4 fp16 causal | ok | 20.272 | 20.136 to 20.283 | 656.0 | 9.8e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=2048 d=128 b=4 h=4 fp16 causal | ok | 1.651 | 1.410 to 1.708 | 8.0 | 9.8e-04 | 2.5e-04 |
| SDPA, flash |  | n=2048 d=128 b=4 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=2048 d=128 b=4 h=4 fp16 causal | ok | 23.439 | 23.418 to 23.486 | 8.1 | 9.8e-04 | 2.5e-04 |
| Triton FA2 | triton | n=2048 d=128 b=4 h=4 fp16 causal | ok | 23.331 | 23.292 to 23.352 | 8.1 | 9.8e-04 | 2.5e-04 |
| Explicit PyTorch | matmul+softmax+matmul | n=4096 d=128 b=4 h=4 fp16 causal | ok | 33.237 | 32.825 to 33.524 | 1040.0 | 1.8e-03 | 6.0e-04 |
| PyTorch SDPA | mem_efficient | n=4096 d=128 b=4 h=4 fp16 causal | ok | 6.173 | 6.075 to 6.470 | 16.0 | 9.4e-04 | 2.6e-04 |
| SDPA, math | math | n=4096 d=128 b=4 h=4 fp16 causal | ok | 83.168 | 82.671 to 84.425 | 2496.1 | 9.4e-04 | 2.0e-04 |
| SDPA, memory-efficient | mem_efficient | n=4096 d=128 b=4 h=4 fp16 causal | ok | 6.133 | 6.024 to 6.228 | 16.0 | 9.4e-04 | 2.6e-04 |
| SDPA, flash |  | n=4096 d=128 b=4 h=4 fp16 causal | unsupported: No available kernel. Aborting execution. |  |  |  |  |  |
| Triton FA1 | triton | n=4096 d=128 b=4 h=4 fp16 causal | ok | 91.468 | 91.410 to 91.577 | 16.2 | 9.4e-04 | 2.5e-04 |
| Triton FA2 | triton | n=4096 d=128 b=4 h=4 fp16 causal | ok | 90.884 | 90.844 to 91.011 | 16.2 | 9.4e-04 | 2.5e-04 |
| Explicit PyTorch |  | n=128 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=128 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=128 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=128 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=128 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=128 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=128 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=512 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=512 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=512 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=512 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=512 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=512 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=512 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=1024 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=1024 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=1024 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=1024 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=1024 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=1024 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=1024 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=2048 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=2048 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=2048 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=2048 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=2048 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=2048 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=2048 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=4096 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=4096 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=4096 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=4096 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=4096 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=4096 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=4096 d=64 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=128 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=128 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=128 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=128 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=128 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=128 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=128 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=512 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=512 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=512 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=512 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=512 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=512 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=512 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=1024 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=1024 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=1024 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=1024 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=1024 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=1024 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=1024 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=2048 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=2048 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=2048 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=2048 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=2048 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=2048 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=2048 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=4096 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=4096 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=4096 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=4096 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=4096 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=4096 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=4096 d=64 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=128 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=128 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=128 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=128 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=128 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=128 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=128 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=512 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=512 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=512 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=512 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=512 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=512 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=512 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=1024 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=1024 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=1024 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=1024 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=1024 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=1024 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=1024 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=2048 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=2048 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=2048 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=2048 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=2048 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=2048 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=2048 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=4096 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=4096 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=4096 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=4096 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=4096 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=4096 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=4096 d=128 b=1 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=128 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=128 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=128 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=128 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=128 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=128 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=128 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=512 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=512 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=512 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=512 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=512 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=512 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=512 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=1024 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=1024 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=1024 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=1024 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=1024 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=1024 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=1024 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=2048 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=2048 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=2048 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=2048 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=2048 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=2048 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=2048 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=4096 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=4096 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=4096 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=4096 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=4096 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=4096 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=4096 d=128 b=4 h=4 bf16 full | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=128 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=128 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=128 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=128 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=128 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=128 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=128 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=512 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=512 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=512 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=512 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=512 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=512 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=512 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=1024 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=1024 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=1024 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=1024 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=1024 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=1024 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=1024 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=2048 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=2048 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=2048 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=2048 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=2048 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=2048 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=2048 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=4096 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=4096 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=4096 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=4096 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=4096 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=4096 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=4096 d=64 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=128 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=128 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=128 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=128 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=128 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=128 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=128 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=512 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=512 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=512 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=512 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=512 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=512 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=512 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=1024 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=1024 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=1024 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=1024 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=1024 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=1024 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=1024 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=2048 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=2048 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=2048 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=2048 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=2048 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=2048 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=2048 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=4096 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=4096 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=4096 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=4096 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=4096 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=4096 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=4096 d=64 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=128 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=128 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=128 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=128 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=128 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=128 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=128 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=512 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=512 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=512 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=512 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=512 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=512 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=512 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=1024 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=1024 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=1024 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=1024 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=1024 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=1024 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=1024 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=2048 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=2048 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=2048 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=2048 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=2048 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=2048 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=2048 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=4096 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=4096 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=4096 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=4096 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=4096 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=4096 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=4096 d=128 b=1 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=128 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=128 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=128 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=128 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=128 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=128 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=128 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=512 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=512 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=512 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=512 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=512 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=512 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=512 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=1024 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=1024 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=1024 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=1024 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=1024 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=1024 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=1024 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=2048 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=2048 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=2048 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=2048 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=2048 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=2048 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=2048 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Explicit PyTorch |  | n=4096 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| PyTorch SDPA |  | n=4096 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, math |  | n=4096 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, memory-efficient |  | n=4096 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| SDPA, flash |  | n=4096 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA1 |  | n=4096 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
| Triton FA2 |  | n=4096 d=128 b=4 h=4 bf16 causal | unsupported: this GPU has no native bfloat16 |  |  |  |  |  |
