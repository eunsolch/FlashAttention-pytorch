# Tesla T4, commit 647a292

The first GPU run of this project, on a free Google Colab runtime on 2026-12-23 (UTC). These files are the baseline for later performance work and are not edited.

| | |
|---|---|
| GPU | Tesla T4, compute capability 7.5, driver 580.82.07 |
| Software | Python 3.13.18, PyTorch 2.14.1+cu130, Triton 3.8.0 |
| GPU tests | 249 passed, 0 failed, 113 skipped |
| Benchmark | 240 configurations measured, 320 unsupported (280 bfloat16, 40 flash SDPA) |

Of the skipped tests, 105 need native bfloat16. The other 8 need the C++ extension, which was built later in the same run; its own suite then gave 130 passed and 0 failed.

- `results.jsonl`: one row per configuration, with all 30 raw timing samples
- `results.csv`, `summary.md`: the same rows without samples
- `env.json`: hardware, software and measurement settings
- `latency_fp16.png`, `memory_fp16.png`: drawn from `results.jsonl`
- `gpu-tests.xml`, `gpu-tests.json`: test report and counts
- `extension.json`: result of building the C++ extension

The Colab archive these came from has SHA-256 `e395a36e39caac6471236258f13d0dad63930824e6e269b63c8c08f8bf4ae981`. The only change is that the runtime's random host name was removed from `gpu-tests.xml`.

The methods were timed one after another, and GPU clocks were not recorded. The rows `sdpa` and `sdpa_mem_efficient` ran the same kernel on the same inputs and differ by up to 1.6 times below length 4096 and by less than 7% at 4096, which shows the size of the drift.

To repeat the run, open the [notebook at this commit](https://colab.research.google.com/github/eunsolch/FlashAttention-pytorch/blob/647a292944fe6105aac5af2ad476ec3c70d2a05b/notebooks/flashattention_colab.ipynb) and set `REF` to `647a292944fe6105aac5af2ad476ec3c70d2a05b`.
