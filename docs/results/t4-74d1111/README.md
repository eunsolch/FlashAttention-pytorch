# Tesla T4, commit 74d1111, Triton 3.8.0

The final GPU run of this project, on a free Google Colab runtime on 2026-12-23 (UTC). It compares the first Triton kernel (commit `647a292`), the same kernel with optimized settings, explicit PyTorch attention and PyTorch SDPA.

| | |
|---|---|
| GPU | Tesla T4, compute capability 7.5, driver 580.82.07 |
| Software | Python 3.13.18, PyTorch 2.14.1+cu130, Triton 3.8.0 |
| GPU tests | 285 passed, 0 failed, 157 skipped (133 need bfloat16, 24 need the C++ extension, which was built later in the run) |
| C++ extension tests | 142 passed (124 on the CPU, 18 on GPU tensors), 113 skipped |
| Benchmark | 40 configurations with 4 methods each, 30 samples per row. The same 40 in bfloat16 are recorded as unsupported |

## Files

| File | Content |
|---|---|
| `results.jsonl` | One row per configuration and method, with every timing sample |
| `results.csv`, `summary.md`, `comparison.md` | The same rows without samples |
| `env.json` | Hardware, software, measurement settings and the settings used |
| `tiles.json` | Every candidate the tuner timed, with samples |
| `microbench.json` | The product alone, the reads alone, and launch overhead |
| `smoke-results.jsonl` | The short benchmark that ran first; a repeat of four configurations |
| `gpu-tests.xml`, `gpu-tests.json` | Test report and counts |
| `extension.json`, `extension-tests.txt` | Build result and test log of the C++ extension |
| `latency_fp16.png`, `memory_fp16.png` | Figures drawn during the run |
| `speedup_fp16.png` | Drawn later from `results.jsonl` with `python -m benchmarks.plotting` |

These come from a Colab archive with SHA-256 `cbf71f64bdb33271148904ce06f30716e10eb9a0a60d4bfcb44d0c6d14c58137`. Some files were renamed. The only change to their content is that the runtime's random host name was removed from `gpu-tests.xml`. The archive's other logs repeat what is in these files and were left out.

## Reading the data

- **The speed-up line in `comparison.md`** covers lengths of 2048 and more. Six shorter configurations are below 1x. They are in the table above that line and in the project README.
- **In `memory_fp16.png`** the SDPA line lies underneath the two Triton lines, because all three need almost the same memory.
- **Quartiles hide an order effect.** Methods are sampled in turn in a fixed cycle. At length 4096 and batch 4, the optimized kernel took 1.05 to 1.37 times longer in the 7 of 30 samples that came directly after SDPA. The raw samples show it.
- **Absolute times** depend on the GPU's clock, which was read only before and after each configuration. Do not combine times from this folder with times from another one.

## Repeat the run

Open the [notebook at this commit](https://colab.research.google.com/github/eunsolch/FlashAttention-pytorch/blob/74d111106d15c829de257a5cd6a92765b4ba887c/notebooks/flashattention_colab.ipynb), set `REF = "74d111106d15c829de257a5cd6a92765b4ba887c"`, choose a T4 GPU and run all cells. The tuner runs again and may pick another setting where two are nearly equal. To use the same settings, pass this folder's `tiles.json` to `benchmarks.run` with `--tiles`.
