# Notes on the FlashAttention paper

Everything on this page is **reported by the paper's authors** in [arXiv 2205.14135](https://arxiv.org/abs/2205.14135) (Dao et al., 2022). None of it was measured with this repository.

The figures are Figures 1 to 3 of that paper. They belong to its authors and are not covered by this repository's MIT licence.

## Main ideas

- **IO-awareness.** On a GPU, moving data to and from high-bandwidth memory (HBM) often takes longer than the arithmetic. The algorithm is organised to reduce that traffic.
- **Tiling.** `Q`, `K` and `V` are split so that each block of attention is computed in on-chip SRAM and the `n x n` matrix is never written to HBM.
- **Recomputation.** The backward pass rebuilds attention blocks from the softmax statistics saved in the forward pass. This does more arithmetic but much less memory access.
- **IO complexity.** FlashAttention needs Θ(N²d²/M) HBM accesses for SRAM size M, against Θ(Nd + N²) for standard attention. The paper also shows that no exact attention algorithm can asymptotically use fewer accesses for *every* M between d and Nd. That is a statement about access counts over a range of sizes, not a proof of optimal memory use on a particular GPU.

![Figure 1 of the paper: memory hierarchy, tiling and GPT-2 attention time](../assets/figure1.png)
*Figure 1, Dao et al., 2022.*

## Reported results

- GPT-2 training up to 3x faster at sequence length 1K, and BERT-large training 15% faster than the MLPerf 1.1 record.
- For GPT-2 medium on an A100, forward and backward (length 1024, head dimension 64, 16 heads, batch size 64):

| | Standard attention | FlashAttention |
|---|---|---|
| GFLOPs | 66.6 | 75.2 |
| HBM reads and writes | 40.3 GB | 4.4 GB |
| Runtime | 41.7 ms | 7.3 ms |

FlashAttention does more arithmetic and is still 5.7 times faster, because it moves about a ninth of the data.

![Figure 2 of the paper: cost comparison, block size and sparsity](../assets/figure2.png)
*Figure 2, Dao et al., 2022.*

- **Block size.** Larger blocks mean fewer HBM accesses. Runtime improves until about 256 and then levels off, because arithmetic becomes the limit.
- **Scaling.** FlashAttention's runtime is still quadratic in sequence length. It beats exact baselines throughout, but approximate methods begin to overtake it between 512 and 1024 tokens.
- **Memory.** Usage grows linearly with sequence length: up to 20 times less than PyTorch's exact attention at the time, and about half of Linformer's at 64K tokens.

![Figure 3 of the paper: runtime and memory against sequence length](../assets/figure3.png)
*Figure 3, Dao et al., 2022.*

## Block-sparse FlashAttention

The paper's extension skips tiles that a fixed sparsity pattern marks as zero. This makes it an *approximate* method. Runtime and the main IO term fall in proportion to the share of tiles kept, and the paper reports it as faster than every method it compared. Its memory footprint is the same as dense FlashAttention's.

It is not implemented in the package. An early, unmaintained version is in `experimental/gpt_notebook_export.py`.

## Historical configuration

Earlier versions of the README listed a GPT-style training configuration (12 layers, model dimension 768, 12 heads, context 512). It belonged to the notebook now in `experimental/`. No trained model or result was kept, several of the listed settings had no effect in that code, and it is not part of this project's claims.
