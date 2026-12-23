"""Triton kernels that time one part of attention at a time. Used by ``microbench.py``."""
import torch
import triton
import triton.language as tl


@triton.jit
def score_sums_kernel(
    Q, K, OUT, n_ctx,
    HEAD_DIM: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr,
    CHUNK: tl.constexpr, WIDEN: tl.constexpr, MULTIPLY: tl.constexpr,
):
    """The first product of attention without the softmax: OUT[i] = sum over j of q_i . k_j.

    With MULTIPLY off it makes the same reads from GPU memory, including the repeated reads
    of the queries when CHUNK is set, but only adds the values up.
    """
    rows = tl.program_id(1) * BR + tl.arange(0, BR)
    first_row = tl.program_id(0).to(tl.int64) * n_ctx
    first = first_row * HEAD_DIM
    row_exists = rows < n_ctx
    WIDTH: tl.constexpr = CHUNK if CHUNK else HEAD_DIM
    total = tl.zeros([BR], tl.float32)
    if CHUNK == 0:
        q = tl.load(
            Q + first + rows[:, None] * HEAD_DIM + tl.arange(0, HEAD_DIM)[None, :], mask=row_exists[:, None], other=0.0
        )
        if WIDEN:
            q = q.to(tl.float32)
    for j in range(0, tl.cdiv(n_ctx, BC)):
        cols = j * BC + tl.arange(0, BC)
        col_exists = cols < n_ctx
        if MULTIPLY:
            scores = tl.zeros([BR, BC], tl.float32)
        else:  # kept per thread, so that threads synchronise once per key tile
            k_sum = tl.zeros([BC, WIDTH], tl.float32)
            q_sum = tl.zeros([BR, WIDTH], tl.float32)
        for c in range(0, HEAD_DIM // WIDTH):
            channels = c * WIDTH + tl.arange(0, WIDTH)
            k = tl.load(
                K + first + cols[:, None] * HEAD_DIM + channels[None, :], mask=col_exists[:, None], other=0.0
            )
            if WIDEN:
                k = k.to(tl.float32)
            if CHUNK:
                q = tl.load(
                    Q + first + rows[:, None] * HEAD_DIM + channels[None, :], mask=row_exists[:, None], other=0.0
                )
                if WIDEN:
                    q = q.to(tl.float32)
            if MULTIPLY:
                scores = tl.dot(q, tl.trans(k), acc=scores, input_precision="ieee")
            else:
                k_sum += k.to(tl.float32)
                if CHUNK:
                    q_sum += q.to(tl.float32)
        if MULTIPLY:
            total += tl.sum(scores, axis=1)
        else:
            total += tl.sum(tl.sum(k_sum, axis=1), axis=0)
            if CHUNK:
                total += tl.sum(q_sum, axis=1)
    tl.store(OUT + first_row + rows, total, mask=row_exists)


def score_sums(q, k, spec, *, multiply):
    batch, n, head_dim = q.shape
    out = torch.empty((batch, n), device=q.device, dtype=torch.float32)
    score_sums_kernel[(batch, triton.cdiv(n, spec.br))](
        q, k, out, n,
        HEAD_DIM=head_dim, BR=spec.br, BC=spec.bc, CHUNK=spec.chunk, WIDEN=spec.widen, MULTIPLY=multiply,
        num_warps=spec.num_warps,
    )
    return out
