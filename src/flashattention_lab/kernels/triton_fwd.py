"""Fused FlashAttention forward kernel.

One work-group computes one tile of queries against every key tile: matmul, mask,
softmax and the product with V happen in registers and shared memory, and only the final
output and log-sum-exp are written to GPU memory. No attention matrix is ever stored.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def attention_fwd_kernel(
    Q, K, V, O, LSE,
    softmax_scale, n_ctx,
    HEAD_DIM: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr,
    CAUSAL: tl.constexpr, RENORM: tl.constexpr,
    CHUNK: tl.constexpr, WIDEN: tl.constexpr,
):
    row_start = tl.program_id(1) * BR
    rows = row_start + tl.arange(0, BR)
    channels = tl.arange(0, HEAD_DIM)
    # First element of this batch entry. 64-bit: 2**31 elements is only 4 GB in float16.
    first_row = tl.program_id(0).to(tl.int64) * n_ctx
    first = first_row * HEAD_DIM

    row_exists = rows < n_ctx
    # Queries past the end load as 0, so their softmax stays finite. They are never stored.
    if CHUNK == 0:
        q_ptrs = Q + first + rows[:, None] * HEAD_DIM + channels[None, :]
        q = tl.load(q_ptrs, mask=row_exists[:, None], other=0.0)
        if WIDEN:
            q = q.to(tl.float32)

    m = tl.full([BR], float("-inf"), tl.float32)
    l = tl.zeros([BR], tl.float32)
    out = tl.zeros([BR, HEAD_DIM], tl.float32)

    # Triton has no `break`, so the causal early exit is part of the loop bound.
    if CAUSAL:
        last_key = tl.minimum(row_start + BR, n_ctx)
    else:
        last_key = n_ctx

    for j in range(0, tl.cdiv(last_key, BC)):
        cols = j * BC + tl.arange(0, BC)
        col_exists = cols < n_ctx
        if CHUNK == 0:
            k_ptrs = K + first + cols[:, None] * HEAD_DIM + channels[None, :]
        v_ptrs = V + first + cols[:, None] * HEAD_DIM + channels[None, :]
        if CHUNK == 0:
            k = tl.load(k_ptrs, mask=col_exists[:, None], other=0.0)
            if WIDEN:
                k = k.to(tl.float32)
        v = tl.load(v_ptrs, mask=col_exists[:, None], other=0.0)
        if WIDEN:
            v = v.to(tl.float32)

        # A key past the end must be excluded, not just zeroed: a zero key scores 0, and
        # exp(0) would still take a share of the softmax.
        visible = col_exists[None, :]
        if CAUSAL:
            visible = visible & (cols[None, :] <= rows[:, None])
        # The product accumulates in float32. "ieee" stops Triton from rounding float32
        # operands to TF32, which has only 10 fraction bits.
        if CHUNK == 0:
            scores = tl.dot(q, tl.trans(k), input_precision="ieee") * softmax_scale
        else:
            # Without tensor cores Triton loads the whole inner dimension into registers
            # before it multiplies. Short pieces keep fewer values alive at a time.
            scores = tl.zeros([BR, BC], tl.float32)
            for c in range(0, HEAD_DIM // CHUNK):
                piece = c * CHUNK + tl.arange(0, CHUNK)
                q_ptrs = Q + first + rows[:, None] * HEAD_DIM + piece[None, :]
                k_ptrs = K + first + cols[:, None] * HEAD_DIM + piece[None, :]
                q_piece = tl.load(q_ptrs, mask=row_exists[:, None], other=0.0)
                k_piece = tl.load(k_ptrs, mask=col_exists[:, None], other=0.0)
                if WIDEN:
                    q_piece = q_piece.to(tl.float32)
                    k_piece = k_piece.to(tl.float32)
                scores = tl.dot(q_piece, tl.trans(k_piece), acc=scores, input_precision="ieee")
            scores = scores * softmax_scale
        scores = tl.where(visible, scores, float("-inf"))

        # Key 0 is visible to every query, so m is finite from the first tile onwards and
        # a fully masked later tile contributes exp(-inf) = 0.
        m_new = tl.maximum(m, tl.max(scores, axis=1))
        p = tl.exp(scores - m_new[:, None])
        rescale = tl.exp(m - m_new)
        l_new = rescale * l + tl.sum(p, axis=1)
        if WIDEN:
            pv = tl.dot(p, v, input_precision="ieee")
        else:
            pv = tl.dot(p.to(V.dtype.element_ty), v, input_precision="ieee")
        if RENORM:  # FlashAttention: divide by the running sum after every key tile
            out = (rescale * l / l_new)[:, None] * out + pv / l_new[:, None]
        else:  # FlashAttention-2: keep the output unscaled until the end
            out = rescale[:, None] * out + pv
        m = m_new
        l = l_new

    if not RENORM:
        out = out / l[:, None]

    o_ptrs = O + first + rows[:, None] * HEAD_DIM + channels[None, :]
    tl.store(o_ptrs, out.to(O.dtype.element_ty), mask=row_exists[:, None])
    tl.store(LSE + first_row + rows, m + tl.log(l), mask=row_exists)


def attention_forward(q, k, v, *, causal, softmax_scale, spec, renorm_each_block):
    """Launch the kernel for ``(batch, n, d)`` inputs. Forward only: no graph is recorded."""
    batch, n, head_dim = q.shape
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    o = torch.empty_like(q)
    lse = torch.empty((batch, n), device=q.device, dtype=torch.float32)
    attention_fwd_kernel[(batch, triton.cdiv(n, spec.br))](
        q, k, v, o, lse,
        softmax_scale, n,
        HEAD_DIM=head_dim, BR=spec.br, BC=spec.bc,
        CAUSAL=causal, RENORM=renorm_each_block,
        CHUNK=spec.chunk, WIDEN=spec.widen,
        num_warps=spec.num_warps,
    )
    return o, lse
