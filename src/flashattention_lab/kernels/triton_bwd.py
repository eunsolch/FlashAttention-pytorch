"""EXPERIMENTAL FlashAttention backward kernel.

Checked in Triton's CPU interpreter and on a Tesla T4, for correctness only. It is not
connected to autograd; call ``fa1_backward_triton_experimental`` directly.
"""
import torch
import triton
import triton.language as tl

from ..common.spec import triton_spec

# At 256 even 16x16 tiles need more shared memory than a T4 or a small Ampere GPU has.
BACKWARD_HEAD_DIMS = (16, 32, 64, 128)


@triton.jit
def attention_bwd_kernel(
    Q, K, V, DO, LSE, CORRECTION, DQ, DK, DV,
    softmax_scale, n_ctx,
    HEAD_DIM: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr, CAUSAL: tl.constexpr,
):
    # One work-group owns one tile of keys, so dK and dV need no synchronisation. Every
    # key tile contributes to dQ, which is therefore accumulated with atomic adds.
    col_start = tl.program_id(1) * BC
    cols = col_start + tl.arange(0, BC)
    channels = tl.arange(0, HEAD_DIM)
    first_row = tl.program_id(0).to(tl.int64) * n_ctx
    first = first_row * HEAD_DIM

    col_exists = cols < n_ctx
    col_offsets = first + cols[:, None] * HEAD_DIM + channels[None, :]
    k = tl.load(K + col_offsets, mask=col_exists[:, None], other=0.0).to(tl.float32)
    v = tl.load(V + col_offsets, mask=col_exists[:, None], other=0.0).to(tl.float32)
    dk = tl.zeros([BC, HEAD_DIM], tl.float32)
    dv = tl.zeros([BC, HEAD_DIM], tl.float32)

    # Query tiles that end before this key tile starts cannot see it when causal.
    if CAUSAL:
        first_tile = col_start // BR
    else:
        first_tile = 0

    for i in range(first_tile, tl.cdiv(n_ctx, BR)):
        rows = i * BR + tl.arange(0, BR)
        row_exists = rows < n_ctx
        row_offsets = first + rows[:, None] * HEAD_DIM + channels[None, :]
        q = tl.load(Q + row_offsets, mask=row_exists[:, None], other=0.0).to(tl.float32)
        do = tl.load(DO + row_offsets, mask=row_exists[:, None], other=0.0).to(tl.float32)
        lse = tl.load(LSE + first_row + rows, mask=row_exists, other=0.0)
        correction = tl.load(CORRECTION + first_row + rows, mask=row_exists, other=0.0)

        # Keys past the end must get weight 0. Their score is 0, so when the real scores
        # are very negative exp(0 - lse) would be inf, and inf * 0 is NaN.
        visible = col_exists[None, :]
        if CAUSAL:
            visible = visible & (cols[None, :] <= rows[:, None])
        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * softmax_scale
        p = tl.exp(tl.where(visible, scores, float("-inf")) - lse[:, None])
        dscore = p * (tl.dot(do, tl.trans(v), input_precision="ieee") - correction[:, None])

        dq = tl.dot(dscore, k, input_precision="ieee") * softmax_scale
        tl.atomic_add(DQ + row_offsets, dq, mask=row_exists[:, None])
        dk += tl.dot(tl.trans(dscore), q, input_precision="ieee") * softmax_scale
        dv += tl.dot(tl.trans(p), do, input_precision="ieee")

    tl.store(DK + col_offsets, dk.to(DK.dtype.element_ty), mask=col_exists[:, None])
    tl.store(DV + col_offsets, dv.to(DV.dtype.element_ty), mask=col_exists[:, None])


def pick_backward_tiles(head_dim):
    """Four float32 products per tile pair need more shared memory than the forward pass."""
    size = 32 if head_dim <= 64 else 16
    return triton_spec(size, size, head_dim)


def attention_backward(q, k, v, o, do, lse, *, causal, softmax_scale, tile=None, dlse=None):
    """Gradients of ``sum(o * do) + sum(lse * dlse)`` for ``(batch, n, d)`` inputs."""
    batch, n, head_dim = q.shape
    if head_dim not in BACKWARD_HEAD_DIMS:
        raise ValueError(f"the backward kernel supports head dimensions {BACKWARD_HEAD_DIMS}, got {head_dim}")
    spec = pick_backward_tiles(head_dim) if tile is None else triton_spec(*tile, head_dim)
    q, k, v, do, lse = (t.contiguous() for t in (q, k, v, do, lse))
    correction = (do.float() * o.float()).sum(-1)
    if dlse is not None:
        correction = correction - dlse.float()
    dq = torch.zeros(q.shape, device=q.device, dtype=torch.float32)  # atomics add to this
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    with torch.cuda.device_of(q):  # Triton launches on the current GPU
        attention_bwd_kernel[(batch, triton.cdiv(n, spec.bc))](
            q, k, v, do, lse, correction, dq, dk, dv,
            softmax_scale, n,
            HEAD_DIM=head_dim, BR=spec.br, BC=spec.bc, CAUSAL=causal,
            num_warps=spec.num_warps,
        )
    return dq.to(q.dtype), dk, dv
