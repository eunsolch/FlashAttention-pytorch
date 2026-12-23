// Tiled exact attention written with ATen tensor operations.
//
// This is host C++ that issues several ATen operations per tile. It contains no CUDA
// device code and is not a fused kernel. It runs on whatever device the tensors are on.
#pragma once

#include <torch/extension.h>

#include <optional>
#include <tuple>

// Returns (output in q's dtype, float32 log-sum-exp). Inputs are (batch, n, d).
// renorm_each_block selects the FlashAttention recurrence, which divides by the running
// sum after every key tile, over the FlashAttention-2 one, which divides once at the end.
std::tuple<at::Tensor, at::Tensor> blockwise_forward(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    bool causal,
    double softmax_scale,
    int64_t br,
    int64_t bc,
    bool renorm_each_block);

// Gradients of sum(o * d_o) + sum(lse * d_lse) with respect to q, k and v.
std::tuple<at::Tensor, at::Tensor, at::Tensor> blockwise_backward(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& o,
    const at::Tensor& d_o,
    const at::Tensor& lse,
    const std::optional<at::Tensor>& d_lse,
    bool causal,
    double softmax_scale,
    int64_t br,
    int64_t bc);
