#include "blockwise.h"

#include <algorithm>
#include <limits>

namespace {

using at::Tensor;

constexpr double kNegInf = -std::numeric_limits<double>::infinity();

void check_inputs(const Tensor& q, const Tensor& k, const Tensor& v, int64_t br, int64_t bc) {
  TORCH_CHECK(q.dim() == 3, "q, k and v must be 3-D (batch, n, d), got ", q.dim(), "-D");
  TORCH_CHECK(
      q.sizes() == k.sizes() && q.sizes() == v.sizes(), "q, k and v must have the same shape");
  TORCH_CHECK(br > 0 && bc > 0, "tile sizes must be positive, got ", br, " and ", bc);
}

Tensor rows_of(const Tensor& t, int64_t start, int64_t length) {
  return t.narrow(1, start, length).to(at::kFloat);
}

// Scores of one tile, with keys later than their query set to -inf when causal.
Tensor tile_scores(
    const Tensor& q_tile,
    const Tensor& k_tile,
    double softmax_scale,
    bool causal,
    int64_t row_start,
    int64_t col_start) {
  auto scores = at::matmul(q_tile, k_tile.transpose(1, 2)) * softmax_scale;
  const int64_t rows = scores.size(1), cols = scores.size(2);
  if (!causal || col_start + cols - 1 <= row_start) {
    return scores;
  }
  const auto index = at::TensorOptions().device(scores.device()).dtype(at::kLong);
  auto r = at::arange(row_start, row_start + rows, index).unsqueeze(1);
  auto c = at::arange(col_start, col_start + cols, index).unsqueeze(0);
  return scores.masked_fill(c > r, kNegInf);
}

} // namespace

std::tuple<Tensor, Tensor> blockwise_forward(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    bool causal,
    double softmax_scale,
    int64_t br,
    int64_t bc,
    bool renorm_each_block) {
  at::NoGradGuard no_grad;
  check_inputs(q, k, v, br, bc);
  const int64_t batch = q.size(0), n = q.size(1), d = q.size(2);
  const auto f32 = at::TensorOptions().device(q.device()).dtype(at::kFloat);

  auto o = at::empty({batch, n, d}, q.options());
  auto lse = at::empty({batch, n}, f32);

  for (int64_t row_start = 0; row_start < n; row_start += br) {
    const int64_t rows = std::min(br, n - row_start);
    auto q_tile = rows_of(q, row_start, rows);
    auto m = at::full({batch, rows}, kNegInf, f32);
    auto l = at::zeros({batch, rows}, f32);
    auto out = at::zeros({batch, rows, d}, f32);

    // A causal query tile sees no key tile that starts at or after its own end.
    const int64_t last_key = causal ? row_start + rows : n;
    for (int64_t col_start = 0; col_start < last_key; col_start += bc) {
      const int64_t cols = std::min(bc, n - col_start);
      auto scores = tile_scores(
          q_tile, rows_of(k, col_start, cols), softmax_scale, causal, row_start, col_start);

      auto m_new = at::maximum(m, scores.amax(-1));
      auto p = (scores - m_new.unsqueeze(-1)).exp();
      auto rescale = (m - m_new).exp();
      auto l_new = rescale * l + p.sum(-1);
      auto pv = at::matmul(p, rows_of(v, col_start, cols));
      if (renorm_each_block) {
        out = (rescale * l / l_new).unsqueeze(-1) * out + pv / l_new.unsqueeze(-1);
      } else {
        out = rescale.unsqueeze(-1) * out + pv;
      }
      m = m_new;
      l = l_new;
    }

    o.narrow(1, row_start, rows).copy_(renorm_each_block ? out : out / l.unsqueeze(-1));
    lse.narrow(1, row_start, rows).copy_(m + l.log());
  }
  return {o, lse};
}

std::tuple<Tensor, Tensor, Tensor> blockwise_backward(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& o,
    const Tensor& d_o,
    const Tensor& lse,
    const std::optional<Tensor>& d_lse,
    bool causal,
    double softmax_scale,
    int64_t br,
    int64_t bc) {
  at::NoGradGuard no_grad;
  check_inputs(q, k, v, br, bc);
  const int64_t n = q.size(1);
  const auto f32 = at::TensorOptions().device(q.device()).dtype(at::kFloat);

  auto dq = at::zeros(q.sizes(), f32);
  auto dk = at::zeros(k.sizes(), f32);
  auto dv = at::zeros(v.sizes(), f32);
  auto correction = (d_o.to(at::kFloat) * o.to(at::kFloat)).sum(-1);
  if (d_lse.has_value()) {
    correction = correction - d_lse->to(at::kFloat);
  }

  for (int64_t row_start = 0; row_start < n; row_start += br) {
    const int64_t rows = std::min(br, n - row_start);
    auto q_tile = rows_of(q, row_start, rows);
    auto do_tile = rows_of(d_o, row_start, rows);
    auto lse_tile = lse.narrow(1, row_start, rows).unsqueeze(-1);
    auto correction_tile = correction.narrow(1, row_start, rows).unsqueeze(-1);

    const int64_t last_key = causal ? row_start + rows : n;
    for (int64_t col_start = 0; col_start < last_key; col_start += bc) {
      const int64_t cols = std::min(bc, n - col_start);
      auto k_tile = rows_of(k, col_start, cols);
      auto v_tile = rows_of(v, col_start, cols);
      auto p = (tile_scores(q_tile, k_tile, softmax_scale, causal, row_start, col_start) - lse_tile).exp();
      auto dscore = p * (at::matmul(do_tile, v_tile.transpose(1, 2)) - correction_tile);

      dq.narrow(1, row_start, rows).add_(at::matmul(dscore, k_tile), softmax_scale);
      dk.narrow(1, col_start, cols).add_(at::matmul(dscore.transpose(1, 2), q_tile), softmax_scale);
      dv.narrow(1, col_start, cols).add_(at::matmul(p.transpose(1, 2), do_tile));
    }
  }
  return {dq.to(q.scalar_type()), dk.to(k.scalar_type()), dv.to(v.scalar_type())};
}
