#pragma once

// Closed-form regularized ZCA whitening operator on top of Rank-1 store-wide
// anisotropy projection (P = I - beta * mu_hat * mu_hat^T) for modality-agnostic
// retrieval.
//
// Zero HNSW / vec0 index rebuilds:
//   - Stage 1 (ANN / fast scan over untouched raw stored vectors) uses the
//     exact adjoint query q_ann = norm(P W^2 (r_1(q) - mu_r1)).
//   - Stage 2 rescored candidates (strictly bounded, e.g. top-64 memories +
//     top-64 member candidates) use one batched GEMM U = W * Y followed by
//     column L2-normalization and dot product with q_w = norm(W (r_1(q) - mu_r1)).
//
// Operator build is strictly O(1) in store size N (stride-sampled to <= 8192
// vectors from resident LONG_TERM memories + resident member vectors; zero
// extra SQL reads) and lazy (rebuilt on Ephemeral query or Consolidate only
// when unbuilt, N_total changed by >= max(16, built_count / 10), or mu_hat
// drifted by > 1e-3).

#include "cortext/processor/processor_context.hpp"

#include <Eigen/Dense>

#include <cstddef>
#include <memory>
#include <vector>

namespace cortext::internal
{

struct ZcaWhiteningState
{
  int dim = 0;
  float beta = 0.0f;
  double eps0 = 0.05;
  double adapt_c = 15.0;
  double power = 0.50;
  double eps_eff = 0.0;
  double trace_c = 0.0;
  std::size_t built_total_count = 0;  // true N_total = M + S at build time
  std::size_t built_sample_count = 0; // N_used (<= kMaxSamples)
  Eigen::VectorXf mu_hat_at_build;    // unit LTM mean used for r_1(x)
  Eigen::VectorXf mu_r1;              // residual mean of r_1(x_i)
  Eigen::MatrixXf W;                  // symmetric (d x d) whitening operator
  bool valid = false;
};

} // namespace cortext::internal

namespace cortext::operations::zca_whitening_internal
{

constexpr std::size_t kMinSamples = 16;
constexpr std::size_t kMaxSamples = 8192;
constexpr std::size_t kStage1MinCandidates = 64;

struct Params
{
  double eps0 = 0.05;
  double adapt_c = 15.0;
  double power = 0.50;
};

struct QueryProjection
{
  std::shared_ptr<const internal::ZcaWhiteningState> state;
  Eigen::VectorXf q_w;   // Stage-2 unit whitened query: norm(W (r_1(q) - mu_r1))
  Eigen::VectorXf q_ann; // Stage-1 exact adjoint ANN query: norm(P W^2 (r_1(q) - mu_r1))
};

/// Returns the active ZCA hyperparameters from environment (or defaults).
Params ActiveParams ();

/// Ensures `p_ctx.zca_whitening_state` is built and fresh for `(mu_hat, beta, params)`.
/// Uses resident `p_ctx.retrieval_surface_cache` (LONG_TERM) + resident
/// `p_ctx.member_vector_index` (active rows) with zero SQL reads.
/// Returns nullptr when fewer than kMinSamples (16) vectors are available or
/// decomposition fails (caller gracefully falls back to Rank1_B70).
/// Sets `*rebuilt = true` iff an eigendecomposition was performed this call,
/// and adds elapsed build time (ms) to `*build_ms` when non-null.
std::shared_ptr<const internal::ZcaWhiteningState>
EnsureOperator (ProcessorContext &p_ctx, const Eigen::VectorXf &mu_hat,
                double beta, const Params &params, bool *rebuilt = nullptr,
                double *build_ms = nullptr);

/// Builds Stage-2 whitened query `q_w` and Stage-1 exact adjoint ANN query
/// `q_ann` from an immutable `ZcaWhiteningState` and raw query embedding `query`.
/// Never mutates `query`. Returns false on dimension mismatch or degeneracy.
bool BuildQueryProjection (
    const std::shared_ptr<const internal::ZcaWhiteningState> &state,
    const Eigen::VectorXf &query, QueryProjection &out);

/// Batch-scores `raw_cols.cols()` candidate vectors stored as columns of
/// `raw_cols` (dim x M_cand) in exact ZCA whitened cosine against `query.q_w`.
/// Mutates `raw_cols` in place to hold `r_1(v_j) - mu_r1` before ONE batched
/// GEMM `U = W * raw_cols`. Zero columns yield score 0.0.
void ScoreColumns (const QueryProjection &query, Eigen::MatrixXf &raw_cols,
                   std::vector<double> &out_scores);

/// Exact ZCA whitened cosine for a single candidate vector.
double ScoreSingle (const QueryProjection &query,
                    const Eigen::VectorXf &target);

} // namespace cortext::operations::zca_whitening_internal
