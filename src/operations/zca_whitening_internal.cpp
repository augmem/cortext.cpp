#include "zca_whitening_internal.hpp"

#include "member_vector_index_internal.hpp"
#include "modality_agnostic_config_internal.hpp"

#include "cortext/telemetry/telemetry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cortext::operations::zca_whitening_internal
{
namespace
{

constexpr std::size_t kCovBlockCols = 256;

// Applies unit-normalization followed by Rank-1 projection
// r_1(x) = norm(x_unit - beta * (mu_hat^T x_unit) * mu_hat) in double precision.
bool
ApplyRank1Double (const Eigen::VectorXd &x_raw, const Eigen::VectorXd &mu_hat,
                  double beta, Eigen::VectorXd &out)
{
  const double raw_norm = x_raw.norm ();
  if (!std::isfinite (raw_norm) || raw_norm <= 1e-9)
    {
      return false;
    }
  out = x_raw / raw_norm;
  const double dot_mu = mu_hat.dot (out);
  out.noalias () -= (beta * dot_mu) * mu_hat;
  const double r1_norm = out.norm ();
  if (!std::isfinite (r1_norm) || r1_norm <= 1e-6)
    {
      return false;
    }
  out /= r1_norm;
  return true;
}

bool
ApplyRank1Float (const Eigen::VectorXf &x_raw, const Eigen::VectorXf &mu_hat,
                 float beta, Eigen::VectorXf &out)
{
  const float raw_norm = x_raw.norm ();
  if (!std::isfinite (raw_norm) || raw_norm <= 1e-9f)
    {
      return false;
    }
  out = x_raw / raw_norm;
  const float dot_mu = mu_hat.dot (out);
  out.noalias () -= (beta * dot_mu) * mu_hat;
  const float r1_norm = out.norm ();
  if (!std::isfinite (r1_norm) || r1_norm <= 1e-6f)
    {
      return false;
    }
  out /= r1_norm;
  return true;
}

std::size_t
CountActiveMembers (const internal::MemberVectorIndex *members, int dim)
{
  if (!members || members->dim != dim || members->signal_ids.empty ())
    {
      return 0;
    }
  const std::size_t rows = std::min (
      members->signal_ids.size (),
      std::min (members->scales.size (),
                members->codes.size () / static_cast<std::size_t> (dim)));
  std::size_t active = 0;
  for (std::size_t r = 0; r < rows; ++r)
    {
      if (std::isfinite (members->scales[r]) && members->scales[r] > 0.0f)
        {
          ++active;
        }
    }
  return active;
}

bool
NeedsRebuild (const internal::ZcaWhiteningState *state, int dim, float beta,
              const Params &params, std::size_t n_total,
              const Eigen::VectorXf &mu_hat)
{
  if (!state || !state->valid || state->dim != dim)
    {
      return true;
    }
  if (std::fabs (state->beta - beta) > 1e-5f
      || std::fabs (state->eps0 - params.eps0) > 1e-9
      || std::fabs (state->adapt_c - params.adapt_c) > 1e-9
      || std::fabs (state->power - params.power) > 1e-9)
    {
      return true;
    }
  const std::size_t diff
      = n_total > state->built_total_count
            ? (n_total - state->built_total_count)
            : (state->built_total_count - n_total);
  const std::size_t growth_threshold
      = std::max<std::size_t> (16, state->built_total_count / 10);
  if (diff >= growth_threshold)
    {
      return true;
    }
  if (state->mu_hat_at_build.size () != dim)
    {
      return true;
    }
  const float dot = mu_hat.dot (state->mu_hat_at_build);
  if (!std::isfinite (dot) || (1.0f - dot) > 1e-3f)
    {
      return true;
    }
  return false;
}

} // namespace

Params
ActiveParams ()
{
  Params p;
  p.eps0 = modality_agnostic_internal::ZcaEps0 ();
  p.adapt_c = modality_agnostic_internal::ZcaAdaptC ();
  p.power = modality_agnostic_internal::ZcaPower ();
  return p;
}

std::shared_ptr<const internal::ZcaWhiteningState>
EnsureOperator (ProcessorContext &p_ctx, const Eigen::VectorXf &mu_hat,
                double beta, const Params &params, bool *rebuilt,
                double *build_ms)
{
  if (rebuilt)
    {
      *rebuilt = false;
    }
  const int dim = static_cast<int> (mu_hat.size ());
  const bool valid_params
      = std::isfinite (params.eps0) && params.eps0 > 0.0
        && std::isfinite (params.adapt_c) && params.adapt_c >= 0.0
        && std::isfinite (params.power) && params.power >= 0.0;
  const bool valid_mu
      = dim > 0 && mu_hat.allFinite ()
        && std::fabs (mu_hat.norm () - 1.0f) <= 1e-3f;
  if (!valid_mu || !std::isfinite (beta) || beta <= 0.0 || !valid_params
      || p_ctx.retrieval_surface_cache.empty ())
    {
      p_ctx.ClearZcaWhiteningState ();
      return nullptr;
    }
  const double clamped_beta = std::clamp (beta, 0.0, 1.0);
  const float beta_f = static_cast<float> (clamped_beta);

  // Fast O(1) LTM count + lightweight scan of resident member scales.
  const std::size_t fast_ltm_count
      = (p_ctx.ltm_embedding_sum.size () == dim) ? p_ctx.ltm_embedding_count
                                                 : 0;
  const internal::MemberVectorIndex *members = p_ctx.member_vector_index.get ();
  const std::size_t fast_member_count = CountActiveMembers (members, dim);
  const std::size_t fast_total = fast_ltm_count + fast_member_count;
  if (fast_total < kMinSamples)
    {
      p_ctx.ClearZcaWhiteningState ();
      return nullptr;
    }

  if (!NeedsRebuild (p_ctx.zca_whitening_state.get (), dim, beta_f, params,
                     fast_total, mu_hat))
    {
      return p_ctx.zca_whitening_state;
    }

  const auto started = std::chrono::steady_clock::now ();

  // Collect exact eligible indices from both resident RAM pools (zero SQL).
  std::vector<std::size_t> ltm_indices;
  ltm_indices.reserve (p_ctx.retrieval_surface_cache.size ());
  for (std::size_t i = 0; i < p_ctx.retrieval_surface_cache.size (); ++i)
    {
      const auto &entry = p_ctx.retrieval_surface_cache[i];
      if (entry.kind == "LONG_TERM" && entry.embedding.size () == dim
          && std::isfinite (entry.embedding_norm)
          && entry.embedding_norm > 1e-9f)
        {
          ltm_indices.push_back (i);
        }
    }

  std::vector<std::size_t> member_rows;
  if (members && members->dim == dim && !members->signal_ids.empty ())
    {
      const std::size_t rows = std::min (
          members->signal_ids.size (),
          std::min (members->scales.size (),
                    members->codes.size () / static_cast<std::size_t> (dim)));
      member_rows.reserve (rows);
      for (std::size_t r = 0; r < rows; ++r)
        {
          if (std::isfinite (members->scales[r]) && members->scales[r] > 0.0f)
            {
              member_rows.push_back (r);
            }
        }
    }

  const std::size_t m_count = ltm_indices.size ();
  const std::size_t s_count = member_rows.size ();
  const std::size_t n_total = m_count + s_count;
  if (n_total < kMinSamples)
    {
      p_ctx.ClearZcaWhiteningState ();
      return nullptr;
    }

  const std::size_t n_select = std::min (n_total, kMaxSamples);
  const Eigen::VectorXd mu_hat_d = mu_hat.cast<double> ();

  auto load_sample_r1 = [&] (std::size_t k, Eigen::VectorXd &raw_buf,
                             Eigen::VectorXd &y_out) -> bool {
    const std::size_t pos
        = (n_total <= kMaxSamples)
              ? k
              : static_cast<std::size_t> (
                    (static_cast<std::uint64_t> (k)
                     * static_cast<std::uint64_t> (n_total))
                    / static_cast<std::uint64_t> (n_select));
    if (pos < m_count)
      {
        const auto &entry = p_ctx.retrieval_surface_cache[ltm_indices[pos]];
        raw_buf = entry.embedding.View ().cast<double> ();
        return ApplyRank1Double (raw_buf, mu_hat_d, clamped_beta, y_out);
      }
    const std::size_t row = member_rows[pos - m_count];
    const double scale = static_cast<double> (members->scales[row]);
    const std::int8_t *c
        = members->codes.data () + row * static_cast<std::size_t> (dim);
    for (int i = 0; i < dim; ++i)
      {
        raw_buf[i] = static_cast<double> (c[i]) * scale;
      }
    return ApplyRank1Double (raw_buf, mu_hat_d, clamped_beta, y_out);
  };

  // Pass 1: exact residual mean mu_r1 in double precision.
  Eigen::VectorXd mu_r1_d = Eigen::VectorXd::Zero (dim);
  Eigen::VectorXd raw_buf (dim);
  Eigen::VectorXd y_buf (dim);
  std::size_t n_used = 0;
  for (std::size_t k = 0; k < n_select; ++k)
    {
      if (!load_sample_r1 (k, raw_buf, y_buf))
        {
          continue;
        }
      mu_r1_d += y_buf;
      ++n_used;
    }
  if (n_used < kMinSamples)
    {
      p_ctx.ClearZcaWhiteningState ();
      return nullptr;
    }
  mu_r1_d /= static_cast<double> (n_used);

  // Pass 2: centered covariance C = (1 / N_used) * sum (y_i - mu_r1)(y_i - mu_r1)^T
  // accumulated via blocked Level-3 SYRK in double precision (bounded 1 MB temp RAM).
  Eigen::MatrixXd cov = Eigen::MatrixXd::Zero (dim, dim);
  Eigen::MatrixXd block (dim, static_cast<Eigen::Index> (
                                  std::min (kCovBlockCols, n_used)));
  Eigen::Index block_col = 0;
  for (std::size_t k = 0; k < n_select; ++k)
    {
      if (!load_sample_r1 (k, raw_buf, y_buf))
        {
          continue;
        }
      block.col (block_col) = y_buf - mu_r1_d;
      ++block_col;
      if (block_col == block.cols ())
        {
          cov.selfadjointView<Eigen::Lower> ().rankUpdate (block);
          block_col = 0;
        }
    }
  if (block_col > 0)
    {
      cov.selfadjointView<Eigen::Lower> ().rankUpdate (
          block.leftCols (block_col));
    }
  cov /= static_cast<double> (n_used);
  cov = cov.selfadjointView<Eigen::Lower> ();
  cov = (0.5 * (cov + cov.transpose ())).eval ();

  if (!cov.allFinite ())
    {
      p_ctx.ClearZcaWhiteningState ();
      telemetry::AddCounter (
          "cortext.retrieval.zca.rebuild_failed", 1,
          { telemetry::Attribute::String ("reason", "non_finite_matrix") });
      return nullptr;
    }

  const double trace_c = std::max (cov.trace (), 1e-9);
  const double eps_eff
      = trace_c
        * (params.eps0 + params.adapt_c / static_cast<double> (n_total));
  if (!std::isfinite (eps_eff) || eps_eff <= 0.0)
    {
      p_ctx.ClearZcaWhiteningState ();
      telemetry::AddCounter (
          "cortext.retrieval.zca.rebuild_failed", 1,
          { telemetry::Attribute::String ("reason", "non_finite_eps") });
      return nullptr;
    }

  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver (cov);
  if (solver.info () != Eigen::Success)
    {
      p_ctx.ClearZcaWhiteningState ();
      telemetry::AddCounter (
          "cortext.retrieval.zca.rebuild_failed", 1,
          { telemetry::Attribute::String ("reason", "eigensolver_failed") });
      return nullptr;
    }
  const Eigen::VectorXd evals = solver.eigenvalues ().cwiseMax (0.0);
  const Eigen::VectorXd inv_p
      = (evals.array () + eps_eff).pow (-params.power).matrix ();
  const Eigen::MatrixXd &evecs = solver.eigenvectors ();
  Eigen::MatrixXd w_d (dim, dim);
  w_d.noalias () = (evecs * inv_p.asDiagonal ()) * evecs.transpose ();
  w_d = (0.5 * (w_d + w_d.transpose ())).eval ();

  auto next = std::make_shared<internal::ZcaWhiteningState> ();
  next->dim = dim;
  next->beta = beta_f;
  next->eps0 = params.eps0;
  next->adapt_c = params.adapt_c;
  next->power = params.power;
  next->eps_eff = eps_eff;
  next->trace_c = trace_c;
  next->built_total_count = n_total;
  next->built_sample_count = n_used;
  next->mu_hat_at_build = mu_hat;
  next->mu_r1 = mu_r1_d.cast<float> ();
  next->W = w_d.cast<float> ();
  if (!next->W.allFinite () || !next->mu_r1.allFinite ())
    {
      p_ctx.ClearZcaWhiteningState ();
      telemetry::AddCounter (
          "cortext.retrieval.zca.rebuild_failed", 1,
          { telemetry::Attribute::String ("reason", "non_finite_matrix") });
      return nullptr;
    }
  next->valid = true;

  p_ctx.zca_whitening_state = next;

  const double elapsed_ms
      = std::chrono::duration<double, std::milli> (
            std::chrono::steady_clock::now () - started)
            .count ();
  if (rebuilt)
    {
      *rebuilt = true;
    }
  if (build_ms)
    {
      *build_ms += elapsed_ms;
    }

  telemetry::AddCounter ("cortext.retrieval.zca_rebuilds_total", 1);
  telemetry::RecordHistogram ("cortext.retrieval.zca_eps_eff", next->eps_eff);
  return next;
}

bool
BuildQueryProjection (
    const std::shared_ptr<const internal::ZcaWhiteningState> &state,
    const Eigen::VectorXf &query, QueryProjection &out)
{
  if (!state || !state->valid || state->dim <= 0
      || query.size () != state->dim || state->W.rows () != state->dim
      || state->W.cols () != state->dim || state->mu_r1.size () != state->dim
      || state->mu_hat_at_build.size () != state->dim)
    {
      return false;
    }

  Eigen::VectorXf q_r1;
  if (!ApplyRank1Float (query, state->mu_hat_at_build, state->beta, q_r1))
    {
      return false;
    }
  const Eigen::VectorXf q_c = q_r1 - state->mu_r1;

  Eigen::VectorXf w_qc (state->dim);
  w_qc.noalias () = state->W * q_c;
  const float qw_norm = w_qc.norm ();
  if (!std::isfinite (qw_norm) || qw_norm <= 1e-6f)
    {
      return false;
    }
  out.q_w = w_qc / qw_norm;

  // Exact adjoint ANN query: t = W(W q_c), q_ann = norm(t - beta (mu_hat^T t) mu_hat).
  Eigen::VectorXf t (state->dim);
  t.noalias () = state->W * w_qc;
  const float t_dot_mu = state->mu_hat_at_build.dot (t);
  t.noalias () -= (state->beta * t_dot_mu) * state->mu_hat_at_build;
  const float qann_norm = t.norm ();
  if (!std::isfinite (qann_norm) || qann_norm <= 1e-6f)
    {
      return false;
    }
  out.q_ann = t / qann_norm;
  out.state = state;
  return true;
}

void
ScoreColumns (const QueryProjection &query, Eigen::MatrixXf &raw_cols,
              std::vector<double> &out_scores)
{
  const Eigen::Index m_cand = raw_cols.cols ();
  out_scores.assign (static_cast<std::size_t> (m_cand), 0.0);
  if (m_cand <= 0 || !query.state || !query.state->valid
      || raw_cols.rows () != query.state->dim)
    {
      return;
    }

  const auto &st = *query.state;
  std::vector<std::uint8_t> valid (static_cast<std::size_t> (m_cand), 0);
  Eigen::Index any_valid = 0;
  for (Eigen::Index j = 0; j < m_cand; ++j)
    {
      auto col = raw_cols.col (j);
      const float raw_norm = col.norm ();
      if (!std::isfinite (raw_norm) || raw_norm <= 1e-9f)
        {
          col.setZero ();
          continue;
        }
      col /= raw_norm;
      const float dot_mu = st.mu_hat_at_build.dot (col);
      col.noalias () -= (st.beta * dot_mu) * st.mu_hat_at_build;
      const float r1_norm = col.norm ();
      if (!std::isfinite (r1_norm) || r1_norm <= 1e-6f)
        {
          col.setZero ();
          continue;
        }
      col /= r1_norm;
      col -= st.mu_r1;
      valid[static_cast<std::size_t> (j)] = 1;
      ++any_valid;
    }

  if (any_valid == 0)
    {
      return;
    }

  // ONE batched GEMM U = W * Y for all candidates.
  Eigen::MatrixXf u (st.dim, m_cand);
  u.noalias () = st.W * raw_cols;

  for (Eigen::Index j = 0; j < m_cand; ++j)
    {
      if (!valid[static_cast<std::size_t> (j)])
        {
          continue;
        }
      const float u_norm = u.col (j).norm ();
      if (!std::isfinite (u_norm) || u_norm <= 1e-6f)
        {
          continue;
        }
      const double score
          = static_cast<double> (query.q_w.dot (u.col (j)) / u_norm);
      if (std::isfinite (score))
        {
          out_scores[static_cast<std::size_t> (j)] = score;
        }
    }
}

double
ScoreSingle (const QueryProjection &query, const Eigen::VectorXf &target)
{
  if (!query.state || !query.state->valid || target.size () != query.state->dim)
    {
      return 0.0;
    }
  const auto &st = *query.state;
  Eigen::VectorXf y;
  if (!ApplyRank1Float (target, st.mu_hat_at_build, st.beta, y))
    {
      return 0.0;
    }
  y -= st.mu_r1;
  Eigen::VectorXf u (st.dim);
  u.noalias () = st.W * y;
  const float u_norm = u.norm ();
  if (!std::isfinite (u_norm) || u_norm <= 1e-6f)
    {
      return 0.0;
    }
  const double score = static_cast<double> (query.q_w.dot (u) / u_norm);
  return std::isfinite (score) ? score : 0.0;
}

} // namespace cortext::operations::zca_whitening_internal
