#include "cortext/operations/graph_retrieval.hpp"
#include "cortext/internal/text_payload.hpp"

#include "constructive_recall_internal.hpp"
#include "cross_modal_index_internal.hpp"
#include "historical_surface_search_cache_internal.hpp"
#include "family_embedding_features_internal.hpp"
#include "../store/memory_text_index_internal.hpp"
#include "retrieval_trace_state.hpp"
#include "member_vector_index_internal.hpp"
#include "modality_agnostic_config_internal.hpp"
#include "standing_memory_internal.hpp"
#include "temporal_seed_internal.hpp"
#include "zca_whitening_internal.hpp"
#include "cortext/core/knobs.hpp"
#include "cortext/core/utils.hpp"
#include "cortext/processor/operation_context.hpp"
#include "cortext/store/store.hpp"
#include "cortext/store/utils.hpp"
#include "cortext/telemetry/telemetry.hpp"
#include "../contiguity_internal.hpp"
#include "../experimental_env.hpp"
#include "../models/aist_late_interaction.hpp"

#include <algorithm>
#include <array>
#include <any>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cortext::operations
{

namespace
{

struct Candidate
{
  long long memory_id = 0;
  long long embedding_id = 0;
  long long start_ts = 0;
  Eigen::VectorXf embedding;
  double seed_score = 0.0;
  double score = 0.0;
};

struct SeedCacheProfile
{
  double distance_ms = 0.0;
  double eligibility_ms = 0.0;
  double sort_ms = 0.0;
  double family_ms = 0.0;
  double family_build_ms = 0.0;
  double family_compare_ms = 0.0;
  double rows_ms = 0.0;
  std::size_t distance_rows = 0;
  std::size_t eligibility_rows = 0;
  std::size_t ranked_rows = 0;
  std::size_t selected_rows = 0;
  std::size_t sqlite_sparse_route_activated_identities = 0;
  std::size_t sqlite_sparse_route_node_rows = 0;
  std::size_t sqlite_sparse_route_activation_snapshot_rows = 0;
  std::size_t sqlite_sparse_route_distance_evaluations = 0;
  std::size_t sqlite_sparse_route_search_effort = 0;
  std::size_t sqlite_sparse_route_search_node_budget = 0;
  std::size_t sqlite_sparse_route_restart_rows = 0;
  std::size_t sqlite_sparse_route_dirty_rows = 0;
  int sqlite_sparse_route_search_failure_code = 0;
  bool sparse_route_used = false;
  bool sparse_exact_fallback = false;
};

struct FamilyExactComparisonBudget
{
  std::size_t used = 0;
  std::size_t limit = 0;
  bool record_trace = true;
};

thread_local FamilyExactComparisonBudget *g_family_exact_comparison_budget
    = nullptr;

class ScopedFamilyExactComparisonCounter
{
public:
  explicit ScopedFamilyExactComparisonCounter (
      FamilyExactComparisonBudget *budget)
      : previous_ (g_family_exact_comparison_budget)
  {
    g_family_exact_comparison_budget = budget;
  }

  ~ScopedFamilyExactComparisonCounter ()
  {
    g_family_exact_comparison_budget = previous_;
  }

private:
  FamilyExactComparisonBudget *previous_ = nullptr;
};

void
AddSeedCachePhaseTime (SeedCacheProfile *profile,
                       double SeedCacheProfile::*field,
                       std::chrono::steady_clock::time_point started)
{
  if (profile)
    {
      profile->*field += std::chrono::duration<double, std::milli> (
                             std::chrono::steady_clock::now () - started)
                             .count ();
    }
}


double
Cosine (const Eigen::VectorXf &a, const Eigen::VectorXf &b)
{
  if (a.size () == 0 || b.size () == 0 || a.size () != b.size ())
    {
      return 0.0;
    }
  const double denom = static_cast<double> (a.norm () * b.norm ());
  if (denom <= 1e-12)
    {
      return 0.0;
    }
  return static_cast<double> (a.dot (b)) / denom;
}

struct Rank1AnisotropyProjection
{
  Eigen::VectorXf mu_hat;
  Eigen::VectorXf q_proj;
  double beta = 0.0;
  double q_proj_dot_mu = 0.0;
  double beta_quad = 0.0; // beta * (2 - beta)
};

template <typename Derived>
double
CosineCentered (const Rank1AnisotropyProjection &proj,
                const Eigen::MatrixBase<Derived> &target)
{
  if (proj.q_proj.size () == 0 || target.size () != proj.q_proj.size ())
    {
      return 0.0;
    }
  const double dot_qv = static_cast<double> (proj.q_proj.dot (target));
  const double dot_muv = static_cast<double> (proj.mu_hat.dot (target));
  const double norm_sq = static_cast<double> (target.squaredNorm ());
  const double num = dot_qv - proj.beta * dot_muv * proj.q_proj_dot_mu;
  const double denom_sq = norm_sq - proj.beta_quad * dot_muv * dot_muv;
  if (!(denom_sq > 1e-12))
    {
      return 0.0;
    }
  return num / std::sqrt (denom_sq);
}

bool
TryBuildRank1Projection (const ProcessorContext &p_ctx,
                         const Eigen::VectorXf &query, double beta,
                         Rank1AnisotropyProjection &out)
{
  if (beta <= 0.0 || query.size () <= 0)
    {
      return false;
    }
  const double clamped_beta = std::clamp (beta, 0.0, 1.0);
  if (!historical_surface_search_cache_internal::TryUnitMean (
          p_ctx, static_cast<int> (query.size ()), out.mu_hat))
    {
      return false;
    }
  const float q_dot_mu = out.mu_hat.dot (query);
  Eigen::VectorXf q_prime
      = query - static_cast<float> (clamped_beta) * q_dot_mu * out.mu_hat;
  const float q_prime_norm = q_prime.norm ();
  if (!std::isfinite (q_prime_norm) || q_prime_norm <= 1e-6f)
    {
      return false;
    }
  out.q_proj = q_prime / q_prime_norm;
  out.beta = clamped_beta;
  out.q_proj_dot_mu = static_cast<double> (out.q_proj.dot (out.mu_hat));
  out.beta_quad = clamped_beta * (2.0 - clamped_beta);
  return true;
}

inline float
CosineDistanceToUnitQuery (const Eigen::VectorXf &unit_query,
                           const internal::SharedEmbedding &target)
{
  const float n = target.Norm ();
  if (!std::isfinite (n) || n <= 1e-9f)
    {
      return 2.0f;
    }
  return 1.0f - (unit_query.dot (target.View ()) / n);
}

template <typename EmbeddingAccessor, typename TieBreakLess>
std::unordered_map<std::size_t, double>
ApplyZcaStage2Rescore (
    std::vector<historical_surface_search_cache_internal::RankedEntry> &ranked,
    const zca_whitening_internal::QueryProjection &zca,
    std::size_t stage1_top_k, int embedding_dim,
    EmbeddingAccessor &&embedding_of, TieBreakLess &&tie_break_less,
    double *zca_rescore_ms)
{
  std::unordered_map<std::size_t, double> zca_scores;
  if (ranked.empty () || !zca.state || !zca.state->valid || embedding_dim <= 0)
    {
      return zca_scores;
    }

  const auto by_stage1 = [&tie_break_less] (
      const historical_surface_search_cache_internal::RankedEntry &a,
      const historical_surface_search_cache_internal::RankedEntry &b) {
    if (a.distance != b.distance)
      {
        return a.distance < b.distance;
      }
    return tie_break_less (a.index, b.index);
  };

  const std::size_t k_s1 = std::min (ranked.size (), stage1_top_k);
  if (k_s1 < ranked.size ())
    {
      std::nth_element (ranked.begin (),
                        ranked.begin () + static_cast<std::ptrdiff_t> (k_s1),
                        ranked.end (), by_stage1);
    }

  const auto rescore_started = std::chrono::steady_clock::now ();
  Eigen::MatrixXf cols (embedding_dim, static_cast<Eigen::Index> (k_s1));
  for (std::size_t j = 0; j < k_s1; ++j)
    {
      cols.col (static_cast<Eigen::Index> (j))
          = embedding_of (ranked[j].index);
    }
  std::vector<double> scores;
  zca_whitening_internal::ScoreColumns (zca, cols, scores);
  if (zca_rescore_ms != nullptr)
    {
      *zca_rescore_ms += std::chrono::duration<double, std::milli> (
                             std::chrono::steady_clock::now ()
                             - rescore_started)
                             .count ();
    }

  zca_scores.reserve (k_s1);
  for (std::size_t j = 0; j < k_s1; ++j)
    {
      zca_scores.emplace (ranked[j].index, scores[j]);
      ranked[j].distance = 1.0f - static_cast<float> (scores[j]);
    }
  // Keep any non-rescored tail strictly after all Stage-2 rescored entries
  // (Stage-2 distance lies in [0, 2]; tail lies in [3, +inf)).
  for (std::size_t j = k_s1; j < ranked.size (); ++j)
    {
      ranked[j].distance = 3.0f + std::max (0.0f, ranked[j].distance);
    }
  return zca_scores;
}

bool
AnyToEmbedding (const std::any &value, int expected_dim, Eigen::VectorXf &out)
{
  if (value.type () == typeid (std::vector<float>))
    {
      const auto &vec = std::any_cast<const std::vector<float> &> (value);
      if (expected_dim > 0 && static_cast<int> (vec.size ()) != expected_dim)
        {
          return false;
        }
      out.resize (static_cast<Eigen::Index> (vec.size ()));
      for (std::size_t i = 0; i < vec.size (); ++i)
        {
          out[static_cast<Eigen::Index> (i)] = vec[i];
        }
      return out.size () > 0;
    }
  if (value.type () == typeid (Eigen::VectorXf))
    {
      out = std::any_cast<Eigen::VectorXf> (value);
      return out.size () > 0
             && (expected_dim <= 0 || out.size () == expected_dim);
    }
  if (expected_dim > 0 && core::DecodeFloatBlob (value, expected_dim, out))
    {
      return true;
    }
  return false;
}

long long
AnyLongLong (const std::map<std::string, std::any> &row,
             const std::string &key)
{
  auto it = row.find (key);
  if (it == row.end ())
    {
      return 0;
    }
  return cortext::store::AnyToLongLong (it->second).value_or (0);
}

std::vector<float>
ToFloatVector (const Eigen::VectorXf &v)
{
  std::vector<float> out;
  out.resize (static_cast<std::size_t> (v.size ()));
  for (int i = 0; i < v.size (); ++i)
    {
      out[static_cast<std::size_t> (i)] = v[i];
    }
  return out;
}

std::vector<float>
ToFloatVector (const internal::SharedEmbedding &v)
{
  return std::vector<float> (v.data (), v.data () + v.size ());
}

long long
LoadCurrentSurfaceEmbeddingId (Transaction &tx, long long memory_id,
                               long long fallback_embedding_id)
{
  const auto latest = constructive_recall::LoadLatestReconstruction (
      tx, memory_id);
  auto rows = tx.Execute (
      "SELECT embedding_id, created_at "
      "FROM current_memory_embeddings WHERE memory_id = ?",
      { memory_id });
  if (!rows.empty () && rows[0].count ("embedding_id") == 1)
    {
      const long long embedding_id = cortext::store::AnyToLongLong (
          rows[0].at ("embedding_id")).value_or (0);
      const bool current_surface_fresh
          = !latest.has_value () || embedding_id == latest->embedding_id;
      if (embedding_id > 0 && current_surface_fresh)
        {
          return embedding_id;
        }
    }
  if (latest.has_value () && latest->embedding_id > 0)
    {
      return latest->embedding_id;
    }
  return fallback_embedding_id;
}

bool
RefreshCandidateToCurrentSurface (Transaction &tx, Candidate &candidate,
                                  int embedding_dim)
{
  if (auto current = constructive_recall::LoadCurrentEmbedding (
          tx, candidate.memory_id, candidate.embedding_id, embedding_dim))
    {
      candidate.embedding_id = LoadCurrentSurfaceEmbeddingId (
          tx, candidate.memory_id, candidate.embedding_id);
      candidate.embedding = std::move (*current);
      return true;
    }
  return false;
}

bool
RefreshCandidateFromProcessorSurface (const ProcessorContext &p_ctx,
                                      Candidate &candidate,
                                      int embedding_dim)
{
  const auto it = p_ctx.retrieval_surface_index.find (candidate.memory_id);
  if (it == p_ctx.retrieval_surface_index.end ()
      || it->second >= p_ctx.retrieval_surface_cache.size ())
    {
      return false;
    }
  const auto &entry = p_ctx.retrieval_surface_cache[it->second];
  if (entry.embedding_id <= 0 || entry.embedding.size () != embedding_dim)
    {
      return false;
    }
  candidate.embedding_id = entry.embedding_id;
  candidate.embedding = entry.embedding.ToVector ();
  return true;
}

void
AppendUniqueRows (
    std::vector<std::map<std::string, std::any>> &rows,
    std::vector<std::map<std::string, std::any>> extra_rows,
    std::unordered_set<long long> &seen_memory_ids)
{
  for (auto &row : extra_rows)
    {
      const long long memory_id = AnyLongLong (row, "memory_id");
      if (memory_id <= 0 || !seen_memory_ids.insert (memory_id).second)
        {
          continue;
        }
      rows.push_back (std::move (row));
    }
}

using FamilyEmbeddingFeatures = family_embedding_features_internal::Features;
constexpr std::size_t kFamilyNormBlockCount
    = family_embedding_features_internal::kNormBlockCount;

FamilyEmbeddingFeatures
BuildFamilyEmbeddingFeatures (const Eigen::VectorXf &embedding)
{
  return family_embedding_features_internal::Build (embedding);
}

FamilyEmbeddingFeatures
BuildFamilyEmbeddingFeatures (const internal::SharedEmbedding &embedding)
{
  return family_embedding_features_internal::Build (embedding.data (),
                                                    embedding.size ());
}

class FamilyRepresentativeIndex
{
public:
  explicit FamilyRepresentativeIndex (double duplicate_threshold)
      : duplicate_threshold_ (
            core::Clamp (duplicate_threshold, -1.0, 1.0))
  {
  }

  bool
  IsDuplicate (const FamilyEmbeddingFeatures &candidate) const
  {
    if (candidate.normalized.size () <= 0)
      {
        return false;
      }
    for (const auto &representative : representatives_)
      {
        if (representative.normalized.size () != candidate.normalized.size ())
          {
            continue;
          }
        const double max_squared_distance
            = candidate.normalized_squared_norm
              + representative.normalized_squared_norm
              - 2.0 * duplicate_threshold_;
        double partial_squared_distance = 0.0;
        bool exceeds_distance_bound = false;
        constexpr double kBoundRoundoff = 1e-7;
        constexpr Eigen::Index kBlockSize = 16;
        for (Eigen::Index begin = 0;
             begin < candidate.normalized.size (); begin += kBlockSize)
          {
            const Eigen::Index count = std::min (
                kBlockSize, candidate.normalized.size () - begin);
            partial_squared_distance
                += (candidate.normalized.segment (begin, count)
                        .cast<double> ()
                    - representative.normalized.segment (begin, count)
                          .cast<double> ())
                       .squaredNorm ();
            if (partial_squared_distance
                > max_squared_distance + kBoundRoundoff)
              {
                exceeds_distance_bound = true;
                break;
              }
          }
        if (exceeds_distance_bound)
          {
            continue;
          }
        double cosine_upper_bound = 0.0;
        for (std::size_t block = 0; block < kFamilyNormBlockCount; ++block)
          {
            cosine_upper_bound += candidate.block_norms[block]
                                  * representative.block_norms[block];
          }
        if (candidate.has_hadamard_features
            && representative.has_hadamard_features)
          {
            double hadamard_upper_bound = 0.0;
            for (std::size_t block = 0; block < kFamilyNormBlockCount;
                 ++block)
              {
                hadamard_upper_bound
                    += candidate.hadamard_block_norms[block]
                       * representative.hadamard_block_norms[block];
              }
            cosine_upper_bound
              = std::min (cosine_upper_bound, hadamard_upper_bound);
          }
        if (cosine_upper_bound + kBoundRoundoff < duplicate_threshold_)
          {
            continue;
          }

        if (g_family_exact_comparison_budget
            && g_family_exact_comparison_budget->used
                   >= g_family_exact_comparison_budget->limit)
          {
            // The candidate remains eligible when the bounded duplicate test
            // cannot make another exact comparison. Output cardinality and
            // ranking remain independently bounded downstream.
            return false;
          }
        if (g_family_exact_comparison_budget)
          ++g_family_exact_comparison_budget->used;
#ifdef CORTEXT_TESTING
        if (!g_family_exact_comparison_budget
            || g_family_exact_comparison_budget->record_trace)
          retrieval_trace::IncrementLastFamilyExactComparisonCount ();
#endif
        double cosine = 0.0;
        for (Eigen::Index dimension = 0;
             dimension < candidate.normalized.size (); ++dimension)
          {
            cosine += static_cast<double> (candidate.normalized[dimension])
                      * static_cast<double> (
                          representative.normalized[dimension]);
          }
        if (cosine >= duplicate_threshold_)
          {
            return true;
          }
      }
    return false;
  }

  void
  Add (FamilyEmbeddingFeatures features)
  {
    representatives_.push_back (std::move (features));
  }

private:
  double duplicate_threshold_ = 1.0;
  std::vector<FamilyEmbeddingFeatures> representatives_;
};

template <typename EntryAccessor>
void
CollapseRankedFamilies (
    std::vector<historical_surface_search_cache_internal::RankedEntry> &ranked,
    double duplicate_threshold, int candidate_limit, EntryAccessor entry_at,
    SeedCacheProfile *profile = nullptr)
{
  std::vector<historical_surface_search_cache_internal::RankedEntry> selected;
  selected.reserve (std::min<std::size_t> (
      ranked.size (),
      static_cast<std::size_t> (std::max (0, candidate_limit))));
  FamilyRepresentativeIndex families (duplicate_threshold);
  for (const auto &candidate : ranked)
    {
      if (static_cast<int> (selected.size ()) >= candidate_limit)
        {
          break;
      }
      const auto &entry = entry_at (candidate.index);
      const auto build_started = std::chrono::steady_clock::now ();
      auto features = [&] {
        if constexpr (std::is_same_v<
                          std::remove_cvref_t<decltype (entry)>,
                          historical_surface_search_cache_internal::Entry>)
          return historical_surface_search_cache_internal::FamilyFeatures (
              entry);
        return BuildFamilyEmbeddingFeatures (entry.embedding);
      } ();
      AddSeedCachePhaseTime (profile, &SeedCacheProfile::family_build_ms,
                             build_started);
      const auto compare_started = std::chrono::steady_clock::now ();
      const bool duplicate = families.IsDuplicate (features);
      AddSeedCachePhaseTime (profile, &SeedCacheProfile::family_compare_ms,
                             compare_started);
      if (duplicate)
        {
          continue;
        }
      families.Add (std::move (features));
      selected.push_back (candidate);
    }
  ranked = std::move (selected);
}

std::optional<std::vector<std::map<std::string, std::any>>>
LoadHistoricalSeedRowsFromCache (
    const ProcessorContext &p_ctx, const Eigen::VectorXf &query_embedding,
    long long exclusion_ts, int candidate_limit,
    double duplicate_threshold, SeedCacheProfile *profile,
    const Rank1AnisotropyProjection *anisotropy = nullptr,
    double *rank1_proj_ms = nullptr,
    const zca_whitening_internal::QueryProjection *zca = nullptr,
    std::size_t zca_stage1_top_k = zca_whitening_internal::kStage1MinCandidates,
    double *zca_rescore_ms = nullptr)
{
  const auto state
      = historical_surface_search_cache_internal::Find (p_ctx);
  const std::size_t embedding_count = state ? state->entries.size () : 0;
  const int embedding_dim = static_cast<int> (query_embedding.size ());
  if (!state || state->recovery_failed || embedding_dim <= 0
      || candidate_limit <= 0
      || state->embedding_dim != embedding_dim)
    {
      return std::nullopt;
    }

  const bool reference_full_distance_scan
      = profile && cortext::internal::experimental_env::Flag (
                       "CORTEXT_PROFILE_GRAPH_FULL_DISTANCE_SCAN");
  auto &distance_scratch = state->distance_scratch;
  if (reference_full_distance_scan)
    {
      const auto distance_started = std::chrono::steady_clock::now ();
      distance_scratch.resize (embedding_count);
      for (std::size_t index = 0; index < embedding_count; ++index)
        distance_scratch[index]
            = zca != nullptr
                  ? CosineDistanceToUnitQuery (
                        zca->q_ann, state->entries[index].embedding)
                  : anisotropy != nullptr
                        ? (1.0f
                           - static_cast<float> (CosineCentered (
                               *anisotropy,
                               state->entries[index].embedding.View ())))
                        : historical_surface_search_cache_internal::
                              RowSquaredDistance (
                                  state->entries[index].embedding,
                                  query_embedding);
      if (zca == nullptr && anisotropy != nullptr && rank1_proj_ms != nullptr)
        *rank1_proj_ms += std::chrono::duration<double, std::milli> (
                              std::chrono::steady_clock::now ()
                              - distance_started)
                              .count ();
      profile->distance_rows += embedding_count;
      AddSeedCachePhaseTime (profile, &SeedCacheProfile::distance_ms,
                             distance_started);
    }
  const auto eligibility_started = std::chrono::steady_clock::now ();
  auto &ranked = state->ranked_scratch;
  ranked.clear ();
  ranked.reserve (state->long_term_entry_indices.size ());
  const std::size_t eligibility_count
      = reference_full_distance_scan ? embedding_count
                                     : state->long_term_entry_indices.size ();
  for (std::size_t candidate_index = 0; candidate_index < eligibility_count;
       ++candidate_index)
    {
      const std::size_t index
          = reference_full_distance_scan
                ? candidate_index
                : state->long_term_entry_indices[candidate_index];
      if (index >= embedding_count)
        {
          return std::nullopt;
        }
      const auto &entry = state->entries[index];
      if (entry.embedding_id <= 0 || entry.embedding.size () != embedding_dim)
        {
          return std::nullopt;
        }
      const auto eligible_reference = std::find_if (
          entry.memory_references.begin (), entry.memory_references.end (),
          [&] (const auto &reference) {
            return reference.memory_id > 0
                   && reference.kind == "LONG_TERM"
                   && reference.start_ts < exclusion_ts
                   && state->current_memory_index.count (
                          reference.memory_id)
                          == 0;
          });
      if (eligible_reference == entry.memory_references.end ())
        {
          continue;
        }
      ranked.push_back (
          { index, reference_full_distance_scan ? distance_scratch[index]
                                                : 0.0f });
    }
  if (profile)
    {
      profile->eligibility_rows += eligibility_count;
      profile->ranked_rows += ranked.size ();
    }
  AddSeedCachePhaseTime (profile, &SeedCacheProfile::eligibility_ms,
                         eligibility_started);
  if (!reference_full_distance_scan)
    {
      const auto distance_started = std::chrono::steady_clock::now ();
      for (auto &candidate : ranked)
        {
          candidate.distance
              = zca != nullptr
                    ? CosineDistanceToUnitQuery (
                          zca->q_ann, state->entries[candidate.index].embedding)
                    : anisotropy != nullptr
                          ? (1.0f
                             - static_cast<float> (CosineCentered (
                                 *anisotropy,
                                 state->entries[candidate.index]
                                     .embedding.View ())))
                          : historical_surface_search_cache_internal::
                                RowBlockSquaredDistance (
                                    state->entries[candidate.index].embedding,
                                    query_embedding);
        }
      if (zca == nullptr && anisotropy != nullptr && rank1_proj_ms != nullptr)
        *rank1_proj_ms += std::chrono::duration<double, std::milli> (
                              std::chrono::steady_clock::now ()
                              - distance_started)
                              .count ();
      if (profile)
        profile->distance_rows += ranked.size ();
      AddSeedCachePhaseTime (profile, &SeedCacheProfile::distance_ms,
                             distance_started);
    }
  std::unordered_map<std::size_t, double> zca_scores;
  if (zca != nullptr)
    {
      zca_scores = ApplyZcaStage2Rescore (
          ranked, *zca, zca_stage1_top_k, embedding_dim,
          [&state] (std::size_t idx) {
            return state->entries[idx].embedding.View ();
          },
          [&state] (std::size_t a, std::size_t b) {
            return state->entries[a].embedding_id
                   < state->entries[b].embedding_id;
          },
          zca_rescore_ms);
    }
  auto by_distance = [&state] (
                         const historical_surface_search_cache_internal::RankedEntry &a,
                         const historical_surface_search_cache_internal::RankedEntry &b) {
    if (a.distance != b.distance)
      {
        return a.distance < b.distance;
      }
    return state->entries[a.index].embedding_id
           < state->entries[b.index].embedding_id;
  };
  const auto sort_started = std::chrono::steady_clock::now ();
  std::sort (ranked.begin (), ranked.end (), by_distance);
  AddSeedCachePhaseTime (profile, &SeedCacheProfile::sort_ms, sort_started);
  const auto family_started = std::chrono::steady_clock::now ();
  CollapseRankedFamilies (
      ranked, duplicate_threshold, candidate_limit,
      [&state] (std::size_t candidate_index) -> const auto & {
        return state->entries[candidate_index];
      },
      profile);
  if (profile)
    profile->selected_rows += ranked.size ();
  AddSeedCachePhaseTime (profile, &SeedCacheProfile::family_ms,
                         family_started);

  const auto rows_started = std::chrono::steady_clock::now ();
  std::vector<std::map<std::string, std::any>> rows;
  rows.reserve (ranked.size ());
  for (const auto &candidate : ranked)
    {
      const auto &entry = state->entries[candidate.index];
      const auto eligible_reference = std::find_if (
          entry.memory_references.begin (), entry.memory_references.end (),
          [&] (const auto &reference) {
            return reference.memory_id > 0
                   && reference.kind == "LONG_TERM"
                   && reference.start_ts < exclusion_ts
                   && state->current_memory_index.count (
                          reference.memory_id)
                          == 0;
          });
      if (eligible_reference == entry.memory_references.end ())
        {
          continue;
        }
      std::map<std::string, std::any> row {
        { "memory_id", eligible_reference->memory_id },
        { "embedding_id", entry.embedding_id },
        { "start_ts", eligible_reference->start_ts },
        { "embedding", ToFloatVector (entry.embedding) }
      };
      if (const auto zca_it = zca_scores.find (candidate.index);
          zca_it != zca_scores.end ())
        {
          row.emplace ("zca_score", zca_it->second);
        }
      rows.push_back (std::move (row));
    }
  AddSeedCachePhaseTime (profile, &SeedCacheProfile::rows_ms, rows_started);
  return rows;
}

std::optional<std::vector<std::map<std::string, std::any>>>
LoadCurrentSeedRowsFromCacheRoute (
    Store *store, const ProcessorContext &p_ctx,
    const Eigen::VectorXf &query_embedding,
    long long exclusion_ts, int candidate_limit,
    double duplicate_threshold, SeedCacheProfile *profile,
    bool sparse_route_enabled,
    bool sqlite_sparse_route_enabled,
    std::size_t sparse_route_capacity,
    const Rank1AnisotropyProjection *anisotropy = nullptr,
    double *rank1_proj_ms = nullptr,
    const zca_whitening_internal::QueryProjection *zca = nullptr,
    std::size_t zca_stage1_top_k = zca_whitening_internal::kStage1MinCandidates,
    double *zca_rescore_ms = nullptr)
{
  const auto state
      = historical_surface_search_cache_internal::Find (p_ctx);
  const std::size_t entry_count = state ? state->current_entries.size () : 0;
  const int embedding_dim = static_cast<int> (query_embedding.size ());
  if (!state || state->recovery_failed || embedding_dim <= 0
      || candidate_limit <= 0
      || state->embedding_dim != embedding_dim)
    {
      return std::nullopt;
    }
  if (entry_count == 0)
    {
      return std::vector<std::map<std::string, std::any>>{};
    }

  const bool use_sparse_route
      = sparse_route_enabled && entry_count > sparse_route_capacity;
  std::vector<std::size_t> candidate_indices;
  if (use_sparse_route)
    {
      auto mutable_state
          = historical_surface_search_cache_internal::FindMutable (p_ctx);
      auto sqlite_route
          = mutable_state && store && sqlite_sparse_route_enabled
                ? historical_surface_search_cache_internal::
                      OpenSQLiteSparseRoute (*mutable_state, *store)
                : nullptr;
      auto route
          = mutable_state && !sqlite_route && !sqlite_sparse_route_enabled
                ? historical_surface_search_cache_internal::EnsureSparseRoute (
                      *mutable_state)
                : nullptr;
      if (sqlite_route)
        {
          const auto dirty_rows = historical_surface_search_cache_internal::
              StageSQLiteSparseRouteDirtyForSearch (
                  *mutable_state, *sqlite_route);
          if (!dirty_rows)
            return std::nullopt;
          if (profile)
            {
              profile->sqlite_sparse_route_dirty_rows = *dirty_rows;
              profile->sqlite_sparse_route_search_effort
                  = sqlite_route->ActivationSearchEffort ();
              profile->sqlite_sparse_route_search_node_budget
                  = sqlite_route->ActivationSearchNodeBudget ();
            }
        }
      const std::size_t route_k
          = zca != nullptr
                ? std::max (sparse_route_capacity, zca_stage1_top_k)
                : sparse_route_capacity;
      const auto memory_ids = sqlite_route
                                  ? sqlite_route->SearchActivated (
                                      query_embedding)
                              : route
                                  ? route->Search (query_embedding, route_k)
                                  : std::nullopt;
      if (!memory_ids)
        {
          if (profile && sqlite_route)
            profile->sqlite_sparse_route_search_failure_code
                = sqlite_route->LastSearchFailureCode ();
          return std::nullopt;
        }
      if (profile)
        {
          profile->sparse_route_used = true;
          profile->sqlite_sparse_route_activated_identities
              = memory_ids->size ();
        }
      if (profile && sqlite_route)
        {
          profile->sqlite_sparse_route_node_rows
              = sqlite_route->LastSearchNodeRows ();
          profile->sqlite_sparse_route_activation_snapshot_rows
              = sqlite_route->LastActivationSnapshotRows ();
          profile->sqlite_sparse_route_distance_evaluations
              = sqlite_route->LastSearchDistanceEvaluations ();
          profile->sqlite_sparse_route_restart_rows
              = sqlite_route->RestartRowsLoaded ();
        }
      candidate_indices.reserve (memory_ids->size ());
      for (const long long memory_id : *memory_ids)
        {
          const auto index = state->current_memory_index.find (memory_id);
          if (index == state->current_memory_index.end ()
              || index->second >= entry_count)
            return std::nullopt;
          candidate_indices.push_back (index->second);
        }
    }

  const auto distance_started = std::chrono::steady_clock::now ();
  auto &distance_scratch = state->distance_scratch;
  if (!use_sparse_route && zca == nullptr)
    {
      distance_scratch.resize (entry_count);
      if (anisotropy != nullptr)
        {
          const auto rescore_started = std::chrono::steady_clock::now ();
          for (std::size_t index = 0; index < entry_count; ++index)
            distance_scratch[index]
                = 1.0f
                  - static_cast<float> (CosineCentered (
                      *anisotropy,
                      state->current_entries[index].embedding.View ()));
          if (rank1_proj_ms != nullptr)
            *rank1_proj_ms += std::chrono::duration<double, std::milli> (
                                  std::chrono::steady_clock::now ()
                                  - rescore_started)
                                  .count ();
        }
      else
        {
          for (std::size_t index = 0; index < entry_count; ++index)
            distance_scratch[index]
                = (state->current_entries[index].embedding.View ()
                   - query_embedding)
                      .squaredNorm ();
        }
    }
  if (profile)
    profile->distance_rows
        += use_sparse_route ? candidate_indices.size () : entry_count;
  AddSeedCachePhaseTime (profile, &SeedCacheProfile::distance_ms,
                         distance_started);
  const auto eligibility_started = std::chrono::steady_clock::now ();
  auto &ranked = state->ranked_scratch;
  ranked.clear ();
  ranked.reserve (use_sparse_route ? candidate_indices.size ()
                                   : entry_count);
  const std::size_t eligibility_count
      = use_sparse_route ? candidate_indices.size () : entry_count;
  const auto sparse_rescore_started = std::chrono::steady_clock::now ();
  for (std::size_t candidate_index = 0;
       candidate_index < eligibility_count; ++candidate_index)
    {
      const std::size_t index = use_sparse_route
                                    ? candidate_indices[candidate_index]
                                    : candidate_index;
      const auto &entry = state->current_entries[index];
      if (entry.memory_id <= 0 || entry.embedding_id <= 0
          || entry.embedding.size () != embedding_dim)
        return std::nullopt;
      const auto surface_it = p_ctx.retrieval_surface_index.find (
          entry.memory_id);
      if (surface_it == p_ctx.retrieval_surface_index.end ()
          || surface_it->second >= p_ctx.retrieval_surface_cache.size ())
        return std::nullopt;
      const auto &surface = p_ctx.retrieval_surface_cache[surface_it->second];
      if (surface.kind != "LONG_TERM" || !surface.vector_seed_eligible
          || surface.start_ts >= exclusion_ts)
        continue;
      const float distance
          = zca != nullptr
                ? CosineDistanceToUnitQuery (zca->q_ann, entry.embedding)
                : use_sparse_route
                      ? (anisotropy != nullptr
                             ? (1.0f
                                - static_cast<float> (CosineCentered (
                                    *anisotropy, entry.embedding.View ())))
                             : (entry.embedding.View () - query_embedding)
                                   .squaredNorm ())
                      : distance_scratch[index];
      ranked.push_back ({ index, distance });
    }
  if (use_sparse_route && zca == nullptr && anisotropy != nullptr
      && rank1_proj_ms != nullptr)
    *rank1_proj_ms += std::chrono::duration<double, std::milli> (
                          std::chrono::steady_clock::now ()
                          - sparse_rescore_started)
                          .count ();
  if (profile)
    {
      profile->eligibility_rows += eligibility_count;
      profile->ranked_rows += ranked.size ();
    }
  AddSeedCachePhaseTime (profile, &SeedCacheProfile::eligibility_ms,
                         eligibility_started);
  // Sparse activation is candidate generation, not an eligibility-complete
  // seed surface. Ineligible ASSOCIATION rows can consume activated slots;
  // underfill must therefore fall through to the exact SQL path.
  if (use_sparse_route
      && ranked.size () < static_cast<std::size_t> (candidate_limit))
    return std::nullopt;
  std::unordered_map<std::size_t, double> zca_scores;
  if (zca != nullptr)
    {
      zca_scores = ApplyZcaStage2Rescore (
          ranked, *zca, zca_stage1_top_k, embedding_dim,
          [&state] (std::size_t idx) {
            return state->current_entries[idx].embedding.View ();
          },
          [&state] (std::size_t a, std::size_t b) {
            return state->current_entries[a].memory_id
                   < state->current_entries[b].memory_id;
          },
          zca_rescore_ms);
    }
  auto by_distance = [&state] (
                         const historical_surface_search_cache_internal::RankedEntry &a,
                         const historical_surface_search_cache_internal::RankedEntry &b) {
    if (a.distance != b.distance)
      {
        return a.distance < b.distance;
      }
    return state->current_entries[a.index].memory_id
           < state->current_entries[b.index].memory_id;
  };
  const auto sort_started = std::chrono::steady_clock::now ();
  std::sort (ranked.begin (), ranked.end (), by_distance);
  AddSeedCachePhaseTime (profile, &SeedCacheProfile::sort_ms, sort_started);
  const auto family_started = std::chrono::steady_clock::now ();
  CollapseRankedFamilies (
      ranked, duplicate_threshold, candidate_limit,
      [&state] (std::size_t candidate_index) -> const auto & {
        return state->current_entries[candidate_index];
      },
      profile);
  // Sparse activation is not family-complete either. Multiple activated rows
  // can collapse to one semantic family, so re-check completeness after the
  // exact family filter before certifying the cache result. Returning no
  // cache result reopens the complete processor-surface or SQL seed path.
  if (use_sparse_route
      && ranked.size () < static_cast<std::size_t> (candidate_limit))
    return std::nullopt;
  if (profile)
    profile->selected_rows += ranked.size ();
  AddSeedCachePhaseTime (profile, &SeedCacheProfile::family_ms,
                         family_started);

  const auto rows_started = std::chrono::steady_clock::now ();
  std::vector<std::map<std::string, std::any>> rows;
  rows.reserve (ranked.size ());
  for (const auto &candidate : ranked)
    {
      const auto &entry = state->current_entries[candidate.index];
      const auto surface_it = p_ctx.retrieval_surface_index.find (
          entry.memory_id);
      if (surface_it == p_ctx.retrieval_surface_index.end ()
          || surface_it->second >= p_ctx.retrieval_surface_cache.size ())
        {
          return std::nullopt;
        }
      const auto &surface = p_ctx.retrieval_surface_cache[surface_it->second];
      std::map<std::string, std::any> row {
        { "memory_id", entry.memory_id },
        { "embedding_id", entry.embedding_id },
        { "start_ts", surface.start_ts },
        { "embedding", ToFloatVector (entry.embedding) }
      };
      if (const auto zca_it = zca_scores.find (candidate.index);
          zca_it != zca_scores.end ())
        {
          row.emplace ("zca_score", zca_it->second);
        }
      rows.push_back (std::move (row));
    }
  AddSeedCachePhaseTime (profile, &SeedCacheProfile::rows_ms, rows_started);
  return rows;
}

/// Seed rows from the authoritative current-surface cache. Sparse
/// activation is candidate generation: when it cannot certify a complete
/// seed set (dirty journal overflow, no published route while a backfill
/// runs, search miss, or eligibility/family underfill), the fail-closed
/// answer is the exact scan over the same in-memory current entries. The
/// caller's SQL seed path stays reserved for an unusable cache; reopening it
/// here re-scanned the whole store, with per-row superseded-id string
/// membership, on every ingest once underfill became routine.
std::optional<std::vector<std::map<std::string, std::any>>>
LoadCurrentSeedRowsFromCache (
    Store *store, const ProcessorContext &p_ctx,
    const Eigen::VectorXf &query_embedding,
    long long exclusion_ts, int candidate_limit,
    double duplicate_threshold, SeedCacheProfile *profile,
    bool sparse_route_enabled,
    bool sqlite_sparse_route_enabled,
    std::size_t sparse_route_capacity,
    const Rank1AnisotropyProjection *anisotropy = nullptr,
    double *rank1_proj_ms = nullptr,
    const zca_whitening_internal::QueryProjection *zca = nullptr,
    std::size_t zca_stage1_top_k = zca_whitening_internal::kStage1MinCandidates,
    double *zca_rescore_ms = nullptr)
{
  auto rows = LoadCurrentSeedRowsFromCacheRoute (
      store, p_ctx, query_embedding, exclusion_ts, candidate_limit,
      duplicate_threshold, profile,
      sparse_route_enabled, sqlite_sparse_route_enabled,
      sparse_route_capacity, anisotropy, rank1_proj_ms, zca, zca_stage1_top_k,
      zca_rescore_ms);
  if (rows || !sparse_route_enabled)
    return rows;
  if (profile)
    profile->sparse_exact_fallback = true;
  return LoadCurrentSeedRowsFromCacheRoute (
      store, p_ctx, query_embedding, exclusion_ts, candidate_limit,
      duplicate_threshold, profile, false, false,
      sparse_route_capacity, anisotropy, rank1_proj_ms, zca, zca_stage1_top_k,
      zca_rescore_ms);
}

std::optional<std::vector<std::map<std::string, std::any>>>
LoadCurrentSeedRowsFromProcessorSurface (
    const ProcessorContext &p_ctx, const Eigen::VectorXf &query_embedding,
    long long exclusion_ts, int candidate_limit,
    double duplicate_threshold,
    const Rank1AnisotropyProjection *anisotropy = nullptr,
    double *rank1_proj_ms = nullptr,
    const zca_whitening_internal::QueryProjection *zca = nullptr,
    std::size_t zca_stage1_top_k = zca_whitening_internal::kStage1MinCandidates,
    double *zca_rescore_ms = nullptr)
{
  const int embedding_dim = static_cast<int> (query_embedding.size ());
  if (embedding_dim <= 0 || candidate_limit <= 0)
    {
      return std::nullopt;
    }

  std::vector<historical_surface_search_cache_internal::RankedEntry> ranked;
  ranked.reserve (p_ctx.retrieval_surface_cache.size ());
  const auto rescore_started = std::chrono::steady_clock::now ();
  for (std::size_t index = 0; index < p_ctx.retrieval_surface_cache.size ();
      ++index)
    {
      const auto &surface = p_ctx.retrieval_surface_cache[index];
      if (surface.kind != "LONG_TERM" || !surface.vector_seed_eligible
          || surface.start_ts >= exclusion_ts)
        {
          continue;
        }
      if (surface.memory_id <= 0 || surface.embedding_id <= 0
          || surface.embedding.size () != embedding_dim)
        {
          return std::nullopt;
        }
      const float distance
          = zca != nullptr
                ? (surface.embedding_norm > 1e-9f
                       ? (1.0f
                          - zca->q_ann.dot (surface.embedding.View ())
                                / surface.embedding_norm)
                       : 2.0f)
                : anisotropy != nullptr
                      ? (1.0f
                         - static_cast<float> (CosineCentered (
                             *anisotropy, surface.embedding.View ())))
                      : (surface.embedding.View () - query_embedding)
                            .squaredNorm ();
      ranked.push_back ({ index, distance });
    }
  if (zca == nullptr && anisotropy != nullptr && rank1_proj_ms != nullptr)
    *rank1_proj_ms += std::chrono::duration<double, std::milli> (
                          std::chrono::steady_clock::now () - rescore_started)
                          .count ();
  std::unordered_map<std::size_t, double> zca_scores;
  if (zca != nullptr)
    {
      zca_scores = ApplyZcaStage2Rescore (
          ranked, *zca, zca_stage1_top_k, embedding_dim,
          [&p_ctx] (std::size_t idx) {
            return p_ctx.retrieval_surface_cache[idx].embedding.View ();
          },
          [&p_ctx] (std::size_t a, std::size_t b) {
            return p_ctx.retrieval_surface_cache[a].memory_id
                   < p_ctx.retrieval_surface_cache[b].memory_id;
          },
          zca_rescore_ms);
    }
  std::sort (ranked.begin (), ranked.end (), [&p_ctx] (const auto &a,
                                                        const auto &b) {
    if (a.distance != b.distance)
      {
        return a.distance < b.distance;
      }
    return p_ctx.retrieval_surface_cache[a.index].memory_id
           < p_ctx.retrieval_surface_cache[b.index].memory_id;
  });
  CollapseRankedFamilies (
      ranked, duplicate_threshold, candidate_limit,
      [&p_ctx] (std::size_t candidate_index) -> const auto & {
        return p_ctx.retrieval_surface_cache[candidate_index];
      });

  std::vector<std::map<std::string, std::any>> rows;
  rows.reserve (ranked.size ());
  for (const auto &candidate : ranked)
    {
      const auto &surface
          = p_ctx.retrieval_surface_cache[candidate.index];
      std::map<std::string, std::any> row {
        { "memory_id", surface.memory_id },
        { "embedding_id", surface.embedding_id },
        { "start_ts", surface.start_ts },
        { "embedding", ToFloatVector (surface.embedding) }
      };
      if (const auto zca_it = zca_scores.find (candidate.index);
          zca_it != zca_scores.end ())
        {
          row.emplace ("zca_score", zca_it->second);
        }
      rows.push_back (std::move (row));
    }
  return rows;
}

bool
RebuildCurrentSearchCacheFromProcessorSurface (ProcessorContext &p_ctx)
{
  const auto prior_state
      = historical_surface_search_cache_internal::Find (p_ctx);
  if (!prior_state || !prior_state->processor_surface_complete)
    {
      return false;
    }
  const bool current_surface_database_current
      = prior_state->current_surface_database_current;
  std::vector<historical_surface_search_cache_internal::Entry>
      current_entries;
  current_entries.reserve (p_ctx.retrieval_surface_cache.size ());
  for (const auto &surface : p_ctx.retrieval_surface_cache)
    {
      if ((surface.kind != "LONG_TERM" && surface.kind != "ASSOCIATION")
          || (surface.kind == "LONG_TERM"
              && !surface.vector_seed_eligible))
        {
          continue;
        }
      if (surface.memory_id <= 0 || surface.embedding_id <= 0
          || surface.embedding.size () <= 0)
        {
          return false;
        }
      const long long base_embedding_id
          = historical_surface_search_cache_internal::BaseEmbeddingIdForMemory (
              p_ctx, surface.memory_id, 0);
      if (base_embedding_id <= 0)
        return false;
      current_entries.push_back (
          { surface.embedding_id, surface.memory_id, 0, std::string (),
            std::string (), surface.embedding, base_embedding_id });
    }
  if (!historical_surface_search_cache_internal::Reset (
          p_ctx, {}, std::move (current_entries)))
    {
      return false;
    }
  historical_surface_search_cache_internal::SetCurrentSurfaceDatabaseCurrent (
      p_ctx, current_surface_database_current);
  historical_surface_search_cache_internal::SetProcessorSurfaceComplete (
      p_ctx, true);
  return true;
}

bool
RebuildSurfaceSearchCache (Transaction &tx, ProcessorContext &p_ctx,
                           int embedding_dim)
{
  try
    {
      auto embedding_rows = tx.Execute (
          "SELECT e.embedding_id, e.embedding, "
          "       COALESCE(m.memory_id, 0) AS memory_id, "
          "       COALESCE(m.start_ts, 0) AS start_ts, "
          "       COALESCE(m.kind, '') AS kind, "
          "       COALESCE(m.source_id, '') AS source_id "
          "FROM embeddings e "
          "LEFT JOIN memories m ON m.embedding_id = e.embedding_id "
          "  AND m.kind IN ('LONG_TERM', 'ASSOCIATION') "
          "ORDER BY e.embedding_id, COALESCE(m.start_ts, 0), m.memory_id");
      std::vector<historical_surface_search_cache_internal::Entry>
          historical_entries;
      historical_entries.reserve (embedding_rows.size ());
      for (const auto &row : embedding_rows)
        {
          const auto embedding_it = row.find ("embedding");
          Eigen::VectorXf embedding;
          if (embedding_it == row.end ()
              || !AnyToEmbedding (embedding_it->second, embedding_dim,
                                  embedding))
            {
              return false;
            }
          const auto string_value = [&row] (const std::string &key) {
            const auto it = row.find (key);
            return it != row.end () && it->second.type () == typeid (std::string)
                       ? std::any_cast<std::string> (it->second)
                       : std::string ();
          };
          historical_entries.push_back (
              { AnyLongLong (row, "embedding_id"),
                AnyLongLong (row, "memory_id"),
                AnyLongLong (row, "start_ts"), string_value ("kind"),
                string_value ("source_id"),
                internal::SharedEmbedding (embedding) });
        }

      auto current_rows = tx.Execute (
          "SELECT m.memory_id, m.embedding_id AS base_embedding_id, "
          "       m.start_ts, m.kind, m.source_id, "
          "       CASE WHEN ?1 != 0 "
          "            THEN COALESCE(latest_r.embedding_id, "
          "                          cme.embedding_id, m.embedding_id) "
          "            ELSE m.embedding_id END AS embedding_id, "
          "       CASE WHEN ?1 != 0 "
          "            THEN COALESCE(latest_e.embedding, cme.embedding, "
          "                          base_e.embedding) "
          "            ELSE base_e.embedding END AS embedding "
          "FROM memories m "
          "LEFT JOIN memory_reconstructions latest_r "
          "  ON latest_r.reconstruction_id = ("
          "    SELECT MAX(mr2.reconstruction_id) "
          "    FROM memory_reconstructions mr2 "
          "    WHERE mr2.memory_id = m.memory_id"
          "  ) "
          "LEFT JOIN embeddings latest_e "
          "  ON latest_e.embedding_id = latest_r.embedding_id "
          "LEFT JOIN current_memory_embeddings cme "
          "  ON cme.memory_id = m.memory_id "
          "JOIN embeddings base_e ON base_e.embedding_id = m.embedding_id "
          "WHERE m.kind IN ('LONG_TERM', 'ASSOCIATION') "
          "ORDER BY m.memory_id",
          { constructive_recall::Disabled () ? 0 : 1 });
      std::vector<historical_surface_search_cache_internal::Entry>
          current_entries;
      current_entries.reserve (current_rows.size ());
      for (const auto &row : current_rows)
        {
          const auto embedding_it = row.find ("embedding");
          Eigen::VectorXf embedding;
          if (embedding_it == row.end ()
              || !AnyToEmbedding (embedding_it->second, embedding_dim,
                                  embedding))
            {
              return false;
            }
          current_entries.push_back (
              { AnyLongLong (row, "embedding_id"),
                AnyLongLong (row, "memory_id"),
                AnyLongLong (row, "start_ts"),
                std::any_cast<std::string> (row.at ("kind")),
                std::any_cast<std::string> (row.at ("source_id")),
                internal::SharedEmbedding (embedding),
                AnyLongLong (row, "base_embedding_id") });
        }
      bool current_surface_database_current = true;
      if (!constructive_recall::Disabled ())
        {
          current_surface_database_current
              = tx.Execute (
                      "SELECT 1 AS stale "
                      "FROM memory_reconstructions mr "
                      "LEFT JOIN current_memory_embeddings cme "
                      "  ON cme.memory_id = mr.memory_id "
                      "WHERE mr.reconstruction_id = ("
                      "  SELECT MAX(mr2.reconstruction_id) "
                      "  FROM memory_reconstructions mr2 "
                      "  WHERE mr2.memory_id = mr.memory_id"
                      ") "
                      "AND (cme.memory_id IS NULL "
                      "     OR cme.embedding_id != mr.embedding_id) "
                      "LIMIT 1",
                      {})
                    .empty ();
        }
      if (!historical_surface_search_cache_internal::Reset (
              p_ctx, std::move (historical_entries),
              std::move (current_entries)))
        {
          return false;
        }
      historical_surface_search_cache_internal::
          SetCurrentSurfaceDatabaseCurrent (
              p_ctx, current_surface_database_current);
      return true;
    }
  catch (const std::exception &e)
    {
      telemetry::LogDebug (
          "cortext.graph_retrieval.cache_rebuild_unavailable",
          { telemetry::Attribute::String ("error", e.what ()) });
      return false;
    }
}

std::vector<std::map<std::string, std::any>>
LoadEligibleSeedRowsFromSqlFallback (
    Transaction &tx, const Eigen::VectorXf &query_embedding,
    long long exclusion_ts, int candidate_limit, int materialization_limit,
    double duplicate_threshold, bool constructive_recall_enabled,
    bool current_surface_database_current)
{
  std::vector<std::map<std::string, std::any>> selected;
  selected.reserve (static_cast<std::size_t> (std::max (0, candidate_limit)));
  if (candidate_limit <= 0 || materialization_limit <= 0
      || query_embedding.size () <= 0)
    {
      return selected;
    }

  std::unordered_set<long long> seen_memory_ids;
  FamilyRepresentativeIndex families (duplicate_threshold);
  const bool use_latest_reconstructions
      = constructive_recall_enabled && !current_surface_database_current;
  std::size_t row_offset = 0;
#ifdef CORTEXT_TESTING
  std::size_t materialized_row_count = 0;
#endif
  while (static_cast<int> (selected.size ()) < candidate_limit)
    {
      std::string query;
      std::vector<std::any> params;
      if (use_latest_reconstructions)
        {
          query = "WITH latest_reconstruction AS ("
      "  SELECT memory_id, MAX(reconstruction_id) AS reconstruction_id "
      "  FROM memory_reconstructions GROUP BY memory_id"
      "), reconstructed_eligible AS ("
      "  SELECT m.memory_id, mr.embedding_id, m.start_ts, "
      "         e.embedding, vec_distance_l2(e.embedding, ?1) AS distance "
      "  FROM latest_reconstruction latest "
      "  JOIN memory_reconstructions mr "
      "    ON mr.reconstruction_id = latest.reconstruction_id "
      "  JOIN embeddings e ON e.embedding_id = mr.embedding_id "
      "  JOIN memories m ON m.memory_id = latest.memory_id "
      "  WHERE m.kind = 'LONG_TERM' "
      "    AND COALESCE(m.start_ts, 0) < ?2"
      "), current_eligible AS ("
      "  SELECT m.memory_id, cme.embedding_id, m.start_ts, cme.embedding, "
      "         vec_distance_l2(cme.embedding, ?1) AS distance "
      "  FROM current_memory_embeddings cme "
      "  JOIN memories m ON m.memory_id = cme.memory_id "
      "  WHERE m.kind = 'LONG_TERM' "
      "    AND COALESCE(m.start_ts, 0) < ?2 "
      "    AND NOT EXISTS ("
      "      SELECT 1 FROM latest_reconstruction latest "
      "      WHERE latest.memory_id = m.memory_id"
      "    )"
      "), historical_eligible AS ("
      "  SELECT m.memory_id, m.embedding_id, m.start_ts, "
      "         e.embedding, "
      "         vec_distance_l2(e.embedding, ?1) AS distance "
      "  FROM memories m "
      "  JOIN embeddings e ON e.embedding_id = m.embedding_id "
      "  WHERE m.kind = 'LONG_TERM' "
      "    AND COALESCE(m.start_ts, 0) < ?2 "
      "    AND NOT EXISTS ("
      "      SELECT 1 FROM current_memory_embeddings cme2 "
      "      WHERE cme2.memory_id = m.memory_id"
      "    ) "
      "    AND NOT EXISTS ("
      "      SELECT 1 FROM latest_reconstruction latest2 "
      "      WHERE latest2.memory_id = m.memory_id"
      "    )"
      "), historical_ranked AS ("
      "  SELECT memory_id, embedding_id, start_ts, embedding, distance, "
      "         ROW_NUMBER() OVER ("
      "           PARTITION BY embedding "
      "           ORDER BY start_ts ASC, memory_id ASC"
      "         ) AS reference_rank "
      "  FROM historical_eligible"
      "), eligible AS ("
      "  SELECT memory_id, embedding_id, start_ts, embedding, distance "
      "  FROM reconstructed_eligible "
      "  UNION ALL "
      "  SELECT memory_id, embedding_id, start_ts, embedding, distance "
      "  FROM current_eligible "
      "  UNION ALL "
      "  SELECT memory_id, embedding_id, start_ts, embedding, distance "
      "  FROM historical_ranked WHERE reference_rank = 1"
      ") "
      "SELECT memory_id, embedding_id, start_ts, embedding "
      "FROM eligible ";
          params = { ToFloatVector (query_embedding), exclusion_ts };
        }
      else
        {
          query
              = "WITH current_eligible AS ("
                "  SELECT m.memory_id, cme.embedding_id, m.start_ts, "
                "         cme.embedding, "
                "         vec_distance_l2(cme.embedding, ?) AS distance "
                "  FROM current_memory_embeddings cme "
                "  JOIN memories m ON m.memory_id = cme.memory_id "
                "  WHERE m.kind = 'LONG_TERM' "
                "    AND COALESCE(m.start_ts, 0) < ?"
                "), historical_eligible AS ("
                "  SELECT m.memory_id, m.embedding_id, m.start_ts, "
                "         e.embedding, "
                "         vec_distance_l2(e.embedding, ?) AS distance "
                "  FROM memories m "
                "  JOIN embeddings e ON e.embedding_id = m.embedding_id "
                "  WHERE m.kind = 'LONG_TERM' "
                "    AND COALESCE(m.start_ts, 0) < ? "
                "    AND NOT EXISTS ("
                "      SELECT 1 FROM current_memory_embeddings cme2 "
                "      WHERE cme2.memory_id = m.memory_id"
                "    )"
                "), historical_ranked AS ("
                "  SELECT memory_id, embedding_id, start_ts, embedding, "
                "         distance, "
                "         ROW_NUMBER() OVER ("
                "           PARTITION BY embedding "
                "           ORDER BY start_ts ASC, memory_id ASC"
                "         ) AS reference_rank "
                "  FROM historical_eligible"
                "), eligible AS ("
                "  SELECT memory_id, embedding_id, start_ts, embedding, "
                "         distance FROM current_eligible "
                "  UNION ALL "
                "  SELECT memory_id, embedding_id, start_ts, embedding, "
                "         distance "
                "  FROM historical_ranked WHERE reference_rank = 1"
                ") "
                "SELECT memory_id, embedding_id, start_ts, embedding "
                "FROM eligible ";
          params = { ToFloatVector (query_embedding), exclusion_ts,
                     ToFloatVector (query_embedding), exclusion_ts };
        }
      query += "ORDER BY distance ASC, memory_id ASC, embedding_id ASC "
               "LIMIT ?";
      params.push_back (static_cast<long long> (materialization_limit));
      if (row_offset > 0)
        {
          query += " OFFSET ?";
          params.push_back (static_cast<long long> (row_offset));
        }
      auto rows = tx.Execute (query, params);
#ifdef CORTEXT_TESTING
      retrieval_trace::IncrementLastSqlFallbackQueryCount ();
      materialized_row_count += rows.size ();
#endif
      if (rows.empty ())
        {
          break;
        }
      row_offset += rows.size ();

      for (auto &row : rows)
        {
          const long long memory_id = AnyLongLong (row, "memory_id");
          const auto embedding_it = row.find ("embedding");
          Eigen::VectorXf embedding;
          if (memory_id <= 0
              || !seen_memory_ids.insert (memory_id).second
              || embedding_it == row.end ()
              || !AnyToEmbedding (embedding_it->second,
                                  static_cast<int> (query_embedding.size ()),
                                  embedding))
            {
              continue;
            }
          auto features = BuildFamilyEmbeddingFeatures (embedding);
          if (families.IsDuplicate (features))
            {
              continue;
            }
          families.Add (std::move (features));
          selected.push_back (std::move (row));
          if (static_cast<int> (selected.size ()) >= candidate_limit)
            {
              break;
            }
        }
      if (rows.size () < static_cast<std::size_t> (materialization_limit))
        {
          break;
        }
    }
#ifdef CORTEXT_TESTING
  retrieval_trace::SetLastSqlFallbackMaterializedRowCount (
      materialized_row_count);
#endif
  return selected;
}

void
InsertOrBoost (std::unordered_map<long long, Candidate> &candidates,
               Candidate candidate)
{
  auto it = candidates.find (candidate.memory_id);
  if (it == candidates.end ())
    {
      candidates.emplace (candidate.memory_id, std::move (candidate));
      return;
    }
  else
    {
      it->second.seed_score = std::max (it->second.seed_score,
                                        candidate.seed_score);
      it->second.score = std::max (it->second.score, candidate.score);
      if (it->second.start_ts <= 0)
        {
          it->second.start_ts = candidate.start_ts;
        }
      if (it->second.embedding.size () == 0)
        {
          it->second.embedding = std::move (candidate.embedding);
          it->second.embedding_id = candidate.embedding_id;
        }
    }
}

std::vector<Candidate>
SelectFamilyRepresentatives (std::vector<Candidate> ranked,
                             double duplicate_threshold, int limit)
{
  std::sort (ranked.begin (), ranked.end (), [] (const Candidate &a,
                                                  const Candidate &b) {
    if (a.score != b.score)
      {
        return a.score > b.score;
      }
    return a.memory_id > b.memory_id;
  });
  std::vector<Candidate> selected;
  selected.reserve (std::min<std::size_t> (
      ranked.size (), static_cast<std::size_t> (std::max (0, limit))));
  FamilyRepresentativeIndex families (duplicate_threshold);
  for (auto &candidate : ranked)
    {
      if (static_cast<int> (selected.size ()) >= limit)
        {
          break;
        }
      auto features = BuildFamilyEmbeddingFeatures (candidate.embedding);
      if (families.IsDuplicate (features))
        {
          continue;
        }
      families.Add (std::move (features));
      selected.push_back (std::move (candidate));
    }
  return selected;
}

void
SortAndLimitCandidates (std::vector<Candidate> &ranked, int limit)
{
  std::sort (ranked.begin (), ranked.end (), [] (const Candidate &a,
                                                  const Candidate &b) {
    if (a.score != b.score)
      {
        return a.score > b.score;
      }
    return a.memory_id > b.memory_id;
  });
  if (static_cast<int> (ranked.size ()) > limit)
    {
      ranked.resize (static_cast<std::size_t> (std::max (0, limit)));
    }
}

void
SortCandidates (std::vector<Candidate> &ranked)
{
  std::sort (ranked.begin (), ranked.end (), [] (const Candidate &a,
                                                 const Candidate &b) {
    if (a.score != b.score)
      {
        return a.score > b.score;
      }
    return a.memory_id > b.memory_id;
  });
}

struct LexicalSeedConfig
{
  bool enabled = true;
  std::size_t limit = 20;
  store::memory_text_index_internal::SearchParams search;
  double rrf_k = 60.0;
  double weight = 1.0;
};

// Experiment hooks only (CORTEXT_EXPERIMENT_HOOKS builds); release builds use
// the defaults.
LexicalSeedConfig
LoadLexicalSeedConfig ()
{
  namespace env = internal::experimental_env;
  LexicalSeedConfig cfg;
  cfg.enabled = modality_agnostic_internal::LexicalChannelEnabled ()
                && env::Int ("CORTEXT_LEXICAL_SEEDS").value_or (1) != 0;
  cfg.limit = static_cast<std::size_t> (
      std::max (0, env::Int ("CORTEXT_LEXICAL_LIMIT").value_or (20)));
  cfg.search.max_terms = static_cast<std::size_t> (std::max (
      1, env::Int ("CORTEXT_LEXICAL_MAX_TERMS")
             .value_or (static_cast<int> (cfg.search.max_terms))));
  cfg.search.max_df_ratio
      = env::Int ("CORTEXT_LEXICAL_MAX_DF_PERMILLE")
            .value_or (static_cast<int> (cfg.search.max_df_ratio * 1000))
        / 1000.0;
  cfg.search.max_df_floor = static_cast<std::size_t> (std::max (
      0, env::Int ("CORTEXT_LEXICAL_MAX_DF_FLOOR")
             .value_or (static_cast<int> (cfg.search.max_df_floor))));
  // Over-fetch: hits at or after the exclusion time are not seeds.
  cfg.search.limit = cfg.limit * 2 + 4;
  cfg.rrf_k = env::Int ("CORTEXT_LEXICAL_RRF_K").value_or (60);
  cfg.weight = env::Int ("CORTEXT_LEXICAL_WEIGHT_PERMILLE").value_or (1000)
               / 1000.0;
  return cfg;
}

// Temporal seed channel for queries with a reference time
// (temporal_seed_internal.hpp). Experiment hooks only (CORTEXT_EXPERIMENT_HOOKS
// builds); release builds use the defaults.
struct TemporalSeedConfig
{
  std::size_t limit = operations::temporal_seed_internal::kLimit;
  double weight = operations::temporal_seed_internal::kWeight;
};

TemporalSeedConfig
LoadTemporalSeedConfig ()
{
  namespace env = internal::experimental_env;
  TemporalSeedConfig cfg;
  cfg.limit = static_cast<std::size_t> (std::max (
      0, env::Int ("CORTEXT_TEMPORAL_LIMIT")
             .value_or (static_cast<int> (cfg.limit))));
  cfg.weight = env::Int ("CORTEXT_TEMPORAL_WEIGHT_PERMILLE")
                   .value_or (static_cast<int> (cfg.weight * 1000))
               / 1000.0;
  return cfg;
}

// Cross-modal seed channel: a query of one modality against the stored
// signal vectors of every other modality in the shared space (text query ->
// image/audio signals, image query -> text/audio signals, ...). Cosines
// across modalities sit far below those within one (the modality gap: a
// matching image scores about as high as unrelated text), so each stored
// modality is ranked in its own list, gated by a per-query z-score over all
// of that modality's vectors, and fused by reciprocal rank like the lexical
// channel instead of competing on raw cosine. Same-modality recall stays
// with dense seeding over memory vectors.
struct CrossModalSeedConfig
{
  bool enabled = true;
  std::size_t limit = 3;  // per stored modality
  double min_z = 1.5;
  double rrf_k = 60.0;
  double weight = 1.0;
  std::size_t min_population = 3;
};

// Experiment hooks only (CORTEXT_EXPERIMENT_HOOKS builds); release builds use
// the defaults.
CrossModalSeedConfig
LoadCrossModalSeedConfig ()
{
  namespace env = internal::experimental_env;
  CrossModalSeedConfig cfg;
  cfg.enabled = modality_agnostic_internal::CrossModalChannelEnabled ()
                && env::Int ("CORTEXT_XMODAL_SEEDS").value_or (1) != 0;
  cfg.limit = static_cast<std::size_t> (
      std::max (0, env::Int ("CORTEXT_XMODAL_LIMIT").value_or (3)));
  cfg.min_z = env::Int ("CORTEXT_XMODAL_MIN_Z_PERMILLE").value_or (1500)
              / 1000.0;
  cfg.weight = env::Int ("CORTEXT_XMODAL_WEIGHT_PERMILLE").value_or (1000)
               / 1000.0;
  return cfg;
}

// Member scoring for queries (member_vector_index_internal.hpp): a memory
// grouped from several signals scores max(cosine of its pooled vector, its
// best member's cosine) in the dense seed ranking, and the `limit` memories
// with the best members join the seeds.
struct MemberSeedConfig
{
  bool enabled = true;
  std::size_t limit = 20;
};

// Experiment hooks only (CORTEXT_EXPERIMENT_HOOKS builds); release builds use
// the defaults.
MemberSeedConfig
LoadMemberSeedConfig ()
{
  namespace env = internal::experimental_env;
  MemberSeedConfig cfg;
  cfg.enabled = env::Int ("CORTEXT_MEMBER_SEEDS").value_or (1) != 0;
  cfg.limit = static_cast<std::size_t> (
      std::max (0, env::Int ("CORTEXT_MEMBER_LIMIT").value_or (20)));
  return cfg;
}

// The memories of the best members (member_vector_index_internal.hpp) with
// their best member's cosine, best first, at most `limit`, each resolved to
// its current memory through the store; members whose signal is gone are
// dropped from the index.
std::vector<std::pair<long long, double> >
SearchMemberVectors (ProcessorContext &p_ctx, Transaction &tx,
                     const Eigen::VectorXf &query, int embedding_dim,
                     std::size_t limit, std::size_t *index_size,
                     std::size_t *refresh_rows, double *warm_wait_ms,
                     const Rank1AnisotropyProjection *anisotropy = nullptr,
                     const zca_whitening_internal::QueryProjection *zca = nullptr,
                     double *zca_rescore_ms = nullptr,
                     bool already_refreshed = false)
{
  namespace members = member_vector_index_internal;
  if (!p_ctx.member_vector_index)
    p_ctx.member_vector_index
        = std::make_shared<internal::MemberVectorIndex> ();
  auto &index = *p_ctx.member_vector_index;
  if (!already_refreshed)
    {
      const std::size_t read
          = members::Refresh (index, tx, embedding_dim, warm_wait_ms);
      if (refresh_rows)
        *refresh_rows = read;
      if (index_size)
        *index_size = index.signal_ids.size ();
    }
  // Over-fetch: several best members can share one memory.
  // Under ZCA, bound Stage-1 member fetch to max(64, limit * 3) (64 at default
  // limit=20) so Stage-2 GEMM rescoring stays strictly bounded O(1).
  const auto hits
      = zca != nullptr
            ? members::SearchZca (
                  index, *zca,
                  std::max<std::size_t> (
                      limit * 3, zca_whitening_internal::kStage1MinCandidates),
                  zca_rescore_ms)
            : anisotropy != nullptr
                  ? members::SearchCentered (
                        index, anisotropy->q_proj, anisotropy->mu_hat,
                        static_cast<float> (anisotropy->beta), limit * 4)
                  : members::Search (index, query, limit * 4);
  if (hits.empty ())
    return {};
  std::string ids;
  std::vector<std::any> params;
  params.reserve (hits.size ());
  for (const auto &[signal_id, score] : hits)
    {
      (void)score;
      ids += ids.empty () ? "?" : ",?";
      params.emplace_back (signal_id);
    }
  std::unordered_map<long long, long long> memory_of;
  for (const auto &row : tx.Execute (
           "SELECT s.signal_id AS signal_id, s.memory_id AS memory_id "
           "FROM signals s WHERE s.signal_id IN (" + ids + ")",
           params))
    memory_of[AnyLongLong (row, "signal_id")] = AnyLongLong (row, "memory_id");
  std::vector<std::pair<long long, double> > out;
  std::unordered_set<long long> seen;
  for (const auto &[signal_id, score] : hits)
    {
      const auto it = memory_of.find (signal_id);
      if (it == memory_of.end () || it->second <= 0)
        {
          members::Drop (index, signal_id);
          continue;
        }
      if (seen.insert (it->second).second)
        out.emplace_back (it->second, static_cast<double> (score));
      if (out.size () >= limit)
        break;
    }
  return out;
}

struct CrossModalHit
{
  long long memory_id = 0;
  double z = 0.0;
};

// Per stored modality other than the query's: memories whose signals match
// the query, best first (per memory, its best signal's z-score among all
// vectors of that modality, kept when >= min_z).
std::map<std::string, std::vector<CrossModalHit>>
SearchCrossModalVectors (const ProcessorContext &p_ctx, Transaction &tx,
                         const Eigen::VectorXf &query,
                         const std::string &query_modality,
                         const CrossModalSeedConfig &cfg)
{
  // The engine's signal modalities; each other one is scored from its
  // resident population (cross_modal_index_internal.hpp), so a query never
  // scans its own modality's vectors and reads from SQLite only the rows
  // stored since the previous query.
  static const char *const kModalities[] = { "text", "image", "audio" };
  std::map<std::string, std::vector<std::pair<long long, double>>> scored;
  for (const char *modality : kModalities)
    {
      if (query_modality == modality)
        continue;
      std::vector<std::pair<long long, double>> list;
      cross_modal_index_internal::ScoreModality (p_ctx, tx, modality, query,
                                                 list);
      if (!list.empty ())
        scored[modality] = std::move (list);
    }
  std::map<std::string, std::vector<CrossModalHit>> out;
  for (const auto &[modality, list] : scored)
    {
      // A z-score needs a population of that modality.
      if (list.size () < cfg.min_population)
        continue;
      double mean = 0.0;
      for (const auto &[id, c] : list)
        mean += c;
      mean /= static_cast<double> (list.size ());
      double var = 0.0;
      for (const auto &[id, c] : list)
        var += (c - mean) * (c - mean);
      const double sd = std::sqrt (var / static_cast<double> (list.size ()));
      if (sd <= 1e-9)
        continue;
      std::unordered_map<long long, double> best;
      for (const auto &[id, c] : list)
        {
          const double z = (c - mean) / sd;
          if (z < cfg.min_z)
            continue;
          auto [it, inserted] = best.emplace (id, z);
          if (!inserted && z > it->second)
            it->second = z;
        }
      auto &hits = out[modality];
      for (const auto &[id, z] : best)
        hits.push_back ({ id, z });
      std::sort (hits.begin (), hits.end (),
                 [] (const CrossModalHit &a, const CrossModalHit &b) {
                   return a.z != b.z ? a.z > b.z : a.memory_id > b.memory_id;
                 });
    }
  return out;
}

// Ranked candidates minus the turns context hydration attaches to a
// higher-ranked pick anyway. Hydration's contiguity completion
// (contiguity_internal.hpp) attaches the adjacent turn on each side of every
// anchor, whatever its modality; a candidate that is such a neighbour of an
// earlier pick would spend an anchor slot on content the packet already
// carries (a reply next to its question, the other half of an exchange).
// Skipped candidates move behind the picks, in order, so a short list still
// fills. Costs one primary-key range lookup per pick. Returns how many
// candidates were moved.
std::size_t
DeferAttachedNeighbours (const ProcessorContext &p_ctx, Transaction &tx,
                         std::vector<Candidate> &ranked, std::size_t limit)
{
  namespace contiguity = internal::contiguity;
  std::unordered_set<long long> attached;
  std::vector<Candidate> picked;
  std::vector<Candidate> deferred;
  picked.reserve (ranked.size ());
  for (auto &candidate : ranked)
    {
      if (picked.size () >= limit
          || attached.count (candidate.memory_id) != 0)
        {
          deferred.push_back (std::move (candidate));
          continue;
        }
      const auto it = p_ctx.retrieval_surface_index.find (candidate.memory_id);
      if (picked.size () + 1 < limit && it != p_ctx.retrieval_surface_index.end ()
          && it->second < p_ctx.retrieval_surface_cache.size ())
        {
          const auto &pick = p_ctx.retrieval_surface_cache[it->second];
          const std::string stream = contiguity::StreamOf (pick.source_id);
          const auto rows = tx.Execute (
              "SELECT * FROM (SELECT memory_id, start_ts, source_id "
              "  FROM memories WHERE memory_id > ? AND memory_id <= ? "
              "  AND kind = 'LONG_TERM' ORDER BY memory_id ASC LIMIT 1) "
              "UNION ALL "
              "SELECT * FROM (SELECT memory_id, start_ts, source_id "
              "  FROM memories WHERE memory_id < ? AND memory_id >= ? "
              "  AND kind = 'LONG_TERM' ORDER BY memory_id DESC LIMIT 1)",
              { candidate.memory_id,
                candidate.memory_id + contiguity::kIdScanSpan,
                candidate.memory_id,
                candidate.memory_id - contiguity::kIdScanSpan });
          for (const auto &row : rows)
            {
              const long long gap = AnyLongLong (row, "start_ts") - pick.start_ts;
              const auto source = row.find ("source_id");
              if (gap > contiguity::kMaxGapMs || gap < -contiguity::kMaxGapMs
                  || source == row.end ())
                continue;
              const auto *source_id
                  = std::any_cast<std::string> (&source->second);
              if (source_id && contiguity::StreamOf (*source_id) == stream)
                attached.insert (AnyLongLong (row, "memory_id"));
            }
        }
      picked.push_back (std::move (candidate));
    }
  const std::size_t moved = std::count_if (
      deferred.begin (), deferred.end (), [&] (const Candidate &c) {
        return attached.count (c.memory_id) != 0;
      });
  for (auto &candidate : deferred)
    picked.push_back (std::move (candidate));
  ranked = std::move (picked);
  return moved;
}

// Resolves a lexical hit to a seed-eligible candidate under the same rules as
// dense seeding: a LONG_TERM vector surface written before the exclusion time.
std::optional<Candidate>
LexicalCandidate (const ProcessorContext &p_ctx, Transaction &tx,
                  long long memory_id, long long exclusion_ts,
                  int embedding_dim)
{
  Candidate candidate;
  const auto it = p_ctx.retrieval_surface_index.find (memory_id);
  if (it != p_ctx.retrieval_surface_index.end ()
      && it->second < p_ctx.retrieval_surface_cache.size ())
    {
      const auto &surface = p_ctx.retrieval_surface_cache[it->second];
      if (surface.kind != "LONG_TERM" || !surface.vector_seed_eligible
          || surface.start_ts >= exclusion_ts || surface.embedding_id <= 0
          || surface.embedding.size () != embedding_dim)
        return std::nullopt;
      candidate.memory_id = memory_id;
      candidate.embedding_id = surface.embedding_id;
      candidate.start_ts = surface.start_ts;
      candidate.embedding = surface.embedding.ToVector ();
      return candidate;
    }
  if (!p_ctx.retrieval_surface_cache.empty ())
    return std::nullopt;
  // No installed surface: read the memory's current vector from the store.
  auto rows = tx.Execute (
      "SELECT m.memory_id, COALESCE(cme.embedding_id, m.embedding_id) "
      "         AS embedding_id, "
      "       COALESCE(m.start_ts, 0) AS start_ts, "
      "       COALESCE(cme.embedding, e.embedding) AS embedding "
      "FROM memories m "
      "LEFT JOIN current_memory_embeddings cme "
      "  ON cme.memory_id = m.memory_id "
      "JOIN embeddings e ON e.embedding_id = m.embedding_id "
      "WHERE m.memory_id = ? AND m.kind = 'LONG_TERM' "
      "  AND COALESCE(m.start_ts, 0) < ?",
      { memory_id, exclusion_ts });
  if (rows.empty ())
    return std::nullopt;
  candidate.memory_id = memory_id;
  candidate.embedding_id = AnyLongLong (rows[0], "embedding_id");
  candidate.start_ts = AnyLongLong (rows[0], "start_ts");
  const auto emb = rows[0].find ("embedding");
  if (candidate.embedding_id <= 0 || emb == rows[0].end ()
      || !AnyToEmbedding (emb->second, embedding_dim, candidate.embedding))
    return std::nullopt;
  return candidate;
}

// The standing signals (standing_memory_internal.hpp) a query packet joins:
// the set's members whose memory is a seed-eligible LONG_TERM surface older
// than the query, ranked within the set by reciprocal-rank fusion of cosine
// to the query (the signal's stored shared-space vector, else its memory's)
// and, for text queries, BM25 of the members' stored terms with document
// frequencies from the set itself (store-wide frequencies would drop the
// topic words that tell directives apart). Best first, at most
// kPacketMembers. Cost follows the bounded set: one row scan, one vector
// lookup per member.
std::vector<retrieval_trace::StandingPick>
SelectStandingSignals (const ProcessorContext &p_ctx, Transaction &tx,
                       const Signal &signal, long long exclusion_ts,
                       int embedding_dim, double rrf_k,
                       modality_agnostic_internal::StandingMode mode,
                       const Rank1AnisotropyProjection *anisotropy = nullptr,
                       const zca_whitening_internal::QueryProjection *zca = nullptr,
                       double *zca_rescore_ms = nullptr)
{
  namespace standing = standing_memory_internal;
  if (mode == modality_agnostic_internal::StandingMode::Off)
    return {};
  const auto rows = tx.Execute (
      "SELECT ss.signal_id AS signal_id, ss.terms AS terms, "
      "       s.memory_id AS memory_id, v.embedding AS embedding "
      "FROM standing_signals ss "
      "JOIN signals s ON s.signal_id = ss.signal_id "
      "LEFT JOIN memory_signal_vectors v ON v.blob_id = s.blob_id "
      "WHERE ss.start_ts < ?",
      { exclusion_ts });
  std::vector<std::pair<long long, double> > dense;
  std::vector<std::pair<long long, std::string> > members;
  std::unordered_map<long long, long long> memory_of;
  dense.reserve (rows.size ());
  members.reserve (rows.size ());
  Eigen::VectorXf vec;
  const bool use_zca
      = mode == modality_agnostic_internal::StandingMode::Embedding
        && zca != nullptr;
  const bool use_centered
      = !use_zca
        && mode == modality_agnostic_internal::StandingMode::Embedding
        && anisotropy != nullptr;
  std::vector<Eigen::VectorXf> zca_vecs;
  if (use_zca)
    zca_vecs.reserve (rows.size ());
  for (const auto &row : rows)
    {
      const long long signal_id = AnyLongLong (row, "signal_id");
      const long long memory_id = AnyLongLong (row, "memory_id");
      const auto candidate
          = LexicalCandidate (p_ctx, tx, memory_id, exclusion_ts, embedding_dim);
      if (!candidate)
        continue;
      const auto emb = row.find ("embedding");
      const bool own = emb != row.end () && emb->second.has_value ()
                       && AnyToEmbedding (emb->second, embedding_dim, vec);
      const Eigen::VectorXf &target_vec = own ? vec : candidate->embedding;
      if (use_zca)
        {
          dense.emplace_back (signal_id, 0.0);
          zca_vecs.push_back (target_vec);
        }
      else
        {
          const double score
              = use_centered ? CosineCentered (*anisotropy, target_vec)
                             : Cosine (signal.embedding, target_vec);
          dense.emplace_back (signal_id, score);
        }
      memory_of[signal_id] = memory_id;
      if (mode == modality_agnostic_internal::StandingMode::Text)
        {
          const auto terms = row.find ("terms");
          members.emplace_back (
              signal_id,
              terms != row.end () && terms->second.type () == typeid (std::string)
                  ? std::any_cast<std::string> (terms->second)
                  : std::string ());
        }
    }
  if (use_zca && !zca_vecs.empty ())
    {
      const auto rescore_started = std::chrono::steady_clock::now ();
      Eigen::MatrixXf cols (embedding_dim,
                            static_cast<Eigen::Index> (zca_vecs.size ()));
      for (std::size_t j = 0; j < zca_vecs.size (); ++j)
        cols.col (static_cast<Eigen::Index> (j)) = zca_vecs[j];
      std::vector<double> scores;
      zca_whitening_internal::ScoreColumns (*zca, cols, scores);
      if (zca_rescore_ms != nullptr)
        *zca_rescore_ms += std::chrono::duration<double, std::milli> (
                               std::chrono::steady_clock::now ()
                               - rescore_started)
                               .count ();
      for (std::size_t j = 0; j < dense.size (); ++j)
        dense[j].second = scores[j];
    }
  if (dense.empty ())
    return {};
  std::sort (dense.begin (), dense.end (), [] (const auto &a, const auto &b) {
    if (a.second != b.second)
      return a.second > b.second;
    return a.first > b.first;
  });
  if (mode == modality_agnostic_internal::StandingMode::Embedding)
    {
      // Modality-agnostic mode: rank standing members purely by dense cosine
      // in the unified embedding space with zero BM25 or lexical tokenization.
      std::vector<retrieval_trace::StandingPick> picked;
      for (const auto &[signal_id, score] : dense)
        {
          (void)score;
          if (picked.size () >= standing::kPacketMembers)
            break;
          picked.push_back ({ memory_of[signal_id], signal_id });
        }
      return picked;
    }
  std::unordered_map<long long, double> fused;
  for (std::size_t rank = 0; rank < dense.size (); ++rank)
    fused[dense[rank].first] = 1.0 / (rrf_k + static_cast<double> (rank + 1));
  if (::cortext::internal::IsTextPayload (signal.modality, signal.mimetype) && signal.payload
      && !signal.payload->empty ())
    {
      const auto lexical = standing::RankByTerms (
          std::string_view (
              reinterpret_cast<const char *> (signal.payload->data ()),
              signal.payload->size ()),
          members);
      for (std::size_t rank = 0; rank < lexical.size (); ++rank)
        fused[lexical[rank].first]
            += 1.0 / (rrf_k + static_cast<double> (rank + 1));
    }
  std::vector<std::pair<long long, double> > ranked (fused.begin (),
                                                     fused.end ());
  std::sort (ranked.begin (), ranked.end (), [] (const auto &a, const auto &b) {
    if (a.second != b.second)
      return a.second > b.second;
    return a.first > b.first;
  });
  std::vector<retrieval_trace::StandingPick> picked;
  for (const auto &[signal_id, score] : ranked)
    {
      (void)score;
      if (picked.size () >= standing::kPacketMembers)
        break;
      picked.push_back ({ memory_of[signal_id], signal_id });
    }
  return picked;
}

// Learned late-interaction rerank of the head of a query's candidate pool
// (models/aist_late_interaction.hpp). Members load in serial order with their
// stored retrieval vector and late-interaction codes. A memory none of whose
// members has codes (a tower without a trained position map, or a signal
// stored before codes existed) keeps its slot: one global vector cannot
// compete with code sets, so moving it would bias against that modality. The
// memories with codes are reordered among the remaining slots. Returns how many
// of the head candidates changed position.
std::size_t
RerankLateInteraction (const internal::LateInteractionModel &model,
                       const Signal &signal, Transaction &tx,
                       std::vector<Candidate> &ranked_all)
{
  const std::size_t depth = std::min<std::size_t> (
      ranked_all.size (), static_cast<std::size_t> (std::max (0, model.Depth ())));
  if (depth < 2)
    return 0;
  std::unordered_map<long long, std::size_t> slot;
  slot.reserve (depth);
  std::string placeholders;
  std::vector<std::any> params;
  params.reserve (depth);
  for (std::size_t i = 0; i < depth; ++i)
    {
      slot.emplace (ranked_all[i].memory_id, i);
      placeholders += (i == 0 ? "?" : ",?");
      params.emplace_back (ranked_all[i].memory_id);
    }
  const auto rows = tx.Execute (
      "SELECT s.memory_id AS memory_id, v.embedding AS embedding, "
      "       c.codes AS li_codes "
      "FROM signals s "
      "LEFT JOIN memory_signal_vectors v ON v.blob_id = s.blob_id "
      "LEFT JOIN memory_signal_li_codes c ON c.blob_id = s.blob_id "
      "WHERE s.memory_id IN (" + placeholders + ") "
      "ORDER BY s.memory_id, s.serial_position, s.signal_id",
      params);
  std::vector<std::vector<internal::LateInteractionModel::Member> > members (
      depth);
  const auto cap = static_cast<std::size_t> (std::max (1, model.MaxMembers ()));
  for (const auto &row : rows)
    {
      const auto it = slot.find (AnyLongLong (row, "memory_id"));
      if (it == slot.end () || members[it->second].size () >= cap)
        continue;
      internal::LateInteractionModel::Member member;
      const auto emb = row.find ("embedding");
      if (emb != row.end () && emb->second.has_value ())
        (void)AnyToEmbedding (emb->second, static_cast<int> (
                                               signal.embedding.size ()),
                              member.global);
      const auto codes = row.find ("li_codes");
      if (codes != row.end () && codes->second.type () == typeid (std::vector<char>))
        {
          const auto &blob = std::any_cast<const std::vector<char> &> (codes->second);
          (void)internal::LateInteractionModel::Deserialize (
              reinterpret_cast<const unsigned char *> (blob.data ()), blob.size (),
              member.codes);
        }
      if (member.global.size () == 0 && member.codes.count == 0)
        continue;
      members[it->second].push_back (std::move (member));
    }
  const std::vector<float> scores
      = model.Score (signal.late_interaction, signal.embedding, members);
  std::vector<std::size_t> movable;
  movable.reserve (depth);
  for (std::size_t i = 0; i < depth; ++i)
    {
      const bool coded = std::any_of (
          members[i].begin (), members[i].end (),
          [] (const internal::LateInteractionModel::Member &m) {
            return m.codes.count > 0;
          });
      if (coded)
        movable.push_back (i);
    }
  std::vector<std::size_t> reordered = movable;
  std::stable_sort (reordered.begin (), reordered.end (),
                    [&scores] (std::size_t a, std::size_t b) {
                      return scores[a] > scores[b];
                    });
  std::vector<std::size_t> order (depth);
  std::iota (order.begin (), order.end (), std::size_t{ 0 });
  for (std::size_t k = 0; k < movable.size (); ++k)
    order[movable[k]] = reordered[k];
  std::vector<Candidate> head;
  head.reserve (depth);
  std::size_t moved = 0;
  for (std::size_t i = 0; i < depth; ++i)
    {
      moved += order[i] != i ? 1 : 0;
      head.push_back (std::move (ranked_all[order[i]]));
    }
  std::move (head.begin (), head.end (), ranked_all.begin ());
  return moved;
}
} // namespace


void
GraphAugmentedRetrieveCandidates::Execute (OperationContext &context,
                                           Transaction &tx) const
{
  auto started = std::chrono::steady_clock::now ();
  retrieval_trace::ClearLastSelectedEmbeddingOrder ();
  retrieval_trace::ClearLastRankedCandidates ();
  retrieval_trace::ClearLastStandingPicks ();
  retrieval_trace::ClearLastAnisotropyProjection ();
  retrieval_trace::ClearLastSeedCandidates ();
  retrieval_trace::ClearLastExactSeedCandidates ();
  retrieval_trace::ClearLastRejectedCandidates ();
  retrieval_trace::ClearLastEvidencePackets ();
  retrieval_trace::ClearLastRetrievalSummary ();
#ifdef CORTEXT_TESTING
  retrieval_trace::ClearLastFamilyExactComparisonCount ();
  retrieval_trace::ClearLastSqlFallbackQueryCount ();
  retrieval_trace::ClearLastSqlFallbackMaterializedRowCount ();
#endif

  if (!context.GetShouldCheckRetrieval ())
    {
      context.SetRetrievedMemoryEmbeddings ({});
      return;
    }

  const auto &signal = context.GetSignal ();
  const auto &cfg = context.GetConfig ();
  const double F = cfg.focus;
  const double S = cfg.sensitivity;
  const double T = cfg.stability;
  const int seed_limit = std::max (1, core::RetrievalMaxResults (F));
  const int output_limit = std::max (
      1, core::RetrievalGraphExpandedRagMaxItems (F, T));
  const int seed_search_limit
      = core::RetrievalSeedSearchK (F, S, T, seed_limit);
  const int fallback_materialization_limit
      = core::RetrievalSeedSearchK (F, S, T, seed_search_limit);
  // The still-open write unit is excluded from every seed path. A query
  // with a reference time and as_of also sees only what was stored by then:
  // start_ts <= reference_ts, so the exclusive bound is reference_ts + 1.
  const bool reference_query = signal.retention == Retention::Ephemeral
                               && signal.reference_ts.has_value ();
  const std::uint64_t reference_ts
      = reference_query
            ? std::min<std::uint64_t> (
                  *signal.reference_ts,
                  static_cast<std::uint64_t> (
                      std::numeric_limits<long long>::max () - 1))
            : 0;
  const std::uint64_t write_exclusion_ts
      = context.GetWriteExclusionTs ().value_or (signal.timestamp);
  const std::uint64_t exclusion_ts
      = reference_query && signal.reference_as_of
            ? std::min (write_exclusion_ts, reference_ts + 1)
            : write_exclusion_ts;
  const double duplicate_threshold
      = core::SupersessionDuplicateThreshold (F, S, T);
  const int embedding_dim = static_cast<int> (signal.embedding.size ());
  const bool constructive_recall_enabled
      = !constructive_recall::Disabled ();
  const bool profile_graph_retrieval = internal::experimental_env::Flag (
      "CORTEXT_PROFILE_GRAPH_RETRIEVAL");
  // SQLite-backed HNSW is the normal internal retrieval route. The flag is a
  // private rollback hook for experiments; it does not select another public
  // write or retrieval API.
  const bool sqlite_sparse_route_enabled = internal::experimental_env::Bool (
      "CORTEXT_SQLITE_SPARSE_ROUTE", true);
  const bool sparse_route_enabled
      = sqlite_sparse_route_enabled
        || internal::experimental_env::Flag ("CORTEXT_HNSW_SPARSE_ROUTE");
  const bool any_sparse_route_enabled
      = sparse_route_enabled || sqlite_sparse_route_enabled;
  const bool capture_sparse_exact_control
      = any_sparse_route_enabled && internal::experimental_env::Flag (
                                    "CORTEXT_CAPTURE_HNSW_EXACT_CONTROL");
  const auto sparse_route_parameters
      = sparse_retrieval_route_sqlite_internal::DeriveParameters (F, S, T);
  const std::size_t sparse_route_capacity
      = sparse_route_parameters.route_capacity;
  FamilyExactComparisonBudget family_exact_comparison_budget {
    0, sparse_route_parameters.family_exact_comparison_limit, true
  };
  ScopedFamilyExactComparisonCounter family_counter_scope (
      &family_exact_comparison_budget);
  std::size_t cache_rebuild_count = 0;
  auto profile_timing =
      [&context, profile_graph_retrieval] (
          std::string_view name,
          std::chrono::steady_clock::time_point section_start) {
    if (!profile_graph_retrieval)
      {
        return;
      }
    context.AddOperationTiming (
        name,
        std::chrono::duration<double, std::milli> (
            std::chrono::steady_clock::now () - section_start)
            .count ());
  };
  std::chrono::steady_clock::time_point section_start;
  auto start_profile_timing = [&section_start, profile_graph_retrieval] {
    if (profile_graph_retrieval)
      {
        section_start = std::chrono::steady_clock::now ();
      }
  };
  auto &p_ctx = context.GetProcessorContext ();

  // Pre-refresh resident member vectors on ephemeral queries before building
  // the ZCA whitening operator so the very first query builds W on the unified
  // `all` sample set (LONG_TERM memories + resident member vectors) in one pass.
  static const MemberSeedConfig member_cfg = LoadMemberSeedConfig ();
  std::size_t member_index_size = 0;
  std::size_t member_refresh_rows = 0;
  double member_warm_wait_ms = 0.0;
  bool member_index_refreshed = false;
  if (member_cfg.enabled && member_cfg.limit > 0
      && signal.retention == Retention::Ephemeral && embedding_dim > 0)
    {
      try
        {
          if (!p_ctx.member_vector_index)
            p_ctx.member_vector_index
                = std::make_shared<internal::MemberVectorIndex> ();
          member_refresh_rows = member_vector_index_internal::Refresh (
              *p_ctx.member_vector_index, tx, embedding_dim,
              &member_warm_wait_ms);
          member_index_size = p_ctx.member_vector_index->signal_ids.size ();
          member_index_refreshed = true;
        }
      catch (const std::exception &e)
        {
          telemetry::LogWarn (
              "cortext.graph_retrieval.member_unavailable",
              { telemetry::Attribute::String ("error", e.what ()) });
        }
    }

  // Rank-1 unified store-wide anisotropy projection (P = I - beta * mu_hat * mu_hat^T)
  // and optional closed-form regularized ZCA whitening on top of Rank-1 for
  // ephemeral queries only. Keeps signal.embedding completely untouched so
  // MniGate / InterruptGate / Context::embedding stay in canonical encoder space.
  double rank1_proj_ms = 0.0;
  double zca_build_ms = 0.0;
  double zca_rescore_ms = 0.0;
  Rank1AnisotropyProjection anisotropy_proj;
  bool anisotropy_active = false;
  zca_whitening_internal::QueryProjection zca_query;
  bool zca_active = false;
  if (signal.retention == Retention::Ephemeral && embedding_dim > 0)
    {
      const double configured_beta
          = modality_agnostic_internal::AnisotropyProjectionBeta ();
      if (configured_beta > 0.0)
        {
          const auto proj_started = std::chrono::steady_clock::now ();
          anisotropy_active = TryBuildRank1Projection (
              p_ctx, signal.embedding, configured_beta, anisotropy_proj);
          rank1_proj_ms += std::chrono::duration<double, std::milli> (
                               std::chrono::steady_clock::now () - proj_started)
                               .count ();
          if (anisotropy_active)
            {
              if (modality_agnostic_internal::ZcaWhiteningEnabled ())
                {
                  const auto zca_state
                      = zca_whitening_internal::EnsureOperator (
                          p_ctx, anisotropy_proj.mu_hat, anisotropy_proj.beta,
                          zca_whitening_internal::ActiveParams (), nullptr,
                          &zca_build_ms);
                  if (zca_state)
                    {
                      const auto q_started = std::chrono::steady_clock::now ();
                      zca_active = zca_whitening_internal::BuildQueryProjection (
                          zca_state, signal.embedding, zca_query);
                      zca_rescore_ms
                          += std::chrono::duration<double, std::milli> (
                                 std::chrono::steady_clock::now () - q_started)
                                 .count ();
                    }
                }
              retrieval_trace::SetLastAnisotropyProjection (
                  ToFloatVector (anisotropy_proj.mu_hat),
                  static_cast<float> (anisotropy_proj.beta),
                  zca_active ? zca_query.state : nullptr);
              telemetry::AddCounter (
                  "cortext.retrieval.anisotropy_proj_queries_total", 1);
              if (zca_active)
                {
                  telemetry::AddCounter ("cortext.retrieval.zca_queries_total",
                                         1);
                }
            }
        }
    }
  const Rank1AnisotropyProjection *anisotropy_ptr
      = anisotropy_active ? &anisotropy_proj : nullptr;
  const zca_whitening_internal::QueryProjection *zca_ptr
      = zca_active ? &zca_query : nullptr;
  const std::size_t zca_stage1_top_k = std::max<std::size_t> (
      zca_whitening_internal::kStage1MinCandidates,
      static_cast<std::size_t> (seed_limit));
  const Eigen::VectorXf &retrieval_query_embedding
      = zca_active          ? zca_query.q_ann
        : anisotropy_active ? anisotropy_proj.q_proj
                            : signal.embedding;
  const auto score_cosine = [&] (const Eigen::VectorXf &target) {
    return zca_active          ? zca_whitening_internal::ScoreSingle (zca_query,
                                                                      target)
           : anisotropy_active ? CosineCentered (anisotropy_proj, target)
                               : Cosine (signal.embedding, target);
  };

  std::vector<std::map<std::string, std::any>> rows;
  std::unordered_set<long long> seen_seed_memory_ids;
  bool sql_fallback_rows_current = false;
  bool cache_search_available = false;
  // Ephemeral retrieval may consume an already-installed cache, but must not
  // create processor-owned state when it falls back to SQL.
  if (signal.retention != Retention::Ephemeral)
    historical_surface_search_cache_internal::SetSparseRouteParameters (
        p_ctx, sparse_route_parameters);
  auto surface_search_state
      = historical_surface_search_cache_internal::Find (p_ctx);
  SeedCacheProfile seed_cache_profile;
  SeedCacheProfile *seed_cache_profile_ptr
      = profile_graph_retrieval ? &seed_cache_profile : nullptr;
  const auto cache_surface_usable = [] (const auto &state) {
    return state && state->current_surface_search_current;
  };
  start_profile_timing ();
  if (cache_surface_usable (surface_search_state))
    {
      auto current_knn_rows = LoadCurrentSeedRowsFromCache (
          context.GetStore (), p_ctx, retrieval_query_embedding,
          static_cast<long long> (exclusion_ts),
          seed_search_limit, duplicate_threshold,
          seed_cache_profile_ptr, any_sparse_route_enabled,
          sqlite_sparse_route_enabled,
          sparse_route_capacity, anisotropy_ptr, &rank1_proj_ms, zca_ptr,
          zca_stage1_top_k, &zca_rescore_ms);
      std::optional<std::vector<std::map<std::string, std::any>>>
          historical_knn_rows;
      if (any_sparse_route_enabled
          && surface_search_state->processor_surface_complete)
        historical_knn_rows
            = std::vector<std::map<std::string, std::any>>{};
      else
        historical_knn_rows = LoadHistoricalSeedRowsFromCache (
            p_ctx, retrieval_query_embedding,
            static_cast<long long> (exclusion_ts),
            seed_search_limit, duplicate_threshold,
            seed_cache_profile_ptr, anisotropy_ptr, &rank1_proj_ms, zca_ptr,
            zca_stage1_top_k, &zca_rescore_ms);
      if (current_knn_rows && historical_knn_rows)
        {
          cache_search_available = true;
          AppendUniqueRows (rows, std::move (*current_knn_rows),
                            seen_seed_memory_ids);
          AppendUniqueRows (rows, std::move (*historical_knn_rows),
                            seen_seed_memory_ids);
        }
    }
  profile_timing ("GraphRetrieve.seed_knn_cache", section_start);
  if (profile_graph_retrieval)
    {
      context.AddOperationTiming ("GraphRetrieve.seed_cache_distance",
                                  seed_cache_profile.distance_ms);
      context.AddOperationTiming ("GraphRetrieve.seed_cache_eligibility",
                                  seed_cache_profile.eligibility_ms);
      context.AddOperationTiming ("GraphRetrieve.seed_cache_sort",
                                  seed_cache_profile.sort_ms);
      context.AddOperationTiming ("GraphRetrieve.seed_cache_family",
                                  seed_cache_profile.family_ms);
      context.AddOperationTiming ("GraphRetrieve.seed_cache_family_build",
                                  seed_cache_profile.family_build_ms);
      context.AddOperationTiming ("GraphRetrieve.seed_cache_family_compare",
                                  seed_cache_profile.family_compare_ms);
      context.AddOperationTiming ("GraphRetrieve.seed_cache_rows",
                                  seed_cache_profile.rows_ms);
      context.AddOperationTiming (
          "GraphRetrieve.seed_cache_distance_rows",
          static_cast<double> (seed_cache_profile.distance_rows));
      context.AddOperationTiming (
          "GraphRetrieve.seed_cache_eligibility_rows",
          static_cast<double> (seed_cache_profile.eligibility_rows));
      context.AddOperationTiming (
          "GraphRetrieve.seed_cache_ranked_rows",
          static_cast<double> (seed_cache_profile.ranked_rows));
      context.AddOperationTiming (
          "GraphRetrieve.seed_cache_selected_rows",
          static_cast<double> (seed_cache_profile.selected_rows));
      context.AddOperationTiming (
          "GraphRetrieve.sqlite_sparse_route_activated_identities",
          static_cast<double> (
              seed_cache_profile.sqlite_sparse_route_activated_identities));
      context.AddOperationTiming (
          "GraphRetrieve.sqlite_sparse_route_node_rows",
          static_cast<double> (
              seed_cache_profile.sqlite_sparse_route_node_rows));
      context.AddOperationTiming (
          "GraphRetrieve.sqlite_sparse_route_activation_snapshot_rows",
          static_cast<double> (
              seed_cache_profile
                  .sqlite_sparse_route_activation_snapshot_rows));
      context.AddOperationTiming (
          "GraphRetrieve.sqlite_sparse_route_distance_evaluations",
          static_cast<double> (
              seed_cache_profile.sqlite_sparse_route_distance_evaluations));
      context.AddOperationTiming (
          "GraphRetrieve.sqlite_sparse_route_search_effort",
          static_cast<double> (
              seed_cache_profile.sqlite_sparse_route_search_effort));
      context.AddOperationTiming (
          "GraphRetrieve.sqlite_sparse_route_search_node_budget",
          static_cast<double> (
              seed_cache_profile.sqlite_sparse_route_search_node_budget));
      context.AddOperationTiming (
          "GraphRetrieve.sqlite_sparse_route_restart_rows",
          static_cast<double> (
              seed_cache_profile.sqlite_sparse_route_restart_rows));
      context.AddOperationTiming (
          "GraphRetrieve.sqlite_sparse_route_dirty_rows",
          static_cast<double> (
              seed_cache_profile.sqlite_sparse_route_dirty_rows));
      context.AddOperationTiming (
          "GraphRetrieve.sqlite_sparse_route_search_failure_code",
          static_cast<double> (
              seed_cache_profile.sqlite_sparse_route_search_failure_code));
      context.AddOperationTiming (
          "GraphRetrieve.seed_sparse_route_active",
          seed_cache_profile.sparse_route_used ? 1.0 : 0.0);
      context.AddOperationTiming (
          "GraphRetrieve.seed_sparse_exact_fallback",
          seed_cache_profile.sparse_exact_fallback ? 1.0 : 0.0);
    }

  if (!cache_search_available && surface_search_state
      && surface_search_state->processor_surface_complete)
    {
      start_profile_timing ();
      if (signal.retention != Retention::Ephemeral
          && RebuildCurrentSearchCacheFromProcessorSurface (p_ctx))
        {
          ++cache_rebuild_count;
          surface_search_state
              = historical_surface_search_cache_internal::Find (p_ctx);
          if (auto current_knn_rows = LoadCurrentSeedRowsFromCache (
                  context.GetStore (), p_ctx, retrieval_query_embedding,
                  static_cast<long long> (exclusion_ts), seed_search_limit,
                  duplicate_threshold, nullptr,
                  any_sparse_route_enabled, sqlite_sparse_route_enabled,
                  sparse_route_capacity, anisotropy_ptr, &rank1_proj_ms,
                  zca_ptr, zca_stage1_top_k, &zca_rescore_ms))
            {
              cache_search_available = true;
              AppendUniqueRows (rows, std::move (*current_knn_rows),
                                seen_seed_memory_ids);
            }
        }
      else if (auto processor_rows
               = LoadCurrentSeedRowsFromProcessorSurface (
                   p_ctx, retrieval_query_embedding,
                   static_cast<long long> (exclusion_ts), seed_search_limit,
                   duplicate_threshold, anisotropy_ptr, &rank1_proj_ms, zca_ptr,
                   zca_stage1_top_k, &zca_rescore_ms))
        {
          cache_search_available = true;
          AppendUniqueRows (rows, std::move (*processor_rows),
                            seen_seed_memory_ids);
        }
      profile_timing ("GraphRetrieve.seed_processor_surface", section_start);
    }

  if (!cache_search_available
      && signal.retention != Retention::Ephemeral
      && !(surface_search_state && surface_search_state->recovery_failed))
    {
      start_profile_timing ();
      if (RebuildSurfaceSearchCache (tx, p_ctx, embedding_dim))
        {
          ++cache_rebuild_count;
          surface_search_state
              = historical_surface_search_cache_internal::Find (p_ctx);
          if (cache_surface_usable (surface_search_state))
            {
              auto current_knn_rows = LoadCurrentSeedRowsFromCache (
                  context.GetStore (), p_ctx, signal.embedding,
                  static_cast<long long> (exclusion_ts), seed_search_limit,
                  duplicate_threshold, nullptr,
                  any_sparse_route_enabled, sqlite_sparse_route_enabled,
                  sparse_route_capacity);
              std::optional<
                  std::vector<std::map<std::string, std::any>>>
                  historical_knn_rows;
              if (any_sparse_route_enabled
                  && surface_search_state->processor_surface_complete)
                historical_knn_rows
                    = std::vector<std::map<std::string, std::any>>{};
              else
                historical_knn_rows = LoadHistoricalSeedRowsFromCache (
                    p_ctx, signal.embedding,
                    static_cast<long long> (exclusion_ts), seed_search_limit,
                    duplicate_threshold, nullptr);
              if (current_knn_rows && historical_knn_rows)
                {
                  cache_search_available = true;
                  AppendUniqueRows (rows, std::move (*current_knn_rows),
                                    seen_seed_memory_ids);
                  AppendUniqueRows (rows, std::move (*historical_knn_rows),
                                    seen_seed_memory_ids);
                }
            }
        }
      else
        {
          historical_surface_search_cache_internal::MarkRecoveryFailed (
              p_ctx, true);
        }
      profile_timing ("GraphRetrieve.seed_knn_cache_rebuild", section_start);
    }

  if (!cache_search_available)
    {
      start_profile_timing ();
      try
        {
          const int sql_seed_limit
              = zca_active
                    ? std::max (seed_limit, static_cast<int> (zca_stage1_top_k))
                    : seed_limit;
          auto fallback_rows = LoadEligibleSeedRowsFromSqlFallback (
              tx, retrieval_query_embedding,
              static_cast<long long> (exclusion_ts),
              sql_seed_limit, fallback_materialization_limit,
              duplicate_threshold,
              constructive_recall_enabled,
              surface_search_state && surface_search_state
                                          ->current_surface_database_current);
          AppendUniqueRows (rows, std::move (fallback_rows),
                            seen_seed_memory_ids);
          sql_fallback_rows_current = constructive_recall_enabled;
        }
      catch (const std::exception &e)
        {
          telemetry::LogDebug (
              "cortext.graph_retrieval.eligible_knn_unavailable",
              { telemetry::Attribute::String ("error", e.what ()) });
        }
      profile_timing ("GraphRetrieve.seed_knn_sql", section_start);
    }

  std::optional<std::vector<std::map<std::string, std::any>>>
      exact_control_rows;
  if (capture_sparse_exact_control && cache_search_available)
    {
      surface_search_state
          = historical_surface_search_cache_internal::Find (p_ctx);
      if (cache_surface_usable (surface_search_state)
          && surface_search_state->processor_surface_complete)
        {
          FamilyExactComparisonBudget exact_control_family_budget {
            0, sparse_route_parameters.family_exact_comparison_limit, false
          };
          ScopedFamilyExactComparisonCounter exact_control_family_scope (
              &exact_control_family_budget);
          exact_control_rows = LoadCurrentSeedRowsFromCache (
              context.GetStore (), p_ctx, retrieval_query_embedding,
              static_cast<long long> (exclusion_ts), seed_search_limit,
              duplicate_threshold, nullptr, false,
              false, sparse_route_capacity, anisotropy_ptr, nullptr, zca_ptr,
              zca_stage1_top_k, nullptr);
        }
    }
  else if (capture_sparse_exact_control && !rows.empty ())
    {
      // During bounded legacy backfill, or after a fail-closed route miss,
      // the production path deliberately falls back to the exact SQL seed
      // query. That result is both the candidate and its exact control; only
      // an active sparse route needs a second full-surface oracle pass.
      exact_control_rows = rows;
    }

  start_profile_timing ();
  const auto build_seeded = [&] (
                                const auto &seed_rows,
                                bool rows_are_current) {
    std::vector<Candidate> result;
    result.reserve (seed_rows.size ());
    std::vector<std::size_t> need_zca_indices;
    std::size_t pre_scored_zca = 0;
    for (const auto &row : seed_rows)
      {
        Candidate candidate;
        candidate.memory_id = AnyLongLong (row, "memory_id");
        candidate.embedding_id = AnyLongLong (row, "embedding_id");
        candidate.start_ts = AnyLongLong (row, "start_ts");
        auto it_embedding = row.find ("embedding");
        if (candidate.memory_id <= 0 || candidate.embedding_id <= 0
            || it_embedding == row.end ()
            || !AnyToEmbedding (it_embedding->second, embedding_dim,
                                candidate.embedding))
          continue;
        bool embedding_replaced = false;
        if (constructive_recall_enabled)
          {
            const long long prev_emb_id = candidate.embedding_id;
            if (!rows_are_current
                && !RefreshCandidateFromProcessorSurface (
                    p_ctx, candidate, embedding_dim))
              (void)RefreshCandidateToCurrentSurface (
                  tx, candidate, embedding_dim);
            embedding_replaced = (candidate.embedding_id != prev_emb_id);
          }
        if (zca_active)
          {
            const auto zca_it = row.find ("zca_score");
            if (!embedding_replaced && zca_it != row.end ()
                && zca_it->second.type () == typeid (double))
              {
                const double s = std::any_cast<double> (zca_it->second);
                candidate.seed_score = core::Map01 (s);
                candidate.score = core::Clamp (candidate.seed_score, 0.0, 1.0);
                ++pre_scored_zca;
              }
            else if (pre_scored_zca >= static_cast<std::size_t> (seed_limit))
              {
                // Stage-2 already scored >= seed_limit distinct Stage-1 leaders;
                // skip tail rows to keep Stage-2 GEMM strictly O(1).
                continue;
              }
            else
              {
                need_zca_indices.push_back (result.size ());
              }
          }
        else
          {
            candidate.seed_score
                = core::Map01 (score_cosine (candidate.embedding));
            candidate.score = core::Clamp (candidate.seed_score, 0.0, 1.0);
          }
        result.push_back (std::move (candidate));
      }
    if (zca_active && !need_zca_indices.empty ())
      {
        const auto rescore_started = std::chrono::steady_clock::now ();
        Eigen::MatrixXf cols (
            embedding_dim, static_cast<Eigen::Index> (need_zca_indices.size ()));
        for (std::size_t j = 0; j < need_zca_indices.size (); ++j)
          cols.col (static_cast<Eigen::Index> (j))
              = result[need_zca_indices[j]].embedding;
        std::vector<double> scores;
        zca_whitening_internal::ScoreColumns (zca_query, cols, scores);
        zca_rescore_ms += std::chrono::duration<double, std::milli> (
                              std::chrono::steady_clock::now ()
                              - rescore_started)
                              .count ();
        for (std::size_t j = 0; j < need_zca_indices.size (); ++j)
          {
            auto &cand = result[need_zca_indices[j]];
            cand.seed_score = core::Map01 (scores[j]);
            cand.score = core::Clamp (cand.seed_score, 0.0, 1.0);
          }
      }
    if (rows_are_current)
      SortAndLimitCandidates (result, seed_limit);
    else
      result = SelectFamilyRepresentatives (
          std::move (result), duplicate_threshold, seed_limit);
    return result;
  };
  std::vector<Candidate> seeded
      = build_seeded (rows, sql_fallback_rows_current);
  bool capture_seed_trace = false;
#ifdef CORTEXT_TESTING
  capture_seed_trace = true;
#else
  capture_seed_trace = internal::experimental_env::Flag (
      "CORTEXT_CAPTURE_RETRIEVAL_SEEDS");
#endif
  if (capture_seed_trace)
    {
      const auto trace_candidates = [] (const auto &candidates) {
        std::vector<retrieval_trace::RankedCandidate> traced;
        traced.reserve (candidates.size ());
        for (const auto &candidate : candidates)
          {
            retrieval_trace::RankedCandidate trace;
            trace.embedding_id = candidate.embedding_id;
            trace.memory_id = candidate.memory_id;
            trace.score = candidate.score;
            trace.relevance = candidate.seed_score;
            trace.activation.base_level = candidate.seed_score;
            trace.activation.activation_total = candidate.score;
            traced.push_back (trace);
          }
        return traced;
      };
      retrieval_trace::SetLastSeedCandidates (
          trace_candidates (seeded));
      if (exact_control_rows)
        retrieval_trace::SetLastExactSeedCandidates (
            trace_candidates (build_seeded (*exact_control_rows, false)));
    }
  profile_timing ("GraphRetrieve.seed_rank", section_start);

  // Member scoring for queries of any modality (see MemberSeedConfig).
  start_profile_timing ();
  std::size_t member_hits = 0;
  std::size_t member_raised = 0;
  std::size_t member_added = 0;
  if (member_cfg.enabled && member_cfg.limit > 0
      && signal.retention == Retention::Ephemeral && embedding_dim > 0)
    {
      std::vector<std::pair<long long, double> > hits;
      try
        {
          hits = SearchMemberVectors (p_ctx, tx, retrieval_query_embedding,
                                      embedding_dim, member_cfg.limit,
                                      &member_index_size,
                                      &member_refresh_rows,
                                      &member_warm_wait_ms, anisotropy_ptr,
                                      zca_ptr, &zca_rescore_ms,
                                      member_index_refreshed);
        }
      catch (const std::exception &e)
        {
          telemetry::LogWarn (
              "cortext.graph_retrieval.member_unavailable",
              { telemetry::Attribute::String ("error", e.what ()) });
        }
      member_hits = hits.size ();
      if (!hits.empty ())
        {
          std::unordered_map<long long, std::size_t> seeded_at;
          for (std::size_t i = 0; i < seeded.size (); ++i)
            seeded_at.emplace (seeded[i].memory_id, i);
          std::vector<std::pair<Candidate, double> > pending_added;
          for (const auto &[memory_id, cosine] : hits)
            {
              const double member_score = core::Map01 (cosine);
              const auto at = seeded_at.find (memory_id);
              if (at != seeded_at.end ())
                {
                  auto &candidate = seeded[at->second];
                  if (member_score > candidate.seed_score)
                    {
                      candidate.seed_score = member_score;
                      candidate.score
                          = core::Clamp (member_score, 0.0, 1.0);
                      ++member_raised;
                    }
                  continue;
                }
              auto candidate = LexicalCandidate (
                  p_ctx, tx, memory_id, static_cast<long long> (exclusion_ts),
                  embedding_dim);
              if (!candidate)
                continue;
              if (zca_active)
                {
                  pending_added.emplace_back (std::move (*candidate),
                                              member_score);
                }
              else
                {
                  candidate->seed_score = std::max (
                      member_score,
                      core::Map01 (score_cosine (candidate->embedding)));
                  candidate->score
                      = core::Clamp (candidate->seed_score, 0.0, 1.0);
                  seeded_at.emplace (memory_id, seeded.size ());
                  seeded.push_back (std::move (*candidate));
                  ++member_added;
                }
            }
          if (zca_active && !pending_added.empty ())
            {
              const auto rescore_started = std::chrono::steady_clock::now ();
              Eigen::MatrixXf cols (
                  embedding_dim,
                  static_cast<Eigen::Index> (pending_added.size ()));
              for (std::size_t j = 0; j < pending_added.size (); ++j)
                cols.col (static_cast<Eigen::Index> (j))
                    = pending_added[j].first.embedding;
              std::vector<double> scores;
              zca_whitening_internal::ScoreColumns (zca_query, cols, scores);
              zca_rescore_ms += std::chrono::duration<double, std::milli> (
                                    std::chrono::steady_clock::now ()
                                    - rescore_started)
                                    .count ();
              for (std::size_t j = 0; j < pending_added.size (); ++j)
                {
                  auto &cand = pending_added[j].first;
                  cand.seed_score = std::max (pending_added[j].second,
                                              core::Map01 (scores[j]));
                  cand.score = core::Clamp (cand.seed_score, 0.0, 1.0);
                  seeded_at.emplace (cand.memory_id, seeded.size ());
                  seeded.push_back (std::move (cand));
                  ++member_added;
                }
            }
          std::stable_sort (seeded.begin (), seeded.end (),
                            [] (const Candidate &a, const Candidate &b) {
                              return a.seed_score > b.seed_score;
                            });
        }
    }
  profile_timing ("GraphRetrieve.member_seeds", section_start);
  context.AddOperationTiming ("GraphRetrieve.member_index_size",
                              static_cast<double> (member_index_size));
  context.AddOperationTiming ("GraphRetrieve.member_refresh_rows",
                              static_cast<double> (member_refresh_rows));
  context.AddOperationTiming ("GraphRetrieve.member_warm_wait_ms",
                              member_warm_wait_ms);
  context.AddOperationTiming ("GraphRetrieve.member_hits",
                              static_cast<double> (member_hits));
  context.AddOperationTiming ("GraphRetrieve.member_raised",
                              static_cast<double> (member_raised));
  context.AddOperationTiming ("GraphRetrieve.member_added",
                              static_cast<double> (member_added));

  std::unordered_map<long long, Candidate> candidates;
  candidates.reserve (seeded.size ());
  for (const auto &candidate : seeded)
    {
      InsertOrBoost (candidates, candidate);
    }

  // Lexical seed channel for queries: FTS5 BM25 over memory text, fused
  // with the dense seed ranking by reciprocal rank. Dense seeding alone
  // misses turns that share the query's rare words (names, numbers) but not
  // its embedding. Ingest-time retrieval stays dense-only: lexical seeds
  // there cost per-turn time without improving recall (hc_bm25 sweep1).
  start_profile_timing ();
  const LexicalSeedConfig lexical_cfg = LoadLexicalSeedConfig ();
  std::unordered_map<long long, double> fused_scores;
  std::size_t lexical_hits = 0;
  std::size_t lexical_added = 0;
  if (lexical_cfg.enabled && lexical_cfg.limit > 0
      && signal.retention == Retention::Ephemeral
      && ::cortext::internal::IsTextPayload (signal.modality, signal.mimetype)
      && signal.payload && !signal.payload->empty () && embedding_dim > 0)
    {
      std::vector<store::memory_text_index_internal::Hit> hits;
      try
        {
          hits = store::memory_text_index_internal::Search (
              tx,
              std::string_view (
                  reinterpret_cast<const char *> (signal.payload->data ()),
                  signal.payload->size ()),
              p_ctx.retrieval_surface_cache.size (), lexical_cfg.search);
        }
      catch (const std::exception &e)
        {
          telemetry::LogWarn (
              "cortext.graph_retrieval.lexical_unavailable",
              { telemetry::Attribute::String ("error", e.what ()) });
        }
      lexical_hits = hits.size ();
      if (!hits.empty ())
        for (std::size_t rank = 0; rank < seeded.size (); ++rank)
          fused_scores[seeded[rank].memory_id]
              += 1.0 / (lexical_cfg.rrf_k + static_cast<double> (rank + 1));
      std::size_t lexical_rank = 0;
      for (const auto &hit : hits)
        {
          if (lexical_rank >= lexical_cfg.limit)
            break;
          auto candidate = LexicalCandidate (
              p_ctx, tx, hit.memory_id,
              static_cast<long long> (exclusion_ts), embedding_dim);
          if (!candidate)
            continue;
          ++lexical_rank;
          fused_scores[hit.memory_id]
              += lexical_cfg.weight
                 / (lexical_cfg.rrf_k + static_cast<double> (lexical_rank));
          if (candidates.count (hit.memory_id) != 0)
            continue;
          candidate->seed_score = core::Map01 (
              score_cosine (candidate->embedding));
          candidate->score = core::Clamp (candidate->seed_score, 0.0, 1.0);
          InsertOrBoost (candidates, std::move (*candidate));
          ++lexical_added;
        }
    }
  profile_timing ("GraphRetrieve.lexical_seeds", section_start);
  context.AddOperationTiming ("GraphRetrieve.lexical_hits",
                              static_cast<double> (lexical_hits));
  context.AddOperationTiming ("GraphRetrieve.lexical_added",
                              static_cast<double> (lexical_added));

  // Cross-modal channel for queries of any modality (see
  // CrossModalSeedConfig): one gap-corrected list per other stored modality,
  // fused by reciprocal rank.
  start_profile_timing ();
  const CrossModalSeedConfig xmodal_cfg = LoadCrossModalSeedConfig ();
  std::size_t xmodal_hits = 0;
  std::size_t xmodal_added = 0;
  if (xmodal_cfg.enabled && xmodal_cfg.limit > 0
      && signal.retention == Retention::Ephemeral && embedding_dim > 0
      && !signal.modality.empty ())
    {
      std::map<std::string, std::vector<CrossModalHit>> lists;
      try
        {
          lists = SearchCrossModalVectors (p_ctx, tx, signal.embedding,
                                           signal.modality, xmodal_cfg);
        }
      catch (const std::exception &e)
        {
          telemetry::LogWarn (
              "cortext.graph_retrieval.cross_modal_unavailable",
              { telemetry::Attribute::String ("error", e.what ()) });
        }
      for (const auto &[modality, hits] : lists)
        {
          (void)modality;
          xmodal_hits += hits.size ();
          if (!hits.empty () && fused_scores.empty ())
            for (std::size_t rank = 0; rank < seeded.size (); ++rank)
              fused_scores[seeded[rank].memory_id]
                  += 1.0 / (xmodal_cfg.rrf_k + static_cast<double> (rank + 1));
          std::size_t list_rank = 0;
          for (const auto &hit : hits)
            {
              if (list_rank >= xmodal_cfg.limit)
                break;
              auto candidate = LexicalCandidate (
                  p_ctx, tx, hit.memory_id,
                  static_cast<long long> (exclusion_ts), embedding_dim);
              if (!candidate)
                continue;
              ++list_rank;
              fused_scores[hit.memory_id]
                  += xmodal_cfg.weight
                     / (xmodal_cfg.rrf_k + static_cast<double> (list_rank));
              if (candidates.count (hit.memory_id) != 0)
                continue;
              candidate->seed_score = core::Map01 (
                  score_cosine (candidate->embedding));
              candidate->score = core::Clamp (candidate->seed_score, 0.0, 1.0);
              InsertOrBoost (candidates, std::move (*candidate));
              ++xmodal_added;
            }
        }
    }
  profile_timing ("GraphRetrieve.cross_modal_seeds", section_start);
  context.AddOperationTiming ("GraphRetrieve.cross_modal_hits",
                              static_cast<double> (xmodal_hits));
  context.AddOperationTiming ("GraphRetrieve.cross_modal_added",
                              static_cast<double> (xmodal_added));

  // Temporal channel for queries with a reference time: the long-term
  // memories nearest it in time (either direction), fused by reciprocal rank
  // like the keyword channel. It only adds candidates and rank mass; the
  // dense and keyword lists keep theirs. Time is stored signal metadata, so
  // every query modality uses it alike.
  if (reference_query && embedding_dim > 0)
    {
      start_profile_timing ();
      static const TemporalSeedConfig temporal_cfg = LoadTemporalSeedConfig ();
      std::vector<temporal_seed_internal::Hit> hits;
      if (temporal_cfg.limit > 0)
        {
          try
            {
              // Over-fetch: memories that are not seed-eligible surfaces
              // (vectorless, superseded families) are skipped below.
              hits = temporal_seed_internal::Nearest (
                  tx, reference_ts, static_cast<long long> (exclusion_ts),
                  temporal_cfg.limit * 2 + 4);
            }
          catch (const std::exception &e)
            {
              telemetry::LogWarn (
                  "cortext.graph_retrieval.temporal_unavailable",
                  { telemetry::Attribute::String ("error", e.what ()) });
            }
        }
      std::size_t temporal_added = 0;
      std::size_t temporal_rank = 0;
      if (!hits.empty () && fused_scores.empty ())
        for (std::size_t rank = 0; rank < seeded.size (); ++rank)
          fused_scores[seeded[rank].memory_id]
              += 1.0 / (lexical_cfg.rrf_k + static_cast<double> (rank + 1));
      for (const auto &hit : hits)
        {
          if (temporal_rank >= temporal_cfg.limit)
            break;
          auto candidate = LexicalCandidate (
              p_ctx, tx, hit.memory_id, static_cast<long long> (exclusion_ts),
              embedding_dim);
          if (!candidate)
            continue;
          ++temporal_rank;
          fused_scores[hit.memory_id]
              += temporal_cfg.weight
                 / (lexical_cfg.rrf_k + static_cast<double> (temporal_rank));
          if (candidates.count (hit.memory_id) != 0)
            continue;
          candidate->seed_score
              = core::Map01 (score_cosine (candidate->embedding));
          candidate->score = core::Clamp (candidate->seed_score, 0.0, 1.0);
          InsertOrBoost (candidates, std::move (*candidate));
          ++temporal_added;
        }
      telemetry::AddCounter ("cortext.retrieval.reference_time_queries_total",
                             1);
      if (signal.reference_as_of)
        telemetry::AddCounter ("cortext.retrieval.as_of_queries_total", 1);
      profile_timing ("GraphRetrieve.temporal_seeds", section_start);
      context.AddOperationTiming ("GraphRetrieve.temporal_hits",
                                  static_cast<double> (temporal_rank));
      context.AddOperationTiming ("GraphRetrieve.temporal_added",
                                  static_cast<double> (temporal_added));
    }

  start_profile_timing ();
  // Candidates are the already family-collapsed seed set.
  std::vector<Candidate> ranked_all;
  ranked_all.reserve (candidates.size ());
  for (auto &[memory_id, candidate] : candidates)
    {
      (void)memory_id;
      ranked_all.push_back (std::move (candidate));
    }
  if (fused_scores.empty ())
    SortCandidates (ranked_all);
  else
    std::sort (ranked_all.begin (), ranked_all.end (),
               [&fused_scores] (const Candidate &a, const Candidate &b) {
                 const auto ia = fused_scores.find (a.memory_id);
                 const auto ib = fused_scores.find (b.memory_id);
                 const double fa
                     = ia == fused_scores.end () ? 0.0 : ia->second;
                 const double fb
                     = ib == fused_scores.end () ? 0.0 : ib->second;
                 if (fa != fb)
                   return fa > fb;
                 if (a.score != b.score)
                   return a.score > b.score;
                 return a.memory_id > b.memory_id;
               });


  // Queries only: ingest-time retrieval feeds the engine's own operations,
  // not a hydrated packet.
  std::size_t neighbours_deferred = 0;
  if (signal.retention == Retention::Ephemeral)
    neighbours_deferred = DeferAttachedNeighbours (
        p_ctx, tx, ranked_all, static_cast<std::size_t> (output_limit));
  context.AddOperationTiming ("GraphRetrieve.neighbours_deferred",
                              static_cast<double> (neighbours_deferred));

  // Queries only: the learned late-interaction reranker reorders the head of
  // the pool after neighbour deferral and before the output cut, so the
  // packet follows its order. It runs after deferral on purpose: deferring
  // the neighbours of its picks lowered Eval1 packet gold-turn recall from
  // 0.938 to 0.892; deferral still orders memories it does not move.
  // A query whose tower has no trained position map (no query vectors, e.g.
  // audio today) keeps the engine order: the model never learned to rank
  // from a lone global vector.
  if (signal.retention == Retention::Ephemeral
      && context.GetConfig ().late_interaction != nullptr
      && signal.late_interaction.count > 0)
    {
      const auto li_start = std::chrono::steady_clock::now ();
      telemetry::ScopedSpan li_span ("cortext.retrieval.late_interaction");
      std::size_t li_moved = 0;
      try
        {
          li_moved = RerankLateInteraction (
              *context.GetConfig ().late_interaction, signal, tx, ranked_all);
          li_span.SetAttribute ("cortext.li.moved",
                                static_cast<std::int64_t> (li_moved));
          li_span.SetStatusOk ();
        }
      catch (const std::exception &e)
        {
          telemetry::LogWarn (
              "cortext.graph_retrieval.late_interaction_unavailable",
              { telemetry::Attribute::String ("error", e.what ()) });
        }
      context.AddOperationTiming ("GraphRetrieve.li_moved",
                                  static_cast<double> (li_moved));
      context.AddOperationTiming (
          "GraphRetrieve.late_interaction_ms",
          std::chrono::duration<double, std::milli> (
              std::chrono::steady_clock::now () - li_start)
              .count ());
    }


  // Standing memories join query packets whatever their rank here.
  if (signal.retention == Retention::Ephemeral && embedding_dim > 0)
    {
      start_profile_timing ();
      const auto standing_mode
          = modality_agnostic_internal::ActiveStandingMode ();
      std::vector<retrieval_trace::StandingPick> standing_ids;
      if (standing_mode != modality_agnostic_internal::StandingMode::Off)
        {
          try
            {
              standing_ids = SelectStandingSignals (
                  p_ctx, tx, signal, static_cast<long long> (exclusion_ts),
                  embedding_dim, lexical_cfg.rrf_k, standing_mode,
                  anisotropy_ptr, zca_ptr, &zca_rescore_ms);
            }
          catch (const std::exception &e)
            {
              telemetry::LogWarn (
                  "cortext.graph_retrieval.standing_unavailable",
                  { telemetry::Attribute::String ("error", e.what ()) });
            }
        }
      context.AddOperationTiming ("GraphRetrieve.standing_selected",
                                  static_cast<double> (standing_ids.size ()));
      retrieval_trace::SetLastStandingPicks (standing_ids);
      profile_timing ("GraphRetrieve.standing", section_start);
    }
  const auto direct_count = std::min<std::size_t> (
      ranked_all.size (), static_cast<std::size_t> (output_limit));
  std::vector<Candidate> ranked (
      ranked_all.begin (),
      ranked_all.begin () + static_cast<std::ptrdiff_t> (direct_count));
  std::unordered_set<long long> selected_memory_ids;
  selected_memory_ids.reserve (direct_count);
  for (const auto &candidate : ranked)
    {
      selected_memory_ids.insert (candidate.memory_id);
    }

  std::vector<retrieval_trace::RejectedCandidate> rejected_trace;
  rejected_trace.reserve (std::min<std::size_t> (64, ranked_all.size ()));
  const auto cutoff_it = std::min_element (
      ranked.begin (), ranked.end (), [] (const Candidate &a,
                                          const Candidate &b) {
        return a.score < b.score;
      });
  const double cutoff_score
      = cutoff_it == ranked.end () ? 0.0 : cutoff_it->score;
  for (const auto &candidate : ranked_all)
    {
      if (rejected_trace.size () >= 64)
        {
          break;
        }
      if (selected_memory_ids.count (candidate.memory_id) != 0)
        {
          continue;
        }
      retrieval_trace::RankedCandidate trace;
      trace.embedding_id = candidate.embedding_id;
      trace.memory_id = candidate.memory_id;
      trace.score = candidate.score;
      trace.relevance = candidate.seed_score;
      trace.activation.base_level = candidate.seed_score;
      trace.activation.activation_total = candidate.score;
      retrieval_trace::RejectedCandidate rejected;
      rejected.candidate = trace;
      rejected.reason = "below_output_limit";
      rejected.stage = "selection";
      rejected.observed = candidate.score;
      rejected.threshold = cutoff_score;
      rejected_trace.push_back (std::move (rejected));
    }
  profile_timing ("GraphRetrieve.rank_candidates", section_start);

  std::unordered_map<long long, Eigen::VectorXf> out;
  out.reserve (ranked.size ());
  std::vector<long long> selected_order;
  selected_order.reserve (ranked.size ());
  std::vector<OperationContext::RetrievedMemoryCandidate> retrieved_candidates;
  retrieved_candidates.reserve (ranked.size ());
  std::vector<retrieval_trace::RankedCandidate> trace_ranked;
  trace_ranked.reserve (ranked.size ());
  for (const auto &candidate : ranked)
    {
      out.emplace (candidate.embedding_id, candidate.embedding);
      selected_order.push_back (candidate.embedding_id);
      retrieved_candidates.push_back (
          { candidate.memory_id, candidate.embedding_id, candidate.embedding,
            candidate.score });

      retrieval_trace::RankedCandidate trace;
      trace.embedding_id = candidate.embedding_id;
      trace.memory_id = candidate.memory_id;
      trace.score = candidate.score;
      trace.relevance = candidate.seed_score;
      trace.activation.base_level = candidate.seed_score;
      trace.activation.activation_total = candidate.score;
      trace_ranked.push_back (trace);
    }

  retrieval_trace::SetLastSelectedEmbeddingOrder (selected_order);
  retrieval_trace::SetLastRankedCandidates (trace_ranked);
  retrieval_trace::SetLastRejectedCandidates (rejected_trace);
  retrieval_trace::SetLastRetrievalSummary ({});
  context.SetRetrievedMemoryEmbeddings (std::move (out));
  context.SetRetrievedMemoryCandidates (std::move (retrieved_candidates));
  if (profile_graph_retrieval)
    {
      context.AddOperationTiming (
          "GraphRetrieve.candidate_count",
          static_cast<double> (ranked_all.size ()));
      context.AddOperationTiming ("GraphRetrieve.candidate_activity",
                                  ranked_all.empty () ? 0.0 : 1.0);
      context.AddOperationTiming (
          "GraphRetrieve.family_exact_comparison_count",
          static_cast<double> (family_exact_comparison_budget.used));
      context.AddOperationTiming (
          "GraphRetrieve.family_exact_comparison_activity",
          family_exact_comparison_budget.used > 0 ? 1.0 : 0.0);
      context.AddOperationTiming (
          "GraphRetrieve.cache_rebuild_count",
          static_cast<double> (cache_rebuild_count));
      context.AddOperationTiming ("GraphRetrieve.cache_rebuild_activity",
                                  cache_rebuild_count > 0 ? 1.0 : 0.0);
      const std::size_t rows_visited = std::max<std::size_t> (
          seed_cache_profile.distance_rows, rows.size ());
      context.AddOperationTiming (
          "GraphRetrieve.rows_visited",
          static_cast<double> (rows_visited));
      context.AddOperationTiming ("GraphRetrieve.rows_visited_activity",
                                  rows_visited > 0 ? 1.0 : 0.0);
    }
  context.AddOperationTiming ("GraphRetrieve.rank1_proj_ms", rank1_proj_ms);
  context.AddOperationTiming ("GraphRetrieve.zca_build_ms", zca_build_ms);
  context.AddOperationTiming ("GraphRetrieve.zca_rescore_ms", zca_rescore_ms);
  context.AddOperationTiming (
      "GraphRetrieve.total",
      std::chrono::duration<double, std::milli> (
          std::chrono::steady_clock::now () - started)
          .count ());

  telemetry::LogDebug ("cortext.graph_retrieval", {
    telemetry::Attribute::Int64 ("selected_count",
                                 static_cast<int64_t> (ranked.size ())),
    telemetry::Attribute::Int64 ("seed_count",
                                 static_cast<int64_t> (seeded.size ())),
    telemetry::Attribute::Double (
        "cortext.retrieval.anisotropy_beta",
        anisotropy_active ? anisotropy_proj.beta : 0.0),
    telemetry::Attribute::Double (
        "cortext.retrieval.zca_eps_eff",
        zca_active && zca_query.state ? zca_query.state->eps_eff : 0.0)
  });
}

} // namespace cortext::operations
