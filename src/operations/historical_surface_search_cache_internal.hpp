#pragma once

#include "cortext/internal/embedding_arena.hpp"
#include "cortext/processor/processor_context.hpp"
#include "family_embedding_features_internal.hpp"
#include "sparse_retrieval_route_internal.hpp"
#include "sparse_retrieval_route_sqlite_internal.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <type_traits>
#include <utility>
#include <vector>

namespace cortext::operations::historical_surface_search_cache_internal
{

struct Entry
{
  struct MemoryReference
  {
    long long memory_id = 0;
    long long start_ts = 0;
    std::string kind;
    std::string source_id;
  };

  long long embedding_id = 0;
  long long base_embedding_id = 0;
  long long memory_id = 0;
  long long start_ts = 0;
  std::string kind;
  std::string source_id;
  internal::SharedEmbedding embedding; ///< Arena row (shared, immutable)
  std::vector<MemoryReference> memory_references;
  /// Lazily built family-collapse norms; the normalized vector itself is
  /// re-expanded from the arena row on use.
  mutable std::shared_ptr<const family_embedding_features_internal::Norms>
      family_norms;

  Entry () = default;

  Entry (long long embedding_id_value, long long memory_id_value,
         long long start_ts_value, std::string kind_value,
         std::string source_id_value,
         internal::SharedEmbedding embedding_value,
         long long base_embedding_id_value = 0)
      : embedding_id (embedding_id_value),
        base_embedding_id (base_embedding_id_value),
        memory_id (memory_id_value),
        start_ts (start_ts_value), kind (std::move (kind_value)),
        source_id (std::move (source_id_value)),
        embedding (std::move (embedding_value))
  {
  }
};

inline family_embedding_features_internal::Features
FamilyFeatures (const Entry &entry)
{
  if (!entry.family_norms)
    entry.family_norms
        = std::make_shared<const family_embedding_features_internal::Norms> (
            family_embedding_features_internal::BuildNorms (
                entry.embedding.data (), entry.embedding.size ()));
  return family_embedding_features_internal::Expand (
      entry.embedding.data (), entry.embedding.size (), *entry.family_norms);
}

/// Squared Euclidean distance from one arena row to @p query, evaluated as
/// the same row-major partial reduction the flat search buffers used, so a
/// scan over arena rows ranks bit-identically to the former matrix scan.
inline float
RowSquaredDistance (const internal::SharedEmbedding &row,
                    const Eigen::VectorXf &query)
{
  using RowMajorMatrix
      = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const Eigen::Map<const RowMajorMatrix> matrix (row.data (), 1,
                                                 query.size ());
  return (matrix.rowwise () - query.transpose ()).rowwise ().squaredNorm ()(
      0);
}

/// Squared Euclidean distance from one arena row to @p query, evaluated as
/// the row-block expression `(matrix.row (i) - query^T).squaredNorm ()` the
/// flat search buffers used for candidate rescoring.
inline float
RowBlockSquaredDistance (const internal::SharedEmbedding &row,
                         const Eigen::VectorXf &query)
{
  using RowMajorMatrix
      = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const Eigen::Map<const RowMajorMatrix> matrix (row.data (), 1,
                                                 query.size ());
  return (matrix.row (0) - query.transpose ()).squaredNorm ();
}

struct RankedEntry
{
  std::size_t index = 0;
  float distance = 0.0f;
};

inline bool
HasLongTermReference (const Entry &entry)
{
  return std::any_of (entry.memory_references.begin (),
                      entry.memory_references.end (), [] (const auto &reference) {
                        return reference.memory_id > 0
                               && reference.kind == "LONG_TERM";
                      });
}

inline bool
IsSupersessionCandidateEntry (const Entry &entry)
{
  return std::any_of (
      entry.memory_references.begin (), entry.memory_references.end (),
      [] (const auto &reference) {
        return reference.memory_id > 0
               && (reference.kind == "LONG_TERM"
                   || reference.kind == "ASSOCIATION");
      });
}

inline std::size_t
SupersessionReferenceCount (const Entry &entry)
{
  return static_cast<std::size_t> (std::count_if (
      entry.memory_references.begin (), entry.memory_references.end (),
      [] (const auto &reference) {
        return reference.memory_id > 0
               && (reference.kind == "LONG_TERM"
                   || reference.kind == "ASSOCIATION");
      }));
}

inline const Entry::MemoryReference *
FindSupersessionMemoryReference (const Entry &entry, long long memory_id)
{
  const auto reference = std::find_if (
      entry.memory_references.begin (), entry.memory_references.end (),
      [memory_id] (const auto &candidate) {
        return candidate.memory_id == memory_id
               && (candidate.kind == "LONG_TERM"
                   || candidate.kind == "ASSOCIATION");
      });
  return reference == entry.memory_references.end () ? nullptr
                                                      : &*reference;
}

struct State
{
  /// Processor context this state is registered under. Route embedding
  /// providers resolve the context's live state through it, so a route handle
  /// carried across Reset keeps resolving current rows.
  const ProcessorContext *owner = nullptr;
  bool recovery_failed = false;
  bool current_surface_database_current = false;
  bool current_surface_search_current = false;
  bool processor_surface_complete = false;
  int embedding_dim = 0;
  std::vector<Entry> entries;
  std::unordered_map<long long, std::size_t> embedding_index;
  std::vector<std::size_t> long_term_entry_indices;
  std::unordered_map<std::size_t, std::size_t> long_term_index_positions;
  std::vector<std::size_t> supersession_entry_indices;
  std::unordered_map<std::size_t, std::size_t>
      supersession_index_positions;
  std::unordered_map<long long, std::size_t>
      supersession_entry_by_memory;
  std::unordered_set<long long> supersession_population_mismatches;
  bool supersession_population_ambiguous = false;
  bool supersession_tie_order_equivalent = true;
  bool supersession_embedding_fanout = false;
  long long supersession_max_embedding_id = 0;
  long long supersession_max_memory_id = 0;
  std::vector<Entry> current_entries;
  std::unordered_map<long long, std::size_t> current_memory_index;
  std::map<long long, std::size_t> current_memory_order;
  mutable std::vector<float> distance_scratch;
  mutable std::vector<RankedEntry> ranked_scratch;
  sparse_retrieval_route_sqlite_internal::Parameters
      sparse_route_parameters
          = sparse_retrieval_route_sqlite_internal::DefaultParameters ();
  std::shared_ptr<sparse_retrieval_route_internal::Route> sparse_route;
  std::shared_ptr<sparse_retrieval_route_sqlite_internal::Route>
      sqlite_sparse_route;
  std::shared_ptr<sparse_retrieval_route_sqlite_internal::Route>
      sqlite_sparse_route_backfill;
  std::size_t sqlite_sparse_route_backfill_last_sealed_rows = 0;
  bool sqlite_sparse_route_backfill_last_published = false;
  int sqlite_sparse_route_backfill_failure_code = 0;
  std::size_t sqlite_sparse_route_backfill_failure_count = 0;
};

inline std::shared_ptr<const State> Find (const ProcessorContext &ctx);

/// Lets a SQLite route share the current surface's arena rows for resident
/// graph nodes instead of holding its own normalized copies. The route
/// verifies every shared row bit for bit, so a stale provider only costs a
/// copy, never a different distance.
inline sparse_retrieval_route_sqlite_internal::Route::EmbeddingProvider
EmbeddingProviderFor (const State &state)
{
  const ProcessorContext *owner = state.owner;
  if (owner == nullptr)
    return {};
  return [owner] (long long memory_id) -> internal::SharedEmbedding {
        const auto current = Find (*owner);
        if (!current || current->recovery_failed)
          return {};
        const auto index = current->current_memory_index.find (memory_id);
        if (index == current->current_memory_index.end ()
            || index->second >= current->current_entries.size ())
          return {};
        return current->current_entries[index->second].embedding;
      };
}

inline std::shared_ptr<sparse_retrieval_route_internal::Route>
EnsureSparseRoute (State &state)
{
  if (state.sparse_route)
    return state.sparse_route;
  std::vector<std::pair<long long, Eigen::VectorXf>> entries;
  entries.reserve (state.current_entries.size ());
  for (const auto &entry : state.current_entries)
    {
      if (entry.memory_id <= 0
          || entry.embedding.size () != state.embedding_dim)
        return nullptr;
      entries.emplace_back (entry.memory_id, entry.embedding.ToVector ());
    }
  state.sparse_route = sparse_retrieval_route_internal::Route::Create (
      state.embedding_dim, entries, state.sparse_route_parameters.hnsw);
  return state.sparse_route;
}

inline std::shared_ptr<sparse_retrieval_route_internal::Route>
BootstrapSparseRoute (State &state)
{
  if (state.sparse_route)
    return state.sparse_route;
  if (state.current_entries.size ()
          <= state.sparse_route_parameters.route_capacity
      || state.current_entries.size ()
             > state.sparse_route_parameters.route_bootstrap_limit)
    return nullptr;
  return EnsureSparseRoute (state);
}

inline std::shared_ptr<sparse_retrieval_route_sqlite_internal::Route>
OpenSQLiteSparseRoute (State &state, Store &store)
{
  if (state.sqlite_sparse_route)
    return state.sqlite_sparse_route;
  state.sqlite_sparse_route
      = sparse_retrieval_route_sqlite_internal::Route::Open (
          store, state.embedding_dim, state.sparse_route_parameters,
          EmbeddingProviderFor (state));
  if (!state.sqlite_sparse_route)
    return nullptr;

  if (!state.sqlite_sparse_route->HasDirtyMemoryIds ()
      && state.sqlite_sparse_route->ActiveCount ()
             != state.current_entries.size ())
    {
      (void)state.sqlite_sparse_route->Invalidate ();
      state.sqlite_sparse_route.reset ();
    }
  return state.sqlite_sparse_route;
}

/// Stage the durable dirty journal as a knob-bounded exact delta over the
/// persisted graph. The graph may stay stale between consolidation edges:
/// changed and newly inserted nodes are scored from the authoritative current
/// surface, removed nodes are excluded, and unchanged nodes continue to use
/// row-addressed HNSW traversal. Overflow fails closed to the exact path.
inline std::optional<std::size_t>
StageSQLiteSparseRouteDirtyForSearch (
  State &state,
    sparse_retrieval_route_sqlite_internal::Route &route)
{
  const std::size_t capacity
      = state.sparse_route_parameters.route_capacity;
  if (capacity == 0)
    return std::nullopt;
  // Read one derived sentinel beyond C only to prove whether the complete
  // journal fits. At most C identities are ever staged as query work.
  const auto dirty_memory_ids = route.DirtyMemoryIds (capacity + 1);
  if (!dirty_memory_ids || dirty_memory_ids->size () > capacity)
    return std::nullopt;
  for (const long long memory_id : *dirty_memory_ids)
    {
      const auto current = state.current_memory_index.find (memory_id);
      if (current == state.current_memory_index.end ())
        {
          if (!route.StagePendingRemove (memory_id))
            return std::nullopt;
          continue;
        }
      const std::size_t index = current->second;
      if (index >= state.current_entries.size ()
          || state.current_entries[index].memory_id != memory_id
          || !route.StagePendingUpsert (
              memory_id, state.current_entries[index].embedding.View ()))
        return std::nullopt;
    }
  return dirty_memory_ids->size ();
}

inline bool
AdvanceSQLiteSparseRouteBackfill (State &state, Store &store)
{
  state.sqlite_sparse_route_backfill_last_sealed_rows = 0;
  state.sqlite_sparse_route_backfill_last_published = false;
  const std::size_t proactive_start_size
      = state.sparse_route_parameters.route_capacity
                > state.sparse_route_parameters.backfill_batch_size
            ? state.sparse_route_parameters.route_capacity
                  - state.sparse_route_parameters.backfill_batch_size
            : 1;
  if (state.sqlite_sparse_route
      || state.current_entries.size () < proactive_start_size)
    return true;
  if (!state.sqlite_sparse_route_backfill)
    state.sqlite_sparse_route_backfill
        = sparse_retrieval_route_sqlite_internal::Route::OpenOrBeginBuild (
            store, state.embedding_dim, state.sparse_route_parameters,
            EmbeddingProviderFor (state));
  auto &build = state.sqlite_sparse_route_backfill;
  if (!build || !build->IsBuilding ())
    return false;

  const auto dirty_memory_ids = build->DirtyMemoryIds (
      state.sparse_route_parameters.route_capacity);
  if (!dirty_memory_ids)
    return false;
  std::size_t dirty_staged = 0;
  for (const long long memory_id : *dirty_memory_ids)
    {
      const auto current = state.current_memory_index.find (memory_id);
      if (current == state.current_memory_index.end ())
        {
          if (!build->StagePendingRemove (memory_id))
            return false;
          ++dirty_staged;
          continue;
        }
      const std::size_t index = current->second;
      if (index >= state.current_entries.size ()
          || state.current_entries[index].memory_id != memory_id
          || !build->StagePendingUpsert (
              memory_id, state.current_entries[index].embedding.View ()))
        return false;
      ++dirty_staged;
    }

  const long long cursor = build->BuildCursor ();
  auto current = state.current_memory_order.upper_bound (cursor);
  std::size_t staged = 0;
  long long next_cursor = cursor;
  while (current != state.current_memory_order.end ()
         && staged < state.sparse_route_parameters.backfill_batch_size)
    {
      const long long memory_id = current->first;
      const std::size_t index = current->second;
      if (index >= state.current_entries.size ()
          || state.current_entries[index].memory_id != memory_id
          || !build->StagePendingUpsert (
              memory_id, state.current_entries[index].embedding.View ()))
        {
          (void)build->Invalidate ();
          build.reset ();
          return false;
        }
      next_cursor = memory_id;
      ++staged;
      ++current;
    }
  if (dirty_staged > 0 || staged > 0)
    {
      if (!build->SetBuildCursor (next_cursor) || !build->Seal ())
        {
          state.sqlite_sparse_route_backfill_failure_code
              = build->LastSealFailureCode ();
          ++state.sqlite_sparse_route_backfill_failure_count;
          if (state.sqlite_sparse_route_backfill_failure_code == 62)
            {
              build.reset ();
              return false;
            }
          (void)build->SetBuildCursor (cursor);
          return false;
        }
      // Preserve the most recent failure code after a later successful retry.
      // The cumulative failure count is otherwise impossible to diagnose from
      // a completed profile because success would erase the paired cause.
      state.sqlite_sparse_route_backfill_last_sealed_rows = staged;
    }
  if (build->HasDirtyMemoryIds ())
    return true;
  if (current != state.current_memory_order.end ())
    return true;
  if (build->ActiveCount () != state.current_entries.size ()
      || !build->PublishBuild (state.current_entries.size ()))
    return false;
  state.sqlite_sparse_route = build;
  build.reset ();
  state.sqlite_sparse_route_backfill_last_published = true;
  return true;
}

inline bool
ReconcileSQLiteSparseRoute (
    State &state, Store &store,
    const std::shared_ptr<sparse_retrieval_route_sqlite_internal::Route>
        &prior,
    const std::shared_ptr<sparse_retrieval_route_internal::Route> &hnsw)
{
  if (prior)
    {
      const auto dirty_memory_ids = prior->DirtyMemoryIds (
          state.sparse_route_parameters.route_capacity);
      if (!dirty_memory_ids)
        {
          (void)prior->Invalidate ();
          state.sqlite_sparse_route.reset ();
          return false;
        }
      for (const long long memory_id : *dirty_memory_ids)
        {
          const auto current = state.current_memory_index.find (memory_id);
          if (current == state.current_memory_index.end ())
            {
              if (!prior->StagePendingRemove (memory_id))
                return false;
              continue;
            }
          const std::size_t index = current->second;
          if (index >= state.current_entries.size ()
              || state.current_entries[index].memory_id != memory_id
              || !prior->StagePendingUpsert (
                  memory_id, state.current_entries[index].embedding.View ()))
            return false;
        }
      if (!dirty_memory_ids->empty () && !prior->Seal ())
        {
          (void)prior->Invalidate ();
          state.sqlite_sparse_route.reset ();
          return false;
        }
      state.sqlite_sparse_route = prior;
      return true;
    }
  if (auto persisted
      = sparse_retrieval_route_sqlite_internal::Route::Open (
          store, state.embedding_dim, state.sparse_route_parameters,
          EmbeddingProviderFor (state)))
    {
      state.sqlite_sparse_route = std::move (persisted);
      return true;
    }
  if (!hnsw)
    return false;
  std::vector<std::pair<long long, Eigen::VectorXf>> entries;
  entries.reserve (state.current_entries.size ());
  for (const auto &entry : state.current_entries)
    {
      if (entry.memory_id <= 0
          || entry.embedding.size () != state.embedding_dim)
        return false;
      entries.emplace_back (entry.memory_id, entry.embedding.ToVector ());
    }
  state.sqlite_sparse_route
      = sparse_retrieval_route_sqlite_internal::Route::Create (
          store, state.embedding_dim, entries, *hnsw,
          state.sparse_route_parameters, EmbeddingProviderFor (state));
  return state.sqlite_sparse_route != nullptr;
}

inline bool
IncrementalSparseRouteSealReady (const State &state,
                                 bool require_sqlite_route)
{
  return !state.recovery_failed && state.current_surface_search_current
         && state.processor_surface_complete
         && (require_sqlite_route
                 ? (state.sqlite_sparse_route != nullptr
                    || state.sqlite_sparse_route_backfill != nullptr
                    || state.current_entries.size ()
                           > state.sparse_route_parameters.route_capacity)
                 : (state.sparse_route != nullptr
                    || state.current_entries.size ()
                           > state.sparse_route_parameters.route_capacity));
}

inline bool
SealSparseRouteDelta (State &state)
{
  if (!state.sparse_route || !state.sparse_route->SealDelta ())
    {
      if (state.sqlite_sparse_route)
        (void)state.sqlite_sparse_route->Invalidate ();
      state.sparse_route.reset ();
      state.sqlite_sparse_route.reset ();
      return false;
    }
  return true;
}

inline bool
ReconcileSparseRoute (
    State &state,
    const std::shared_ptr<sparse_retrieval_route_internal::Route> &prior)
{
  std::vector<std::pair<long long, Eigen::VectorXf>> entries;
  entries.reserve (state.current_entries.size ());
  for (const auto &entry : state.current_entries)
    {
      if (entry.memory_id <= 0
          || entry.embedding.size () != state.embedding_dim)
        return false;
      entries.emplace_back (entry.memory_id, entry.embedding.ToVector ());
    }
  if (prior && prior->Sync (entries) && prior->SealDelta ())
    {
      state.sparse_route = prior;
      return true;
    }
  if (prior)
    {
      // A failed incremental seal must not hide an unbounded consolidation
      // rebuild. Drop the derived route and let exact retrieval remain the
      // correctness fallback until it can be recovered from SQLite.
      state.sparse_route.reset ();
      return false;
    }
  state.sparse_route = sparse_retrieval_route_internal::Route::Create (
      state.embedding_dim, entries, state.sparse_route_parameters.hnsw);
  return state.sparse_route != nullptr;
}

inline bool
CurrentMatchesSupersessionEntry (const State &state, long long memory_id)
{
  const auto historical = state.supersession_entry_by_memory.find (memory_id);
  const auto current = state.current_memory_index.find (memory_id);
  if (historical == state.supersession_entry_by_memory.end ()
      || current == state.current_memory_index.end ()
      || historical->second >= state.entries.size ()
      || current->second >= state.current_entries.size ())
    return false;
  const auto &base = state.entries[historical->second];
  const auto &surface = state.current_entries[current->second];
  return surface.base_embedding_id == base.embedding_id
         && surface.embedding.size () == base.embedding.size ()
         && surface.embedding.View ().isApprox (base.embedding.View (),
                                               0.0f);
}

inline void
RefreshSupersessionPopulationMismatch (State &state, long long memory_id)
{
  const bool has_historical
      = state.supersession_entry_by_memory.count (memory_id) != 0;
  const bool has_current = state.current_memory_index.count (memory_id) != 0;
  if (!has_historical && !has_current)
    {
      state.supersession_population_mismatches.erase (memory_id);
      return;
    }
  if (CurrentMatchesSupersessionEntry (state, memory_id))
    state.supersession_population_mismatches.erase (memory_id);
  else
    state.supersession_population_mismatches.insert (memory_id);
}

inline bool
CurrentPopulationCoversHistorical (const State &state,
                                   long long excluded_memory_id)
{
  if (state.supersession_population_ambiguous
      || state.supersession_embedding_fanout
      || !state.supersession_tie_order_equivalent)
    return false;
  if (state.supersession_population_mismatches.empty ())
    return true;
  return state.supersession_population_mismatches.size () == 1
         && state.supersession_population_mismatches.count (
                excluded_memory_id)
                == 1;
}

struct SupersessionCandidate
{
  long long memory_id = 0;
  /// Arena row borrowed from a cache entry kept alive by the rows' owner.
  const internal::SharedEmbedding *borrowed_embedding = nullptr;
  std::optional<Eigen::VectorXf> owned_embedding;

  bool
  HasEmbedding () const
  {
    return borrowed_embedding != nullptr || owned_embedding.has_value ();
  }

  Eigen::Index
  EmbeddingSize () const
  {
    return borrowed_embedding != nullptr
               ? borrowed_embedding->size ()
               : (owned_embedding ? owned_embedding->size () : 0);
  }
};

struct SupersessionCandidateRows
{
  std::shared_ptr<const State> cache_owner;
  std::vector<SupersessionCandidate> rows;
};

template <typename Target>
inline double
SupersessionCosineSimilarity (const Eigen::VectorXf &query,
                              double query_norm,
                              const Eigen::MatrixBase<Target> &target)
{
  if (query.size () == 0 || query.size () != target.size ())
    {
      return 0.0;
    }
  static_assert (std::is_same_v<typename Target::Scalar, float>);
  const double target_norm = target.norm ();
  if (query_norm == 0.0 || target_norm == 0.0)
    {
      return 0.0;
    }
  return query.dot (target) / (query_norm * target_norm);
}

struct RegistryState
{
  std::mutex mutex;
  std::unordered_map<const ProcessorContext *, std::shared_ptr<State>> states;
};

inline RegistryState &
Registry ()
{
  // Avoid static-destruction ordering hazards for process-lifetime processors.
  // Entries are still erased by SignalProcessor teardown; only the empty
  // registry owner itself intentionally survives until process exit.
  static RegistryState *registry = new RegistryState ();
  return *registry;
}

inline std::shared_ptr<State>
FindMutable (const ProcessorContext &ctx)
{
  auto &registry = Registry ();
  std::lock_guard<std::mutex> lock (registry.mutex);
  const auto it = registry.states.find (&ctx);
  return it == registry.states.end () ? nullptr : it->second;
}

inline std::shared_ptr<const State>
Find (const ProcessorContext &ctx)
{
  return FindMutable (ctx);
}

inline bool
RecoveryFailed (const ProcessorContext &ctx)
{
  const auto state = Find (ctx);
  return state && state->recovery_failed;
}

inline bool
CurrentSurfaceDatabaseCurrent (const ProcessorContext &ctx)
{
  const auto state = Find (ctx);
  return state && state->current_surface_database_current;
}

inline bool
CurrentSurfaceSearchCurrent (const ProcessorContext &ctx)
{
  const auto state = Find (ctx);
  return state && state->current_surface_search_current;
}

inline void
SetCurrentSurfaceDatabaseCurrent (const ProcessorContext &ctx,
                                  bool database_current)
{
  auto &registry = Registry ();
  std::lock_guard<std::mutex> lock (registry.mutex);
  auto &state = registry.states[&ctx];
  if (!state)
    {
      state = std::make_shared<State> ();
      state->owner = &ctx;
    }
  state->current_surface_database_current = database_current;
}

inline void
SetProcessorSurfaceComplete (const ProcessorContext &ctx, bool complete)
{
  auto &registry = Registry ();
  std::lock_guard<std::mutex> lock (registry.mutex);
  auto &state = registry.states[&ctx];
  if (!state)
    {
      state = std::make_shared<State> ();
      state->owner = &ctx;
    }
  state->processor_surface_complete = complete;
}

inline void
SetSparseRouteParameters (
    const ProcessorContext &ctx,
    sparse_retrieval_route_sqlite_internal::Parameters parameters)
{
  auto &registry = Registry ();
  std::lock_guard<std::mutex> lock (registry.mutex);
  auto &state = registry.states[&ctx];
  if (!state)
    {
      state = std::make_shared<State> ();
      state->owner = &ctx;
    }
  state->sparse_route_parameters = std::move (parameters);
}

inline void
MarkRecoveryFailed (const ProcessorContext &ctx,
                    bool preserve_surface_state = false)
{
  auto state = std::make_shared<State> ();
  state->owner = &ctx;
  state->recovery_failed = true;
  auto &registry = Registry ();
  std::lock_guard<std::mutex> lock (registry.mutex);
  const auto existing = registry.states.find (&ctx);
  if (preserve_surface_state && existing != registry.states.end ()
      && existing->second)
    {
      state->current_surface_database_current
          = existing->second->current_surface_database_current;
      state->processor_surface_complete
          = existing->second->processor_surface_complete;
      state->embedding_dim = existing->second->embedding_dim;
      state->sparse_route_parameters
          = existing->second->sparse_route_parameters;
      // Preserve only the current-to-base lineage needed to reconstruct the
      // search surface (entries share their arena rows), and recovery_failed
      // keeps every cache reader fail-closed.
      state->current_entries = existing->second->current_entries;
      state->current_memory_index = existing->second->current_memory_index;
      state->current_memory_order = existing->second->current_memory_order;
      // An unpublished generation cannot affect retrieval correctness. Keep
      // its bounded progress across exact-SQL recovery and let the next
      // authoritative Reset validate the population before publication.
      state->sqlite_sparse_route_backfill
          = existing->second->sqlite_sparse_route_backfill;
      state->sqlite_sparse_route_backfill_failure_code
          = existing->second->sqlite_sparse_route_backfill_failure_code;
      state->sqlite_sparse_route_backfill_failure_count
          = existing->second->sqlite_sparse_route_backfill_failure_count;
    }
  registry.states[&ctx] = std::move (state);
}

inline void
Erase (const ProcessorContext &ctx)
{
  auto &registry = Registry ();
  std::lock_guard<std::mutex> lock (registry.mutex);
  registry.states.erase (&ctx);
}

inline bool
Reset (const ProcessorContext &ctx, std::vector<Entry> entries,
       std::vector<Entry> current_entries = {})
{
  const auto prior_state = FindMutable (ctx);
  auto state = std::make_shared<State> ();
  state->owner = &ctx;
  std::unordered_map<long long, std::size_t> unique_embedding_index;
  state->entries.reserve (entries.size ());
  for (auto &entry : entries)
    {
      if (entry.memory_id > 0)
        {
          entry.memory_references.push_back (
              { entry.memory_id, entry.start_ts, entry.kind,
                entry.source_id });
        }
      const auto existing = unique_embedding_index.find (entry.embedding_id);
      if (existing == unique_embedding_index.end ())
        {
          unique_embedding_index.emplace (entry.embedding_id,
                                          state->entries.size ());
          state->entries.push_back (std::move (entry));
          continue;
        }
      auto &representative = state->entries[existing->second];
      if (entry.embedding.size () != representative.embedding.size ()
          || !entry.embedding.View ().isApprox (
              representative.embedding.View (), 0.0f))
        {
          Erase (ctx);
          return false;
        }
      representative.memory_references.insert (
          representative.memory_references.end (),
          std::make_move_iterator (entry.memory_references.begin ()),
          std::make_move_iterator (entry.memory_references.end ()));
    }
  for (auto &entry : state->entries)
    {
      std::sort (entry.memory_references.begin (),
                 entry.memory_references.end (), [] (const auto &a,
                                                      const auto &b) {
                   if (a.start_ts != b.start_ts)
                     {
                       return a.start_ts < b.start_ts;
                     }
                   return a.memory_id < b.memory_id;
                 });
      entry.memory_references.erase (
          std::unique (entry.memory_references.begin (),
                       entry.memory_references.end (), [] (const auto &a,
                                                           const auto &b) {
                         return a.memory_id == b.memory_id;
                       }),
          entry.memory_references.end ());
    }
  if (state->entries.empty () && current_entries.empty ())
    {
      state->current_surface_search_current = true;
      auto &registry = Registry ();
      std::lock_guard<std::mutex> lock (registry.mutex);
      registry.states[&ctx] = std::move (state);
      return true;
    }
  state->embedding_dim = static_cast<int> (
      state->entries.empty () ? current_entries.front ().embedding.size ()
                              : state->entries.front ().embedding.size ());
  if (state->embedding_dim <= 0)
    {
      Erase (ctx);
      return false;
    }
  state->embedding_index.reserve (state->entries.size ());
  for (std::size_t index = 0; index < state->entries.size (); ++index)
    {
      const auto &entry = state->entries[index];
      if (entry.embedding_id <= 0
          || entry.embedding.size () != state->embedding_dim
          || !state->embedding_index.emplace (entry.embedding_id, index).second)
        {
          Erase (ctx);
          return false;
        }
      if (HasLongTermReference (entry))
        {
          state->long_term_index_positions.emplace (
              index, state->long_term_entry_indices.size ());
          state->long_term_entry_indices.push_back (index);
        }
      if (IsSupersessionCandidateEntry (entry))
        {
          state->supersession_embedding_fanout
              = state->supersession_embedding_fanout
                || SupersessionReferenceCount (entry) > 1;
          state->supersession_index_positions.emplace (
              index, state->supersession_entry_indices.size ());
          state->supersession_entry_indices.push_back (index);
          for (const auto &reference : entry.memory_references)
            {
              if (reference.memory_id <= 0
                  || (reference.kind != "LONG_TERM"
                      && reference.kind != "ASSOCIATION"))
                continue;
              if (!state->supersession_entry_by_memory.emplace (
                      reference.memory_id, index)
                       .second)
                state->supersession_population_ambiguous = true;
            }
        }
    }
  std::vector<std::pair<long long, long long>> supersession_order;
  supersession_order.reserve (state->supersession_entry_by_memory.size ());
  for (const auto &[memory_id, index] :
       state->supersession_entry_by_memory)
    {
      if (index >= state->entries.size ())
        {
          Erase (ctx);
          return false;
        }
      supersession_order.emplace_back (state->entries[index].embedding_id,
                                       memory_id);
    }
  std::sort (supersession_order.begin (), supersession_order.end ());
  for (std::size_t index = 0; index < supersession_order.size (); ++index)
    {
      const auto &[embedding_id, memory_id] = supersession_order[index];
      if (index > 0
          && memory_id <= supersession_order[index - 1].second)
        state->supersession_tie_order_equivalent = false;
      state->supersession_max_embedding_id
          = std::max (state->supersession_max_embedding_id, embedding_id);
      state->supersession_max_memory_id
          = std::max (state->supersession_max_memory_id, memory_id);
    }
  state->current_entries = std::move (current_entries);
  state->current_memory_index.reserve (state->current_entries.size ());
  for (std::size_t index = 0; index < state->current_entries.size (); ++index)
    {
      auto &entry = state->current_entries[index];
      if (entry.base_embedding_id <= 0)
        entry.base_embedding_id = entry.embedding_id;
      if (entry.memory_id <= 0 || entry.embedding_id <= 0
          || entry.embedding.size () != state->embedding_dim
          || !state->current_memory_index.emplace (entry.memory_id, index)
                  .second)
        {
          Erase (ctx);
          return false;
        }
      state->current_memory_order.emplace (entry.memory_id, index);
    }
  for (const auto &[memory_id, index] :
       state->supersession_entry_by_memory)
    {
      (void)index;
      state->supersession_population_mismatches.insert (memory_id);
    }
  for (const auto &entry : state->current_entries)
    RefreshSupersessionPopulationMismatch (*state, entry.memory_id);
  // A search-buffer refresh does not create a new retrieval-route lifecycle.
  // Preserve process-owned route handles that have already observed the same
  // authoritative mutations; explicit Erase/recovery paths still discard
  // them before Reset and therefore fail closed.
  if (prior_state && prior_state->embedding_dim == state->embedding_dim)
    {
      state->sparse_route_parameters
          = prior_state->sparse_route_parameters;
      state->current_surface_database_current
          = prior_state->current_surface_database_current;
      state->processor_surface_complete
          = prior_state->processor_surface_complete;
      if (!prior_state->recovery_failed)
        {
          state->sparse_route = prior_state->sparse_route;
          state->sqlite_sparse_route = prior_state->sqlite_sparse_route;
        }
      state->sqlite_sparse_route_backfill
          = prior_state->sqlite_sparse_route_backfill;
      state->sqlite_sparse_route_backfill_failure_code
          = prior_state->sqlite_sparse_route_backfill_failure_code;
      state->sqlite_sparse_route_backfill_failure_count
          = prior_state->sqlite_sparse_route_backfill_failure_count;
    }
  auto &registry = Registry ();
  state->current_surface_search_current = true;
  std::lock_guard<std::mutex> lock (registry.mutex);
  registry.states[&ctx] = std::move (state);
  return true;
}

inline void
UpsertCurrent (const ProcessorContext &ctx, Entry entry)
{
  auto state_owner = FindMutable (ctx);
  if (!state_owner)
    {
      return;
    }
  auto &state = *state_owner;
  if (state.recovery_failed)
    {
      return;
    }
  if (entry.memory_id <= 0 || entry.embedding_id <= 0
      || entry.embedding.size () != state.embedding_dim)
    {
      Erase (ctx);
      return;
    }
  const auto existing = state.current_memory_index.find (entry.memory_id);
  if (existing != state.current_memory_index.end ())
    {
      const std::size_t index = existing->second;
      if (entry.base_embedding_id <= 0)
        entry.base_embedding_id
            = state.current_entries[index].base_embedding_id;
      state.current_entries[index] = std::move (entry);
      RefreshSupersessionPopulationMismatch (
          state, state.current_entries[index].memory_id);
      if (state.sparse_route
          && !state.sparse_route->Upsert (
              state.current_entries[index].memory_id,
              state.current_entries[index].embedding.ToVector ()))
        state.sparse_route.reset ();
      if (state.sqlite_sparse_route
          && !state.sqlite_sparse_route->Upsert (
              state.current_entries[index].memory_id,
              state.current_entries[index].embedding.View ()))
        state.sqlite_sparse_route.reset ();
      if (state.sqlite_sparse_route_backfill
          && !state.sqlite_sparse_route_backfill->Upsert (
              state.current_entries[index].memory_id,
              state.current_entries[index].embedding.View ()))
        state.sqlite_sparse_route_backfill.reset ();
      return;
    }
  if (entry.base_embedding_id <= 0)
    entry.base_embedding_id = entry.embedding_id;
  state.current_memory_index.emplace (entry.memory_id,
                                      state.current_entries.size ());
  state.current_memory_order.emplace (entry.memory_id,
                                      state.current_entries.size ());
  state.current_entries.push_back (std::move (entry));
  RefreshSupersessionPopulationMismatch (
      state, state.current_entries.back ().memory_id);
  if (state.sparse_route
      && !state.sparse_route->Upsert (
          state.current_entries.back ().memory_id,
          state.current_entries.back ().embedding.ToVector ()))
    state.sparse_route.reset ();
  if (state.sqlite_sparse_route
      && !state.sqlite_sparse_route->Upsert (
          state.current_entries.back ().memory_id,
          state.current_entries.back ().embedding.View ()))
    state.sqlite_sparse_route.reset ();
  if (state.sqlite_sparse_route_backfill
      && !state.sqlite_sparse_route_backfill->Upsert (
          state.current_entries.back ().memory_id,
          state.current_entries.back ().embedding.View ()))
    state.sqlite_sparse_route_backfill.reset ();
}

inline long long
BaseEmbeddingIdForMemory (const ProcessorContext &ctx, long long memory_id,
                          long long fallback_embedding_id)
{
  const auto state = Find (ctx);
  if (!state)
    return fallback_embedding_id;
  const auto index = state->current_memory_index.find (memory_id);
  if (index == state->current_memory_index.end ()
      || index->second >= state->current_entries.size ())
    return fallback_embedding_id;
  const long long base_embedding_id
      = state->current_entries[index->second].base_embedding_id;
  return base_embedding_id > 0 ? base_embedding_id : fallback_embedding_id;
}

inline void
RemoveCurrent (const ProcessorContext &ctx, long long memory_id)
{
  auto state_owner = FindMutable (ctx);
  if (!state_owner)
    {
      return;
    }
  auto &state = *state_owner;
  if (state.recovery_failed)
    {
      return;
    }
  const auto index_it = state.current_memory_index.find (memory_id);
  if (index_it == state.current_memory_index.end ())
    {
      return;
    }
  const std::size_t index = index_it->second;
  const std::size_t last = state.current_entries.size () - 1;
  if (index != last)
    {
      state.current_entries[index] = std::move (state.current_entries[last]);
      state.current_memory_index[state.current_entries[index].memory_id] = index;
      state.current_memory_order[state.current_entries[index].memory_id]
          = index;
    }
  state.current_memory_index.erase (memory_id);
  state.current_memory_order.erase (memory_id);
  state.current_entries.pop_back ();
  RefreshSupersessionPopulationMismatch (state, memory_id);
  if (state.sparse_route && !state.sparse_route->Remove (memory_id))
    state.sparse_route.reset ();
  if (state.sqlite_sparse_route
      && !state.sqlite_sparse_route->Remove (memory_id))
    state.sqlite_sparse_route.reset ();
  if (state.sqlite_sparse_route_backfill
      && !state.sqlite_sparse_route_backfill->Remove (memory_id))
    state.sqlite_sparse_route_backfill.reset ();
}

inline void
Append (const ProcessorContext &ctx, Entry entry)
{
  auto state_owner = FindMutable (ctx);
  if (!state_owner)
    {
      return;
    }
  auto &state = *state_owner;
  if (state.recovery_failed)
    {
      return;
    }
  if (entry.embedding_id <= 0 || entry.embedding.size () <= 0
      || (state.embedding_dim != 0
          && entry.embedding.size () != state.embedding_dim)
      || state.embedding_index.count (entry.embedding_id) != 0)
    {
      Erase (ctx);
      return;
    }
  if (state.embedding_dim == 0)
    {
      state.embedding_dim = static_cast<int> (entry.embedding.size ());
    }
  if (entry.memory_id > 0 && entry.memory_references.empty ())
    {
      entry.memory_references.push_back (
          { entry.memory_id, entry.start_ts, entry.kind, entry.source_id });
    }
  state.embedding_index.emplace (entry.embedding_id, state.entries.size ());
  const std::size_t index = state.entries.size ();
  state.entries.push_back (std::move (entry));
  if (HasLongTermReference (state.entries.back ()))
    {
      state.long_term_index_positions.emplace (
          index, state.long_term_entry_indices.size ());
      state.long_term_entry_indices.push_back (index);
    }
  if (IsSupersessionCandidateEntry (state.entries.back ()))
    {
      const auto &candidate = state.entries.back ();
      state.supersession_embedding_fanout
          = state.supersession_embedding_fanout
            || SupersessionReferenceCount (candidate) > 1;
      state.supersession_index_positions.emplace (
          index, state.supersession_entry_indices.size ());
      state.supersession_entry_indices.push_back (index);
      long long candidate_max_memory_id = 0;
      for (const auto &reference : candidate.memory_references)
        {
          if (reference.memory_id <= 0
              || (reference.kind != "LONG_TERM"
                  && reference.kind != "ASSOCIATION"))
            continue;
          if (!state.supersession_entry_by_memory.emplace (
                  reference.memory_id, index)
                   .second)
            state.supersession_population_ambiguous = true;
          if (reference.memory_id <= state.supersession_max_memory_id)
            state.supersession_tie_order_equivalent = false;
          candidate_max_memory_id
              = std::max (candidate_max_memory_id, reference.memory_id);
          RefreshSupersessionPopulationMismatch (state,
                                                 reference.memory_id);
        }
      if (candidate.embedding_id <= state.supersession_max_embedding_id)
        state.supersession_tie_order_equivalent = false;
      state.supersession_max_embedding_id = std::max (
          state.supersession_max_embedding_id, candidate.embedding_id);
      state.supersession_max_memory_id = std::max (
          state.supersession_max_memory_id, candidate_max_memory_id);
    }
}

inline void
RemoveEmbedding (const ProcessorContext &ctx, long long embedding_id)
{
  auto state_owner = FindMutable (ctx);
  if (!state_owner)
    {
      return;
    }
  auto &state = *state_owner;
  if (state.recovery_failed)
    {
      return;
    }
  const auto index_it = state.embedding_index.find (embedding_id);
  if (index_it == state.embedding_index.end ())
    {
      return;
    }
  const std::size_t index = index_it->second;
  if (index >= state.entries.size () || state.embedding_dim <= 0)
    {
      Erase (ctx);
      return;
    }
  const std::size_t last = state.entries.size () - 1;
  // Only removing a fan-out entry can clear the fan-out flag; otherwise it
  // is unchanged and needs no store-sized rescan.
  const bool removed_fanout
      = SupersessionReferenceCount (state.entries[index]) > 1;
  std::vector<long long> removed_supersession_memory_ids;
  if (IsSupersessionCandidateEntry (state.entries[index]))
    for (const auto &reference : state.entries[index].memory_references)
      if (reference.memory_id > 0
          && (reference.kind == "LONG_TERM"
              || reference.kind == "ASSOCIATION"))
        removed_supersession_memory_ids.push_back (reference.memory_id);
  const auto long_term_position = state.long_term_index_positions.find (index);
  if (long_term_position != state.long_term_index_positions.end ())
    {
      const std::size_t position = long_term_position->second;
      const std::size_t last_position
          = state.long_term_entry_indices.size () - 1;
      if (position != last_position)
        {
          const std::size_t moved_index
              = state.long_term_entry_indices[last_position];
          state.long_term_entry_indices[position] = moved_index;
          state.long_term_index_positions[moved_index] = position;
        }
      state.long_term_entry_indices.pop_back ();
      state.long_term_index_positions.erase (long_term_position);
    }
  const auto supersession_position
      = state.supersession_index_positions.find (index);
  if (supersession_position != state.supersession_index_positions.end ())
    {
      const std::size_t position = supersession_position->second;
      const std::size_t last_position
          = state.supersession_entry_indices.size () - 1;
      if (position != last_position)
        {
          const std::size_t moved_index
              = state.supersession_entry_indices[last_position];
          state.supersession_entry_indices[position] = moved_index;
          state.supersession_index_positions[moved_index] = position;
        }
      state.supersession_entry_indices.pop_back ();
      state.supersession_index_positions.erase (supersession_position);
      for (const long long memory_id : removed_supersession_memory_ids)
        state.supersession_entry_by_memory.erase (memory_id);
    }
  if (index != last)
    {
      state.entries[index] = std::move (state.entries[last]);
      state.embedding_index[state.entries[index].embedding_id] = index;
      const auto moved_long_term_position
          = state.long_term_index_positions.find (last);
      if (moved_long_term_position != state.long_term_index_positions.end ())
        {
          state.long_term_entry_indices[moved_long_term_position->second]
              = index;
          state.long_term_index_positions.emplace (
              index, moved_long_term_position->second);
          state.long_term_index_positions.erase (moved_long_term_position);
        }
      const auto moved_supersession_position
          = state.supersession_index_positions.find (last);
      if (moved_supersession_position
          != state.supersession_index_positions.end ())
        {
          state.supersession_entry_indices[
              moved_supersession_position->second] = index;
          state.supersession_index_positions.emplace (
              index, moved_supersession_position->second);
          state.supersession_index_positions.erase (
              moved_supersession_position);
          if (IsSupersessionCandidateEntry (state.entries[index]))
            for (const auto &reference :
                 state.entries[index].memory_references)
              if (reference.memory_id > 0
                  && (reference.kind == "LONG_TERM"
                      || reference.kind == "ASSOCIATION"))
                state.supersession_entry_by_memory[reference.memory_id]
                    = index;
        }
    }
  state.embedding_index.erase (embedding_id);
  state.entries.pop_back ();
  if (removed_fanout)
    state.supersession_embedding_fanout = std::any_of (
        state.entries.begin (), state.entries.end (), [] (const auto &entry) {
          return SupersessionReferenceCount (entry) > 1;
        });
  for (const long long memory_id : removed_supersession_memory_ids)
    RefreshSupersessionPopulationMismatch (
        state, memory_id);
}

/// Computes the unit-normalized unified running mean direction over stored
/// LONG_TERM embeddings kept in lockstep with `p_ctx.retrieval_surface_cache`.
/// Returns true iff at least 8 LONG_TERM embeddings are present with matching
/// dimension and non-degenerate norm (> 1e-6). Zero extra SQL reads; O(d).
[[nodiscard]] inline bool
TryUnitMean (const ProcessorContext &p_ctx, int expected_dim,
             Eigen::VectorXf &out_mu_hat)
{
  constexpr std::size_t kMinLongTermCount = 8;
  if (expected_dim <= 0 || p_ctx.retrieval_surface_cache.empty ()
      || p_ctx.ltm_embedding_count < kMinLongTermCount
      || p_ctx.ltm_embedding_sum.size () != expected_dim)
    {
      return false;
    }
  const float norm = p_ctx.ltm_embedding_sum.norm ();
  if (!std::isfinite (norm) || norm <= 1e-6f)
    {
      return false;
    }
  out_mu_hat = p_ctx.ltm_embedding_sum / norm;
  return true;
}

#ifdef CORTEXT_TESTING
inline std::size_t
RegistrySizeForTest ()
{
  auto &registry = Registry ();
  std::lock_guard<std::mutex> lock (registry.mutex);
  return registry.states.size ();
}
#endif

} // namespace cortext::operations::historical_surface_search_cache_internal
