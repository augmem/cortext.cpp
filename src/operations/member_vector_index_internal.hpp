#pragma once

// Member vectors: the stored shared-space vectors (memory_signal_vectors) of
// the signals of multi-signal LONG_TERM memories, resident for queries.
//
// A memory grouped from several signals (a Natural unit: a stretch of
// conversation) carries one pooled retrieval vector, which sits between its
// members and is close to none of them; a query about one member ranks the
// memory far below where that member alone would rank. Queries therefore
// also rank memories by their best member (graph_retrieval.cpp, member
// channel), from this index.
//
// The index reads new rows on demand (signal ids above the highest it has
// read, of memories that are LONG_TERM with more than one signal when read)
// and keeps each vector as int8 codes with one scale (dim + 4 bytes per
// member). Single-signal memories are never read: their member vector is
// their memory vector. Callers resolve each hit's current memory through the
// store before use, so a signal that moved or left since it was read never
// yields a stale memory.
//
// Opening a file store in WAL mode starts a warm read of the rows already
// stored on a connection and thread of its own (StartWarm), so the first
// query after open adopts it instead of reading every member itself; a query
// waits only for whatever of the warm read is still running.

#include "cortext/store/store.hpp"

#include <Eigen/Dense>

#include <cstddef>
#include <cstdint>
#include <future>
#include <string>
#include <utility>
#include <vector>

namespace cortext::internal
{

struct MemberVectors
{
  int dim = 0;
  long long read_through = 0; // highest signal_id read
  std::vector<long long> signal_ids;
  std::vector<std::int8_t> codes; // dim per member
  std::vector<float> scales;      // 0 = dropped member
};

struct MemberVectorIndex : MemberVectors
{
  // The warm read started at open (StartWarm), until a refresh adopts it.
  std::future<MemberVectors> warm;
};

} // namespace cortext::internal

namespace cortext::operations::zca_whitening_internal
{
struct QueryProjection;
}

namespace cortext::operations::member_vector_index_internal
{

/// Starts reading the member rows of the database at `path` on a read-only
/// connection and thread of their own; the next Refresh adopts the result.
/// `path` must be readable concurrently (SQLiteStore::ConcurrentReadPath).
void StartWarm (internal::MemberVectorIndex &index, const std::string &path);

/// Adopts a started warm read (waiting for it when still running; the wait
/// in milliseconds goes to `warm_wait_ms`), then reads member rows stored
/// since the last refresh. Returns rows added by the refresh itself.
std::size_t Refresh (internal::MemberVectorIndex &index, Transaction &tx,
                     int dim, double *warm_wait_ms = nullptr);

/// The `limit` best members by cosine to `query` (normalised inside), best
/// first, as (signal_id, cosine).
std::vector<std::pair<long long, float> >
Search (const internal::MemberVectorIndex &index,
        const Eigen::VectorXf &query, std::size_t limit);

/// The `limit` best members by Rank-1 centered cosine to `query_proj`
/// (already projected and unit-normalized) under unit mean `mu_hat` and
/// strength `beta`. Runs the quantized int8 scan with `query_proj` over an
/// over-fetched candidate pool, then rescores those candidates in exact
/// centered cosine from their resident int8 codes (zero extra SQL).
std::vector<std::pair<long long, float> >
SearchCentered (const internal::MemberVectorIndex &index,
                const Eigen::VectorXf &query_proj,
                const Eigen::VectorXf &mu_hat, float beta,
                std::size_t limit);

/// The `limit` best members by exact ZCA whitened cosine.
/// Stage 1 runs the quantized int8 scan with exact adjoint `zca.q_ann` over
/// at least 64 candidates; Stage 2 rescores those candidates with ONE batched
/// GEMM from their resident int8 codes (zero extra SQL).
std::vector<std::pair<long long, float> >
SearchZca (const internal::MemberVectorIndex &index,
           const zca_whitening_internal::QueryProjection &zca,
           std::size_t limit, double *rescore_ms = nullptr);

/// Marks a member dropped (its signal left the store or its memory).
void Drop (internal::MemberVectorIndex &index, long long signal_id);

} // namespace cortext::operations::member_vector_index_internal
