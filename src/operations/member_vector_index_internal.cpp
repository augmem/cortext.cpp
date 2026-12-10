#include "member_vector_index_internal.hpp"
#include "zca_whitening_internal.hpp"

#include "cortext/core/utils.hpp"
#include "cortext/store/utils.hpp"
#include "cortext/telemetry/telemetry.hpp"

#include <sqlite3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>

namespace cortext::operations::member_vector_index_internal
{
namespace
{

// Member rows of grouped LONG_TERM memories past a signal id. CROSS JOIN
// keeps signals first: a range on its primary key, so a refresh reads only
// rows stored since the last one.
constexpr const char *kMemberRowsSql
    = "SELECT s.signal_id AS signal_id, v.embedding AS embedding "
      "FROM signals s "
      "CROSS JOIN memories m ON m.memory_id = s.memory_id "
      "CROSS JOIN memory_signal_vectors v ON v.blob_id = s.blob_id "
      "WHERE s.signal_id > ? AND m.kind = 'LONG_TERM' AND m.n_signals > 1 "
      "ORDER BY s.signal_id";

// The highest LONG_TERM signal row (any memory size) above a signal id:
// walks down from the top of the signals key, past at most the working-memory
// tail. Refreshes read up to it and resume above it, so the long-term rows
// that are not members (single-signal memories) are read once, not on every
// query. Rows above it can only be working rows, which never become members
// (a closed unit is written as new LONG_TERM rows), so nothing is skipped.
constexpr const char *kTopLongTermRowSql
    = "SELECT s.signal_id AS signal_id "
      "FROM signals s CROSS JOIN memories m ON m.memory_id = s.memory_id "
      "WHERE s.signal_id > ? AND m.kind = 'LONG_TERM' "
      "ORDER BY s.signal_id DESC LIMIT 1";

// Appends one member as int8 codes (normalised, one scale). `vec` is
// normalised in place.
void
Append (internal::MemberVectors &index, long long signal_id,
        Eigen::VectorXf &vec)
{
  index.read_through = std::max (index.read_through, signal_id);
  const float norm = vec.norm ();
  if (norm <= 0.0f)
    return;
  vec /= norm;
  const float max_abs = vec.cwiseAbs ().maxCoeff ();
  const float scale = max_abs > 0.0f ? max_abs / 127.0f : 0.0f;
  if (scale <= 0.0f)
    return;
  index.signal_ids.push_back (signal_id);
  index.scales.push_back (scale);
  for (int i = 0; i < index.dim; ++i)
    index.codes.push_back (static_cast<std::int8_t> (
        std::lround (std::clamp (vec[i] / scale, -127.0f, 127.0f))));
}

// The warm read: every member row of the database at `path`, on its own
// read-only connection. Dimension from the first vector's size. Empty
// (dim 0) on any failure.
internal::MemberVectors
ReadAll (const std::string &path)
{
  const auto start = std::chrono::steady_clock::now ();
  internal::MemberVectors out;
  sqlite3 *db = nullptr;
  bool ok = sqlite3_open_v2 (path.c_str (), &db,
                             SQLITE_OPEN_READONLY | SQLITE_OPEN_NOMUTEX,
                             nullptr)
            == SQLITE_OK;
  // One read transaction, so the mark and the rows come from one snapshot.
  ok = ok && sqlite3_exec (db, "BEGIN", nullptr, nullptr, nullptr) == SQLITE_OK;
  sqlite3_stmt *stmt = nullptr;
  long long mark = 0;
  ok = ok
       && sqlite3_prepare_v2 (db, kTopLongTermRowSql, -1, &stmt, nullptr)
              == SQLITE_OK
       && sqlite3_bind_int64 (stmt, 1, 0) == SQLITE_OK;
  int rc = ok ? sqlite3_step (stmt) : SQLITE_ERROR;
  if (rc == SQLITE_ROW)
    mark = sqlite3_column_int64 (stmt, 0);
  ok = ok && (rc == SQLITE_ROW || rc == SQLITE_DONE);
  sqlite3_finalize (stmt);
  stmt = nullptr;
  ok = ok
       && sqlite3_prepare_v2 (db, kMemberRowsSql, -1, &stmt, nullptr)
              == SQLITE_OK
       && sqlite3_bind_int64 (stmt, 1, 0) == SQLITE_OK;
  Eigen::VectorXf vec;
  rc = SQLITE_DONE;
  while (ok && (rc = sqlite3_step (stmt)) == SQLITE_ROW)
    {
      const long long signal_id = sqlite3_column_int64 (stmt, 0);
      if (signal_id > mark)
        break;
      const void *blob = sqlite3_column_blob (stmt, 1);
      const int bytes = sqlite3_column_bytes (stmt, 1);
      if (signal_id <= 0 || !blob || bytes <= 0
          || bytes % static_cast<int> (sizeof (float)) != 0)
        continue;
      const int dim = bytes / static_cast<int> (sizeof (float));
      if (out.dim == 0)
        out.dim = dim;
      if (dim != out.dim)
        {
          out.read_through = std::max (out.read_through, signal_id);
          continue;
        }
      vec.resize (dim);
      std::memcpy (vec.data (), blob, static_cast<std::size_t> (bytes));
      Append (out, signal_id, vec);
    }
  ok = ok && (rc == SQLITE_DONE || rc == SQLITE_ROW);
  sqlite3_finalize (stmt);
  if (db)
    sqlite3_exec (db, "COMMIT", nullptr, nullptr, nullptr);
  sqlite3_close (db);
  if (ok)
    out.read_through = std::max (out.read_through, mark);
  if (!ok)
    {
      telemetry::AddCounter ("cortext.member_index.warm_failed_total", 1);
      return {};
    }
  telemetry::RecordHistogram (
      "cortext.member_index.warm_duration_ms",
      std::chrono::duration<double, std::milli> (
          std::chrono::steady_clock::now () - start)
          .count ());
  return out;
}

} // namespace

void
StartWarm (internal::MemberVectorIndex &index, const std::string &path)
{
  if (path.empty () || index.warm.valid () || index.read_through > 0)
    return;
  index.warm = std::async (std::launch::async, ReadAll, path);
}

std::size_t
Refresh (internal::MemberVectorIndex &index, Transaction &tx, int dim,
         double *warm_wait_ms)
{
  if (dim <= 0)
    return 0;
  if (index.warm.valid ())
    {
      const auto start = std::chrono::steady_clock::now ();
      auto warmed = index.warm.get ();
      if (warm_wait_ms)
        *warm_wait_ms = std::chrono::duration<double, std::milli> (
                            std::chrono::steady_clock::now () - start)
                            .count ();
      // Rows read since open are all past the warm read's snapshot, so the
      // refresh below continues where it ended.
      // A warm read with no members has no dimension of its own; its mark
      // still holds.
      if (warmed.signal_ids.empty () && warmed.read_through > 0)
        warmed.dim = dim;
      if (warmed.dim == dim && index.read_through == 0)
        static_cast<internal::MemberVectors &> (index) = std::move (warmed);
    }
  if (index.dim != dim)
    {
      index = internal::MemberVectorIndex ();
      index.dim = dim;
    }
  // Read the new mark first: rows above it can only be working rows.
  const auto top = tx.Execute (kTopLongTermRowSql, { index.read_through });
  if (top.empty ())
    return 0;
  const long long mark
      = store::AnyToLongLong (top.front ().at ("signal_id")).value_or (0);
  if (mark <= index.read_through)
    return 0;
  const auto rows = tx.Execute (kMemberRowsSql, { index.read_through });
  index.read_through = mark;
  Eigen::VectorXf vec;
  std::size_t added = 0;
  for (const auto &row : rows)
    {
      const auto id_it = row.find ("signal_id");
      const auto emb_it = row.find ("embedding");
      if (id_it == row.end () || emb_it == row.end ())
        continue;
      const long long signal_id
          = store::AnyToLongLong (id_it->second).value_or (0);
      if (signal_id <= 0 || signal_id > mark)
        continue;
      index.read_through = std::max (index.read_through, signal_id);
      if (!core::DecodeFloatBlob (emb_it->second, dim, vec))
        continue;
      const std::size_t before = index.signal_ids.size ();
      Append (index, signal_id, vec);
      added += index.signal_ids.size () - before;
    }
  return added;
}

namespace
{

std::vector<std::pair<std::size_t, float> >
SearchTopRows (const internal::MemberVectorIndex &index,
               const Eigen::VectorXf &query, std::size_t limit)
{
  std::vector<std::pair<std::size_t, float> > out;
  const int dim = index.dim;
  if (limit == 0 || dim <= 0 || query.size () != dim
      || index.signal_ids.empty ())
    return out;
  const float norm = query.norm ();
  if (norm <= 0.0f)
    return out;
  // The query is quantized like the members, so each dot product is an
  // int32 sum the compiler vectorizes (a float sum may not be reordered).
  const Eigen::VectorXf q = query / norm;
  const float q_max = q.cwiseAbs ().maxCoeff ();
  if (q_max <= 0.0f)
    return out;
  const float q_scale = q_max / 127.0f;
  std::vector<std::int16_t> q_codes (static_cast<std::size_t> (dim));
  for (int i = 0; i < dim; ++i)
    q_codes[static_cast<std::size_t> (i)] = static_cast<std::int16_t> (
        std::lround (std::clamp (q[i] / q_scale, -127.0f, 127.0f)));
  const std::int16_t *qc = q_codes.data ();
  // Min-heap of the best `limit` (score, row).
  using Item = std::pair<float, std::size_t>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item> > best;
  const std::int8_t *codes = index.codes.data ();
  for (std::size_t row = 0; row < index.signal_ids.size (); ++row)
    {
      const float scale = index.scales[row];
      if (scale <= 0.0f)
        continue;
      const std::int8_t *c = codes + row * static_cast<std::size_t> (dim);
      std::int32_t dot = 0;
      for (int i = 0; i < dim; ++i)
        dot += static_cast<std::int32_t> (qc[i]) * c[i];
      const float score = static_cast<float> (dot) * q_scale * scale;
      if (best.size () < limit)
        best.emplace (score, row);
      else if (score > best.top ().first)
        {
          best.pop ();
          best.emplace (score, row);
        }
    }
  out.reserve (best.size ());
  while (!best.empty ())
    {
      out.emplace_back (best.top ().second, best.top ().first);
      best.pop ();
    }
  std::reverse (out.begin (), out.end ());
  return out;
}

} // namespace

std::vector<std::pair<long long, float> >
Search (const internal::MemberVectorIndex &index, const Eigen::VectorXf &query,
        std::size_t limit)
{
  const auto rows = SearchTopRows (index, query, limit);
  std::vector<std::pair<long long, float> > out;
  out.reserve (rows.size ());
  for (const auto &[row, score] : rows)
    out.emplace_back (index.signal_ids[row], score);
  return out;
}

std::vector<std::pair<long long, float> >
SearchCentered (const internal::MemberVectorIndex &index,
                const Eigen::VectorXf &query_proj,
                const Eigen::VectorXf &mu_hat, float beta, std::size_t limit)
{
  const int dim = index.dim;
  if (limit == 0 || dim <= 0 || query_proj.size () != dim
      || mu_hat.size () != dim || beta <= 0.0f || index.signal_ids.empty ())
    return Search (index, query_proj, limit);

  const float q_norm = query_proj.norm ();
  if (!std::isfinite (q_norm) || q_norm <= 1e-6f)
    return {};
  const Eigen::VectorXf q_unit = query_proj / q_norm;
  const double beta_d = static_cast<double> (std::clamp (beta, 0.0f, 1.0f));
  const double q_dot_mu = static_cast<double> (q_unit.dot (mu_hat));
  const double beta_quad = beta_d * (2.0 - beta_d);

  // Over-fetch once via the quantized int8 scan so candidate rescoring covers
  // at least 128 candidates (or 2x requested limit) with O(1) cost in store size.
  const std::size_t doubled_limit
      = (limit > std::numeric_limits<std::size_t>::max () / 2u)
            ? std::numeric_limits<std::size_t>::max ()
            : (limit * 2u);
  const std::size_t pool_limit
      = std::min (index.signal_ids.size (),
                  std::max<std::size_t> (doubled_limit, 128u));
  const auto rows = SearchTopRows (index, q_unit, pool_limit);
  if (rows.empty ())
    return {};

  const std::int8_t *codes = index.codes.data ();
  std::vector<std::pair<long long, float> > rescored;
  rescored.reserve (rows.size ());
  for (const auto &[row, rough_score] : rows)
    {
      (void)rough_score;
      const double scale = static_cast<double> (index.scales[row]);
      if (scale <= 0.0)
        continue;
      const std::int8_t *c = codes + row * static_cast<std::size_t> (dim);
      double dot_qv = 0.0;
      double dot_muv = 0.0;
      double norm_sq = 0.0;
      for (int i = 0; i < dim; ++i)
        {
          const double vi = static_cast<double> (c[i]) * scale;
          dot_qv += static_cast<double> (q_unit[i]) * vi;
          dot_muv += static_cast<double> (mu_hat[i]) * vi;
          norm_sq += vi * vi;
        }
      const double num = dot_qv - beta_d * dot_muv * q_dot_mu;
      const double denom_sq = norm_sq - beta_quad * dot_muv * dot_muv;
      const double centered
          = (std::isfinite (denom_sq) && denom_sq > 1e-12
             && std::isfinite (num))
                ? (num / std::sqrt (denom_sq))
                : 0.0;
      rescored.emplace_back (index.signal_ids[row],
                             static_cast<float> (
                                 std::isfinite (centered) ? centered : 0.0));
    }
  std::stable_sort (rescored.begin (), rescored.end (),
                    [] (const auto &a, const auto &b) {
                      return a.second > b.second;
                    });
  if (rescored.size () > limit)
    rescored.resize (limit);
  return rescored;
}

std::vector<std::pair<long long, float> >
SearchZca (const internal::MemberVectorIndex &index,
           const zca_whitening_internal::QueryProjection &zca,
           std::size_t limit, double *rescore_ms)
{
  const int dim = index.dim;
  if (limit == 0 || dim <= 0 || !zca.state || !zca.state->valid
      || zca.state->dim != dim || zca.q_ann.size () != dim
      || index.signal_ids.empty ())
    return {};

  // Stage 1: fast quantized int8 scan with exact adjoint q_ann (at least 64
  // candidates, strictly bounded O(1) in store size for Stage-2 GEMM).
  const std::size_t pool_limit = std::min (
      index.signal_ids.size (),
      std::max<std::size_t> (limit, zca_whitening_internal::kStage1MinCandidates));
  const auto rows = SearchTopRows (index, zca.q_ann, pool_limit);
  if (rows.empty ())
    return {};

  const auto rescore_started = std::chrono::steady_clock::now ();
  std::vector<std::size_t> valid_rows;
  valid_rows.reserve (rows.size ());
  for (const auto &[row, rough_score] : rows)
    {
      (void)rough_score;
      if (index.scales[row] > 0.0f)
        valid_rows.push_back (row);
    }
  if (valid_rows.empty ())
    return {};

  const std::int8_t *codes = index.codes.data ();
  Eigen::MatrixXf cols (dim, static_cast<Eigen::Index> (valid_rows.size ()));
  for (std::size_t j = 0; j < valid_rows.size (); ++j)
    {
      const std::size_t row = valid_rows[j];
      const float scale = index.scales[row];
      const std::int8_t *c = codes + row * static_cast<std::size_t> (dim);
      auto col = cols.col (static_cast<Eigen::Index> (j));
      for (int i = 0; i < dim; ++i)
        col[i] = static_cast<float> (c[i]) * scale;
    }

  std::vector<double> scores;
  zca_whitening_internal::ScoreColumns (zca, cols, scores);
  if (rescore_ms != nullptr)
    *rescore_ms += std::chrono::duration<double, std::milli> (
                       std::chrono::steady_clock::now () - rescore_started)
                       .count ();

  std::vector<std::pair<long long, float> > rescored;
  rescored.reserve (valid_rows.size ());
  for (std::size_t j = 0; j < valid_rows.size (); ++j)
    rescored.emplace_back (index.signal_ids[valid_rows[j]],
                           static_cast<float> (scores[j]));

  std::stable_sort (rescored.begin (), rescored.end (),
                    [] (const auto &a, const auto &b) {
                      return a.second > b.second;
                    });
  if (rescored.size () > limit)
    rescored.resize (limit);
  return rescored;
}

void
Drop (internal::MemberVectorIndex &index, long long signal_id)
{
  const auto it = std::lower_bound (index.signal_ids.begin (),
                                    index.signal_ids.end (), signal_id);
  if (it != index.signal_ids.end () && *it == signal_id)
    index.scales[static_cast<std::size_t> (it - index.signal_ids.begin ())]
        = 0.0f;
}

} // namespace cortext::operations::member_vector_index_internal
