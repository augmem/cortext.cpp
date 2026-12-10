#include "test_helpers.hpp"

#include "../src/operations/historical_surface_search_cache_internal.hpp"
#include "../src/operations/member_vector_index_internal.hpp"
#include "../src/operations/modality_agnostic_config_internal.hpp"
#include "../src/operations/standing_memory_internal.hpp"
#include "../src/operations/zca_whitening_internal.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cortext/cortext.hpp>
#include <cortext/data/centroids.hpp>
#include <cortext/operations/centroids.hpp>
#include <cortext/operations/graph_retrieval.hpp>
#include <cortext/operations/memory_storage.hpp>
#include <cortext/processor.hpp>
#include <cortext/processor/accumulator_state.hpp>
#include <cortext/processor/operation_context.hpp>
#include <cortext/processor/operation_set.hpp>
#include <cortext/store/object_store.hpp>
#include <cortext/store/schema.hpp>
#include <cortext/store/sqlite_store.hpp>
#include <cortext/store/utils.hpp>

#include <Eigen/Dense>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace cortext::store
{
std::set<int64_t> DebugGetAppliedMigrationIdsForTest (Store &store);
void DebugApplyLegacyMigrationChainThroughForTest (Store &store,
                                                   int64_t maximum_id);
} // namespace cortext::store

using namespace cortext;
namespace agnostic = cortext::operations::modality_agnostic_internal;
namespace standing = cortext::operations::standing_memory_internal;

namespace
{

class DummyEncoder256 : public Encoder
{
public:
  int
  EmbeddingDim () const override
  {
    return 256;
  }

  void
  EncodeText (const std::string &, std::vector<float> &out) override
  {
    out.assign (256, 0.0f);
    out[0] = 1.0f;
  }

  void
  EncodeAudio (const float *, std::size_t, std::vector<float> &out) override
  {
    out.assign (256, 0.0f);
    out[0] = 1.0f;
  }

  void
  EncodeImage (const std::uint8_t *, int, int, int,
               std::vector<float> &out) override
  {
    out.assign (256, 0.0f);
    out[0] = 1.0f;
  }
};

class SeedMultiSignalOp : public IOperation
{
public:
  SeedMultiSignalOp (std::string modality, std::string mime,
                     std::vector<std::vector<unsigned char> > payloads)
      : modality_ (std::move (modality)), mime_ (std::move (mime)),
        payloads_ (std::move (payloads))
  {
  }

  void
  Execute (OperationContext &ctx, Transaction & /*tx*/) const override
  {
    const auto &signal = ctx.GetSignal ();
    AccumulatorState acc;
    acc.mu_acc = signal.embedding;
    acc.c_t = signal.embedding;
    acc.n_signals = static_cast<int> (payloads_.size ());
    acc.s_sum = 0.6 * static_cast<double> (payloads_.size ());
    acc.s_max = 0.6;
    acc.t_start = signal.timestamp;

    for (std::size_t i = 0; i < payloads_.size (); ++i)
      {
        SignalRecord rec;
        rec.embedding = signal.embedding;
        rec.timestamp = signal.timestamp + static_cast<std::uint64_t> (i * 10);
        rec.modality = modality_;
        rec.mime = mime_;
        rec.payload = payloads_[i];
        rec.score = 0.6;
        rec.serial_position = static_cast<int> (i);
        acc.signals.push_back (std::move (rec));
      }

    ctx.GetProcessorContext ().accumulator_states[signal.source_id]
        = std::move (acc);
    ctx.SetAccumulatorWriteDecision (true);
    ctx.SetRepresentativeEmbedding (signal.embedding);
  }

private:
  std::string modality_;
  std::string mime_;
  std::vector<std::vector<unsigned char> > payloads_;
};

long long
SeedNonTextMemory (Store &store, const std::string &modality,
                   const std::string &mime, const std::vector<unsigned char> &bytes,
                   long long ts, const std::string &source_id, int dim = 512)
{
  auto tx = store.Begin ();
  const auto blob_id = cortext::PutObject (nullptr, *tx, bytes);
  std::vector<float> vec (static_cast<std::size_t> (dim), 0.0f);
  vec[0] = 1.0f;
  tx->Execute (
      "INSERT INTO embeddings (embedding, created_at) VALUES (?, ?)",
      { vec, ts });
  const long long emb_id
      = store::AnyToLongLong (
            tx->Execute ("SELECT last_insert_rowid() AS id", {})[0].at ("id"))
            .value ();
  tx->Execute (
      "INSERT INTO memories ("
      "  embedding_id, source_id, kind, start_ts, end_ts, n_signals, "
      "  modality, s_max, s_avg, s_emotion_max, s_arousal_avg, boundary_score, "
      "  drift_mag, blob_id, created_at, source_origin, strength"
      ") VALUES (?, ?, 'LONG_TERM', ?, ?, 1, ?, 0.5, 0.5, 0.0, 0.0, 0.5, 0.0, "
      "?, ?, 'source', 1.0)",
      { emb_id, source_id, ts, ts, modality, blob_id, ts });
  const long long mem_id
      = store::AnyToLongLong (
            tx->Execute ("SELECT last_insert_rowid() AS id", {})[0].at ("id"))
            .value ();
  tx->Execute (
      "INSERT INTO signals ("
      "  memory_id, source_id, embedding_id, timestamp, modality, mime, "
      "  blob_id, serial_position, score, created_at"
      ") VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0.5, ?)",
      { mem_id, source_id, emb_id, ts, modality, mime, blob_id, ts });
  tx->Commit ();
  return mem_id;
}

} // namespace

TEST_CASE ("Modality-agnostic geometry config defaults to always-on Rank-1 + ZCA with numeric overrides",
           "[modality_agnostic][unit]")
{
  {
    cortext::testing::ScopedEnvVar ab ("CORTEXT_ANISOTROPY_BETA");
    cortext::testing::ScopedEnvVar ze ("CORTEXT_ZCA_ENABLED");

    REQUIRE (agnostic::AnisotropyProjectionBeta () == Catch::Approx (0.70));
    REQUIRE (agnostic::ZcaWhiteningEnabled ());
  }

  {
    cortext::testing::ScopedEnvVar ab ("CORTEXT_ANISOTROPY_BETA", "0");
    cortext::testing::ScopedEnvVar ze ("CORTEXT_ZCA_ENABLED");

    REQUIRE (agnostic::AnisotropyProjectionBeta () == Catch::Approx (0.0));
    REQUIRE_FALSE (agnostic::ZcaWhiteningEnabled ());
  }

  {
    cortext::testing::ScopedEnvVar ab_hi ("CORTEXT_ANISOTROPY_BETA", "1.7");
    REQUIRE (agnostic::AnisotropyProjectionBeta () == Catch::Approx (1.0));
  }
  {
    cortext::testing::ScopedEnvVar ab_lo ("CORTEXT_ANISOTROPY_BETA", "-0.4");
    REQUIRE (agnostic::AnisotropyProjectionBeta () == Catch::Approx (0.0));
  }
  {
    cortext::testing::ScopedEnvVar ab_mid ("CORTEXT_ANISOTROPY_BETA", "0.50");
    REQUIRE (agnostic::AnisotropyProjectionBeta () == Catch::Approx (0.50));
  }
}

TEST_CASE ("Unified EmbeddingGemma-2 centroids slice cleanly across MRL dims",
           "[centroids][modality_agnostic][unit]")
{
  for (const int dim : { 128, 256, 512, 768 })
    {
      const auto c = cortext::data::GetEmbeddedCentroidsForDim (dim);
      REQUIRE (c.affect.valence_positive.size () == dim);
      REQUIRE (c.affect.valence_negative.size () == dim);
      REQUIRE (c.affect.arousal_high.size () == dim);
      REQUIRE (c.affect.arousal_low.size () == dim);
      REQUIRE (c.affect.goal_aligned.size () == dim);
      REQUIRE (c.affect.goal_unaligned.size () == dim);
      REQUIRE (c.affect.violation_high.size () == dim);
      REQUIRE (c.affect.violation_low.size () == dim);
      REQUIRE (c.emotion_centroids.size () == 6);

      REQUIRE (c.affect.valence_positive.norm ()
               == Catch::Approx (1.0f).margin (1e-4f));
      REQUIRE (c.affect.arousal_high.norm ()
               == Catch::Approx (1.0f).margin (1e-4f));
      for (const auto &ec : c.emotion_centroids)
        {
          REQUIRE (ec.size () == dim);
          REQUIRE (ec.norm () == Catch::Approx (1.0f).margin (1e-4f));
        }
    }

  const auto def = cortext::data::GetEmbeddedCentroids ();
  REQUIRE (def.affect.valence_positive.size () == 512);
  REQUIRE (def.emotion_centroids.size () == 6);
}

TEST_CASE ("MemoryStorage avoids raw concatenation for encoded audio containers",
           "[memory_storage][modality_agnostic][unit]")
{
  const auto run_case = [] (const std::string &mime) {
    auto store = std::shared_ptr<Store> (SQLiteStore::Create (":memory:"));
    cortext::testing::InitializeCoreSchema (*store);

    std::vector<std::vector<unsigned char> > payloads = {
      { 'R', 'I', 'F', 'F', 1, 2, 3, 4 },
      { 'R', 'I', 'F', 'F', 5, 6, 7, 8 },
    };
    auto root = std::make_unique<OperationSet<SeedMultiSignalOp,
                                              operations::MemoryStorage> > (
        SeedMultiSignalOp ("audio", mime, payloads),
        operations::MemoryStorage ());

    DummyEncoder256 enc;
    SignalProcessor::Config cfg;
    cfg.encoder = &enc;
    SignalProcessor processor (cfg, store, std::move (root));

    Signal sig;
    sig.modality = "audio";
    sig.mimetype = mime;
    sig.source_id = "test/audio";
    sig.timestamp = 1000;
    sig.embedding = Eigen::VectorXf::Zero (256);
    sig.embedding[0] = 1.0f;

    const auto out = processor.Process (sig);
    REQUIRE (out.stored_memory_id.has_value ());

    const auto mem_rows = store->Execute (
        "SELECT blob_id IS NOT NULL AS has_blob FROM memories WHERE memory_id = ?",
        { *out.stored_memory_id });
    REQUIRE (mem_rows.size () == 1);
    const auto sig_rows = store->Execute (
        "SELECT blob_id IS NOT NULL AS has_blob FROM signals "
        "WHERE memory_id = ? ORDER BY serial_position",
        { *out.stored_memory_id });
    REQUIRE (sig_rows.size () == 2);
    REQUIRE (store::AnyToLongLong (sig_rows[0].at ("has_blob")).value_or (0) == 1);
    REQUIRE (store::AnyToLongLong (sig_rows[1].at ("has_blob")).value_or (0) == 1);
    return store::AnyToLongLong (mem_rows[0].at ("has_blob")).value_or (0) == 1;
  };

  // Encoded audio container must NOT concatenate into a single corrupted blob.
  REQUIRE_FALSE (run_case ("audio/wav"));
  REQUIRE_FALSE (run_case ("audio/mpeg"));
  // Raw float32 PCM still concatenates cleanly.
  REQUIRE (run_case ("audio/pcm;format=f32"));
}

TEST_CASE ("MemoryStorage operates purely modality-agnostically with no FTS5 or regex standing path",
           "[memory_storage][modality_agnostic][unit]")
{
  auto store = std::shared_ptr<Store> (SQLiteStore::Create (":memory:"));
  cortext::testing::InitializeCoreSchema (*store);

  const std::string text = "Always remember the quillfeather vault code 4417.";
  std::vector<unsigned char> payload (text.begin (), text.end ());
  auto root = std::make_unique<
      OperationSet<SeedMultiSignalOp, operations::MemoryStorage> > (
      SeedMultiSignalOp ("text", "text/plain", { payload }),
      operations::MemoryStorage ());

  DummyEncoder256 enc;
  SignalProcessor::Config cfg;
  cfg.encoder = &enc;
  SignalProcessor processor (cfg, store, std::move (root));

  Signal sig;
  sig.modality = "text";
  sig.mimetype = "text/plain";
  sig.source_id = "test/text";
  sig.timestamp = 2000;
  sig.payload = payload;
  sig.embedding = Eigen::VectorXf::Zero (256);
  sig.embedding[0] = 1.0f;

  const auto out = processor.Process (sig);
  REQUIRE (out.stored_memory_id.has_value ());

  // FTS5 table is no longer created in v3 schema.
  const auto fts_tables = store->Execute (
      "SELECT name FROM sqlite_master WHERE name = 'memory_text_fts'", {});
  REQUIRE (fts_tables.empty ());

  // English "Always ..." text does NOT trigger standing_signals without an
  // embedding matching the standing-directive prototype.
  const auto standing_rows
      = store->Execute ("SELECT COUNT(*) AS n FROM standing_signals", {});
  REQUIRE (store::AnyToLongLong (standing_rows[0].at ("n")).value_or (-1) == 0);
}

TEST_CASE ("Supersession hydration attaches non-text predecessors and successors",
           "[supersession][modality_agnostic][gemma2]")
{
  auto store = std::shared_ptr<Store> (SQLiteStore::Create (":memory:"));
  Cortext::Config cfg;
  auto ctx = Cortext::Create (cfg, store);

  const std::vector<unsigned char> older_img = { 0x89, 'P', 'N', 'G', 1, 2, 3 };
  const std::vector<unsigned char> anchor_img = { 0x89, 'P', 'N', 'G', 4, 5, 6 };
  const std::vector<unsigned char> newer_aud = { 'R', 'I', 'F', 'F', 7, 8, 9 };

  const long long older_id = SeedNonTextMemory (
      *store, "image", "image/png", older_img, 1000, "cam/front");
  const long long anchor_id = SeedNonTextMemory (
      *store, "image", "image/png", anchor_img, 2000, "cam/front");
  const long long newer_id = SeedNonTextMemory (
      *store, "audio", "audio/wav", newer_aud, 3000, "mic/room");

  // anchor supersedes older; newer supersedes anchor.
  store->Execute (
      "INSERT INTO associations (source_memory_id, target_memory_id, "
      "edge_type, weight) VALUES (?, ?, 'supersedes', 0.9)",
      { anchor_id, older_id });
  store->Execute (
      "INSERT INTO associations (source_memory_id, target_memory_id, "
      "edge_type, weight) VALUES (?, ?, 'supersedes', 0.95)",
      { newer_id, anchor_id });

  // Hydrate anchor with no as_of: both older image predecessor (before) and
  // newer audio successor (after) attach with mimetypes & timestamps preserved.
  const auto packet = ctx->DebugHydrateForTest ({ anchor_id }, {});
  REQUIRE (packet.output.operation_ms.at (
               "Cortext.superseded_predecessors_attached")
           == 1.0);
  REQUIRE (packet.output.operation_ms.at (
               "Cortext.superseding_successors_attached")
           == 1.0);
  REQUIRE (packet.retrieved_memory.size () == 1);
  const auto &mem = packet.retrieved_memory.front ();
  REQUIRE (mem.content.size () == 3);
  REQUIRE (mem.content_mimetypes.size () == 3);
  REQUIRE (mem.content_timestamps.size () == 3);

  REQUIRE (mem.content[0] == older_img);
  REQUIRE (mem.content_mimetypes[0] == "image/png");
  REQUIRE (mem.content_timestamps[0] == 1000);

  REQUIRE (mem.content[1] == anchor_img);
  REQUIRE (mem.content_mimetypes[1] == "image/png");
  REQUIRE (mem.content_timestamps[1] == 2000);

  REQUIRE (mem.content[2] == newer_aud);
  REQUIRE (mem.content_mimetypes[2] == "audio/wav");
  REQUIRE (mem.content_timestamps[2] == 3000);
}

TEST_CASE ("TryUnitMean tracks incremental appends, updates, removals, and invalidations",
           "[anisotropy][modality_agnostic][unit]")
{
  namespace cache = cortext::operations::historical_surface_search_cache_internal;
  constexpr int kDim = 16;

  ProcessorContext p_ctx;
  auto make_entry = [&] (long long id, const Eigen::VectorXf &vec,
                         const std::string &kind = "LONG_TERM",
                         const std::string &modality = "text") {
    ProcessorContext::RetrievalSurfaceEntry entry;
    entry.memory_id = id;
    entry.embedding_id = id * 10;
    entry.start_ts = id * 1000;
    entry.kind = kind;
    entry.source_id = "s";
    entry.modality = modality;
    entry.embedding = internal::SharedEmbedding (vec);
    return entry;
  };

  auto exact_unit_mean = [&] () -> Eigen::VectorXf {
    Eigen::VectorXf sum = Eigen::VectorXf::Zero (kDim);
    for (const auto &entry : p_ctx.retrieval_surface_cache)
      {
        if (entry.kind == "LONG_TERM" && entry.embedding_norm > 1e-9f)
          sum += entry.embedding.View () / entry.embedding_norm;
      }
    return sum / sum.norm ();
  };

  // Below threshold (< 8 LONG_TERM entries), TryUnitMean must return false.
  Eigen::VectorXf mu_hat;
  for (int i = 1; i <= 7; ++i)
    {
      Eigen::VectorXf v = Eigen::VectorXf::Zero (kDim);
      v[0] = 2.0f; // non-unit input verifies unit normalization
      v[i] = 0.5f;
      p_ctx.UpsertRetrievalSurface (
          make_entry (i, v, "LONG_TERM", i % 2 == 0 ? "image" : "audio"));
    }
  // Non-LONG_TERM entries must not contribute to the count or mean.
  {
    Eigen::VectorXf assoc = Eigen::VectorXf::Zero (kDim);
    assoc[kDim - 1] = 1.0f;
    p_ctx.UpsertRetrievalSurface (make_entry (100, assoc, "ASSOCIATION"));
    p_ctx.UpsertRetrievalSurface (make_entry (101, assoc, "WORKING"));
  }
  REQUIRE (p_ctx.ltm_embedding_count == 7);
  REQUIRE_FALSE (cache::TryUnitMean (p_ctx, kDim, mu_hat));

  // 8th LONG_TERM entry activates TryUnitMean with zero drift vs exact recompute.
  {
    Eigen::VectorXf v8 = Eigen::VectorXf::Zero (kDim);
    v8[0] = 1.0f;
    v8[8] = 0.4f;
    p_ctx.UpsertRetrievalSurface (make_entry (8, v8, "LONG_TERM", "text"));
  }
  REQUIRE (p_ctx.ltm_embedding_count == 8);
  REQUIRE (cache::TryUnitMean (p_ctx, kDim, mu_hat));
  REQUIRE ((mu_hat - exact_unit_mean ()).norm ()
           == Catch::Approx (0.0f).margin (1e-5f));
  REQUIRE_FALSE (cache::TryUnitMean (p_ctx, kDim + 1, mu_hat));

  // Append more, update existing LONG_TERM embedding, change kind, and remove.
  for (int i = 9; i <= 12; ++i)
    {
      Eigen::VectorXf v = Eigen::VectorXf::Zero (kDim);
      v[0] = 1.0f;
      v[i] = 0.3f;
      p_ctx.UpsertRetrievalSurface (make_entry (i, v));
    }
  {
    Eigen::VectorXf updated = Eigen::VectorXf::Zero (kDim);
    updated[0] = 0.6f;
    updated[13] = 0.8f;
    p_ctx.UpsertRetrievalSurface (make_entry (3, updated));
  }
  // Transition entry 4 from LONG_TERM -> ASSOCIATION (decrements count).
  {
    Eigen::VectorXf assoc = Eigen::VectorXf::Zero (kDim);
    assoc[14] = 1.0f;
    p_ctx.UpsertRetrievalSurface (make_entry (4, assoc, "ASSOCIATION"));
  }
  p_ctx.RemoveRetrievalSurface (5);
  REQUIRE (p_ctx.ltm_embedding_count == 10);
  REQUIRE (cache::TryUnitMean (p_ctx, kDim, mu_hat));
  REQUIRE ((mu_hat - exact_unit_mean ()).norm ()
           == Catch::Approx (0.0f).margin (1e-5f));

  // Invalidation resets cleanly.
  p_ctx.ClearLtmEmbeddingMean ();
  REQUIRE (p_ctx.ltm_embedding_count == 0);
  REQUIRE_FALSE (cache::TryUnitMean (p_ctx, kDim, mu_hat));
}

TEST_CASE ("Rank-1 anisotropy projection separates anisotropic cone and preserves Context::embedding",
           "[anisotropy][modality_agnostic][gemma2]")
{
  constexpr int kDim = 256;
  auto make_unit = [&] (float c0, int axis, float ca) {
    Eigen::VectorXf v = Eigen::VectorXf::Zero (kDim);
    v[0] = c0;
    if (axis >= 0 && axis < kDim)
      v[axis] = ca;
    v.normalize ();
    return v;
  };

  const Eigen::VectorXf query = make_unit (0.95f, 2, 0.31f);
  const Eigen::VectorXf distractor = make_unit (0.995f, 2, -0.05f);
  const Eigen::VectorXf target = make_unit (0.55f, 2, 0.835f);
  // Sanity check: raw cosine ranks distractor strictly above target.
  REQUIRE (query.dot (distractor) > query.dot (target));

  auto run_retrieval = [&] (int bg_count, const char *beta_env) {
    cortext::testing::ScopedEnvVar ab ("CORTEXT_ANISOTROPY_BETA", beta_env);
    cortext::testing::ScopedEnvVar ze ("CORTEXT_ZCA_ENABLED", "0");

    auto store = std::shared_ptr<Store> (SQLiteStore::Create (":memory:"));
    cortext::testing::InitializeCoreSchema (*store);

    ProcessorContext p_ctx;
    auto seed = [&] (long long id, const Eigen::VectorXf &v, long long ts) {
      std::vector<float> fv (v.data (), v.data () + v.size ());
      auto tx = store->Begin ();
      tx->Execute (
          "INSERT INTO embeddings (embedding, created_at) VALUES (?, ?)",
          { fv, ts });
      const long long emb_id
          = store::AnyToLongLong (
                tx->Execute ("SELECT last_insert_rowid() AS id", {})[0].at (
                    "id"))
                .value ();
      tx->Execute (
          "INSERT INTO memories ("
          "  memory_id, embedding_id, source_id, kind, start_ts, end_ts, "
          "  n_signals, modality, s_max, s_avg, s_emotion_max, s_arousal_avg, "
          "  boundary_score, drift_mag, created_at, source_origin, strength"
          ") VALUES (?, ?, 's', 'LONG_TERM', ?, ?, 1, 'text', 0.5, 0.5, "
          "0.0, 0.0, 0.5, 0.0, ?, 'source', 1.0)",
          { id, emb_id, ts, ts, ts });
      tx->Commit ();

      ProcessorContext::RetrievalSurfaceEntry entry;
      entry.memory_id = id;
      entry.embedding_id = emb_id;
      entry.start_ts = ts;
      entry.kind = "LONG_TERM";
      entry.source_id = "s";
      entry.modality = "text";
      entry.embedding = internal::SharedEmbedding (v);
      p_ctx.UpsertRetrievalSurface (std::move (entry));
    };

    const long long distractor_id = 1;
    const long long target_id = 2;
    seed (distractor_id, distractor, 1000);
    seed (target_id, target, 2000);
    for (int i = 0; i < bg_count; ++i)
      {
        const Eigen::VectorXf bg = make_unit (0.95f, 3 + (i % (kDim - 3)), 0.31f);
        seed (10 + i, bg, 3000 + i * 100);
      }

    SignalProcessor::Config cfg;
    cfg.retrieval_geometry
        = agnostic::ResolveRetrievalGeometryConfig (cfg.retrieval_geometry);
    Signal q_sig;
    q_sig.modality = "text";
    q_sig.source_id = "q";
    q_sig.timestamp = 100000;
    q_sig.retention = Retention::Ephemeral;
    q_sig.embedding = query;

    OperationContext op_ctx (q_sig, p_ctx, cfg);
    op_ctx.SetShouldCheckRetrieval (true);
    auto tx = store->Begin ();
    operations::GraphAugmentedRetrieveCandidates op;
    op.Execute (op_ctx, *tx);
    tx->Commit ();

    // Signal embedding must remain untouched.
    REQUIRE ((op_ctx.GetSignal ().embedding - query).norm ()
             == Catch::Approx (0.0f).margin (1e-6f));
    const auto &cands = op_ctx.GetRetrievedMemoryCandidates ();
    REQUIRE_FALSE (cands.empty ());
    return std::make_pair (cands.front ().memory_id,
                           op_ctx.GetOperationTimings ());
  };

  // Beta=0 disables projection -> distractor wins raw cosine.
  {
    const auto [top_id, timings] = run_retrieval (10, "0");
    REQUIRE (top_id == 1);
    REQUIRE (timings.count ("GraphRetrieve.rank1_proj_ms") == 1);
    REQUIRE (timings.at ("GraphRetrieve.rank1_proj_ms") == Catch::Approx (0.0));
  }

  // Count < 8 safely no-ops even when beta > 0.
  {
    const auto [top_id, timings] = run_retrieval (5, "0.70"); // total = 7 < 8
    REQUIRE (top_id == 1);
    REQUIRE (timings.count ("GraphRetrieve.rank1_proj_ms") == 1);
  }

  // Count >= 8 and beta=0.70 cleanly separates cone -> target wins #1!
  {
    const auto [top_id, timings] = run_retrieval (10, "0.70");
    REQUIRE (top_id == 2);
    REQUIRE (timings.count ("GraphRetrieve.rank1_proj_ms") == 1);
  }

  // MemberVectorIndex SearchCentered separates the exact same cone cleanly.
  {
    internal::MemberVectorIndex idx;
    idx.dim = kDim;
    auto push_member = [&] (long long sig_id, const Eigen::VectorXf &v) {
      const float max_abs = v.cwiseAbs ().maxCoeff ();
      const float scale = max_abs / 127.0f;
      idx.signal_ids.push_back (sig_id);
      idx.scales.push_back (scale);
      for (int i = 0; i < kDim; ++i)
        idx.codes.push_back (static_cast<std::int8_t> (
            std::lround (std::clamp (v[i] / scale, -127.0f, 127.0f))));
    };
    push_member (101, distractor);
    push_member (102, target);

    Eigen::VectorXf mu_hat = Eigen::VectorXf::Zero (kDim);
    mu_hat[0] = 1.0f;
    Eigen::VectorXf q_proj = query - 0.70f * mu_hat.dot (query) * mu_hat;
    q_proj.normalize ();

    const auto raw_hits
        = operations::member_vector_index_internal::Search (idx, query, 2);
    REQUIRE (raw_hits.size () == 2);
    REQUIRE (raw_hits.front ().first == 101);

    const auto centered_hits
        = operations::member_vector_index_internal::SearchCentered (
            idx, q_proj, mu_hat, 0.70f, 2);
    REQUIRE (centered_hits.size () == 2);
    REQUIRE (centered_hits.front ().first == 102);
  }

  // End-to-end Cortext facade preserves exact unmodified Context::embedding.
  {
    auto store = std::shared_ptr<Store> (SQLiteStore::Create (":memory:"));
    Cortext::Config cfg;
    {
      auto ctx = Cortext::Create (cfg, store);
      for (int i = 0; i < 10; ++i)
        {
          (void)ctx->ProcessTextAt (
              "Daily note entry number " + std::to_string (i)
                  + " about gardening and coffee.",
              "src", static_cast<std::uint64_t> (1000 + i * 1000),
              Retention::Durable);
        }
    }
    const std::string query_text = "What did we discuss about coffee?";
    std::vector<float> emb_beta0;
    {
      cortext::testing::ScopedEnvVar ab ("CORTEXT_ANISOTROPY_BETA", "0");
      auto ctx0 = Cortext::Create (cfg, store);
      const auto out0
          = ctx0->ProcessTextAt (query_text, "src", 50000, Retention::Ephemeral);
      emb_beta0 = out0.embedding;
    }
    std::vector<float> emb_beta70;
    {
      cortext::testing::ScopedEnvVar ab ("CORTEXT_ANISOTROPY_BETA", "0.70");
      auto ctx70 = Cortext::Create (cfg, store);
      const auto out70 = ctx70->ProcessTextAt (query_text, "src", 51000,
                                               Retention::Ephemeral);
      emb_beta70 = out70.embedding;
      REQUIRE (out70.output.operation_ms.count ("GraphRetrieve.rank1_proj_ms")
               == 1);
    }
    REQUIRE_FALSE (emb_beta0.empty ());
    REQUIRE (emb_beta70.size () == emb_beta0.size ());
    for (std::size_t i = 0; i < emb_beta0.size (); ++i)
      {
        REQUIRE (emb_beta70[i] == Catch::Approx (emb_beta0[i]).margin (1e-6f));
      }
  }
}

TEST_CASE ("ZCA whitening config resolves defaults and env overrides",
           "[zca][modality_agnostic][unit]")
{
  {
    cortext::testing::ScopedEnvVar ab ("CORTEXT_ANISOTROPY_BETA");
    cortext::testing::ScopedEnvVar ze ("CORTEXT_ZCA_ENABLED");
    cortext::testing::ScopedEnvVar eps ("CORTEXT_ZCA_EPS");
    cortext::testing::ScopedEnvVar ac ("CORTEXT_ZCA_ADAPT_C");
    cortext::testing::ScopedEnvVar pw ("CORTEXT_ZCA_POWER");

    REQUIRE (agnostic::ZcaWhiteningEnabled ());
    REQUIRE (agnostic::ZcaEps0 () == Catch::Approx (0.05));
    REQUIRE (agnostic::ZcaAdaptC () == Catch::Approx (15.0));
    REQUIRE (agnostic::ZcaPower () == Catch::Approx (0.50));
  }

  {
    cortext::testing::ScopedEnvVar ab ("CORTEXT_ANISOTROPY_BETA", "0");
    cortext::testing::ScopedEnvVar ze ("CORTEXT_ZCA_ENABLED");

    REQUIRE_FALSE (agnostic::ZcaWhiteningEnabled ());
  }

  {
    cortext::testing::ScopedEnvVar ze ("CORTEXT_ZCA_ENABLED", "0");
    cortext::testing::ScopedEnvVar eps ("CORTEXT_ZCA_EPS", "0.12");
    cortext::testing::ScopedEnvVar ac ("CORTEXT_ZCA_ADAPT_C", "20.0");
    cortext::testing::ScopedEnvVar pw ("CORTEXT_ZCA_POWER", "0.35");

    REQUIRE_FALSE (agnostic::ZcaWhiteningEnabled ());
    REQUIRE (agnostic::ZcaEps0 () == Catch::Approx (0.12));
    REQUIRE (agnostic::ZcaAdaptC () == Catch::Approx (20.0));
    REQUIRE (agnostic::ZcaPower () == Catch::Approx (0.35));
  }
}

TEST_CASE ("ZCA whitening operator properties, exact parity, dirty rebuild, and reset invalidation",
           "[zca][modality_agnostic][unit]")
{
  namespace cache = cortext::operations::historical_surface_search_cache_internal;
  namespace zca = cortext::operations::zca_whitening_internal;
  constexpr int kDim = 32;
  constexpr double kBeta = 0.70;

  ProcessorContext p_ctx;
  auto make_entry = [&] (long long id, const Eigen::VectorXf &vec) {
    ProcessorContext::RetrievalSurfaceEntry entry;
    entry.memory_id = id;
    entry.embedding_id = id * 10;
    entry.start_ts = id * 1000;
    entry.kind = "LONG_TERM";
    entry.source_id = "s";
    entry.modality = "text";
    entry.embedding = internal::SharedEmbedding (vec);
    return entry;
  };

  auto synth_vec = [&] (int idx) {
    Eigen::VectorXf v = Eigen::VectorXf::Zero (kDim);
    v[0] = 0.85f;
    v[1] = (idx % 2 == 0 ? 0.50f : -0.50f);
    v[2 + (idx % (kDim - 2))] = 0.25f;
    v.normalize ();
    return v;
  };

  // < 16 samples gracefully returns nullptr (fallback to Rank1_B70).
  for (int i = 1; i <= 15; ++i)
    p_ctx.UpsertRetrievalSurface (make_entry (i, synth_vec (i)));

  Eigen::VectorXf mu_hat;
  REQUIRE (cache::TryUnitMean (p_ctx, kDim, mu_hat));
  zca::Params params;
  bool rebuilt = false;
  double build_ms = 0.0;
  REQUIRE (zca::EnsureOperator (p_ctx, mu_hat, kBeta, params, &rebuilt, &build_ms)
           == nullptr);
  REQUIRE_FALSE (rebuilt);

  // Add 17 more -> N = 32 >= 16: operator builds cleanly.
  for (int i = 16; i <= 32; ++i)
    p_ctx.UpsertRetrievalSurface (make_entry (i, synth_vec (i)));
  REQUIRE (cache::TryUnitMean (p_ctx, kDim, mu_hat));
  const auto st1
      = zca::EnsureOperator (p_ctx, mu_hat, kBeta, params, &rebuilt, &build_ms);
  REQUIRE (st1 != nullptr);
  REQUIRE (st1->valid);
  REQUIRE (rebuilt);
  REQUIRE (st1->built_total_count == 32);
  REQUIRE (st1->built_sample_count == 32);
  REQUIRE (st1->W.rows () == kDim);
  REQUIRE (st1->W.cols () == kDim);

  // Symmetry & positive-definiteness of W.
  REQUIRE ((st1->W - st1->W.transpose ()).norm ()
           == Catch::Approx (0.0f).margin (1e-5f));
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> w_eig (st1->W);
  REQUIRE (w_eig.info () == Eigen::Success);
  REQUIRE (w_eig.eigenvalues ().minCoeff () > 0.0f);

  // Exact whitened cosine parity vs independent reference formula.
  Eigen::VectorXd mu_d = mu_hat.cast<double> ();
  Eigen::MatrixXd Y (32, kDim);
  for (int i = 0; i < 32; ++i)
    {
      Eigen::VectorXd x = synth_vec (i + 1).cast<double> ();
      x.normalize ();
      Eigen::VectorXd y = x - kBeta * (mu_d.dot (x)) * mu_d;
      y.normalize ();
      Y.row (i) = y.transpose ();
    }
  Eigen::VectorXd ref_mu_r1 = Y.colwise ().mean ();
  Eigen::MatrixXd Yc = Y.rowwise () - ref_mu_r1.transpose ();
  Eigen::MatrixXd ref_C = (Yc.transpose () * Yc) / 32.0;
  const double ref_eps = ref_C.trace () * (params.eps0 + params.adapt_c / 32.0);
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ref_solver (ref_C);
  Eigen::VectorXd ref_evals = ref_solver.eigenvalues ().cwiseMax (0.0);
  Eigen::VectorXd ref_inv_p
      = (ref_evals.array () + ref_eps).pow (-params.power).matrix ();
  Eigen::MatrixXd ref_W
      = (ref_solver.eigenvectors () * ref_inv_p.asDiagonal ())
        * ref_solver.eigenvectors ().transpose ();

  REQUIRE ((st1->mu_r1 - ref_mu_r1.cast<float> ()).norm ()
           == Catch::Approx (0.0f).margin (1e-5f));
  REQUIRE ((st1->W - ref_W.cast<float> ()).norm ()
           == Catch::Approx (0.0f).margin (1e-4f));

  Eigen::VectorXf q = Eigen::VectorXf::Zero (kDim);
  q[0] = 0.7f;
  q[1] = 0.4f;
  q[7] = 0.55f;
  q.normalize ();
  zca::QueryProjection qp;
  REQUIRE (zca::BuildQueryProjection (st1, q, qp));

  // Verify q_w and q_ann against exact algebraic formulas.
  Eigen::VectorXd q_d = q.cast<double> ();
  Eigen::VectorXd q_r1_d = q_d - kBeta * (mu_d.dot (q_d)) * mu_d;
  q_r1_d.normalize ();
  Eigen::VectorXd q_c_d = q_r1_d - ref_mu_r1;
  Eigen::VectorXd ref_qw = (ref_W * q_c_d).normalized ();
  Eigen::VectorXd ref_t = ref_W * (ref_W * q_c_d);
  Eigen::VectorXd ref_qann
      = (ref_t - kBeta * (mu_d.dot (ref_t)) * mu_d).normalized ();
  REQUIRE ((qp.q_w - ref_qw.cast<float> ()).norm ()
           == Catch::Approx (0.0f).margin (1e-4f));
  REQUIRE ((qp.q_ann - ref_qann.cast<float> ()).norm ()
           == Catch::Approx (0.0f).margin (1e-4f));

  // Verify ScoreColumns batched GEMM matches ScoreSingle and exact reference.
  Eigen::MatrixXf batch (kDim, 4);
  for (int j = 0; j < 4; ++j)
    batch.col (j) = synth_vec (j + 3);
  std::vector<double> batch_scores;
  zca::ScoreColumns (qp, batch, batch_scores);
  REQUIRE (batch_scores.size () == 4);
  for (int j = 0; j < 4; ++j)
    {
      const Eigen::VectorXf v = synth_vec (j + 3);
      const double single_score = zca::ScoreSingle (qp, v);
      Eigen::VectorXd vd = v.cast<double> ();
      Eigen::VectorXd vr1 = (vd - kBeta * (mu_d.dot (vd)) * mu_d).normalized ();
      Eigen::VectorXd vw = (ref_W * (vr1 - ref_mu_r1)).normalized ();
      const double ref_score = ref_qw.dot (vw);
      REQUIRE (batch_scores[static_cast<std::size_t> (j)]
               == Catch::Approx (single_score).margin (1e-5));
      REQUIRE (batch_scores[static_cast<std::size_t> (j)]
               == Catch::Approx (ref_score).margin (1e-4));
    }

  // Steady-state query with no growth pays 0 rebuilds.
  double warm_ms = 0.0;
  const auto st2
      = zca::EnsureOperator (p_ctx, mu_hat, kBeta, params, &rebuilt, &warm_ms);
  REQUIRE (st2 == st1);
  REQUIRE_FALSE (rebuilt);
  REQUIRE (warm_ms == Catch::Approx (0.0));

  // Small addition below dirty threshold (< max(16, 32/10) = 16) does NOT rebuild.
  for (int i = 33; i <= 40; ++i)
    p_ctx.UpsertRetrievalSurface (make_entry (i, synth_vec (i)));
  REQUIRE (cache::TryUnitMean (p_ctx, kDim, mu_hat));
  const auto st3
      = zca::EnsureOperator (p_ctx, mu_hat, kBeta, params, &rebuilt, &warm_ms);
  REQUIRE (st3 == st1);
  REQUIRE_FALSE (rebuilt);

  // Growth >= 16 triggers dirty rebuild!
  for (int i = 41; i <= 50; ++i)
    p_ctx.UpsertRetrievalSurface (make_entry (i, synth_vec (i)));
  REQUIRE (cache::TryUnitMean (p_ctx, kDim, mu_hat));
  const auto st4
      = zca::EnsureOperator (p_ctx, mu_hat, kBeta, params, &rebuilt, &warm_ms);
  REQUIRE (st4 != nullptr);
  REQUIRE (st4 != st1);
  REQUIRE (rebuilt);
  REQUIRE (st4->built_total_count == 50);

  // Explicit ClearZcaWhiteningState invalidation forces clean rebuild.
  p_ctx.ClearZcaWhiteningState ();
  REQUIRE (p_ctx.zca_whitening_state == nullptr);
  const auto st5
      = zca::EnsureOperator (p_ctx, mu_hat, kBeta, params, &rebuilt, &warm_ms);
  REQUIRE (st5 != nullptr);
  REQUIRE (rebuilt);
}

TEST_CASE ("ZCA whitening separates correlated background subspace where raw and Rank-1 fail",
           "[zca][modality_agnostic][gemma2]")
{
  namespace zca = cortext::operations::zca_whitening_internal;
  constexpr int kDim = 256;

  auto make_vec = [&] (float c0, float c1, float c10, int extra_axis = -1,
                       float c_extra = 0.0f) {
    Eigen::VectorXf v = Eigen::VectorXf::Zero (kDim);
    v[0] = c0;
    v[1] = c1;
    v[10] = c10;
    if (extra_axis >= 0 && extra_axis < kDim)
      v[extra_axis] = c_extra;
    v.normalize ();
    return v;
  };

  // Axis 0: shared cone mean (removed by Rank-1).
  // Axis 1: zero-mean high-variance correlated background axis (NOT removed by Rank-1!).
  // Axis 10: low-variance semantic target axis.
  const Eigen::VectorXf query = make_vec (0.65f, 0.65f, 0.35f);
  const Eigen::VectorXf distractor = make_vec (0.65f, 0.76f, 0.0f);
  const Eigen::VectorXf target = make_vec (0.65f, 0.0f, 0.76f);

  // Verify BOTH raw cosine AND Rank-1 beta=0.70 rank distractor strictly above target!
  REQUIRE (query.dot (distractor) > query.dot (target));
  {
    Eigen::VectorXf mu0 = Eigen::VectorXf::Zero (kDim);
    mu0[0] = 1.0f;
    Eigen::VectorXf qr1 = (query - 0.70f * mu0.dot (query) * mu0).normalized ();
    Eigen::VectorXf dr1
        = (distractor - 0.70f * mu0.dot (distractor) * mu0).normalized ();
    Eigen::VectorXf tr1
        = (target - 0.70f * mu0.dot (target) * mu0).normalized ();
    REQUIRE (qr1.dot (dr1) > qr1.dot (tr1));
  }

  auto run_graph = [&] (const char *zca_env, int bg_count) {
    cortext::testing::ScopedEnvVar ab ("CORTEXT_ANISOTROPY_BETA", "0.70");
    cortext::testing::ScopedEnvVar ze ("CORTEXT_ZCA_ENABLED", zca_env);

    auto store = std::shared_ptr<Store> (SQLiteStore::Create (":memory:"));
    cortext::testing::InitializeCoreSchema (*store);

    ProcessorContext p_ctx;
    auto seed = [&] (long long id, const Eigen::VectorXf &v, long long ts) {
      std::vector<float> fv (v.data (), v.data () + v.size ());
      auto tx = store->Begin ();
      tx->Execute (
          "INSERT INTO embeddings (embedding, created_at) VALUES (?, ?)",
          { fv, ts });
      const long long emb_id
          = store::AnyToLongLong (
                tx->Execute ("SELECT last_insert_rowid() AS id", {})[0].at (
                    "id"))
                .value ();
      tx->Execute (
          "INSERT INTO memories ("
          "  memory_id, embedding_id, source_id, kind, start_ts, end_ts, "
          "  n_signals, modality, s_max, s_avg, s_emotion_max, s_arousal_avg, "
          "  boundary_score, drift_mag, created_at, source_origin, strength"
          ") VALUES (?, ?, 's', 'LONG_TERM', ?, ?, 1, 'text', 0.5, 0.5, "
          "0.0, 0.0, 0.5, 0.0, ?, 'source', 1.0)",
          { id, emb_id, ts, ts, ts });
      tx->Commit ();

      ProcessorContext::RetrievalSurfaceEntry entry;
      entry.memory_id = id;
      entry.embedding_id = emb_id;
      entry.start_ts = ts;
      entry.kind = "LONG_TERM";
      entry.source_id = "s";
      entry.modality = "text";
      entry.embedding = internal::SharedEmbedding (v);
      p_ctx.UpsertRetrievalSurface (std::move (entry));
    };

    seed (1, distractor, 1000);
    seed (2, target, 2000);
    // Symmetric +/- on axis 1 gives zero mean along axis 1 (invisible to Rank-1)
    // and massive variance along axis 1 (whitened down by ZCA!).
    for (int i = 0; i < bg_count; ++i)
      {
        const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
        const int extra = 12 + (i % (kDim - 12));
        const Eigen::VectorXf bg = make_vec (0.65f, sign * 0.75f, 0.0f, extra, 0.08f);
        seed (10 + i, bg, 3000 + i * 100);
      }

    SignalProcessor::Config cfg;
    cfg.retrieval_geometry
        = agnostic::ResolveRetrievalGeometryConfig (cfg.retrieval_geometry);
    Signal q_sig;
    q_sig.modality = "text";
    q_sig.source_id = "q";
    q_sig.timestamp = 100000;
    q_sig.retention = Retention::Ephemeral;
    q_sig.embedding = query;

    OperationContext op_ctx (q_sig, p_ctx, cfg);
    op_ctx.SetShouldCheckRetrieval (true);
    auto tx = store->Begin ();
    operations::GraphAugmentedRetrieveCandidates op;
    op.Execute (op_ctx, *tx);
    tx->Commit ();

    REQUIRE ((op_ctx.GetSignal ().embedding - query).norm ()
             == Catch::Approx (0.0f).margin (1e-6f));
    const auto &cands = op_ctx.GetRetrievedMemoryCandidates ();
    REQUIRE_FALSE (cands.empty ());
    return std::make_tuple (cands.front ().memory_id,
                            op_ctx.GetOperationTimings (),
                            p_ctx.zca_whitening_state);
  };

  // ZCA disabled -> Rank1_B70 runs and distractor (id=1) wins!
  {
    const auto [top_id, timings, zca_st] = run_graph ("0", 60);
    REQUIRE (top_id == 1);
    REQUIRE (zca_st == nullptr);
    REQUIRE (timings.at ("GraphRetrieve.zca_build_ms") == Catch::Approx (0.0));
    REQUIRE (timings.at ("GraphRetrieve.zca_rescore_ms") == Catch::Approx (0.0));
  }

  // ZCA enabled with < 16 samples -> graceful fallback to Rank1_B70!
  {
    const auto [top_id, timings, zca_st] = run_graph ("1", 10); // total = 12 < 16
    REQUIRE (top_id == 1);
    REQUIRE (zca_st == nullptr);
    REQUIRE (timings.at ("GraphRetrieve.zca_build_ms") == Catch::Approx (0.0));
  }

  // ZCA enabled with >= 16 samples -> whitens correlated axis 1 and target (id=2) wins #1!
  {
    const auto [top_id, timings, zca_st] = run_graph ("1", 60);
    REQUIRE (top_id == 2);
    REQUIRE (zca_st != nullptr);
    REQUIRE (zca_st->valid);
    REQUIRE (timings.at ("GraphRetrieve.zca_build_ms") > 0.0);
    REQUIRE (timings.at ("GraphRetrieve.zca_rescore_ms") > 0.0);

    // MemberVectorIndex SearchZca separates the exact same correlated subspace!
    internal::MemberVectorIndex idx;
    idx.dim = kDim;
    auto push_member = [&] (long long sig_id, const Eigen::VectorXf &v) {
      const float max_abs = v.cwiseAbs ().maxCoeff ();
      const float scale = max_abs / 127.0f;
      idx.signal_ids.push_back (sig_id);
      idx.scales.push_back (scale);
      for (int i = 0; i < kDim; ++i)
        idx.codes.push_back (static_cast<std::int8_t> (
            std::lround (std::clamp (v[i] / scale, -127.0f, 127.0f))));
    };
    push_member (201, distractor);
    push_member (202, target);

    zca::QueryProjection qp;
    REQUIRE (zca::BuildQueryProjection (zca_st, query, qp));
    double member_rescore_ms = 0.0;
    const auto zca_hits = operations::member_vector_index_internal::SearchZca (
        idx, qp, 2, &member_rescore_ms);
    REQUIRE (zca_hits.size () == 2);
    REQUIRE (zca_hits.front ().first == 202);
    REQUIRE (member_rescore_ms >= 0.0);
  }

  // End-to-end Cortext facade: Context::embedding stays bit-identical with ZCA on vs off,
  // and steady-state second query pays 0.0 ms zca_build_ms.
  {
    auto store = std::shared_ptr<Store> (SQLiteStore::Create (":memory:"));
    Cortext::Config cfg;
    {
      auto ctx = Cortext::Create (cfg, store);
      for (int i = 0; i < 20; ++i)
        {
          (void)ctx->ProcessTextAt (
              "Daily journal record " + std::to_string (i)
                  + " covering astronomy, tea, and hiking trails.",
              "src_" + std::to_string (i),
              static_cast<std::uint64_t> (1000 + i * 1000), Retention::Durable);
        }
    }
    const std::string query_text = "What hiking trails did we talk about?";
    std::vector<float> emb_zca_off;
    {
      cortext::testing::ScopedEnvVar ze ("CORTEXT_ZCA_ENABLED", "0");
      auto ctx_off = Cortext::Create (cfg, store);
      const auto out_off = ctx_off->ProcessTextAt (query_text, "q", 50000,
                                                   Retention::Ephemeral);
      emb_zca_off = out_off.embedding;
    }
    std::vector<float> emb_zca_on;
    {
      cortext::testing::ScopedEnvVar ze ("CORTEXT_ZCA_ENABLED", "1");
      auto ctx_on = Cortext::Create (cfg, store);
      const auto out_cold = ctx_on->ProcessTextAt (query_text, "q", 51000,
                                                   Retention::Ephemeral);
      emb_zca_on = out_cold.embedding;
      REQUIRE (out_cold.output.operation_ms.count ("GraphRetrieve.zca_build_ms")
               == 1);
      REQUIRE (out_cold.output.operation_ms.at ("GraphRetrieve.zca_build_ms")
               > 0.0);
      REQUIRE (
          out_cold.output.operation_ms.count ("GraphRetrieve.zca_rescore_ms")
          == 1);

      // Second query must reuse cached ZCA operator (0.0 ms eigendecomp!).
      const auto out_warm = ctx_on->ProcessTextAt (query_text, "q", 52000,
                                                   Retention::Ephemeral);
      REQUIRE (out_warm.output.operation_ms.at ("GraphRetrieve.zca_build_ms")
               == Catch::Approx (0.0));
    }
    REQUIRE_FALSE (emb_zca_off.empty ());
    REQUIRE (emb_zca_on.size () == emb_zca_off.size ());
    for (std::size_t i = 0; i < emb_zca_off.size (); ++i)
      {
        REQUIRE (emb_zca_on[i] == Catch::Approx (emb_zca_off[i]).margin (1e-6f));
      }
  }
}

TEST_CASE ("Modality-agnostic env parsers reject malformed values fail-fast",
           "[modality_agnostic][config][unit]")
{
  {
    cortext::testing::ScopedEnvVar v ("CORTEXT_ANISOTROPY_BETA", "not_a_number");
    REQUIRE_THROWS_AS (agnostic::AnisotropyProjectionBeta (),
                       std::invalid_argument);
  }
  {
    cortext::testing::ScopedEnvVar v ("CORTEXT_ANISOTROPY_BETA", "0.5abc");
    REQUIRE_THROWS_AS (agnostic::AnisotropyProjectionBeta (),
                       std::invalid_argument);
  }
  {
    cortext::testing::ScopedEnvVar v ("CORTEXT_ANISOTROPY_BETA", "nan");
    REQUIRE_THROWS_AS (agnostic::AnisotropyProjectionBeta (),
                       std::invalid_argument);
  }
  {
    cortext::testing::ScopedEnvVar v ("CORTEXT_ZCA_ENABLED", "maybe");
    REQUIRE_THROWS_AS (agnostic::ZcaWhiteningEnabled (), std::invalid_argument);
  }
  {
    cortext::testing::ScopedEnvVar v ("CORTEXT_ZCA_EPS", "inf");
    REQUIRE_THROWS_AS (agnostic::ZcaEps0 (), std::invalid_argument);
  }
  {
    cortext::testing::ScopedEnvVar v ("CORTEXT_ZCA_ADAPT_C", "bad");
    REQUIRE_THROWS_AS (agnostic::ZcaAdaptC (), std::invalid_argument);
  }
  {
    cortext::testing::ScopedEnvVar v ("CORTEXT_ZCA_POWER", "0.5xyz");
    REQUIRE_THROWS_AS (agnostic::ZcaPower (), std::invalid_argument);
  }
}

TEST_CASE ("ZCA whitening rejects invalid or degenerate inputs and clears stale state",
           "[zca][modality_agnostic][unit]")
{
  namespace cache = cortext::operations::historical_surface_search_cache_internal;
  namespace zca = cortext::operations::zca_whitening_internal;
  constexpr int kDim = 16;

  ProcessorContext p_ctx;
  auto make_entry = [&] (long long id, const Eigen::VectorXf &vec) {
    ProcessorContext::RetrievalSurfaceEntry entry;
    entry.memory_id = id;
    entry.embedding_id = id * 10;
    entry.start_ts = id * 1000;
    entry.kind = "LONG_TERM";
    entry.source_id = "s";
    entry.modality = "text";
    entry.embedding = internal::SharedEmbedding (vec);
    return entry;
  };
  for (int i = 1; i <= 24; ++i)
    {
      Eigen::VectorXf v = Eigen::VectorXf::Zero (kDim);
      v[0] = 0.8f;
      v[1 + (i % (kDim - 1))] = (i % 2 == 0 ? 0.45f : -0.45f);
      v.normalize ();
      p_ctx.UpsertRetrievalSurface (make_entry (i, v));
    }

  Eigen::VectorXf mu_hat;
  REQUIRE (cache::TryUnitMean (p_ctx, kDim, mu_hat));
  zca::Params valid_params;

  // Build valid state first, verify strict symmetry (no Eigen aliasing UB).
  auto st = zca::EnsureOperator (p_ctx, mu_hat, 0.70, valid_params);
  REQUIRE (st != nullptr);
  REQUIRE (st->valid);
  REQUIRE ((st->W - st->W.transpose ()).norm () < 1e-5f);
  REQUIRE (st->W.allFinite ());
  REQUIRE (st->mu_r1.allFinite ());

  auto rebuild_valid = [&] () {
    auto ok = zca::EnsureOperator (p_ctx, mu_hat, 0.70, valid_params);
    REQUIRE (ok != nullptr);
    REQUIRE (p_ctx.zca_whitening_state != nullptr);
  };

  // NaN beta must fail and clear stale state.
  REQUIRE (zca::EnsureOperator (p_ctx, mu_hat,
                                std::numeric_limits<double>::quiet_NaN (),
                                valid_params)
           == nullptr);
  REQUIRE (p_ctx.zca_whitening_state == nullptr);

  // Invalid Params (eps0 <= 0, adapt_c < 0, power < 0, NaN) clear stale state.
  rebuild_valid ();
  {
    zca::Params bad = valid_params;
    bad.eps0 = 0.0;
    REQUIRE (zca::EnsureOperator (p_ctx, mu_hat, 0.70, bad) == nullptr);
    REQUIRE (p_ctx.zca_whitening_state == nullptr);
  }
  rebuild_valid ();
  {
    zca::Params bad = valid_params;
    bad.adapt_c = -1.0;
    REQUIRE (zca::EnsureOperator (p_ctx, mu_hat, 0.70, bad) == nullptr);
    REQUIRE (p_ctx.zca_whitening_state == nullptr);
  }
  rebuild_valid ();
  {
    zca::Params bad = valid_params;
    bad.power = -0.5;
    REQUIRE (zca::EnsureOperator (p_ctx, mu_hat, 0.70, bad) == nullptr);
    REQUIRE (p_ctx.zca_whitening_state == nullptr);
  }
  rebuild_valid ();
  {
    zca::Params bad = valid_params;
    bad.eps0 = std::numeric_limits<double>::quiet_NaN ();
    REQUIRE (zca::EnsureOperator (p_ctx, mu_hat, 0.70, bad) == nullptr);
    REQUIRE (p_ctx.zca_whitening_state == nullptr);
  }

  // Non-unit mu_hat and non-finite mu_hat clear stale state.
  rebuild_valid ();
  {
    Eigen::VectorXf scaled_mu = mu_hat * 2.5f;
    REQUIRE (zca::EnsureOperator (p_ctx, scaled_mu, 0.70, valid_params)
             == nullptr);
    REQUIRE (p_ctx.zca_whitening_state == nullptr);
  }
  rebuild_valid ();
  {
    Eigen::VectorXf nan_mu = mu_hat;
    nan_mu[0] = std::numeric_limits<float>::quiet_NaN ();
    REQUIRE (zca::EnsureOperator (p_ctx, nan_mu, 0.70, valid_params)
             == nullptr);
    REQUIRE (p_ctx.zca_whitening_state == nullptr);
  }

  // Dimension mismatch clears stale state.
  rebuild_valid ();
  {
    Eigen::VectorXf wrong_dim = Eigen::VectorXf::Zero (kDim + 4);
    wrong_dim[0] = 1.0f;
    REQUIRE (zca::EnsureOperator (p_ctx, wrong_dim, 0.70, valid_params)
             == nullptr);
    REQUIRE (p_ctx.zca_whitening_state == nullptr);
  }

  // Zero vectors and NaN vectors are rejected by UpsertRetrievalSurface.
  {
    ProcessorContext nan_ctx;
    Eigen::VectorXf zero_v = Eigen::VectorXf::Zero (kDim);
    nan_ctx.UpsertRetrievalSurface (make_entry (1, zero_v));
    Eigen::VectorXf nan_v = Eigen::VectorXf::Zero (kDim);
    nan_v[0] = std::numeric_limits<float>::quiet_NaN ();
    nan_ctx.UpsertRetrievalSurface (make_entry (2, nan_v));
    REQUIRE (nan_ctx.retrieval_surface_cache.empty ());
    REQUIRE (nan_ctx.ltm_embedding_count == 0);
  }
}

TEST_CASE ("ApplyMigrationsWithPostHook rolls back schema atomically and fails closed on unparseable vec0 DDL",
           "[schema][modality_agnostic][unit]")
{
  // Older-schema store at migration 50 (standing_signals arrives in migration 53).
  {
    auto store = SQLiteStore::Create (":memory:");
    cortext::store::DebugApplyLegacyMigrationChainThroughForTest (*store, 50);
    store->Execute (
        "CREATE TABLE IF NOT EXISTS cortext_embedding_model_pin ("
        "  id INTEGER PRIMARY KEY CHECK (id = 1),"
        "  fingerprint TEXT NOT NULL"
        ")",
        {});
    store->Execute (
        "INSERT INTO cortext_embedding_model_pin (id, fingerprint) "
        "VALUES (1, 'old-model-pin')",
        {});

    const auto ids_before
        = cortext::store::DebugGetAppliedMigrationIdsForTest (*store);
    REQUIRE (*ids_before.rbegin () == 50);
    REQUIRE_FALSE (cortext::store::TableExists (*store, "standing_signals"));

    REQUIRE_THROWS_AS (
        cortext::store::ApplyMigrationsWithPostHook (
            *store, 256,
            [] (Store &) {
              throw std::runtime_error ("simulated pin mismatch");
            }),
        std::runtime_error);

    // Schema version, DDL, and pin row must all be rolled back untouched.
    const auto ids_after
        = cortext::store::DebugGetAppliedMigrationIdsForTest (*store);
    REQUIRE (ids_after == ids_before);
    REQUIRE_FALSE (cortext::store::TableExists (*store, "standing_signals"));
    const auto pin_rows = store->Execute (
        "SELECT fingerprint FROM cortext_embedding_model_pin WHERE id = 1", {});
    REQUIRE (pin_rows.size () == 1);
    REQUIRE (std::any_cast<std::string> (pin_rows[0].at ("fingerprint"))
             == "old-model-pin");
  }

  // Existing embeddings table without a parseable float[N] vec0 dimension must fail closed.
  {
    auto store = SQLiteStore::Create (":memory:");
    store->Execute (
        "CREATE TABLE embeddings (embedding_id INTEGER PRIMARY KEY, embedding BLOB)",
        {});
    REQUIRE_THROWS_AS (cortext::store::ApplyMigrations (*store, 512),
                       std::runtime_error);
  }
}

TEST_CASE ("Cortext::Create pin mismatch on older-schema store rolls back both schema and pin atomically",
           "[schema][gemma2][modality_agnostic]")
{
  auto store = std::shared_ptr<Store> (SQLiteStore::Create (":memory:"));
  cortext::store::DebugApplyLegacyMigrationChainThroughForTest (*store, 50);
  store->Execute (
      "CREATE TABLE IF NOT EXISTS cortext_embedding_model_pin ("
      "  id INTEGER PRIMARY KEY CHECK (id = 1),"
      "  fingerprint TEXT NOT NULL"
      ")",
      {});
  store->Execute (
      "INSERT INTO cortext_embedding_model_pin (id, fingerprint) "
      "VALUES (1, 'mismatched-legacy-model-pin')",
      {});

  const auto ids_before
      = cortext::store::DebugGetAppliedMigrationIdsForTest (*store);
  REQUIRE (*ids_before.rbegin () == 50);
  REQUIRE_FALSE (cortext::store::TableExists (*store, "standing_signals"));

  cortext::testing::ScopedEnvVar dim_env ("CORTEXT_EMBEDDING_DIM", "256");
  Cortext::Config cfg;
  REQUIRE_THROWS_WITH (
      Cortext::Create (cfg, store),
      Catch::Matchers::ContainsSubstring ("embedding-model pin mismatch"));

  const auto ids_after
      = cortext::store::DebugGetAppliedMigrationIdsForTest (*store);
  REQUIRE (ids_after == ids_before);
  REQUIRE_FALSE (cortext::store::TableExists (*store, "standing_signals"));
  const auto pin_rows = store->Execute (
      "SELECT fingerprint FROM cortext_embedding_model_pin WHERE id = 1", {});
  REQUIRE (pin_rows.size () == 1);
  REQUIRE (std::any_cast<std::string> (pin_rows[0].at ("fingerprint"))
           == "mismatched-legacy-model-pin");
}

TEST_CASE ("EmotionCentroids uses deterministic lexicographic tie-breaking on equal scores",
           "[centroids][modality_agnostic][unit]")
{
  cortext::data::EmotionCentroids emo;
  Eigen::VectorXf v = Eigen::VectorXf::Zero (4);
  v[0] = 1.0f;
  emo.centroids["sadness"] = v;
  emo.centroids["anger"] = v;
  emo.centroids["joy"] = v;
  emo.centroids["fear"] = v;

  REQUIRE (emo.ClassifyEmotion (v) == "anger");
  const auto top = emo.GetTopEmotions (v, 4);
  REQUIRE (top.size () == 4);
  REQUIRE (top[0].first == "anger");
  REQUIRE (top[1].first == "fear");
  REQUIRE (top[2].first == "joy");
  REQUIRE (top[3].first == "sadness");
}
