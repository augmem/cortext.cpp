#include "test_helpers.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cortext/cortext.hpp>
#include <cortext/data/centroids.hpp>
#include <cortext/models/embedding_model_pin.hpp>
#include <cortext/models/embeddinggemma2_encoder.hpp>
#include <cortext/store/schema.hpp>
#include <cortext/store/sqlite_store.hpp>
#include <cortext/store/utils.hpp>
#include "../src/operations/standing_memory_internal.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace cortext;

namespace
{

std::filesystem::path
MakeUniqueTempDir (const std::string &prefix)
{
  static std::atomic<std::uint64_t> counter{ 0 };
  const auto ticks = std::chrono::steady_clock::now ().time_since_epoch ().count ();
  const auto id = counter.fetch_add (1, std::memory_order_relaxed);
  const auto dir = std::filesystem::temp_directory_path ()
                   / (prefix + "_" + std::to_string (ticks) + "_"
                      + std::to_string (id));
  std::filesystem::create_directories (dir);
  return dir;
}

struct ScopedTempDir
{
  std::filesystem::path path;
  explicit ScopedTempDir (const std::string &prefix)
      : path (MakeUniqueTempDir (prefix))
  {
  }
  ~ScopedTempDir ()
  {
    std::error_code ec;
    std::filesystem::remove_all (path, ec);
  }
  ScopedTempDir (const ScopedTempDir &) = delete;
  ScopedTempDir &operator= (const ScopedTempDir &) = delete;
};

#if defined(CORTEXT_ENABLE_EMBEDDINGGEMMA2)
float
DotProduct (const std::vector<float> &a, const std::vector<float> &b)
{
  REQUIRE (a.size () == b.size ());
  double acc = 0.0;
  for (std::size_t i = 0; i < a.size (); ++i)
    {
      acc += static_cast<double> (a[i]) * static_cast<double> (b[i]);
    }
  return static_cast<float> (acc);
}

float
L2Norm (const std::vector<float> &v)
{
  double acc = 0.0;
  for (float x : v)
    {
      acc += static_cast<double> (x) * static_cast<double> (x);
    }
  return static_cast<float> (std::sqrt (acc));
}
#endif

} // namespace

TEST_CASE ("EmbeddingGemma2 prompt formatting enforces official asymmetric contract",
           "[gemma2][unit]")
{
  REQUIRE (ParseEmbeddingGemma2PromptMode ("asymmetric")
           == EmbeddingGemma2PromptMode::Asymmetric);
  REQUIRE (ParseEmbeddingGemma2PromptMode ("doc")
           == EmbeddingGemma2PromptMode::DocumentOnly);
  REQUIRE (ParseEmbeddingGemma2PromptMode ("raw")
           == EmbeddingGemma2PromptMode::Raw);
  REQUIRE_THROWS_AS (ParseEmbeddingGemma2PromptMode ("bogus"),
                     std::invalid_argument);

  REQUIRE (FormatEmbeddingGemma2TextPrompt (
               "hello world", EncodeRole::Document,
               EmbeddingGemma2PromptMode::Asymmetric)
           == "title: none | text: hello world");
  REQUIRE (FormatEmbeddingGemma2TextPrompt (
               "hello world", EncodeRole::Query,
               EmbeddingGemma2PromptMode::Asymmetric)
           == "task: search result | query: hello world");
  REQUIRE (FormatEmbeddingGemma2TextPrompt (
               "hello world", EncodeRole::Query,
               EmbeddingGemma2PromptMode::DocumentOnly)
           == "title: none | text: hello world");
  REQUIRE (FormatEmbeddingGemma2TextPrompt (
               "hello world", EncodeRole::Document,
               EmbeddingGemma2PromptMode::Raw)
           == "hello world");
}

TEST_CASE ("EmbeddingGemma2Config parses env vars and auto-detects sibling mmproj",
           "[gemma2][unit]")
{
  ScopedTempDir tmp ("cortext_gemma2_cfg_test");
  const auto &tmp_dir = tmp.path;

  const auto fake_model = tmp_dir / "embeddinggemma-2-Q8_0.gguf";
  const auto fake_mmproj = tmp_dir / "mmproj-embeddinggemma-2-Q8_0.gguf";
  {
    std::ofstream (fake_model) << "stub";
    std::ofstream (fake_mmproj) << "stub";
  }

  {
    cortext::testing::ScopedEnvVar m ("CORTEXT_GEMMA2_MODEL_PATH",
                                      fake_model.string ());
    cortext::testing::ScopedEnvVar mp ("CORTEXT_GEMMA2_MMPROJ_PATH");
    cortext::testing::ScopedEnvVar dim ("CORTEXT_EMBEDDING_DIM");
    cortext::testing::ScopedEnvVar ngl ("CORTEXT_GEMMA2_GPU_LAYERS");
    cortext::testing::ScopedEnvVar thr ("CORTEXT_GEMMA2_THREADS");
    cortext::testing::ScopedEnvVar ctx ("CORTEXT_GEMMA2_CTX");
    cortext::testing::ScopedEnvVar imax ("CORTEXT_GEMMA2_IMAGE_MAX_TOKENS");
    cortext::testing::ScopedEnvVar lazy ("CORTEXT_GEMMA2_LAZY_MMPROJ");
    cortext::testing::ScopedEnvVar mode ("CORTEXT_GEMMA2_PROMPT_MODE");

    const auto defaults = EmbeddingGemma2Config::FromEnvironment ();
    REQUIRE (defaults.model_path == fake_model.string ());
    REQUIRE (defaults.mmproj_path == fake_mmproj.string ());
    REQUIRE (defaults.output_dim == 512);
    REQUIRE (defaults.n_ctx == 512);
    REQUIRE (defaults.image_max_tokens == 70);
    REQUIRE (defaults.lazy_mmproj == true);
    REQUIRE (defaults.prompt_mode == EmbeddingGemma2PromptMode::Asymmetric);
  }

  {
    cortext::testing::ScopedEnvVar m ("CORTEXT_GEMMA2_MODEL_PATH",
                                      fake_model.string ());
    cortext::testing::ScopedEnvVar mp ("CORTEXT_GEMMA2_MMPROJ_PATH");
    cortext::testing::ScopedEnvVar dim ("CORTEXT_EMBEDDING_DIM", "768");
    cortext::testing::ScopedEnvVar ngl ("CORTEXT_GEMMA2_GPU_LAYERS", "32");
    cortext::testing::ScopedEnvVar thr ("CORTEXT_GEMMA2_THREADS", "4");
    cortext::testing::ScopedEnvVar ctx ("CORTEXT_GEMMA2_CTX", "2048");
    cortext::testing::ScopedEnvVar imax ("CORTEXT_GEMMA2_IMAGE_MAX_TOKENS",
                                         "140");
    cortext::testing::ScopedEnvVar lazy ("CORTEXT_GEMMA2_LAZY_MMPROJ", "false");
    cortext::testing::ScopedEnvVar mode ("CORTEXT_GEMMA2_PROMPT_MODE", "raw");

    const auto cfg = EmbeddingGemma2Config::FromEnvironment ();
    REQUIRE (cfg.model_path == fake_model.string ());
    REQUIRE (cfg.mmproj_path == fake_mmproj.string ());
    REQUIRE (cfg.output_dim == 768);
    REQUIRE (cfg.n_gpu_layers == 32);
    REQUIRE (cfg.n_threads == 4);
    REQUIRE (cfg.n_ctx == 2048);
    REQUIRE (cfg.image_max_tokens == 140);
    REQUIRE (cfg.lazy_mmproj == false);
    REQUIRE (cfg.prompt_mode == EmbeddingGemma2PromptMode::Raw);
  }

  {
    cortext::testing::ScopedEnvVar m ("CORTEXT_GEMMA2_MODEL_PATH",
                                      fake_model.string ());
    cortext::testing::ScopedEnvVar dim ("CORTEXT_EMBEDDING_DIM", "256");
    cortext::testing::ScopedEnvVar imax ("CORTEXT_GEMMA2_IMAGE_MAX_TOKENS",
                                         "0");
    const auto cfg = EmbeddingGemma2Config::FromEnvironment ();
    REQUIRE (cfg.output_dim == 256);
    REQUIRE (cfg.image_max_tokens == 0);
  }
}

TEST_CASE ("EmbeddingGemma2Config::FromEnvironment rejects invalid dims, bounds, and log levels",
           "[config][unit]")
{
  ScopedTempDir tmp ("cortext_gemma2_env_neg");
  const auto fake_model = tmp.path / "embeddinggemma-2-Q8_0.gguf";
  {
    std::ofstream (fake_model) << "stub";
  }

  cortext::testing::ScopedEnvVar m ("CORTEXT_GEMMA2_MODEL_PATH",
                                    fake_model.string ());
  cortext::testing::ScopedEnvVar mp ("CORTEXT_GEMMA2_MMPROJ_PATH");

  {
    cortext::testing::ScopedEnvVar dim ("CORTEXT_EMBEDDING_DIM", "300");
    REQUIRE_THROWS_AS (EmbeddingGemma2Config::FromEnvironment (),
                       std::invalid_argument);
  }
  {
    cortext::testing::ScopedEnvVar dim ("CORTEXT_EMBEDDING_DIM", "0");
    REQUIRE_THROWS_AS (EmbeddingGemma2Config::FromEnvironment (),
                       std::invalid_argument);
  }
  {
    cortext::testing::ScopedEnvVar ngl ("CORTEXT_GEMMA2_GPU_LAYERS", "-1");
    REQUIRE_THROWS_AS (EmbeddingGemma2Config::FromEnvironment (),
                       std::invalid_argument);
  }
  {
    cortext::testing::ScopedEnvVar thr ("CORTEXT_GEMMA2_THREADS", "0");
    REQUIRE_THROWS_AS (EmbeddingGemma2Config::FromEnvironment (),
                       std::invalid_argument);
  }
  {
    cortext::testing::ScopedEnvVar imax ("CORTEXT_GEMMA2_IMAGE_MAX_TOKENS",
                                         "-1");
    REQUIRE_THROWS_AS (EmbeddingGemma2Config::FromEnvironment (),
                       std::invalid_argument);
  }
  {
    cortext::testing::ScopedEnvVar imax ("CORTEXT_GEMMA2_IMAGE_MAX_TOKENS",
                                         "99999");
    REQUIRE_THROWS_AS (EmbeddingGemma2Config::FromEnvironment (),
                       std::invalid_argument);
  }
  {
    cortext::testing::ScopedEnvVar ll ("CORTEXT_GGML_LOG_LEVEL", "verbose");
    REQUIRE_THROWS_AS (EmbeddingGemma2Config::FromEnvironment (),
                       std::invalid_argument);
  }
  {
    cortext::testing::ScopedEnvVar ll ("CORTEXT_GGML_LOG_LEVEL", "warn");
    REQUIRE_NOTHROW (EmbeddingGemma2Config::FromEnvironment ());
  }
}

TEST_CASE ("EmbeddingGemma2Encoder validates direct EmbeddingGemma2Config numeric preconditions",
           "[config][unit]")
{
  auto expect_invalid = [] (EmbeddingGemma2Config cfg) {
    REQUIRE_THROWS_AS (EmbeddingGemma2Encoder (std::move (cfg)),
                       std::invalid_argument);
  };

  {
    EmbeddingGemma2Config cfg;
    cfg.output_dim = 300;
    expect_invalid (cfg);
  }
  {
    EmbeddingGemma2Config cfg;
    cfg.n_gpu_layers = -1;
    expect_invalid (cfg);
  }
  {
    EmbeddingGemma2Config cfg;
    cfg.n_threads = -1;
    expect_invalid (cfg);
  }
  {
    EmbeddingGemma2Config cfg;
    cfg.n_ctx = -1;
    expect_invalid (cfg);
  }
  {
    EmbeddingGemma2Config cfg;
    cfg.n_batch = -1;
    expect_invalid (cfg);
  }
  {
    EmbeddingGemma2Config cfg;
    cfg.n_ubatch = -1;
    expect_invalid (cfg);
  }
  {
    EmbeddingGemma2Config cfg;
    cfg.image_max_tokens = -1;
    expect_invalid (cfg);
  }
  {
    EmbeddingGemma2Config cfg;
    cfg.image_max_tokens = 99999;
    expect_invalid (cfg);
  }
  {
    EmbeddingGemma2Config cfg;
    cfg.image_min_tokens = -1;
    expect_invalid (cfg);
  }
  {
    EmbeddingGemma2Config cfg;
    cfg.image_min_tokens = 99999;
    expect_invalid (cfg);
  }
}

TEST_CASE ("ComputeEmbeddingModelPin distinguishes prompt mode and mmproj fingerprint",
           "[schema][unit]")
{
  ScopedTempDir tmp ("cortext_pin_test");
  const auto model_file = tmp.path / "model.gguf";
  const auto mmproj_a = tmp.path / "mmproj_a.gguf";
  const auto mmproj_b = tmp.path / "mmproj_b.gguf";
  {
    std::ofstream (model_file) << "model-bytes";
    std::ofstream (mmproj_a) << "mmproj-a";
    std::ofstream (mmproj_b) << "mmproj-b";
  }

  const auto pin_asym_none = cortext::models::ComputeEmbeddingModelPin (
      "EmbeddingGemma-2", model_file, 512, "asymmetric", {});
  const auto pin_raw_none = cortext::models::ComputeEmbeddingModelPin (
      "EmbeddingGemma-2", model_file, 512, "raw", {});
  const auto pin_asym_a = cortext::models::ComputeEmbeddingModelPin (
      "EmbeddingGemma-2", model_file, 512, "asymmetric", mmproj_a);
  const auto pin_asym_b = cortext::models::ComputeEmbeddingModelPin (
      "EmbeddingGemma-2", model_file, 512, "asymmetric", mmproj_b);

  REQUIRE (pin_asym_none.find (":pm=asymmetric:mmproj=none") != std::string::npos);
  REQUIRE (pin_raw_none.find (":pm=raw:mmproj=none") != std::string::npos);
  REQUIRE (pin_asym_none != pin_raw_none);
  REQUIRE (pin_asym_none != pin_asym_a);
  REQUIRE (pin_asym_a != pin_asym_b);
}

TEST_CASE ("ApplyMigrations creates dynamic vec0 tables for arbitrary dimensions",
           "[schema][gemma2][unit]")
{
  REQUIRE_THROWS_AS (
      [&] () {
        auto s = SQLiteStore::Create (":memory:");
        cortext::store::ApplyMigrations (*s, 0);
      }(),
      std::invalid_argument);

  for (const int dim : { 128, 256, 512, 768 })
    {
      auto store = SQLiteStore::Create (":memory:");
      cortext::store::ApplyMigrations (*store, dim);

      std::vector<float> vec (static_cast<std::size_t> (dim), 0.0f);
      vec[0] = 1.0f;
      REQUIRE_NOTHROW (store->Execute (
          "INSERT INTO embeddings (embedding_id, embedding, created_at) "
          "VALUES (1, ?, 1000)",
          { vec }));
      REQUIRE_NOTHROW (store->Execute (
          "INSERT INTO current_memory_embeddings "
          "(memory_id, embedding, embedding_id, created_at) "
          "VALUES (1, ?, 1, 1000)",
          { vec }));

      const auto rows = store->Execute (
          "SELECT embedding_id, distance FROM embeddings "
          "WHERE embedding MATCH ? AND k = 1",
          { vec });
      REQUIRE (rows.size () == 1);

      const auto ddl_rows = store->Execute (
          "SELECT sql FROM sqlite_schema "
          "WHERE type = 'table' AND name = 'embeddings'",
          {});
      REQUIRE (ddl_rows.size () == 1);
      const auto ddl = std::any_cast<std::string> (ddl_rows[0].at ("sql"));
      REQUIRE (ddl.find ("chunk_size=128") != std::string::npos);
    }
}

TEST_CASE ("ApplyMigrations rejects embedding_dim mismatch on existing vec0 store even when empty",
           "[schema][unit]")
{
  auto store = SQLiteStore::Create (":memory:");
  cortext::store::ApplyMigrations (*store, 256);
  // Table has 0 rows; re-opening with 512d must still throw std::runtime_error.
  REQUIRE_THROWS_AS (cortext::store::ApplyMigrations (*store, 512),
                     std::runtime_error);
  // Re-opening with matching 256d succeeds idempotently.
  REQUIRE_NOTHROW (cortext::store::ApplyMigrations (*store, 256));
}

TEST_CASE ("Centroids safely handle embeddings whose dimension differs from 512",
           "[centroids][gemma2][unit]")
{
  const auto centroids = cortext::data::GetEmbeddedCentroids ();
  REQUIRE (centroids.affect.valence_positive.size () == 512);
  Eigen::VectorXf v768 = Eigen::VectorXf::Zero (768);
  v768[0] = 1.0f;

  REQUIRE (centroids.affect.ComputeValence (v768) == Catch::Approx (0.0f));
  REQUIRE (centroids.affect.ComputeArousal (v768) == Catch::Approx (0.5f));
  REQUIRE (centroids.affect.ComputeGoalAlignment (v768)
           == Catch::Approx (0.5f));
  REQUIRE (centroids.affect.ComputeViolation (v768) == Catch::Approx (0.5f));

  cortext::data::EmotionCentroids emo;
  emo.centroids["joy"] = centroids.emotion_centroids.at (2);
  REQUIRE (emo.ClassifyEmotion (v768).empty ());
  REQUIRE (emo.GetEmotionScore (v768, "joy") == Catch::Approx (0.0f));
  REQUIRE (emo.GetTopEmotions (v768, 3).empty ());
}

#if defined(CORTEXT_ENABLE_EMBEDDINGGEMMA2)
TEST_CASE ("EmbeddingGemma2Encoder native inference, MRL, lazy mmproj, and "
           "end-to-end 768d Cortext roundtrip",
           "[.][gemma2][integration]")
{
  const auto resolved_model = ResolveEmbeddingGemma2ModelPath ();
  REQUIRE (resolved_model.has_value ());
  const std::filesystem::path model_path = *resolved_model;
  REQUIRE (std::filesystem::exists (model_path));

  EmbeddingGemma2Config cfg;
  cfg.model_path = model_path.string ();
  cfg.output_dim = 768;
  cfg.n_ctx = 1024;
  cfg.lazy_mmproj = true;

  EmbeddingGemma2Encoder enc768 (cfg);
  REQUIRE (enc768.EmbeddingDim () == 768);
  REQUIRE (enc768.NativeEmbeddingDim () == 768);
  REQUIRE_FALSE (enc768.IsMmprojLoaded ());

  std::vector<float> doc_emb;
  std::vector<float> qry_emb;
  enc768.EncodeText (
      "The northern lights are caused by charged particles from the sun.",
      doc_emb, EncodeRole::Document);
  enc768.EncodeText ("What causes the northern lights?", qry_emb,
                     EncodeRole::Query);

  REQUIRE (doc_emb.size () == 768);
  REQUIRE (qry_emb.size () == 768);
  REQUIRE (L2Norm (doc_emb) == Catch::Approx (1.0f).margin (1e-4f));
  REQUIRE (L2Norm (qry_emb) == Catch::Approx (1.0f).margin (1e-4f));
  REQUIRE (DotProduct (doc_emb, qry_emb) > 0.5f);
  // Still no mmproj loaded after text-only calls.
  REQUIRE_FALSE (enc768.IsMmprojLoaded ());

  // Over-length text safely truncates without crashing.
  std::string long_text;
  long_text.reserve (20000);
  for (int i = 0; i < 2000; ++i)
    {
      long_text += "northern lights aurora borealis ";
    }
  std::vector<float> long_emb;
  REQUIRE_NOTHROW (
      enc768.EncodeText (long_text, long_emb, EncodeRole::Document));
  REQUIRE (long_emb.size () == 768);
  REQUIRE (L2Norm (long_emb) == Catch::Approx (1.0f).margin (1e-4f));

  // First image call lazily loads mmproj.
  std::vector<std::uint8_t> rgb (64 * 64 * 3, 128);
  for (int y = 0; y < 64; ++y)
    {
      for (int x = 0; x < 64; ++x)
        {
          rgb[(y * 64 + x) * 3 + 0] = static_cast<std::uint8_t> (x * 4);
          rgb[(y * 64 + x) * 3 + 1] = static_cast<std::uint8_t> (y * 4);
          rgb[(y * 64 + x) * 3 + 2] = 90;
        }
    }
  std::vector<float> img_emb;
  enc768.EncodeImage (rgb.data (), 64, 64, 3, img_emb, EncodeRole::Document);
  REQUIRE (enc768.IsMmprojLoaded ());
  REQUIRE (img_emb.size () == 768);
  REQUIRE (L2Norm (img_emb) == Catch::Approx (1.0f).margin (1e-4f));

  // Audio call produces unit-normalized 768d embedding.
  std::vector<float> pcm (16000, 0.0f);
  for (std::size_t i = 0; i < pcm.size (); ++i)
    {
      pcm[i] = 0.25f * std::sin (2.0f * 3.14159265f * 440.0f * i / 16000.0f);
    }
  std::vector<float> aud_emb;
  enc768.EncodeAudio (pcm.data (), pcm.size (), aud_emb, EncodeRole::Document);
  REQUIRE (aud_emb.size () == 768);
  REQUIRE (L2Norm (aud_emb) == Catch::Approx (1.0f).margin (1e-4f));

  // Interleaved multimodal parts.
  std::vector<ModalityPart> parts;
  ModalityPart p_txt;
  p_txt.kind = ModalityPart::Kind::Text;
  p_txt.text = "A synthetic color gradient: ";
  parts.push_back (p_txt);
  ModalityPart p_img;
  p_img.kind = ModalityPart::Kind::Image;
  p_img.image_data = rgb.data ();
  p_img.width = 64;
  p_img.height = 64;
  p_img.channels = 3;
  parts.push_back (p_img);
  std::vector<float> mm_emb;
  enc768.EncodeParts (parts, mm_emb, EncodeRole::Document);
  REQUIRE (mm_emb.size () == 768);
  REQUIRE (L2Norm (mm_emb) == Catch::Approx (1.0f).margin (1e-4f));

  // Literal `<__media__>` in user text must NEVER be treated as a media marker.
  {
    std::vector<ModalityPart> adversarial_parts;
    ModalityPart p_adv_txt;
    p_adv_txt.kind = ModalityPart::Kind::Text;
    p_adv_txt.text = "User literal marker <__media__> and <start_of_image> text ";
    adversarial_parts.push_back (p_adv_txt);
    adversarial_parts.push_back (p_img);
    std::vector<float> adv_emb;
    REQUIRE_NOTHROW (
        enc768.EncodeParts (adversarial_parts, adv_emb, EncodeRole::Document));
    REQUIRE (adv_emb.size () == 768);
    REQUIRE (L2Norm (adv_emb) == Catch::Approx (1.0f).margin (1e-4f));
  }

  // Hostile image dimensions/channels and unknown ModalityPart::Kind must fail fast.
  {
    std::vector<float> bad_out;
    std::vector<std::uint8_t> dummy (64, 0);
    REQUIRE_THROWS_AS (
        enc768.EncodeImage (dummy.data (), 4, 4, 2, bad_out),
        std::invalid_argument);
    REQUIRE_THROWS_AS (
        enc768.EncodeImage (dummy.data (), 4, 4, 5, bad_out),
        std::invalid_argument);
    REQUIRE_THROWS_AS (
        enc768.EncodeImage (dummy.data (), 20000, 20000, 3, bad_out),
        std::invalid_argument);
    REQUIRE_THROWS_AS (
        enc768.EncodeImage (dummy.data (), 100000, 100000, 3, bad_out),
        std::invalid_argument);
    ModalityPart bad_part;
    bad_part.kind = static_cast<ModalityPart::Kind> (99);
    REQUIRE_THROWS_AS (enc768.EncodeParts ({ bad_part }, bad_out),
                       std::invalid_argument);
  }

  // MRL 256d truncation matches normalized first 256 dims of 768d.
  EmbeddingGemma2Config cfg256 = cfg;
  cfg256.output_dim = 256;
  EmbeddingGemma2Encoder enc256 (cfg256);
  std::vector<float> doc_emb_256;
  enc256.EncodeText (
      "The northern lights are caused by charged particles from the sun.",
      doc_emb_256, EncodeRole::Document);
  REQUIRE (doc_emb_256.size () == 256);
  std::vector<float> manual_slice (doc_emb.begin (), doc_emb.begin () + 256);
  const float n256 = L2Norm (manual_slice);
  for (float &x : manual_slice)
    x /= n256;
  REQUIRE (DotProduct (doc_emb_256, manual_slice) > 0.9999f);

  // Default 512d encoder starts at n_ctx=512, auto-expands in power-of-2
  // buckets with >=0.9999 cosine parity against a fixed n_ctx=4096 encoder,
  // and uses image_max_tokens=70 by default.
  {
    EmbeddingGemma2Config cfg_dyn;
    cfg_dyn.model_path = model_path.string ();
    REQUIRE (cfg_dyn.output_dim == 512);
    REQUIRE (cfg_dyn.n_ctx == 512);
    REQUIRE (cfg_dyn.image_max_tokens == 70);

    EmbeddingGemma2Config cfg_ref = cfg_dyn;
    cfg_ref.n_ctx = 4096;

    EmbeddingGemma2Encoder enc_dyn (cfg_dyn);
    EmbeddingGemma2Encoder enc_ref (cfg_ref);
    REQUIRE (enc_dyn.EmbeddingDim () == 512);
    REQUIRE (enc_dyn.CurrentContextTokens () == 512);
    REQUIRE (enc_ref.CurrentContextTokens () == 4096);

    // Short text keeps n_ctx=512 and matches reference >= 0.9999.
    std::vector<float> short_dyn, short_ref;
    const std::string short_text
        = "The northern lights are caused by charged particles from the sun.";
    enc_dyn.EncodeText (short_text, short_dyn, EncodeRole::Document);
    enc_ref.EncodeText (short_text, short_ref, EncodeRole::Document);
    REQUIRE (enc_dyn.CurrentContextTokens () == 512);
    REQUIRE (short_dyn.size () == 512);
    REQUIRE (DotProduct (short_dyn, short_ref) >= 0.9999f);

    // Medium-long text (>512 tokens, <1024 tokens) auto-expands to 1024 and
    // matches reference >= 0.9999.
    std::string med_text;
    for (int i = 0; i < 120; ++i)
      {
        med_text += "aurora borealis geomagnetic storm solar wind ";
      }
    std::vector<float> med_dyn, med_ref;
    enc_dyn.EncodeText (med_text, med_dyn, EncodeRole::Document);
    enc_ref.EncodeText (med_text, med_ref, EncodeRole::Document);
    REQUIRE (enc_dyn.CurrentContextTokens () == 1024);
    REQUIRE (DotProduct (med_dyn, med_ref) >= 0.9999f);

    // Longer text (>1024 tokens, <2048 tokens) auto-expands to 2048 and
    // matches reference >= 0.9999.
    std::string long_text_2k;
    for (int i = 0; i < 250; ++i)
      {
        long_text_2k += "aurora borealis geomagnetic storm solar wind ";
      }
    std::vector<float> long2k_dyn, long2k_ref;
    enc_dyn.EncodeText (long_text_2k, long2k_dyn, EncodeRole::Document);
    enc_ref.EncodeText (long_text_2k, long2k_ref, EncodeRole::Document);
    REQUIRE (enc_dyn.CurrentContextTokens () == 2048);
    REQUIRE (DotProduct (long2k_dyn, long2k_ref) >= 0.9999f);

    // Image and audio parity at 512d default (image_max_tokens=70).
    std::vector<float> img_dyn, img_ref, aud_dyn, aud_ref;
    enc_dyn.EncodeImage (rgb.data (), 64, 64, 3, img_dyn, EncodeRole::Document);
    enc_ref.EncodeImage (rgb.data (), 64, 64, 3, img_ref, EncodeRole::Document);
    REQUIRE (DotProduct (img_dyn, img_ref) >= 0.9999f);

    enc_dyn.EncodeAudio (pcm.data (), pcm.size (), aud_dyn,
                         EncodeRole::Document);
    enc_ref.EncodeAudio (pcm.data (), pcm.size (), aud_ref,
                         EncodeRole::Document);
    REQUIRE (DotProduct (aud_dyn, aud_ref) >= 0.9999f);
  }

  // End-to-end Cortext default 512d ingest + ephemeral retrieval + blob LRU cache.
  {
    cortext::testing::ScopedEnvVar mod_var ("CORTEXT_GEMMA2_MODEL_PATH",
                                            model_path.string ());
    cortext::testing::ScopedEnvVar dim_var ("CORTEXT_EMBEDDING_DIM");

    auto store = std::shared_ptr<Store> (SQLiteStore::Create (":memory:"));
    Cortext::Config ctx_cfg;
    ctx_cfg.signal_filter_text_enabled = false;
    ctx_cfg.signal_filter_image_enabled = false;
    ctx_cfg.signal_filter_audio_enabled = false;

    auto engine = Cortext::Create (ctx_cfg, store);
    auto c1 = engine->ProcessText (
        "The northern lights are caused by solar wind hitting the magnetosphere.",
        "src/test", Retention::Durable);
    REQUIRE (c1.embedding.size () == 512);

    auto q1 = engine->ProcessText ("What causes the northern lights?",
                                   "src/test", Retention::Ephemeral);
    REQUIRE (q1.embedding.size () == 512);
    REQUIRE_FALSE (q1.retrieved_memory.empty ());

    // Repeat query serves cached blobs with zero misses.
    auto q2 = engine->ProcessText ("What causes the northern lights?",
                                   "src/test", Retention::Ephemeral);
    REQUIRE (q2.output.operation_ms.at ("Cortext.blob_cache_hits") > 0.0);
    REQUIRE (q2.output.operation_ms.at ("Cortext.blob_cache_misses") == 0.0);

    // Reset clears the blob LRU cache cleanly.
    engine->Reset ();
    auto q3 = engine->ProcessText ("What causes the northern lights?",
                                   "src/test", Retention::Ephemeral);
    REQUIRE (q3.output.operation_ms.at ("Cortext.blob_cache_misses") > 0.0);

    const auto pin_rows = store->Execute (
        "SELECT fingerprint FROM cortext_embedding_model_pin WHERE id = 1", {});
    REQUIRE (pin_rows.size () == 1);
    const auto pin
        = std::any_cast<std::string> (pin_rows[0].at ("fingerprint"));
    REQUIRE (pin.find (":dim512") != std::string::npos);
    REQUIRE (pin.find (":pm=asymmetric:") != std::string::npos);

    // Hostile image inputs are rejected cleanly at the Cortext facade boundary.
    std::vector<std::uint8_t> dummy_img (64, 0);
    REQUIRE_THROWS_AS (
        engine->ProcessImage (dummy_img.data (), 4, 4, 2, "src/bad"),
        std::invalid_argument);
    REQUIRE_THROWS_AS (
        engine->ProcessImage (dummy_img.data (), 4, 4, 5, "src/bad"),
        std::invalid_argument);
    REQUIRE_THROWS_AS (
        engine->ProcessImage (dummy_img.data (), 20000, 20000, 3, "src/bad"),
        std::invalid_argument);

    // Swapping CORTEXT_GEMMA2_PROMPT_MODE against an existing pinned store fails loudly.
    {
      cortext::testing::ScopedEnvVar pm_var ("CORTEXT_GEMMA2_PROMPT_MODE",
                                             "raw");
      REQUIRE_THROWS_AS (Cortext::Create (ctx_cfg, store), std::runtime_error);
    }

    // Negative/malformed CORTEXT_BLOB_CACHE_BYTES is rejected fail-fast.
    {
      cortext::testing::ScopedEnvVar bc_var ("CORTEXT_BLOB_CACHE_BYTES", "-1");
      auto fresh_store = std::shared_ptr<Store> (SQLiteStore::Create (":memory:"));
      REQUIRE_THROWS_AS (Cortext::Create (ctx_cfg, fresh_store),
                         std::invalid_argument);
    }
  }

  // End-to-end Cortext explicit 768d override ingest + ephemeral retrieval.
  {
    cortext::testing::ScopedEnvVar mod_var ("CORTEXT_GEMMA2_MODEL_PATH",
                                            model_path.string ());
    cortext::testing::ScopedEnvVar dim_var ("CORTEXT_EMBEDDING_DIM", "768");

    auto store = std::shared_ptr<Store> (SQLiteStore::Create (":memory:"));
    Cortext::Config ctx_cfg;
    ctx_cfg.signal_filter_text_enabled = false;
    ctx_cfg.signal_filter_image_enabled = false;
    ctx_cfg.signal_filter_audio_enabled = false;

    auto engine = Cortext::Create (ctx_cfg, store);
    auto c1 = engine->ProcessText (
        "The northern lights are caused by solar wind hitting the magnetosphere.",
        "src/test", Retention::Durable);
    REQUIRE (c1.embedding.size () == 768);

    auto c2 = engine->ProcessText (
        "Sourdough bread rises using wild yeast and lactic acid bacteria.",
        "src/test", Retention::Durable);
    REQUIRE (c2.embedding.size () == 768);

    auto q = engine->ProcessText ("What causes the northern lights?",
                                  "src/test", Retention::Ephemeral);
    REQUIRE (q.embedding.size () == 768);
    REQUIRE_FALSE (q.retrieved_memory.empty ());

    const auto pin_rows = store->Execute (
        "SELECT fingerprint FROM cortext_embedding_model_pin WHERE id = 1", {});
    REQUIRE (pin_rows.size () == 1);
    const auto pin
        = std::any_cast<std::string> (pin_rows[0].at ("fingerprint"));
    REQUIRE (pin.rfind ("EmbeddingGemma-2:b3-", 0) == 0);
    REQUIRE (pin.find (":dim768") != std::string::npos);
  }
}

TEST_CASE ("EmbeddingGemma2 modality-agnostic end-to-end: unified centroids, "
           "FTS5 bypass, and embedding standing directives on text & audio",
           "[.][gemma2][modality_agnostic][integration]")
{
  const auto resolved_model = ResolveEmbeddingGemma2ModelPath ();
  REQUIRE (resolved_model.has_value ());
  const std::filesystem::path model_path = *resolved_model;
  REQUIRE (std::filesystem::exists (model_path));

  // 1. Unified Gemma-2 affect & emotion centroids work across 256d, 512d, 768d.
  for (const int dim : { 256, 512, 768 })
    {
      cortext::testing::ScopedEnvVar mod_var ("CORTEXT_GEMMA2_MODEL_PATH",
                                              model_path.string ());
      cortext::testing::ScopedEnvVar dim_var ("CORTEXT_EMBEDDING_DIM",
                                              std::to_string (dim));

      auto store = std::shared_ptr<Store> (SQLiteStore::Create (":memory:"));
      Cortext::Config cfg;
      cfg.signal_filter_text_enabled = false;
      cfg.signal_filter_image_enabled = false;
      cfg.signal_filter_audio_enabled = false;
      auto engine = Cortext::Create (cfg, store);

      const auto happy = engine->ProcessText (
          "I am overjoyed and deeply grateful, this is the happiest day!",
          "eval/affect", Retention::Durable);
      const auto angry = engine->ProcessText (
          "I am furious and heartbroken about this outrageous betrayal!",
          "eval/affect", Retention::Durable);
      const auto calm = engine->ProcessText (
          "A quiet, sleepy afternoon resting peacefully in the gentle breeze.",
          "eval/affect", Retention::Durable);

      REQUIRE (happy.embedding.size () == static_cast<std::size_t> (dim));
      REQUIRE (happy.output.emotion_intensity > 0.0);
      REQUIRE (angry.output.emotion_intensity > 0.0);
      REQUIRE (happy.output.valence > angry.output.valence);
      REQUIRE (angry.output.arousal > calm.output.arousal);
    }

  // 2. Full modality-agnostic pipeline at 768d: zero FTS5 table, embedding-space
  //    standing directives work on multilingual text + spoken audio.
  {
    cortext::testing::ScopedEnvVar mod_var ("CORTEXT_GEMMA2_MODEL_PATH",
                                            model_path.string ());
    cortext::testing::ScopedEnvVar dim_var ("CORTEXT_EMBEDDING_DIM", "768");

    auto store = std::shared_ptr<Store> (SQLiteStore::Create (":memory:"));
    Cortext::Config cfg;
    cfg.signal_filter_text_enabled = false;
    cfg.signal_filter_image_enabled = false;
    cfg.signal_filter_audio_enabled = false;
    auto engine = Cortext::Create (cfg, store);

    // Ordinary non-directive turn must NOT join standing_signals.
    const auto chat = engine->ProcessText (
        "Yesterday I bought apples and bread at the farmers market.",
        "conv/1", Retention::Durable);
    REQUIRE (chat.output.stored_memory_id.has_value ());
    const auto standing_after_chat = store->Execute (
        "SELECT COUNT(*) AS n FROM standing_signals", {});
    REQUIRE (store::AnyToLongLong (standing_after_chat[0].at ("n")).value_or (-1)
             == 0);

    // Multilingual lasting directive (Spanish, zero English regex markers!).
    const auto es_dir = engine->ProcessText (
        "A partir de ahora, responde siempre en español y sin emojis.",
        "conv/1", Retention::Durable);
    REQUIRE (es_dir.output.stored_memory_id.has_value ());
    const auto standing_after_es = store->Execute (
        "SELECT COUNT(*) AS n FROM standing_signals", {});
    REQUIRE (store::AnyToLongLong (standing_after_es[0].at ("n")).value_or (0)
             >= 1);

    // Verify FTS5 table does not exist in v3 schema.
    const auto fts_tables = store->Execute (
        "SELECT name FROM sqlite_master WHERE name = 'memory_text_fts'", {});
    REQUIRE (fts_tables.empty ());

    // Real spoken audio directive vs non-directive test when macOS say + ffmpeg exist.
    ScopedTempDir tmp_audio ("cortext_gemma2_audio_standing_test");
    const auto &tmp_dir = tmp_audio.path;
    auto synth_pcm = [&] (const std::string &name,
                          const std::string &utterance) -> std::vector<float> {
      const auto aiff_path = tmp_dir / (name + ".aiff");
      const auto pcm_path = tmp_dir / (name + ".f32");
      const std::string cmd
          = "/usr/bin/say -o \"" + aiff_path.string () + "\" \"" + utterance
            + "\" && ffmpeg -y -loglevel error -i \"" + aiff_path.string ()
            + "\" -ar 16000 -ac 1 -f f32le \"" + pcm_path.string () + "\"";
      if (!std::filesystem::exists ("/usr/bin/say")
          || std::system (cmd.c_str ()) != 0
          || !std::filesystem::exists (pcm_path))
        return {};
      std::ifstream pcm_in (pcm_path, std::ios::binary);
      std::vector<char> raw ((std::istreambuf_iterator<char> (pcm_in)),
                             std::istreambuf_iterator<char> ());
      std::vector<float> samples (raw.size () / sizeof (float));
      std::memcpy (samples.data (), raw.data (),
                   samples.size () * sizeof (float));
      return samples;
    };
    const auto dir_pcm = synth_pcm (
        "directive",
        "From now on, always reply in French and keep answers concise.");
    const auto chat_pcm = synth_pcm (
        "chat", "Yesterday I bought apples and bread at the farmers market.");
    const auto joy_pcm = synth_pcm (
        "joy", "I am overjoyed and thrilled, this is the happiest day of my life!");
    const auto ang_pcm = synth_pcm (
        "ang", "I am furious and outraged about this unacceptable betrayal!");
    if (!dir_pcm.empty () && !chat_pcm.empty ())
      {
        const auto aud_dir = engine->ProcessAudio (
            dir_pcm.data (), dir_pcm.size (), "conv/1", Retention::Durable);
        const auto aud_chat = engine->ProcessAudio (
            chat_pcm.data (), chat_pcm.size (), "conv/1", Retention::Durable);
        const auto aud_joy = engine->ProcessAudio (
            joy_pcm.data (), joy_pcm.size (), "eval/aud_affect",
            Retention::Durable);
        const auto aud_ang = engine->ProcessAudio (
            ang_pcm.data (), ang_pcm.size (), "eval/aud_affect",
            Retention::Durable);

        const auto score_of = [] (const std::vector<float> &v) {
          return cortext::operations::standing_memory_internal::
              StandingDirectiveEmbeddingScore (
                  Eigen::Map<const Eigen::VectorXf> (
                      v.data (), static_cast<Eigen::Index> (v.size ())));
        };
        const double s_dir = score_of (aud_dir.embedding);
        const double s_chat = score_of (aud_chat.embedding);
        INFO ("Audio directive score=" << s_dir << " vs audio chat score="
              << s_chat << " (threshold="
              << cortext::operations::standing_memory_internal::
                     StandingDirectiveEmbeddingThreshold (768)
              << ") | audio joy val=" << aud_joy.output.valence
              << " emo=" << aud_joy.output.emotion_intensity
              << " vs audio ang val=" << aud_ang.output.valence
              << " emo=" << aud_ang.output.emotion_intensity);
        REQUIRE (s_dir > s_chat + 0.20);
        REQUIRE (aud_joy.output.valence > 0.7);
        REQUIRE (aud_ang.output.valence < 0.3);
        REQUIRE (aud_joy.output.valence > aud_ang.output.valence);
      }

    // Ephemeral query retrieves standing directive via pure dense/ZCA cosine.
    const auto q = engine->ProcessText (
        "How should you format your replies going forward?", "conv/query",
        Retention::Ephemeral);
    REQUIRE_FALSE (q.standing_memory.empty ());
  }
}
#endif
