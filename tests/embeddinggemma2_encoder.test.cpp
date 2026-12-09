#include "test_helpers.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cortext/cortext.hpp>
#include <cortext/data/centroids.hpp>
#include <cortext/models/embeddinggemma2_encoder.hpp>
#include <cortext/store/schema.hpp>
#include <cortext/store/sqlite_store.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace cortext;

namespace
{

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
  const auto tmp_dir = std::filesystem::temp_directory_path ()
                       / "cortext_gemma2_cfg_test";
  std::filesystem::remove_all (tmp_dir);
  std::filesystem::create_directories (tmp_dir);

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
    cortext::testing::ScopedEnvVar dim ("CORTEXT_EMBEDDING_DIM", "512");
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
    REQUIRE (cfg.output_dim == 512);
    REQUIRE (cfg.n_gpu_layers == 32);
    REQUIRE (cfg.n_threads == 4);
    REQUIRE (cfg.n_ctx == 2048);
    REQUIRE (cfg.image_max_tokens == 140);
    REQUIRE (cfg.lazy_mmproj == false);
    REQUIRE (cfg.prompt_mode == EmbeddingGemma2PromptMode::Raw);
  }

  std::filesystem::remove_all (tmp_dir);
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
    }
}

TEST_CASE ("Centroids safely handle embeddings whose dimension differs from 256",
           "[centroids][gemma2][unit]")
{
  const auto centroids = cortext::data::GetEmbeddedCentroids ();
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
  const char *env_model = std::getenv ("CORTEXT_GEMMA2_MODEL_PATH");
  const std::filesystem::path model_path
      = (env_model != nullptr && *env_model != '\0')
            ? std::filesystem::path (env_model)
            : std::filesystem::path (
                  "/Volumes/Build/cortext/gemma2-ab/models/"
                  "embeddinggemma-2-Q8_0.gguf");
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

  // End-to-end Cortext 768d ingest + ephemeral retrieval with gemma2 (no AIST-LI).
  {
    cortext::testing::ScopedEnvVar enc_var ("CORTEXT_ENCODER", "gemma2");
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
#endif
