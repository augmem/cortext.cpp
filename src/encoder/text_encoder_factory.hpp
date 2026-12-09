#pragma once

#include "cortext/models/aist_gguf_encoder.hpp"
#include "cortext/models/embeddinggemma2_encoder.hpp"
#include "models/aist_embedded_model.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace cortext::internal
{

struct TextEncoderSelection
{
  std::unique_ptr<Encoder> encoder;
  std::string backend_name;
  std::filesystem::path resolved_path;
};

namespace detail
{

inline std::string
LowerEnv (const char *name)
{
  const char *val = std::getenv (name);
  if (val == nullptr || *val == '\0')
    {
      return {};
    }
  std::string out (val);
  for (char &ch : out)
    {
      ch = static_cast<char> (std::tolower (static_cast<unsigned char> (ch)));
    }
  return out;
}

inline bool
HasNonEmptyEnv (const char *name)
{
  const char *val = std::getenv (name);
  return val != nullptr && *val != '\0';
}

} // namespace detail

/// Create the engine's encoder. Selects EmbeddingGemma-2 when
/// CORTEXT_ENCODER=gemma2 (or when CORTEXT_ENCODER is unset and
/// CORTEXT_GEMMA2_MODEL_PATH is set); otherwise resolves AIST-87M-GGUF via
/// CORTEXT_AIST_MODEL_PATH, on-disk search roots, or the baked-in library
/// payload. A database's stored embeddings are pinned to the active encoder's
/// fingerprint and dimension, so silently swapping encoders is never allowed.
inline TextEncoderSelection
CreatePreferredTextEncoder ()
{
  const std::string requested = detail::LowerEnv ("CORTEXT_ENCODER");
  const bool explicit_gemma2
      = requested == "gemma2" || requested == "embeddinggemma2"
        || requested == "embeddinggemma-2";
  const bool explicit_aist
      = requested == "aist" || requested == "aist-87m"
        || requested == "aist-87m-gguf";
  if (!requested.empty () && !explicit_gemma2 && !explicit_aist)
    {
      throw std::invalid_argument (
          "Unknown CORTEXT_ENCODER value '" + requested
          + "' (expected 'aist' or 'gemma2')");
    }

  const bool use_gemma2
      = explicit_gemma2
        || (!explicit_aist
            && detail::HasNonEmptyEnv ("CORTEXT_GEMMA2_MODEL_PATH"));

  if (use_gemma2)
    {
      EmbeddingGemma2Config cfg = EmbeddingGemma2Config::FromEnvironment ();
      if (cfg.model_path.empty ())
        {
          throw std::runtime_error (
              "EmbeddingGemma-2 requested but model not found. Set "
              "CORTEXT_GEMMA2_MODEL_PATH to an embeddinggemma-2 .gguf file.");
        }
      TextEncoderSelection selection;
      selection.backend_name = "EmbeddingGemma-2";
      selection.resolved_path = cfg.model_path;
      selection.encoder = std::make_unique<EmbeddingGemma2Encoder> (cfg);
      return selection;
    }

  // Explicit env / override path is handled inside ResolveAistGgufModelPath
  // when given a search root; also try empty-root env-only via models/.
  const std::vector<std::filesystem::path> search_roots = {
    "models",
    "../models",
    "../../models",
  };

  for (const auto &root : search_roots)
    if (auto aist = ResolveAistGgufModelPath (root))
      {
        AistGgufConfig cfg;
        cfg.model_path = aist->string ();
        TextEncoderSelection selection;
        selection.backend_name = "AIST-87M-GGUF";
        selection.resolved_path = *aist;
        selection.encoder = std::make_unique<AistGgufEncoder> (cfg);
        return selection;
      }

  // Linked Git shards inside libcortext: assemble full GGUF into the cache once.
  if (auto embedded = MaterializeEmbeddedAistModel ())
    {
      AistGgufConfig cfg;
      cfg.model_path = embedded->string ();
      // Vocab is written beside the model tree by materialize
      // (.../mdbr-leaf-ir/vocab.txt) for ResolveAistTokenizerPath.
      (void)MaterializeEmbeddedAistVocab ();
      TextEncoderSelection selection;
      selection.backend_name = "AIST-87M-GGUF";
      selection.resolved_path = *embedded;
      selection.encoder = std::make_unique<AistGgufEncoder> (cfg);
      return selection;
    }

  throw std::runtime_error (
      "AIST GGUF model not found. This Cortext build has no linked AIST shards "
      "and no on-disk assets; set CORTEXT_AIST_MODEL_PATH to an AIST .gguf file, "
      "or rebuild with -DCORTEXT_EMBED_AIST_MODEL=ON (default shared library).");
}

} // namespace cortext::internal
