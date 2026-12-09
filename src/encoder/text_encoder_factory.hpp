#pragma once

#include "cortext/models/embeddinggemma2_encoder.hpp"

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

namespace cortext::internal
{

struct TextEncoderSelection
{
  std::unique_ptr<Encoder> encoder;
  std::string backend_name;
  std::filesystem::path resolved_path;
};

/// Create Cortext's unified multimodal EmbeddingGemma-2 encoder.
///
/// Model resolution order (handled by EmbeddingGemma2Config::FromEnvironment):
///   1. CORTEXT_GEMMA2_MODEL_PATH (explicit GGUF file path)
///   2. On-disk search roots: $CORTEXT_MODEL_DIR, models/embeddinggemma-2-GGUF,
///      ../models/..., ../../models/..., and ~/.cache/cortext/models/embeddinggemma-2-GGUF
///   3. Sibling mmproj-embeddinggemma-2-Q8_0.gguf (or CORTEXT_GEMMA2_MMPROJ_PATH)
///
/// A database's stored embeddings are pinned to the active encoder's
/// fingerprint and dimension, so mismatches fail loudly.
inline TextEncoderSelection
CreatePreferredTextEncoder ()
{
  EmbeddingGemma2Config cfg = EmbeddingGemma2Config::FromEnvironment ();
  if (cfg.model_path.empty ())
    {
      throw std::runtime_error (
          "EmbeddingGemma-2 GGUF model not found. Set "
          "CORTEXT_GEMMA2_MODEL_PATH to an embeddinggemma-2-Q8_0.gguf file, "
          "set CORTEXT_MODEL_DIR to your model directory, or run "
          "`python3 scripts/download_model.py` to download the default model "
          "into models/embeddinggemma-2-GGUF/ (or ~/.cache/cortext/models/).");
    }
  TextEncoderSelection selection;
  selection.backend_name = "EmbeddingGemma-2";
  selection.resolved_path = cfg.model_path;
  selection.encoder = std::make_unique<EmbeddingGemma2Encoder> (cfg);
  return selection;
}

} // namespace cortext::internal
