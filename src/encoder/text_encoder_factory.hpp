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
  std::string prompt_mode;
  std::filesystem::path resolved_mmproj_path;
};

inline std::string
PromptModePinLabel (EmbeddingGemma2PromptMode mode)
{
  switch (mode)
    {
    case EmbeddingGemma2PromptMode::Asymmetric:
      return "asymmetric";
    case EmbeddingGemma2PromptMode::DocumentOnly:
      return "doc";
    case EmbeddingGemma2PromptMode::Raw:
      return "raw";
    }
  return "asymmetric";
}

/// Create Cortext's unified multimodal EmbeddingGemma-2 encoder.
///
/// Model resolution order (handled by EmbeddingGemma2Config::FromEnvironment):
///   1. CORTEXT_GEMMA2_MODEL_PATH (explicit GGUF file path)
///   2. On-disk search roots: $CORTEXT_MODEL_DIR, user cache
///      (~/.cache/cortext/models/...), then repo-local models/
///   3. Sibling mmproj-embeddinggemma-2-Q8_0.gguf (or CORTEXT_GEMMA2_MMPROJ_PATH)
///
/// A database's stored embeddings are pinned to the active encoder's
/// fingerprint, prompt mode, mmproj fingerprint, and dimension, so mismatches
/// fail loudly.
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
  selection.prompt_mode = PromptModePinLabel (cfg.prompt_mode);
  selection.resolved_mmproj_path = cfg.mmproj_path;
  selection.encoder = std::make_unique<EmbeddingGemma2Encoder> (cfg);
  return selection;
}

} // namespace cortext::internal
