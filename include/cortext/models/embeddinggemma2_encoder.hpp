#pragma once

#include "cortext/encoder/encoder.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cortext
{

/// @brief Prompting policy for text inputs encoded with EmbeddingGemma-2.
///
/// Media inputs (images and audio) are ALWAYS encoded without any text prefix,
/// matching the official EmbeddingGemma-2 model card.
enum class EmbeddingGemma2PromptMode
{
  /// @brief Official asymmetric retrieval prefixes:
  /// Document = "title: none | text: ", Query = "task: search result | query: ".
  Asymmetric,
  /// @brief Always apply the document prefix ("title: none | text: ") to text.
  DocumentOnly,
  /// @brief Apply no task instruction prefix to text (raw text).
  Raw,
};

/// @brief Runtime configuration for the native in-process EmbeddingGemma-2 encoder.
struct EmbeddingGemma2Config
{
  /// @brief Path to the EmbeddingGemma-2 text backbone GGUF file.
  std::string model_path;
  /// @brief Path to the EmbeddingGemma-2 multimodal projector GGUF file.
  /// When empty, auto-detected as a sibling `mmproj-*.gguf` of `model_path`.
  std::string mmproj_path;
  /// @brief MRL output embedding dimensionality (128, 256, 512, or 768).
  int output_dim = 512;
  /// @brief Number of transformer layers to offload to GPU (99 = all layers).
  int n_gpu_layers = 99;
  /// @brief Worker thread count (0 = automatic).
  int n_threads = 0;
  /// @brief Initial context window in tokens (defaults to 512; auto-expands in
  /// power-of-2 buckets up to 8192 for longer text or media).
  int n_ctx = 512;
  /// @brief Logical batch size (0 = match n_ctx).
  int n_batch = 0;
  /// @brief Physical micro-batch size (0 = match n_batch; must cover sequence for non-causal attention).
  int n_ubatch = 0;
  /// @brief Vision soft-token budget upper bound (default 70; 0 = model metadata default / 280).
  int image_max_tokens = 70;
  /// @brief Vision soft-token budget lower bound (0 = model metadata default).
  int image_min_tokens = 0;
  /// @brief Defer loading mmproj until the first image or audio encode call.
  bool lazy_mmproj = true;
  /// @brief Text prompting mode (media inputs never receive prefixes).
  EmbeddingGemma2PromptMode prompt_mode = EmbeddingGemma2PromptMode::Asymmetric;

  /// @brief Builds configuration from environment variables:
  /// - CORTEXT_GEMMA2_MODEL_PATH
  /// - CORTEXT_GEMMA2_MMPROJ_PATH
  /// - CORTEXT_EMBEDDING_DIM (128|256|512|768)
  /// - CORTEXT_GEMMA2_GPU_LAYERS (>= 0)
  /// - CORTEXT_GEMMA2_THREADS (>= 1, clamped to [1, max(64, 2*hw)])
  /// - CORTEXT_GEMMA2_CTX (> 0, clamped to [512, 8192])
  /// - CORTEXT_GEMMA2_IMAGE_MAX_TOKENS ([0, 8192])
  /// - CORTEXT_GEMMA2_LAZY_MMPROJ (0|1|false|true)
  /// - CORTEXT_GEMMA2_PROMPT_MODE (asymmetric|doc|raw)
  /// - CORTEXT_GGML_LOG_LEVEL (none|error|warn|info|debug)
  ///
  /// Throws std::invalid_argument on malformed or out-of-range env values,
  /// and std::runtime_error if an explicit model/mmproj env path is missing.
  static EmbeddingGemma2Config FromEnvironment ();
};

/// @brief Resolves an EmbeddingGemma-2 backbone GGUF path from env or search roots.
[[nodiscard]] std::optional<std::filesystem::path>
ResolveEmbeddingGemma2ModelPath (
    const std::vector<std::filesystem::path> &search_roots = {});

/// @brief Resolves the companion mmproj GGUF path from env or sibling of model_path.
[[nodiscard]] std::optional<std::filesystem::path>
ResolveEmbeddingGemma2MmprojPath (const std::filesystem::path &model_path);

/// @brief Parses a prompt mode string ("asymmetric", "doc", "raw").
EmbeddingGemma2PromptMode
ParseEmbeddingGemma2PromptMode (const std::string &mode);

/// @brief Formats a text input according to prompt mode and role.
std::string
FormatEmbeddingGemma2TextPrompt (const std::string &text, EncodeRole role,
                                 EmbeddingGemma2PromptMode mode);

/// @brief Native in-process multimodal EmbeddingGemma-2 encoder backed by
/// libllama and libmtmd.
///
/// Maps text, images, audio, and interleaved multimodal inputs into a single
/// shared L2-normalized embedding space with optional MRL truncation
/// (128, 256, 512, or 768 dimensions).
///
/// Thread safety:
/// - All public methods are thread-safe. Inference calls serialize on an
///   internal mutex; lazy mmproj disk loading is coordinated by a short-lived
///   state mutex + condition variable so no mutex is held during blocking disk
///   I/O and concurrent text encodes never block on mmproj loading.
///
/// Lifetimes and units:
/// - Input pointers (`pcm`, `data`, `ModalityPart::image_data`,
///   `ModalityPart::audio_pcm`) are borrowed only for the duration of the call
///   and never retained.
/// - Audio inputs are expected as 16 kHz mono float32 PCM (`num_samples` > 0);
///   inputs exceeding the 8K-token audio budget are safely truncated.
/// - Image inputs are row-major uint8 pixels (`channels` in {1, 3, 4},
///   dimensions <= 16384x16384 and <= 64M pixels).
///
/// Exception contract:
/// - Throws std::invalid_argument for invalid configuration or caller inputs
///   (unsupported output_dim, null pointers, bad dimensions/channels, unknown
///   ModalityPart::Kind, empty parts, oversized text).
/// - Throws std::runtime_error for initialization/runtime failures (missing
///   model/mmproj files, unsupported runtime build, backend inference errors,
///   or degenerate non-finite/zero embeddings).
class EmbeddingGemma2Encoder : public Encoder
{
public:
  /// @brief Returns true when Cortext was built as a native (non-Emscripten) build.
  static bool IsRuntimeCompiled ();

  explicit EmbeddingGemma2Encoder (
      EmbeddingGemma2Config config = EmbeddingGemma2Config::FromEnvironment ());
  ~EmbeddingGemma2Encoder () override;

  EmbeddingGemma2Encoder (const EmbeddingGemma2Encoder &) = delete;
  EmbeddingGemma2Encoder &operator= (const EmbeddingGemma2Encoder &) = delete;

  /// @brief Returns the resolved immutable configuration for this encoder.
  ///
  /// Lifetime: the returned reference remains valid for the lifetime of this
  /// EmbeddingGemma2Encoder instance.
  const EmbeddingGemma2Config &Config () const;

  int EmbeddingDim () const override;
  /// @brief Returns a static-storage std::string_view ("EmbeddingGemma-2"),
  /// valid for the lifetime of the program.
  std::string_view BackendName () const override;
  int NativeEmbeddingDim () const;
  int CurrentContextTokens () const;
  bool IsMmprojLoaded () const;

  void EncodeText (const std::string &text,
                   std::vector<float> &out_embedding) override;
  void EncodeText (const std::string &text, std::vector<float> &out_embedding,
                   EncodeRole role) override;

  void EncodeAudio (const float *pcm, std::size_t num_samples,
                    std::vector<float> &out_embedding) override;
  void EncodeAudio (const float *pcm, std::size_t num_samples,
                    std::vector<float> &out_embedding,
                    EncodeRole role) override;

  void EncodeImage (const std::uint8_t *data, int width, int height,
                    int channels, std::vector<float> &out_embedding) override;
  void EncodeImage (const std::uint8_t *data, int width, int height,
                    int channels, std::vector<float> &out_embedding,
                    EncodeRole role) override;

  void EncodeParts (const std::vector<ModalityPart> &parts,
                    std::vector<float> &out_embedding,
                    EncodeRole role = EncodeRole::Document) override;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace cortext
