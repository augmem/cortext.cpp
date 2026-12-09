#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace cortext
{

/// @brief Semantic role of an encoded input for asymmetric embedding models.
///
/// Stored memories use @ref EncodeRole::Document; retrieval queries
/// (Retention::Ephemeral) use @ref EncodeRole::Query. Symmetric encoders
/// ignore this hint.
enum class EncodeRole
{
  Document,
  Query,
};

/// @brief One segment of an interleaved multimodal input sequence.
struct ModalityPart
{
  enum class Kind
  {
    Text,
    Image,
    Audio,
  };

  Kind kind = Kind::Text;
  std::string text;                         ///< UTF-8 text when kind == Text
  const std::uint8_t *image_data = nullptr; ///< Raw row-major pixels when kind == Image
  int width = 0;                            ///< Image width in pixels
  int height = 0;                           ///< Image height in pixels
  int channels = 0;                         ///< Image channel count (1, 3, or 4)
  const float *audio_pcm = nullptr;         ///< 16 kHz mono float32 PCM when kind == Audio
  std::size_t audio_samples = 0;            ///< Number of PCM samples
};

/// @brief Per-position encoder features (text tokens, image patches, audio
/// frames) that the late-interaction reranker consumes.
struct EncoderPositions
{
  std::string tower;          ///< "text" | "image" | "audio"; empty = none
  int count = 0;              ///< Number of positions
  int dim = 0;                ///< Feature width per position
  std::vector<float> values;  ///< Row-major [count x dim]
};

/// @brief Interface for tri-modal encoding generation.
class Encoder
{
public:
  virtual ~Encoder () = default;

  /// @brief Output dimensionality of retrieval embeddings produced by this encoder.
  virtual int
  EmbeddingDim () const
  {
    return 256;
  }

  /// @brief Canonical encoder backend identifier used to match space-specific
  /// assets such as affect/emotion centroids (e.g. "AIST-87M-GGUF",
  /// "EmbeddingGemma-2").
  virtual std::string_view
  BackendName () const
  {
    return "AIST-87M-GGUF";
  }

  /// @brief Encodes text input into an embedding vector.
  /// @param text Input text string (UTF-8 encoded).
  /// @param out_embedding Output embedding vector (cleared and resized by implementation).
  ///
  /// Throws std::runtime_error on encoding failure (e.g., model not available).
  /// The output embedding dimension is implementation-defined but typically fixed.
  virtual void EncodeText (const std::string &text,
                           std::vector<float> &out_embedding)
      = 0;

  /// @brief Role-aware overload of EncodeText. Defaults to forwarding to EncodeText.
  virtual void
  EncodeText (const std::string &text, std::vector<float> &out_embedding,
              EncodeRole role)
  {
    (void)role;
    EncodeText (text, out_embedding);
  }

  /// @brief Encodes audio PCM samples into an embedding vector.
  /// @param pcm Pointer to PCM float32 samples (must be non-null).
  /// @param num_samples Number of PCM samples.
  /// @param out_embedding Output embedding vector (cleared and resized by implementation).
  ///
  /// Throws std::runtime_error on encoding failure (e.g., unsupported sample rate).
  /// Expected format is encoder-specific; audio-capable encoders generally use
  /// mono float32 PCM.
  virtual void EncodeAudio (const float *pcm, std::size_t num_samples,
                            std::vector<float> &out_embedding)
      = 0;

  /// @brief Role-aware overload of EncodeAudio. Defaults to forwarding to EncodeAudio.
  virtual void
  EncodeAudio (const float *pcm, std::size_t num_samples,
               std::vector<float> &out_embedding, EncodeRole role)
  {
    (void)role;
    EncodeAudio (pcm, num_samples, out_embedding);
  }

  /// @brief Encodes image data into an embedding vector.
  /// @param data Pointer to raw image pixels (must be non-null).
  /// @param width Image width in pixels (must be > 0).
  /// @param height Image height in pixels (must be > 0).
  /// @param channels Number of color channels (3 for RGB, 4 for RGBA).
  /// @param out_embedding Output embedding vector (cleared and resized by implementation).
  ///
  /// Throws std::runtime_error on encoding failure (e.g., invalid dimensions).
  /// Image data is expected in row-major order: height × width × channels.
  virtual void EncodeImage (const std::uint8_t *data, int width, int height,
                            int channels, std::vector<float> &out_embedding)
      = 0;

  /// @brief Role-aware overload of EncodeImage. Defaults to forwarding to EncodeImage.
  virtual void
  EncodeImage (const std::uint8_t *data, int width, int height, int channels,
               std::vector<float> &out_embedding, EncodeRole role)
  {
    (void)role;
    EncodeImage (data, width, height, channels, out_embedding);
  }

  /// @brief Encodes an interleaved sequence of text, image, and audio parts.
  ///
  /// Default implementation forwards single-part inputs to the modality-specific
  /// encoder methods and throws on multi-part inputs. Multimodal encoders such
  /// as EmbeddingGemma2Encoder override this for native interleaved encoding.
  virtual void
  EncodeParts (const std::vector<ModalityPart> &parts,
               std::vector<float> &out_embedding,
               EncodeRole role = EncodeRole::Document)
  {
    if (parts.empty ())
      {
        throw std::invalid_argument ("EncodeParts: parts must not be empty");
      }
    if (parts.size () == 1)
      {
        const auto &part = parts.front ();
        switch (part.kind)
          {
          case ModalityPart::Kind::Text:
            EncodeText (part.text, out_embedding, role);
            return;
          case ModalityPart::Kind::Image:
            EncodeImage (part.image_data, part.width, part.height,
                         part.channels, out_embedding, role);
            return;
          case ModalityPart::Kind::Audio:
            EncodeAudio (part.audio_pcm, part.audio_samples, out_embedding,
                         role);
            return;
          }
      }
    throw std::runtime_error (
        "Encoder does not support interleaved multimodal EncodeParts");
  }

  /// @brief EncodeText plus per-token position features. Encoders without
  /// position features leave out_positions empty.
  virtual void
  EncodeTextPositions (const std::string &text,
                       std::vector<float> &out_embedding,
                       EncoderPositions &out_positions)
  {
    EncodeText (text, out_embedding);
    out_positions = {};
  }

  /// @brief Role-aware EncodeTextPositions.
  virtual void
  EncodeTextPositions (const std::string &text,
                       std::vector<float> &out_embedding,
                       EncoderPositions &out_positions, EncodeRole role)
  {
    (void)role;
    EncodeTextPositions (text, out_embedding, out_positions);
  }

  /// @brief EncodeImage plus per-patch position features (empty when the
  /// encoder has none).
  virtual void
  EncodeImagePositions (const std::uint8_t *data, int width, int height,
                        int channels, std::vector<float> &out_embedding,
                        EncoderPositions &out_positions)
  {
    EncodeImage (data, width, height, channels, out_embedding);
    out_positions = {};
  }

  /// @brief Role-aware EncodeImagePositions.
  virtual void
  EncodeImagePositions (const std::uint8_t *data, int width, int height,
                        int channels, std::vector<float> &out_embedding,
                        EncoderPositions &out_positions, EncodeRole role)
  {
    (void)role;
    EncodeImagePositions (data, width, height, channels, out_embedding,
                          out_positions);
  }

  /// @brief EncodeAudio plus per-frame position features (empty when the
  /// encoder has none).
  virtual void
  EncodeAudioPositions (const float *pcm, std::size_t num_samples,
                        std::vector<float> &out_embedding,
                        EncoderPositions &out_positions)
  {
    EncodeAudio (pcm, num_samples, out_embedding);
    out_positions = {};
  }

  /// @brief Role-aware EncodeAudioPositions.
  virtual void
  EncodeAudioPositions (const float *pcm, std::size_t num_samples,
                        std::vector<float> &out_embedding,
                        EncoderPositions &out_positions, EncodeRole role)
  {
    (void)role;
    EncodeAudioPositions (pcm, num_samples, out_embedding, out_positions);
  }
};

} // namespace cortext
