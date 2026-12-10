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
///
/// Pointer fields (`image_data`, `audio_pcm`) are non-owning views borrowed
/// only for the duration of the EncodeParts() call.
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
  const std::uint8_t *image_data = nullptr; ///< Borrowed row-major pixels when kind == Image (must outlive EncodeParts call)
  int width = 0;                            ///< Image width in pixels (> 0)
  int height = 0;                           ///< Image height in pixels (> 0)
  int channels = 0;                         ///< Image channel count (1, 3, or 4)
  const float *audio_pcm = nullptr;         ///< Borrowed 16 kHz mono float32 PCM when kind == Audio (must outlive EncodeParts call)
  std::size_t audio_samples = 0;            ///< Number of PCM samples (> 0)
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
    return 512;
  }

  /// @brief Canonical encoder backend identifier.
  ///
  /// Lifetime: the returned std::string_view remains valid for at least the
  /// lifetime of the Encoder instance (static storage for built-in encoders).
  virtual std::string_view
  BackendName () const
  {
    return "EmbeddingGemma-2";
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
  /// @param pcm Borrowed pointer to 16 kHz mono float32 PCM samples (must be non-null).
  /// @param num_samples Number of PCM samples (must be > 0).
  /// @param out_embedding Output embedding vector (cleared and resized by implementation).
  ///
  /// Throws std::invalid_argument on invalid caller inputs (null pointer or
  /// zero samples) and std::runtime_error on backend encoding failures.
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
  /// @param data Borrowed pointer to raw image pixels (must be non-null).
  /// @param width Image width in pixels (must be > 0).
  /// @param height Image height in pixels (must be > 0).
  /// @param channels Number of color channels (1 for grayscale, 3 for RGB, 4 for RGBA).
  /// @param out_embedding Output embedding vector (cleared and resized by implementation).
  ///
  /// Throws std::invalid_argument on invalid caller inputs (null pointer, bad
  /// dimensions or channels) and std::runtime_error on backend encoding failures.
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
          default:
            throw std::invalid_argument ("EncodeParts: unknown ModalityPart::Kind");
          }
      }
    throw std::runtime_error (
        "Encoder does not support interleaved multimodal EncodeParts");
  }
};

} // namespace cortext
