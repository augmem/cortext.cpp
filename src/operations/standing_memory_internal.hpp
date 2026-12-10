#pragma once

// Standing memories: a small, bounded set of stored signals that state a
// lasting directive or preference for future behaviour ("Always cite the
// version when I ask about libraries", "From now on reply in French", "I
// prefer short answers"). A directive is stated once and must shape answers
// long after it scrolls out of query similarity, so queries draw on this set
// on its own: the best few members join every query packet, ranked within
// the set in the unified embedding space, whatever their rank among all
// memories.
//
// Membership is detected and ranked purely in EmbeddingGemma-2's unified MRL
// embedding space (table standing_signals), working identically on
// multilingual text, spoken audio, and images with zero lexical tokenization
// or language-specific regexes.

#include <Eigen/Dense>
#include <cstddef>

namespace cortext::operations::standing_memory_internal
{

/// Members kept per store; the oldest member leaves when a new one joins a
/// full set.
inline constexpr std::size_t kCapacity = 256;

/// Members joined to each query packet.
inline constexpr std::size_t kPacketMembers = 5;

/// Modality-agnostic embedding-space directive score in EmbeddingGemma-2's
/// unified MRL space: cosine(emb, directive_pos) - cosine(emb, directive_neg),
/// sliced to emb.size() and L2-normalized. Works identically on multilingual
/// text, spoken audio, and images.
double StandingDirectiveEmbeddingScore (const Eigen::VectorXf &embedding);

/// Calibrated decision threshold for @ref StandingDirectiveEmbeddingScore at
/// the given MRL embedding dimensionality (128, 256, 512, or 768).
double StandingDirectiveEmbeddingThreshold (int dim);

/// True when @p embedding exceeds the calibrated standing-directive threshold
/// in EmbeddingGemma-2's unified embedding space.
bool IsStandingDirectiveEmbedding (const Eigen::VectorXf &embedding);

} // namespace cortext::operations::standing_memory_internal
