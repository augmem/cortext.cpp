#pragma once

// Standing memories: a small, bounded set of stored memories that state a
// lasting directive or preference for future behaviour ("Always cite the
// version when I ask about libraries", "From now on reply in French", "I
// prefer short answers"). A directive is stated once and must shape answers
// long after it scrolls out of query similarity, so queries draw on this set
// on its own: the best few members join every query packet, ranked within
// the set, whatever their rank among all memories.
//
// Membership is a property of the stored signal that states the directive
// (table standing_signals, schema migration 53), not of its modality or of
// the memory that groups it: a Natural unit holds a directive among longer
// turns, and the packet joins that signal, not the whole unit. The detector
// here is the one that exists today, a cheap pattern check over a signal's
// text; signals without text are never members until another modality has a
// detector of its own.

#include <Eigen/Dense>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cortext::operations::standing_memory_internal
{

/// Members kept per store; the oldest member leaves when a new one joins a
/// full set.
inline constexpr std::size_t kCapacity = 256;

/// Members joined to each query packet.
inline constexpr std::size_t kPacketMembers = 5;

/// Longest signal text (bytes) the detector considers: a standing directive
/// is a short statement, while long turns that merely contain "always" are
/// explanations or code.
inline constexpr std::size_t kMaxTextBytes = 480;

/// True when the text is short and one of its clauses opens with a
/// directive or preference marker ("always", "never", "from now on",
/// "going forward", "whenever I", "I prefer", ...), optionally after
/// "please". Clauses start at the text start or after : . ! ? ; or a line
/// break. Case-insensitive ASCII.
bool IsStandingDirective (std::string_view text);

/// The text's distinct non-stopword words, lowercased and cut to their first
/// kStemBytes bytes (a crude stem: "assemble" and "assembly" match),
/// space-separated. Stored with each member.
std::string TermsOf (std::string_view text);

inline constexpr std::size_t kStemBytes = 6;

/// BM25 (k1 = 1.2, b = 0.75, document frequencies from the set itself) of
/// each member's stored terms against the query text. Members without a
/// shared term are left out; best first, ties by newer (larger) id.
std::vector<std::pair<long long, double> >
RankByTerms (std::string_view query_text,
             const std::vector<std::pair<long long, std::string> > &members);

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
