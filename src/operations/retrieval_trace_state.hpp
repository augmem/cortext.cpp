#pragma once

#include <memory>
#include <string>
#include <vector>

namespace cortext::internal
{
struct ZcaWhiteningState;
}

namespace cortext::operations::retrieval_trace
{

struct ActivationLedger
{
  double base_level = 0.0;
  double recent_inhibition = 0.0;
  double utility = 0.0;
  double exploration_noise = 0.0;
  double activation_total = 0.0;
};

struct RankedCandidate
{
  long long embedding_id = 0;
  long long memory_id = 0;
  double score = 0.0;
  double relevance = 0.0;
  double proc_score = 0.0;
  int label_match_count = 0;
  double durable_source_boost = 0.0;
  int durable_source_count = 0;
  double evidence_confidence = 0.0;
  double evidence_weight = 0.0;
  int evidence_source_diversity = 0;
  double evidence_contradiction_mass = 0.0;
  ActivationLedger activation;
};

struct RejectedCandidate
{
  RankedCandidate candidate;
  std::string reason;
  std::string stage;
  double observed = 0.0;
  double threshold = 0.0;
};

struct EvidencePacketMember
{
  int rank = 0;
  long long embedding_id = 0;
  long long memory_id = 0;
  double weight = 0.0;
  double score = 0.0;
  ActivationLedger activation;
  double evidence_confidence = 0.0;
  double evidence_weight = 0.0;
  int evidence_source_diversity = 0;
  double evidence_contradiction_mass = 0.0;
};

struct EvidencePacket
{
  int packet_id = 0;
  std::string consumer;
  std::string reason;
  double tie_margin = 0.0;
  double temperature = 0.0;
  double score_span = 0.0;
  double activation_total = 0.0;
  double evidence_confidence = 0.0;
  double evidence_weight = 0.0;
  int evidence_source_diversity = 0;
  double evidence_contradiction_mass = 0.0;
  std::vector<EvidencePacketMember> members;
};

struct RetrievalSummary
{
  int text_query_token_count = 0;
  int text_query_wm_slots = 0;
  int text_query_wm_chars = 0;
  int rejected_candidate_count = 0;
  int rejected_filter_count = 0;
  int rejected_selection_count = 0;
  int evidence_packet_count = 0;
  int evidence_packet_member_count = 0;
  double evidence_packet_confidence_mean = 0.0;
};

struct SurfaceMutation
{
  enum class Action
  {
    Upsert,
    Remove,
  };

  Action action = Action::Upsert;
  long long memory_id = 0;
  long long embedding_id = 0;
  std::vector<float> embedding;
};

void ClearLastSelectedEmbeddingOrder ();
void SetLastSelectedEmbeddingOrder (const std::vector<long long> &embedding_ids);
const std::vector<long long> &GetLastSelectedEmbeddingOrder ();
// Standing signals (standing_memory_internal.hpp) the last query packet
// joins, best first: each stored signal with the memory that holds it.
struct StandingPick
{
  long long memory_id = 0;
  long long signal_id = 0;
};
void ClearLastStandingPicks ();
void SetLastStandingPicks (const std::vector<StandingPick> &picks);
const std::vector<StandingPick> &GetLastStandingPicks ();
struct AnisotropyProjectionTrace
{
  std::vector<float> mu_hat;
  float beta = 0.0f;
  std::shared_ptr<const internal::ZcaWhiteningState> zca_state;
};
void ClearLastAnisotropyProjection ();
void SetLastAnisotropyProjection (
    std::vector<float> mu_hat, float beta,
    std::shared_ptr<const internal::ZcaWhiteningState> zca_state = nullptr);
const AnisotropyProjectionTrace &GetLastAnisotropyProjection ();
void ClearLastRankedCandidates ();
void SetLastRankedCandidates (const std::vector<RankedCandidate> &candidates);
const std::vector<RankedCandidate> &GetLastRankedCandidates ();
void ClearLastSeedCandidates ();
void SetLastSeedCandidates (const std::vector<RankedCandidate> &candidates);
const std::vector<RankedCandidate> &GetLastSeedCandidates ();
void ClearLastExactSeedCandidates ();
void
SetLastExactSeedCandidates (const std::vector<RankedCandidate> &candidates);
const std::vector<RankedCandidate> &GetLastExactSeedCandidates ();
void ClearLastRejectedCandidates ();
void
SetLastRejectedCandidates (const std::vector<RejectedCandidate> &candidates);
const std::vector<RejectedCandidate> &GetLastRejectedCandidates ();
void ClearLastEvidencePackets ();
void SetLastEvidencePackets (const std::vector<EvidencePacket> &packets);
const std::vector<EvidencePacket> &GetLastEvidencePackets ();
void ClearLastRetrievalSummary ();
void SetLastRetrievalSummary (const RetrievalSummary &summary);
RetrievalSummary GetLastRetrievalSummary ();
void ClearLastFamilyExactComparisonCount ();
void IncrementLastFamilyExactComparisonCount ();
std::size_t GetLastFamilyExactComparisonCount ();
void ClearLastSqlFallbackQueryCount ();
void IncrementLastSqlFallbackQueryCount ();
std::size_t GetLastSqlFallbackQueryCount ();
void ClearLastSqlFallbackMaterializedRowCount ();
void SetLastSqlFallbackMaterializedRowCount (std::size_t count);
std::size_t GetLastSqlFallbackMaterializedRowCount ();
void SetSurfaceMutationCaptureEnabled (bool enabled);
bool SurfaceMutationCaptureEnabled ();
void ClearSurfaceMutations ();
void RecordSurfaceUpsert (long long memory_id, long long embedding_id,
                          std::vector<float> embedding);
void RecordSurfaceRemove (long long memory_id);
const std::vector<SurfaceMutation> &GetSurfaceMutations ();

bool CaptureEnabled ();

class ScopedCapture
{
public:
  explicit ScopedCapture (bool enabled);
  ~ScopedCapture ();

  ScopedCapture (const ScopedCapture &) = delete;
  ScopedCapture &operator= (const ScopedCapture &) = delete;

private:
  bool previous_;
};

} // namespace cortext::operations::retrieval_trace
