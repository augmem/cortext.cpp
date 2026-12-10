#pragma once

#include "cortext/consolidation_state.hpp"
#include "cortext/operations/metrics.hpp"
#include "cortext/processor/operation.hpp"
#include "cortext/processor/processor_context.hpp"
#include "cortext/store/object_store.hpp"
#include "cortext/store/store.hpp"
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cortext
{

struct Signal;
class OperationContext;
class Encoder;
class Clock;

/// @brief Orchestrates the signal processing.
///
/// The SignalProcessor hosts a composable set of operations that evaluate
/// signals and store them as memories within episodic transactions.
class SignalProcessor
{
public:
  /// @brief Configuration for the Processor's behavior.
  struct Config
  {
    /// @brief Immutable retrieval-geometry tuning resolved once at
    /// SignalProcessor construction (no per-query std::getenv reads).
    struct RetrievalGeometryConfig
    {
      double anisotropy_beta = 0.70;
      bool zca_enabled = true;
      double zca_eps = 0.05;
      double zca_adapt_c = 15.0;
      double zca_power = 0.50;
      bool use_env_overrides = true;
    };

    double focus = 0.5;
    double sensitivity = 0.5;
    double stability = 0.5;
    bool affect_interrupt = true;

    RetrievalGeometryConfig retrieval_geometry;

    Encoder *encoder = nullptr; // Required for embedding-based operations
    std::shared_ptr<Clock> clock;
  };

  /// @brief Constructs a SignalProcessor with a defined set of operations.
  /// @param config The initial knob settings.
  /// @param store A shared pointer to the underlying database store.
  /// @param root_operation The root of the operation tree to execute.
  SignalProcessor (const Config &config, std::shared_ptr<Store> store,
                   std::unique_ptr<IOperation> root_operation,
                   std::shared_ptr<ObjectStore> object_store = nullptr);

  ~SignalProcessor ();

  // Disable copy and move semantics.
  SignalProcessor (const SignalProcessor &) = delete;
  SignalProcessor &operator= (const SignalProcessor &) = delete;
  SignalProcessor (SignalProcessor &&) = delete;
  SignalProcessor &operator= (SignalProcessor &&) = delete;

  /// @brief Output for a single Process() call.
  struct Output
  {
    // Memory-related
    std::vector<long long> candidate_memory_ids; // retrieved candidates (ids)
    std::vector<long long>
        used_memory_ids; // subset marked used in this processing step

    // Gate decisions
    bool interrupt_allowed = false;  // Algorithm 27
    bool at_boundary = false;        // Algorithm 12
    bool write_decision = false;     // a closed unit was stored
    bool interrupt_aborted = false;  // Interrupt-triggered accumulator abort

    // Storage output (MemoryStorage operation)
    std::optional<long long> stored_embedding_id;  // Set if stored to memory
    std::optional<long long> stored_memory_id;     // Set if stored to memory
    std::optional<long long> stored_signal_id;     // Set if stored to signal

    // Key thresholds and stabilizers
    double effective_focus = 0.0;      // Alg 10 stabilizer
    double coherence = 0.0;            // Structural coherence

    // Emotion projections (Alg 4)
    double emotion_intensity = 0.0;
    double valence = 0.5;
    double arousal = 0.0;

    // MNI diagnostics (Alg 27)
    double mni_jaccard = 0.0;
    double mni_best_mu = 0.0;
    double mni_dup_thresh = 0.0;
    double mni_tau_jaccard_eff = 0.0;
    double mni_tau_mu_eff = 0.0;
    bool interrupt_gate_has_candidates = false;
    bool interrupt_gate_blocked_no_store = false;
    bool interrupt_gate_rel_pass = false;
    bool interrupt_gate_novelty_pass = false;
    bool interrupt_gate_mu_pass = false;
    bool interrupt_gate_novelty_mu_pass = false;
    bool interrupt_gate_dup_pass = false;
    bool interrupt_gate_boundary_mu_pass = false;
    double interrupt_gate_rel_star = 0.0;
    double interrupt_gate_retrieval_thresh = 0.0;
    double interrupt_gate_boundary_mult_eff = 0.0;
    double interrupt_gate_affect_drive = 0.0;
    std::optional<double> boundary_score;
    /// @brief Boundary trigger label when at_boundary (e.g. explicit_turn).
    std::optional<std::string> boundary_type;
    ConsolidationState consolidation_state = ConsolidationState::None;

    // Composite score (if provided)
    std::optional<double> composite_score;

    // Metrics (Algorithm 7 inputs) in normalized domains
    std::unordered_map<operations::Metric, double> metrics;

    // Per-operation timings (ms) for this signal
    std::unordered_map<std::string, double> operation_ms;

    // Active query-time anisotropy projection (Rank-1 / ZCA) used during
    // retrieval, passed explicitly to downstream hydration/evidence fitting
    // without relying on thread-local diagnostic trace state.
    struct AnisotropyProjection
    {
      std::vector<float> mu_hat;
      float beta = 0.0f;
      std::shared_ptr<const internal::ZcaWhiteningState> zca_state;
    };
    AnisotropyProjection anisotropy_projection;
  };

  /// @brief Processes a single signal by executing the instruction set.
  /// @param signal The signal to process.
  Output Process (const Signal &signal);

  /// @brief Commits buffered write instructions and starts a new episode.
  void Flush ();

private:
  void StartNewEpisode (Transaction *tx, uint64_t start_ts);
  void FinalizeEpisode (Transaction *tx, const OperationContext *op_context);
  // Sources whose open unit Flush closes, oldest activity first. Empty for
  // a custom root, which keeps its own meaning for open state.
  std::vector<std::pair<uint64_t, std::string> > OpenUnits () const;
  // Flush: close each listed source's open unit as at a boundary (write
  // gate, storage, working memory, reset), so no accumulated signal outlives
  // a commit request. Returns the number of units closed.
  int CloseOpenUnits (
      const std::vector<std::pair<uint64_t, std::string> > &open,
      Transaction &tx, ObjectTransaction *object_tx);

  // State persistence helpers (called within Process transaction)
  // v2 schema: Unified state persistence
  void PersistState (Transaction &tx);           // Unified STATE table
  void PersistWorkingMemory (Transaction &tx, bool force = false,
                             OperationContext *op_context = nullptr);

  Config config_;
  std::shared_ptr<Clock> clock_;
  std::shared_ptr<Store> store_;
  std::shared_ptr<ObjectStore> object_store_;
  std::unique_ptr<IOperation> root_operation_;

  std::unique_ptr<ProcessorContext> context_;
};

} // namespace cortext
