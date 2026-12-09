#pragma once

// Runtime configuration for modality-agnostic mode and per-channel ablation
// switches.
//
// When CORTEXT_MODALITY_AGNOSTIC=1 (or true/yes/on):
//   - FTS5 lexical write indexing and query search are disabled (unless
//     explicitly overridden via CORTEXT_DISABLE_LEXICAL_SEEDS=0).
//   - Cross-modal brute-force scan (cross_modal_index_internal) is disabled
//     (unless explicitly overridden via CORTEXT_DISABLE_CROSS_MODAL_SEEDS=0).
//   - Standing directives default to `embedding` mode (modality-agnostic
//     embedding-space directive detector + pure dense cosine ranking, zero
//     English regex or BM25), overridable via CORTEXT_STANDING_MODE=off|embedding|text.
//   - Rank-1 store-wide anisotropy projection (P = I - beta * mu_hat * mu_hat^T)
//     defaults to enabled (overridable via CORTEXT_ANISOTROPY_BETA in [0.0, 1.0];
//     0.0 disables).
//
// When CORTEXT_MODALITY_AGNOSTIC is unset or 0:
//   - Legacy defaults hold (FTS5 enabled, cross-modal seeds enabled, standing
//     directives in `text` mode, anisotropy projection beta=0.0) so existing
//     AIST behavior and tests are unchanged, while each channel remains
//     individually controllable via CORTEXT_DISABLE_LEXICAL_SEEDS,
//     CORTEXT_DISABLE_CROSS_MODAL_SEEDS, CORTEXT_STANDING_MODE, and
//     CORTEXT_ANISOTROPY_BETA.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <string>

namespace cortext::operations::modality_agnostic_internal
{

enum class StandingMode
{
  Off,
  Embedding,
  Text,
};

namespace detail
{

inline std::optional<std::string>
GetEnvLower (const char *name)
{
  const char *val = std::getenv (name);
  if (val == nullptr || *val == '\0')
    {
      return std::nullopt;
    }
  std::string out (val);
  std::transform (out.begin (), out.end (), out.begin (),
                  [] (unsigned char c) {
                    return static_cast<char> (std::tolower (c));
                  });
  return out;
}

inline std::optional<bool>
ParseEnvBool (const char *name)
{
  const auto val = GetEnvLower (name);
  if (!val)
    {
      return std::nullopt;
    }
  if (*val == "1" || *val == "true" || *val == "yes" || *val == "on")
    {
      return true;
    }
  if (*val == "0" || *val == "false" || *val == "no" || *val == "off")
    {
      return false;
    }
  return std::nullopt;
}

inline std::optional<double>
ParseEnvDouble (const char *name)
{
  const char *val = std::getenv (name);
  if (val == nullptr || *val == '\0')
    {
      return std::nullopt;
    }
  char *end = nullptr;
  const double parsed = std::strtod (val, &end);
  if (end == val || !std::isfinite (parsed))
    {
      return std::nullopt;
    }
  while (*end != '\0' && std::isspace (static_cast<unsigned char> (*end)))
    {
      ++end;
    }
  if (*end != '\0')
    {
      return std::nullopt;
    }
  return parsed;
}

} // namespace detail

inline bool
ModalityAgnosticEnabled ()
{
  return detail::ParseEnvBool ("CORTEXT_MODALITY_AGNOSTIC").value_or (false);
}

inline bool
LexicalChannelEnabled ()
{
  if (const auto disable = detail::ParseEnvBool ("CORTEXT_DISABLE_LEXICAL_SEEDS"))
    {
      return !*disable;
    }
  if (ModalityAgnosticEnabled ())
    {
      return false;
    }
  return true;
}

inline bool
CrossModalChannelEnabled ()
{
  if (const auto disable
      = detail::ParseEnvBool ("CORTEXT_DISABLE_CROSS_MODAL_SEEDS"))
    {
      return !*disable;
    }
  if (ModalityAgnosticEnabled ())
    {
      return false;
    }
  return true;
}

inline StandingMode
ActiveStandingMode ()
{
  if (const auto mode = detail::GetEnvLower ("CORTEXT_STANDING_MODE"))
    {
      if (*mode == "off" || *mode == "none" || *mode == "0"
          || *mode == "false")
        {
          return StandingMode::Off;
        }
      if (*mode == "embedding" || *mode == "emb" || *mode == "vector"
          || *mode == "agnostic")
        {
          return StandingMode::Embedding;
        }
      if (*mode == "text" || *mode == "legacy" || *mode == "regex")
        {
          return StandingMode::Text;
        }
    }
  return ModalityAgnosticEnabled () ? StandingMode::Embedding
                                    : StandingMode::Text;
}

inline const char *
StandingModeName (StandingMode mode)
{
  switch (mode)
    {
    case StandingMode::Off:
      return "off";
    case StandingMode::Embedding:
      return "embedding";
    case StandingMode::Text:
      return "text";
    }
  return "text";
}

/// Rank-1 unified anisotropy projection strength beta in [0.0, 1.0].
/// Reads CORTEXT_ANISOTROPY_BETA when set (0.0 disables); otherwise defaults
/// to 0.70 when CORTEXT_MODALITY_AGNOSTIC=1 and 0.0 when off.
inline double
AnisotropyProjectionBeta ()
{
  constexpr double kDefaultModalityAgnosticBeta = 0.70;
  if (const auto override_beta
      = detail::ParseEnvDouble ("CORTEXT_ANISOTROPY_BETA"))
    {
      return std::clamp (*override_beta, 0.0, 1.0);
    }
  return ModalityAgnosticEnabled () ? kDefaultModalityAgnosticBeta : 0.0;
}

/// Closed-form regularized ZCA whitening toggle on top of Rank-1 projection.
/// Reads CORTEXT_ZCA_ENABLED (0|1) when set; otherwise enabled by default when
/// CORTEXT_MODALITY_AGNOSTIC=1 and AnisotropyProjectionBeta() > 0.0, and
/// disabled when CORTEXT_MODALITY_AGNOSTIC is off so legacy AIST stays
/// bit-identical.
inline bool
ZcaWhiteningEnabled ()
{
  if (const auto enabled = detail::ParseEnvBool ("CORTEXT_ZCA_ENABLED"))
    {
      return *enabled;
    }
  return ModalityAgnosticEnabled () && AnisotropyProjectionBeta () > 0.0;
}

/// Base trace-scaled regularization floor eps0 for ZCA whitening
/// (eps_eff = tr(C) * (eps0 + c / N_total)). Defaults to 0.05.
inline double
ZcaEps0 ()
{
  constexpr double kDefaultEps0 = 0.05;
  if (const auto override_eps = detail::ParseEnvDouble ("CORTEXT_ZCA_EPS"))
    {
      return std::clamp (*override_eps, 1e-6, 100.0);
    }
  return kDefaultEps0;
}

/// Adaptive finite-sample shrinkage constant c for ZCA whitening
/// (eps_eff = tr(C) * (eps0 + c / N_total)). Defaults to 15.0.
inline double
ZcaAdaptC ()
{
  constexpr double kDefaultAdaptC = 15.0;
  if (const auto override_c = detail::ParseEnvDouble ("CORTEXT_ZCA_ADAPT_C"))
    {
      return std::clamp (*override_c, 0.0, 1e6);
    }
  return kDefaultAdaptC;
}

/// Fractional whitening exponent p in W = U diag((lambda + eps_eff)^(-p)) U^T.
/// Defaults to 0.50 (standard ZCA square-root whitening).
inline double
ZcaPower ()
{
  constexpr double kDefaultPower = 0.50;
  if (const auto override_p = detail::ParseEnvDouble ("CORTEXT_ZCA_POWER"))
    {
      return std::clamp (*override_p, 0.0, 2.0);
    }
  return kDefaultPower;
}

} // namespace cortext::operations::modality_agnostic_internal
