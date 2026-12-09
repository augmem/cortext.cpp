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
//
// When CORTEXT_MODALITY_AGNOSTIC is unset or 0:
//   - Legacy defaults hold (FTS5 enabled, cross-modal seeds enabled, standing
//     directives in `text` mode) so existing AIST behavior and tests are
//     unchanged, while each channel remains individually controllable via
//     CORTEXT_DISABLE_LEXICAL_SEEDS, CORTEXT_DISABLE_CROSS_MODAL_SEEDS, and
//     CORTEXT_STANDING_MODE.

#include <algorithm>
#include <cctype>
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

} // namespace cortext::operations::modality_agnostic_internal
