#pragma once

// Runtime numeric tuning overrides for Cortext's unified modality-agnostic
// retrieval geometry:
//   - Rank-1 store-wide anisotropy projection (P = I - beta * mu_hat * mu_hat^T)
//     defaults to beta = 0.70 (overridable via CORTEXT_ANISOTROPY_BETA in
//     [0.0, 1.0]; 0.0 disables).
//   - Closed-form regularized ZCA whitening on top of Rank-1 projection
//     defaults to enabled whenever beta > 0.0 (overridable via
//     CORTEXT_ZCA_ENABLED=0|1, CORTEXT_ZCA_EPS, CORTEXT_ZCA_ADAPT_C, and
//     CORTEXT_ZCA_POWER).

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>

namespace cortext::operations::modality_agnostic_internal
{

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
  throw std::invalid_argument (
      std::string ("Invalid boolean value for ") + name + ": '" + *val + "'");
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
      throw std::invalid_argument (
          std::string ("Invalid numeric value for ") + name + ": '" + val
          + "'");
    }
  while (*end != '\0' && std::isspace (static_cast<unsigned char> (*end)))
    {
      ++end;
    }
  if (*end != '\0')
    {
      throw std::invalid_argument (
          std::string ("Invalid numeric value for ") + name + ": '" + val
          + "'");
    }
  return parsed;
}

} // namespace detail

/// Rank-1 unified anisotropy projection strength beta in [0.0, 1.0].
/// Defaults unconditionally to 0.70; reads CORTEXT_ANISOTROPY_BETA when set
/// (0.0 disables).
inline double
AnisotropyProjectionBeta ()
{
  constexpr double kDefaultAnisotropyBeta = 0.70;
  if (const auto override_beta
      = detail::ParseEnvDouble ("CORTEXT_ANISOTROPY_BETA"))
    {
      return std::clamp (*override_beta, 0.0, 1.0);
    }
  return kDefaultAnisotropyBeta;
}

/// Closed-form regularized ZCA whitening toggle on top of Rank-1 projection.
/// Enabled by default whenever AnisotropyProjectionBeta() > 0.0; reads
/// CORTEXT_ZCA_ENABLED (0|1) when explicitly set.
inline bool
ZcaWhiteningEnabled ()
{
  if (const auto enabled = detail::ParseEnvBool ("CORTEXT_ZCA_ENABLED"))
    {
      return *enabled;
    }
  return AnisotropyProjectionBeta () > 0.0;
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
