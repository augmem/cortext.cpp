#include "cortext/models/embeddinggemma2_encoder.hpp"

#include "cortext/telemetry/telemetry.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(CORTEXT_ENABLE_EMBEDDINGGEMMA2)
#include "models/ggml_support.hpp"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wgcc-compat"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wsign-compare"
#pragma clang diagnostic ignored "-Wpedantic"
#endif
#include <llama.h>
#include <mtmd-helper.h>
#include <mtmd.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif

namespace cortext
{

namespace
{

constexpr int kDefaultNativeDim = 768;
#if defined(CORTEXT_ENABLE_EMBEDDINGGEMMA2)
constexpr int kMinContextTokens = 512;
constexpr int kMaxContextTokens = 8192;
constexpr int kAudioSamplesPerSecond = 16000;
constexpr int kAudioTokensPerSecond = 25;
#endif

std::string
ToLowerCopy (std::string value)
{
  for (char &ch : value)
    {
      ch = static_cast<char> (std::tolower (static_cast<unsigned char> (ch)));
    }
  return value;
}

std::optional<std::string>
ReadEnvString (const char *name)
{
  const char *value = std::getenv (name);
  if (value == nullptr || *value == '\0')
    {
      return std::nullopt;
    }
  return std::string (value);
}

std::optional<int>
ReadEnvInt (const char *name)
{
  auto value = ReadEnvString (name);
  if (!value)
    {
      return std::nullopt;
    }
  try
    {
      std::size_t consumed = 0;
      const int parsed = std::stoi (*value, &consumed);
      if (consumed != value->size ())
        {
          throw std::invalid_argument ("trailing characters");
        }
      return parsed;
    }
  catch (const std::exception &)
    {
      throw std::invalid_argument (
          std::string ("Invalid integer value for ") + name + ": '" + *value
          + "'");
    }
}

std::optional<bool>
ReadEnvBool (const char *name)
{
  auto value = ReadEnvString (name);
  if (!value)
    {
      return std::nullopt;
    }
  const std::string lower = ToLowerCopy (*value);
  if (lower == "1" || lower == "true" || lower == "yes" || lower == "on")
    {
      return true;
    }
  if (lower == "0" || lower == "false" || lower == "no" || lower == "off")
    {
      return false;
    }
  throw std::invalid_argument (
      std::string ("Invalid boolean value for ") + name + ": '" + *value + "'");
}

#if defined(CORTEXT_ENABLE_EMBEDDINGGEMMA2)
bool
IsSupportedMrlDim (int dim)
{
  return dim == 128 || dim == 256 || dim == 512 || dim == 768;
}
#endif

const char *
RoleAttributeValue (EncodeRole role)
{
  return role == EncodeRole::Query ? "query" : "document";
}

bool
FileExistsRegular (const std::filesystem::path &path)
{
  std::error_code ec;
  return !path.empty () && std::filesystem::exists (path, ec)
         && !std::filesystem::is_directory (path, ec);
}

std::optional<std::filesystem::path>
FindSiblingMmproj (const std::filesystem::path &model_path)
{
  if (model_path.empty ())
    {
      return std::nullopt;
    }
  const std::filesystem::path parent = model_path.parent_path ();
  if (parent.empty ())
    {
      return std::nullopt;
    }
  std::error_code ec;
  if (!std::filesystem::exists (parent, ec)
      || !std::filesystem::is_directory (parent, ec))
    {
      return std::nullopt;
    }

  // Prefer exact stem match mmproj-<model_filename> first.
  const std::filesystem::path exact
      = parent / ("mmproj-" + model_path.filename ().string ());
  if (FileExistsRegular (exact))
    {
      return exact;
    }

  std::vector<std::filesystem::path> candidates;
  for (const auto &entry : std::filesystem::directory_iterator (parent, ec))
    {
      if (ec)
        {
          break;
        }
      if (!entry.is_regular_file (ec))
        {
          continue;
        }
      const std::string fname = ToLowerCopy (entry.path ().filename ().string ());
      if (fname.rfind ("mmproj-", 0) == 0
          && fname.size () >= 5
          && fname.compare (fname.size () - 5, 5, ".gguf") == 0)
        {
          candidates.push_back (entry.path ());
        }
    }
  if (candidates.empty ())
    {
      return std::nullopt;
    }
  std::sort (candidates.begin (), candidates.end ());
  return candidates.front ();
}

#if defined(CORTEXT_ENABLE_EMBEDDINGGEMMA2)

void
SliceAndNormalize (const float *raw, int native_dim, int output_dim,
                   std::vector<float> &out)
{
  if (raw == nullptr || native_dim <= 0 || output_dim <= 0
      || output_dim > native_dim)
    {
      throw std::runtime_error (
          "EmbeddingGemma2Encoder: invalid raw embedding buffer or dimension");
    }
  out.resize (static_cast<std::size_t> (output_dim));
  double norm_sq = 0.0;
  for (int i = 0; i < output_dim; ++i)
    {
      const float v = raw[i];
      if (!std::isfinite (v))
        {
          throw std::runtime_error (
              "EmbeddingGemma2Encoder: model produced non-finite embedding");
        }
      out[static_cast<std::size_t> (i)] = v;
      norm_sq += static_cast<double> (v) * static_cast<double> (v);
    }
  const double norm = std::sqrt (norm_sq);
  if (norm > 1e-12 && std::isfinite (norm))
    {
      const float inv_norm = static_cast<float> (1.0 / norm);
      for (float &v : out)
        {
          v *= inv_norm;
        }
    }
}

void
ConvertToRgb (const std::uint8_t *data, int width, int height, int channels,
              std::vector<unsigned char> &rgb)
{
  if (data == nullptr || width <= 0 || height <= 0)
    {
      throw std::invalid_argument (
          "EmbeddingGemma2Encoder::EncodeImage: invalid image pointer or "
          "dimensions");
    }
  if (channels != 1 && channels != 3 && channels != 4)
    {
      throw std::invalid_argument (
          "EmbeddingGemma2Encoder::EncodeImage: channels must be 1, 3, or 4");
    }
  const std::size_t pixels
      = static_cast<std::size_t> (width) * static_cast<std::size_t> (height);
  rgb.resize (pixels * 3);
  if (channels == 3)
    {
      std::memcpy (rgb.data (), data, pixels * 3);
      return;
    }
  if (channels == 4)
    {
      for (std::size_t i = 0; i < pixels; ++i)
        {
          rgb[i * 3 + 0] = data[i * 4 + 0];
          rgb[i * 3 + 1] = data[i * 4 + 1];
          rgb[i * 3 + 2] = data[i * 4 + 2];
        }
      return;
    }
  // channels == 1 (grayscale)
  for (std::size_t i = 0; i < pixels; ++i)
    {
      const unsigned char v = data[i];
      rgb[i * 3 + 0] = v;
      rgb[i * 3 + 1] = v;
      rgb[i * 3 + 2] = v;
    }
}

struct LlamaLogState
{
  ggml_log_level threshold = GGML_LOG_LEVEL_ERROR;
  std::atomic<bool> emit_continuation{ false };
};

void
CortextLlamaLogCallback (ggml_log_level level, const char *text,
                         void *user_data)
{
  auto *state = static_cast<LlamaLogState *> (user_data);
  if (state == nullptr || text == nullptr)
    {
      return;
    }
  if (level == GGML_LOG_LEVEL_CONT)
    {
      if (state->emit_continuation.load ())
        {
          std::fputs (text, stderr);
          std::fflush (stderr);
        }
      return;
    }
  const bool emit = state->threshold != GGML_LOG_LEVEL_NONE
                    && level >= state->threshold;
  state->emit_continuation.store (emit);
  if (emit)
    {
      std::fputs (text, stderr);
      std::fflush (stderr);
    }
}

void
InitializeLlamaRuntimeOnce ()
{
  static std::once_flag once;
  static LlamaLogState log_state;
  std::call_once (once, [] () {
    log_state.threshold = internal::ResolveGgmlLogLevel ();
    llama_log_set (CortextLlamaLogCallback, &log_state);
    mtmd_helper_log_set (CortextLlamaLogCallback, &log_state);
    internal::LoadGgmlBackendsOnce ();
    llama_backend_init ();
  });
}

int
ResolveThreadCount (int requested)
{
  if (requested > 0)
    {
      return requested;
    }
  const unsigned int hw = std::thread::hardware_concurrency ();
  if (hw == 0)
    {
      return 4;
    }
  return static_cast<int> (std::min<unsigned int> (hw, 8u));
}

int
NextContextBucket (int needed_tokens)
{
  int bucket = kMinContextTokens;
  while (bucket < needed_tokens && bucket < kMaxContextTokens)
    {
      bucket *= 2;
    }
  return std::min (bucket, kMaxContextTokens);
}

#endif // CORTEXT_ENABLE_EMBEDDINGGEMMA2

} // namespace

EmbeddingGemma2PromptMode
ParseEmbeddingGemma2PromptMode (const std::string &mode)
{
  const std::string lower = ToLowerCopy (mode);
  if (lower.empty () || lower == "asymmetric" || lower == "default")
    {
      return EmbeddingGemma2PromptMode::Asymmetric;
    }
  if (lower == "doc" || lower == "document" || lower == "doc_only")
    {
      return EmbeddingGemma2PromptMode::DocumentOnly;
    }
  if (lower == "raw" || lower == "none")
    {
      return EmbeddingGemma2PromptMode::Raw;
    }
  throw std::invalid_argument (
      "Invalid EmbeddingGemma-2 prompt mode: '" + mode
      + "' (expected asymmetric, doc, or raw)");
}

std::string
FormatEmbeddingGemma2TextPrompt (const std::string &text, EncodeRole role,
                                 EmbeddingGemma2PromptMode mode)
{
  switch (mode)
    {
    case EmbeddingGemma2PromptMode::Asymmetric:
      if (role == EncodeRole::Query)
        {
          return "task: search result | query: " + text;
        }
      return "title: none | text: " + text;
    case EmbeddingGemma2PromptMode::DocumentOnly:
      return "title: none | text: " + text;
    case EmbeddingGemma2PromptMode::Raw:
      return text;
    }
  return "title: none | text: " + text;
}

std::optional<std::filesystem::path>
ResolveEmbeddingGemma2ModelPath (
    const std::vector<std::filesystem::path> &search_roots)
{
  if (auto env_path = ReadEnvString ("CORTEXT_GEMMA2_MODEL_PATH"))
    {
      std::filesystem::path p (*env_path);
      if (FileExistsRegular (p))
        {
          return p;
        }
      throw std::runtime_error (
          "CORTEXT_GEMMA2_MODEL_PATH points to a missing file: "
          + p.string ());
    }

  static const std::vector<std::string> kCandidateNames = {
    "embeddinggemma-2-Q8_0.gguf",
    "embeddinggemma-2-BF16.gguf",
    "embeddinggemma-2-F16.gguf",
    "embeddinggemma-2.gguf",
  };
  std::vector<std::filesystem::path> roots = search_roots;
  if (roots.empty ())
    {
      roots = {
        "models/embeddinggemma-2",
        "models",
        "../models/embeddinggemma-2",
        "../models",
        "../../models/embeddinggemma-2",
        "../../models",
      };
    }

  for (const auto &root : roots)
    {
      for (const auto &name : kCandidateNames)
        {
          const std::filesystem::path candidate = root / name;
          if (FileExistsRegular (candidate))
            {
              return candidate;
            }
        }
    }
  return std::nullopt;
}

std::optional<std::filesystem::path>
ResolveEmbeddingGemma2MmprojPath (const std::filesystem::path &model_path)
{
  if (auto env_path = ReadEnvString ("CORTEXT_GEMMA2_MMPROJ_PATH"))
    {
      std::filesystem::path p (*env_path);
      if (FileExistsRegular (p))
        {
          return p;
        }
      throw std::runtime_error (
          "CORTEXT_GEMMA2_MMPROJ_PATH points to a missing file: "
          + p.string ());
    }
  return FindSiblingMmproj (model_path);
}

EmbeddingGemma2Config
EmbeddingGemma2Config::FromEnvironment ()
{
  EmbeddingGemma2Config cfg;
  if (auto model = ResolveEmbeddingGemma2ModelPath ())
    {
      cfg.model_path = model->string ();
    }
  if (auto mmproj = ResolveEmbeddingGemma2MmprojPath (cfg.model_path))
    {
      cfg.mmproj_path = mmproj->string ();
    }
  if (auto dim = ReadEnvInt ("CORTEXT_EMBEDDING_DIM"))
    {
      cfg.output_dim = *dim;
    }
  if (auto ngl = ReadEnvInt ("CORTEXT_GEMMA2_GPU_LAYERS"))
    {
      cfg.n_gpu_layers = *ngl;
    }
  if (auto threads = ReadEnvInt ("CORTEXT_GEMMA2_THREADS"))
    {
      cfg.n_threads = *threads;
    }
  if (auto n_ctx = ReadEnvInt ("CORTEXT_GEMMA2_CTX"))
    {
      cfg.n_ctx = *n_ctx;
    }
  if (auto img_max = ReadEnvInt ("CORTEXT_GEMMA2_IMAGE_MAX_TOKENS"))
    {
      cfg.image_max_tokens = *img_max;
    }
  if (auto lazy = ReadEnvBool ("CORTEXT_GEMMA2_LAZY_MMPROJ"))
    {
      cfg.lazy_mmproj = *lazy;
    }
  if (auto mode = ReadEnvString ("CORTEXT_GEMMA2_PROMPT_MODE"))
    {
      cfg.prompt_mode = ParseEmbeddingGemma2PromptMode (*mode);
    }
  return cfg;
}

bool
EmbeddingGemma2Encoder::IsRuntimeCompiled ()
{
#if defined(CORTEXT_ENABLE_EMBEDDINGGEMMA2)
  return true;
#else
  return false;
#endif
}

struct EmbeddingGemma2Encoder::Impl
{
  EmbeddingGemma2Config config;
  int native_dim = kDefaultNativeDim;

#if defined(CORTEXT_ENABLE_EMBEDDINGGEMMA2)
  mutable std::mutex mutex;
  llama_model *model = nullptr;
  const llama_vocab *vocab = nullptr;
  llama_context *lctx = nullptr;
  mtmd_context *mctx = nullptr;
  int current_n_ctx = 0;
  int current_n_batch = 0;
  int threads = 4;

  explicit Impl (EmbeddingGemma2Config cfg) : config (std::move (cfg))
  {
    if (!IsSupportedMrlDim (config.output_dim))
      {
        throw std::invalid_argument (
            "EmbeddingGemma2Encoder: output_dim must be one of 128, 256, 512, "
            "768 (got "
            + std::to_string (config.output_dim) + ")");
      }
    if (config.model_path.empty ())
      {
        if (auto resolved = ResolveEmbeddingGemma2ModelPath ())
          {
            config.model_path = resolved->string ();
          }
      }
    if (!FileExistsRegular (config.model_path))
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: model file not found: '"
            + config.model_path
            + "'. Set CORTEXT_GEMMA2_MODEL_PATH to embeddinggemma-2 GGUF.");
      }
    if (config.mmproj_path.empty ())
      {
        if (auto resolved = ResolveEmbeddingGemma2MmprojPath (config.model_path))
          {
            config.mmproj_path = resolved->string ();
          }
      }
    if (config.n_ctx <= 0)
      {
        config.n_ctx = kMinContextTokens;
      }
    config.n_ctx = std::clamp (config.n_ctx, kMinContextTokens, kMaxContextTokens);
    threads = ResolveThreadCount (config.n_threads);

    InitializeLlamaRuntimeOnce ();

    llama_model_params mparams = llama_model_default_params ();
    mparams.n_gpu_layers = config.n_gpu_layers;
    model = llama_model_load_from_file (config.model_path.c_str (), mparams);
    if (model == nullptr)
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: failed to load llama model from '"
            + config.model_path + "'");
      }

    vocab = llama_model_get_vocab (model);
    native_dim = llama_model_n_embd_out (model);
    if (native_dim <= 0)
      {
        native_dim = llama_model_n_embd (model);
      }
    if (config.output_dim > native_dim)
      {
        llama_model_free (model);
        model = nullptr;
        throw std::invalid_argument (
            "EmbeddingGemma2Encoder: requested output_dim ("
            + std::to_string (config.output_dim)
            + ") exceeds model native dimension ("
            + std::to_string (native_dim) + ")");
      }

    try
      {
        CreateContextLocked (config.n_ctx);
        if (!config.lazy_mmproj && !config.mmproj_path.empty ())
          {
            EnsureMmprojLoadedLocked ();
          }
      }
    catch (...)
      {
        Cleanup ();
        throw;
      }

    telemetry::LogInfo (
        "cortext.encoder.gemma2.initialized",
        { telemetry::Attribute::String ("cortext.encoder.backend", "gemma2"),
          telemetry::Attribute::Int64 ("cortext.encoder.dim",
                                       config.output_dim),
          telemetry::Attribute::Int64 ("cortext.encoder.native_dim",
                                       native_dim),
          telemetry::Attribute::Int64 ("cortext.encoder.n_ctx", current_n_ctx),
          telemetry::Attribute::Bool ("cortext.encoder.mmproj_loaded",
                                      mctx != nullptr) });
  }

  ~Impl ()
  {
    Cleanup ();
  }

  void
  Cleanup () noexcept
  {
    if (mctx != nullptr)
      {
        mtmd_free (mctx);
        mctx = nullptr;
      }
    if (lctx != nullptr)
      {
        llama_free (lctx);
        lctx = nullptr;
      }
    if (model != nullptr)
      {
        llama_model_free (model);
        model = nullptr;
      }
  }

  void
  CreateContextLocked (int target_n_ctx, bool force_full_batch = false)
  {
    const int ctx_size
        = std::clamp (target_n_ctx, kMinContextTokens, kMaxContextTokens);
    const int batch_size
        = (!force_full_batch && config.n_batch > 0)
              ? std::clamp (config.n_batch, 64, ctx_size)
              : ctx_size;
    const int ubatch_size
        = (!force_full_batch && config.n_ubatch > 0)
              ? std::clamp (config.n_ubatch, 64, batch_size)
              : batch_size;

    llama_context_params cparams = llama_context_default_params ();
    cparams.n_ctx = static_cast<uint32_t> (ctx_size);
    cparams.n_batch = static_cast<uint32_t> (batch_size);
    cparams.n_ubatch = static_cast<uint32_t> (ubatch_size);
    cparams.n_seq_max = 1;
    cparams.embeddings = true;
    cparams.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;
    cparams.attention_type = LLAMA_ATTENTION_TYPE_UNSPECIFIED;
    cparams.n_threads = threads;
    cparams.n_threads_batch = threads;
    cparams.no_perf = true;

    llama_context *next_ctx = llama_init_from_model (model, cparams);
    if (next_ctx == nullptr)
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: llama_init_from_model failed for n_ctx="
            + std::to_string (ctx_size));
      }
    if (lctx != nullptr)
      {
        llama_free (lctx);
      }
    lctx = next_ctx;
    current_n_ctx = ctx_size;
    current_n_batch = batch_size;
  }

  void
  ExpandContextLocked (int needed_tokens)
  {
    const int target = NextContextBucket (needed_tokens);
    if (target <= current_n_ctx)
      {
        return;
      }
    const int prev = current_n_ctx;
    CreateContextLocked (target, /*force_full_batch=*/true);
    telemetry::AddCounter ("cortext.encoder.gemma2.ctx_expansions_total", 1);
    telemetry::LogInfo (
        "cortext.encoder.gemma2.ctx_expanded",
        { telemetry::Attribute::String ("cortext.encoder.backend", "gemma2"),
          telemetry::Attribute::Int64 ("cortext.encoder.prev_n_ctx", prev),
          telemetry::Attribute::Int64 ("cortext.encoder.n_ctx",
                                       current_n_ctx) });
  }

  void
  EnsureMmprojLoadedLocked ()
  {
    if (mctx != nullptr)
      {
        return;
      }
    if (config.mmproj_path.empty () || !FileExistsRegular (config.mmproj_path))
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: mmproj file not found ('"
            + config.mmproj_path
            + "'). Set CORTEXT_GEMMA2_MMPROJ_PATH or place mmproj-*.gguf "
              "beside the model file.");
      }

    mtmd_context_params mparams = mtmd_context_params_default ();
    mparams.use_gpu = (config.n_gpu_layers != 0);
    mparams.print_timings = false;
    mparams.n_threads = threads;
    mparams.warmup = false;
    if (config.image_max_tokens > 0)
      {
        mparams.image_max_tokens = config.image_max_tokens;
        if (config.image_min_tokens > 0)
          {
            mparams.image_min_tokens
                = std::min (config.image_min_tokens, config.image_max_tokens);
          }
        else if (mparams.image_min_tokens > config.image_max_tokens)
          {
            mparams.image_min_tokens = config.image_max_tokens;
          }
      }
    else if (config.image_min_tokens > 0)
      {
        mparams.image_min_tokens = config.image_min_tokens;
      }

    mctx = mtmd_init_from_file (config.mmproj_path.c_str (), model, mparams);
    if (mctx == nullptr)
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: failed to load mmproj from '"
            + config.mmproj_path + "'");
      }

    telemetry::LogInfo (
        "cortext.encoder.gemma2.mmproj_loaded",
        { telemetry::Attribute::String ("cortext.encoder.backend", "gemma2"),
          telemetry::Attribute::Bool ("cortext.encoder.supports_vision",
                                      mtmd_support_vision (mctx)),
          telemetry::Attribute::Bool ("cortext.encoder.supports_audio",
                                      mtmd_support_audio (mctx)),
          telemetry::Attribute::Int64 ("cortext.encoder.image_max_tokens",
                                       config.image_max_tokens) });
  }

  void
  ExtractPooledEmbeddingLocked (std::vector<float> &out_embedding)
  {
    const enum llama_pooling_type pooling = llama_pooling_type (lctx);
    const float *raw = nullptr;
    if (pooling == LLAMA_POOLING_TYPE_NONE)
      {
        raw = llama_get_embeddings_ith (lctx, -1);
      }
    else
      {
        raw = llama_get_embeddings_seq (lctx, 0);
      }
    if (raw == nullptr)
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: llama returned null embedding pointer");
      }
    SliceAndNormalize (raw, native_dim, config.output_dim, out_embedding);
  }

  void
  EncodeTextLocked (const std::string &text, EncodeRole role,
                    std::vector<float> &out_embedding)
  {
    const std::string prompt
        = FormatEmbeddingGemma2TextPrompt (text, role, config.prompt_mode);

    const int32_t probe = llama_tokenize (
        vocab, prompt.c_str (), static_cast<int32_t> (prompt.size ()), nullptr,
        0, /*add_special=*/true, /*parse_special=*/false);
    int32_t needed = probe < 0 ? -probe : probe;
    std::vector<llama_token> tokens;
    if (needed > 0)
      {
        tokens.resize (static_cast<std::size_t> (needed));
        const int32_t actual = llama_tokenize (
            vocab, prompt.c_str (), static_cast<int32_t> (prompt.size ()),
            tokens.data (), needed, /*add_special=*/true,
            /*parse_special=*/false);
        if (actual < 0)
          {
            throw std::runtime_error (
                "EmbeddingGemma2Encoder: llama_tokenize failed");
          }
        tokens.resize (static_cast<std::size_t> (actual));
      }

    if (tokens.empty ())
      {
        const llama_token bos = llama_vocab_bos (vocab);
        if (bos != LLAMA_TOKEN_NULL)
          {
            tokens.push_back (bos);
          }
        const llama_token eos = llama_vocab_eos (vocab);
        if (eos != LLAMA_TOKEN_NULL && llama_vocab_get_add_eos (vocab))
          {
            tokens.push_back (eos);
          }
      }

    // Auto-expand context in power-of-2 buckets up to kMaxContextTokens so
    // short inputs keep minimal Metal/CPU compute buffers while long inputs
    // still run in a single bidirectional batch matching llama-server.
    if (static_cast<int> (tokens.size ()) > current_n_ctx
        && current_n_ctx < kMaxContextTokens)
      {
        const int needed = std::min (static_cast<int> (tokens.size ()),
                                     kMaxContextTokens);
        ExpandContextLocked (needed);
      }

    // Safely truncate over-length text to current_n_ctx, preserving trailing EOS.
    if (static_cast<int> (tokens.size ()) > current_n_ctx)
      {
        const llama_token eos = llama_vocab_eos (vocab);
        const bool had_eos = llama_vocab_get_add_eos (vocab)
                             && eos != LLAMA_TOKEN_NULL
                             && tokens.back () == eos;
        tokens.resize (static_cast<std::size_t> (current_n_ctx));
        if (had_eos && !tokens.empty ())
          {
            tokens.back () = eos;
          }
      }

    const int32_t n_tokens = static_cast<int32_t> (tokens.size ());
    llama_memory_clear (llama_get_memory (lctx), true);

    struct BatchExtDeleter
    {
      void
      operator() (llama_batch_ext *b) const noexcept
      {
        if (b != nullptr)
          {
            llama_batch_ext_free (b);
          }
      }
    };
    std::unique_ptr<llama_batch_ext, BatchExtDeleter> batch (
        llama_batch_ext_init (lctx));
    if (!batch)
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: llama_batch_ext_init failed");
      }

    for (int32_t i = 0; i < n_tokens; ++i)
      {
        const int32_t idx = llama_batch_ext_add_token (
            batch.get (), 0, tokens[static_cast<std::size_t> (i)]);
        if (idx < 0)
          {
            throw std::runtime_error (
                "EmbeddingGemma2Encoder: llama_batch_ext_add_token failed ("
                + std::to_string (idx) + ")");
          }
        const llama_pos pos = i;
        llama_batch_ext_set_pos (batch.get (), idx, &pos);
        llama_batch_ext_set_output_embd (batch.get (), idx, true);
      }

    const enum llama_process_type ptype
        = (llama_model_has_encoder (model) && !llama_model_has_decoder (model))
              ? LLAMA_PROCESS_TYPE_ENCODE
              : LLAMA_PROCESS_TYPE_DECODE;
    const int32_t rc = llama_process (lctx, ptype, batch.get ());
    if (rc != 0)
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: llama_process failed with rc="
            + std::to_string (rc));
      }

    ExtractPooledEmbeddingLocked (out_embedding);
  }

  void
  EncodeChunksLocked (const std::string &prompt_with_markers,
                      std::vector<const mtmd_bitmap *> &bitmaps,
                      std::vector<float> &out_embedding)
  {
    EnsureMmprojLoadedLocked ();

    mtmd::input_chunks chunks (mtmd_input_chunks_init ());
    if (!chunks.ptr)
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: mtmd_input_chunks_init failed");
      }

    mtmd_input_text input_text{};
    input_text.text = prompt_with_markers.c_str ();
    input_text.text_len = prompt_with_markers.size ();
    input_text.add_special = true;
    input_text.parse_special = true;

    const int32_t tok_rc = mtmd_tokenize (
        mctx, chunks.ptr.get (), &input_text, bitmaps.data (), bitmaps.size ());
    if (tok_rc != 0)
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: mtmd_tokenize failed with rc="
            + std::to_string (tok_rc));
      }

    const std::size_t total_tokens = mtmd_helper_get_n_tokens (chunks.ptr.get ());
    if (total_tokens == 0)
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: mtmd_tokenize produced 0 tokens");
      }
    if (total_tokens > static_cast<std::size_t> (kMaxContextTokens))
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: multimodal input requires "
            + std::to_string (total_tokens)
            + " tokens, exceeding max context "
            + std::to_string (kMaxContextTokens));
      }
    if (static_cast<int> (total_tokens) > current_n_ctx)
      {
        ExpandContextLocked (static_cast<int> (total_tokens));
      }

    // Build ONE unified llama_batch_ext combining text tokens and encoded
    // media embeddings so non-causal bidirectional attention and mean pooling
    // operate over the entire sequence in a single forward pass (matching
    // llama-server's add_mtmd_chunk behavior).
    const int32_t n_embd_inp = llama_model_n_embd_inp (model);
    if (n_embd_inp <= 0)
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: invalid llama_model_n_embd_inp");
      }
    const bool is_mrope = mtmd_decode_use_mrope (mctx);

    struct BatchExtDeleter
    {
      void
      operator() (llama_batch_ext *b) const noexcept
      {
        if (b != nullptr)
          {
            llama_batch_ext_free (b);
          }
      }
    };
    std::unique_ptr<llama_batch_ext, BatchExtDeleter> batch (
        llama_batch_ext_init (lctx));
    if (!batch)
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: llama_batch_ext_init failed");
      }

    // Retain per-chunk encoded media buffers until llama_process completes so
    // multiple media chunks in an interleaved sequence do not overwrite each
    // other's mtmd output buffer.
    std::vector<std::vector<float>> owned_media_embds;
    const std::size_t n_chunks = mtmd_input_chunks_size (chunks.ptr.get ());
    owned_media_embds.reserve (n_chunks);

    llama_pos cur_pos = 0;
    for (std::size_t c = 0; c < n_chunks; ++c)
      {
        const mtmd_input_chunk *chunk
            = mtmd_input_chunks_get (chunks.ptr.get (), c);
        const enum mtmd_input_chunk_type ctype
            = mtmd_input_chunk_get_type (chunk);
        if (ctype == MTMD_INPUT_CHUNK_TYPE_TEXT)
          {
            std::size_t n_text_tokens = 0;
            const llama_token *toks
                = mtmd_input_chunk_get_tokens_text (chunk, &n_text_tokens);
            for (std::size_t i = 0; i < n_text_tokens; ++i)
              {
                const int32_t idx
                    = llama_batch_ext_add_token (batch.get (), 0, toks[i]);
                if (idx < 0)
                  {
                    throw std::runtime_error (
                        "EmbeddingGemma2Encoder: llama_batch_ext_add_token "
                        "failed ("
                        + std::to_string (idx) + ")");
                  }
                const llama_pos p = cur_pos++;
                llama_batch_ext_set_pos (batch.get (), idx, &p);
                llama_batch_ext_set_output_embd (batch.get (), idx, true);
              }
          }
        else if (ctype == MTMD_INPUT_CHUNK_TYPE_IMAGE
                 || ctype == MTMD_INPUT_CHUNK_TYPE_AUDIO)
          {
            const int32_t enc_rc = mtmd_encode_chunk (mctx, chunk);
            if (enc_rc != 0)
              {
                throw std::runtime_error (
                    "EmbeddingGemma2Encoder: mtmd_encode_chunk failed with rc="
                    + std::to_string (enc_rc));
              }
            const float *embd_ptr = mtmd_get_output_embd (mctx);
            const std::size_t n_media_tokens
                = mtmd_input_chunk_get_n_tokens (chunk);
            if (embd_ptr == nullptr || n_media_tokens == 0)
              {
                throw std::runtime_error (
                    "EmbeddingGemma2Encoder: empty mtmd_get_output_embd");
              }

            const std::size_t floats_count
                = n_media_tokens * static_cast<std::size_t> (n_embd_inp);
            owned_media_embds.emplace_back (embd_ptr, embd_ptr + floats_count);
            const float *stored_embd = owned_media_embds.back ().data ();
            const mtmd_image_tokens *img_tokens
                = mtmd_input_chunk_get_tokens_image (chunk);
            const llama_pos pos_0 = cur_pos;

            for (std::size_t i = 0; i < n_media_tokens; ++i)
              {
                llama_embd row{};
                row.data = stored_embd
                           + i * static_cast<std::size_t> (n_embd_inp);
                row.n_rows = 1;
                row.n_embd = static_cast<std::size_t> (n_embd_inp);

                const int32_t idx
                    = llama_batch_ext_add_embd (batch.get (), 0, row);
                if (idx < 0)
                  {
                    throw std::runtime_error (
                        "EmbeddingGemma2Encoder: llama_batch_ext_add_embd "
                        "failed ("
                        + std::to_string (idx) + ")");
                  }
                if (is_mrope && img_tokens != nullptr)
                  {
                    const mtmd_decoder_pos rel
                        = mtmd_image_tokens_get_decoder_pos (img_tokens, pos_0,
                                                             i);
                    const llama_pos pos4[4]
                        = { static_cast<llama_pos> (rel.t),
                            static_cast<llama_pos> (rel.y),
                            static_cast<llama_pos> (rel.x),
                            static_cast<llama_pos> (rel.z) };
                    llama_batch_ext_set_pos (batch.get (), idx, pos4);
                  }
                else
                  {
                    const llama_pos p = pos_0 + static_cast<llama_pos> (i);
                    llama_batch_ext_set_pos (batch.get (), idx, &p);
                  }
                llama_batch_ext_set_output_embd (batch.get (), idx, true);
              }
            cur_pos += mtmd_input_chunk_get_n_pos (chunk);
          }
        else
          {
            throw std::runtime_error (
                "EmbeddingGemma2Encoder: unsupported mtmd chunk type");
          }
      }

    llama_memory_clear (llama_get_memory (lctx), true);
    const int32_t proc_rc
        = llama_process (lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get ());
    if (proc_rc != 0)
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: llama_process (multimodal) failed with rc="
            + std::to_string (proc_rc));
      }

    ExtractPooledEmbeddingLocked (out_embedding);
  }

  void
  EncodeImageLocked (const std::uint8_t *data, int width, int height,
                     int channels, std::vector<float> &out_embedding)
  {
    EnsureMmprojLoadedLocked ();
    if (!mtmd_support_vision (mctx))
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: loaded mmproj does not support vision");
      }
    std::vector<unsigned char> rgb;
    ConvertToRgb (data, width, height, channels, rgb);

    mtmd::bitmap_ptr bmp (mtmd_bitmap_init (static_cast<uint32_t> (width),
                                            static_cast<uint32_t> (height),
                                            rgb.data ()));
    if (!bmp)
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: mtmd_bitmap_init failed");
      }
    // Official EmbeddingGemma-2 contract: NO text prefix on media inputs.
    const std::string marker = mtmd_default_marker ();
    std::vector<const mtmd_bitmap *> bitmaps = { bmp.get () };
    EncodeChunksLocked (marker, bitmaps, out_embedding);
  }

  void
  EncodeAudioLocked (const float *pcm, std::size_t num_samples,
                     std::vector<float> &out_embedding)
  {
    if (pcm == nullptr || num_samples == 0)
      {
        throw std::invalid_argument (
            "EmbeddingGemma2Encoder::EncodeAudio: pcm must be non-null and "
            "num_samples > 0");
      }
    EnsureMmprojLoadedLocked ();
    if (!mtmd_support_audio (mctx))
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: loaded mmproj does not support audio");
      }

    // Clamp overly long audio safely to the 8K token budget (~320 seconds at 16 kHz).
    const int sample_rate = mtmd_get_audio_sample_rate (mctx);
    const std::size_t effective_rate
        = sample_rate > 0 ? static_cast<std::size_t> (sample_rate)
                          : static_cast<std::size_t> (kAudioSamplesPerSecond);
    const std::size_t max_audio_tokens
        = static_cast<std::size_t> (std::max (1, kMaxContextTokens - 64));
    const std::size_t max_samples
        = (max_audio_tokens / static_cast<std::size_t> (kAudioTokensPerSecond))
          * effective_rate;
    const std::size_t clamped_samples = std::min (num_samples, max_samples);

    mtmd::bitmap_ptr bmp (mtmd_bitmap_init_from_audio (clamped_samples, pcm));
    if (!bmp)
      {
        throw std::runtime_error (
            "EmbeddingGemma2Encoder: mtmd_bitmap_init_from_audio failed");
      }
    // Official EmbeddingGemma-2 contract: NO text prefix on media inputs.
    const std::string marker = mtmd_default_marker ();
    std::vector<const mtmd_bitmap *> bitmaps = { bmp.get () };
    EncodeChunksLocked (marker, bitmaps, out_embedding);
  }

  void
  EncodePartsLocked (const std::vector<ModalityPart> &parts, EncodeRole role,
                     std::vector<float> &out_embedding)
  {
    if (parts.empty ())
      {
        throw std::invalid_argument (
            "EmbeddingGemma2Encoder::EncodeParts: parts must not be empty");
      }

    bool has_media = false;
    for (const auto &part : parts)
      {
        if (part.kind != ModalityPart::Kind::Text)
          {
            has_media = true;
            break;
          }
      }

    if (!has_media)
      {
        std::string combined;
        for (const auto &part : parts)
          {
            combined += part.text;
          }
        EncodeTextLocked (combined, role, out_embedding);
        return;
      }

    EnsureMmprojLoadedLocked ();
    const std::string marker = mtmd_default_marker ();
    std::string prompt;
    std::vector<mtmd::bitmap_ptr> owned_bitmaps;
    std::vector<const mtmd_bitmap *> bitmap_ptrs;

    for (const auto &part : parts)
      {
        switch (part.kind)
          {
          case ModalityPart::Kind::Text:
            prompt += part.text;
            break;
          case ModalityPart::Kind::Image:
            {
              if (!mtmd_support_vision (mctx))
                {
                  throw std::runtime_error (
                      "EmbeddingGemma2Encoder: mmproj does not support vision");
                }
              std::vector<unsigned char> rgb;
              ConvertToRgb (part.image_data, part.width, part.height,
                            part.channels, rgb);
              mtmd::bitmap_ptr bmp (mtmd_bitmap_init (
                  static_cast<uint32_t> (part.width),
                  static_cast<uint32_t> (part.height), rgb.data ()));
              if (!bmp)
                {
                  throw std::runtime_error (
                      "EmbeddingGemma2Encoder: mtmd_bitmap_init failed");
                }
              bitmap_ptrs.push_back (bmp.get ());
              owned_bitmaps.push_back (std::move (bmp));
              prompt += marker;
              break;
            }
          case ModalityPart::Kind::Audio:
            {
              if (part.audio_pcm == nullptr || part.audio_samples == 0)
                {
                  throw std::invalid_argument (
                      "EmbeddingGemma2Encoder::EncodeParts: invalid audio part");
                }
              if (!mtmd_support_audio (mctx))
                {
                  throw std::runtime_error (
                      "EmbeddingGemma2Encoder: mmproj does not support audio");
                }
              mtmd::bitmap_ptr bmp (mtmd_bitmap_init_from_audio (
                  part.audio_samples, part.audio_pcm));
              if (!bmp)
                {
                  throw std::runtime_error (
                      "EmbeddingGemma2Encoder: mtmd_bitmap_init_from_audio "
                      "failed");
                }
              bitmap_ptrs.push_back (bmp.get ());
              owned_bitmaps.push_back (std::move (bmp));
              prompt += marker;
              break;
            }
          }
      }

    EncodeChunksLocked (prompt, bitmap_ptrs, out_embedding);
  }
#else
  explicit Impl (EmbeddingGemma2Config cfg) : config (std::move (cfg))
  {
    throw std::runtime_error (
        "EmbeddingGemma2Encoder requires building Cortext with "
        "-DCORTEXT_ENABLE_EMBEDDINGGEMMA2=ON");
  }
#endif
};

EmbeddingGemma2Encoder::EmbeddingGemma2Encoder (EmbeddingGemma2Config config)
    : impl_ (std::make_unique<Impl> (std::move (config)))
{
}

EmbeddingGemma2Encoder::~EmbeddingGemma2Encoder () = default;

const EmbeddingGemma2Config &
EmbeddingGemma2Encoder::Config () const
{
  return impl_->config;
}

int
EmbeddingGemma2Encoder::EmbeddingDim () const
{
  return impl_->config.output_dim;
}

std::string_view
EmbeddingGemma2Encoder::BackendName () const
{
  return "EmbeddingGemma-2";
}

int
EmbeddingGemma2Encoder::NativeEmbeddingDim () const
{
  return impl_->native_dim;
}

int
EmbeddingGemma2Encoder::CurrentContextTokens () const
{
#if defined(CORTEXT_ENABLE_EMBEDDINGGEMMA2)
  std::lock_guard<std::mutex> lock (impl_->mutex);
  return impl_->current_n_ctx;
#else
  return 0;
#endif
}

bool
EmbeddingGemma2Encoder::IsMmprojLoaded () const
{
#if defined(CORTEXT_ENABLE_EMBEDDINGGEMMA2)
  std::lock_guard<std::mutex> lock (impl_->mutex);
  return impl_->mctx != nullptr;
#else
  return false;
#endif
}

void
EmbeddingGemma2Encoder::EncodeText (const std::string &text,
                                    std::vector<float> &out_embedding)
{
  EncodeText (text, out_embedding, EncodeRole::Document);
}

void
EmbeddingGemma2Encoder::EncodeText (const std::string &text,
                                    std::vector<float> &out_embedding,
                                    EncodeRole role)
{
  telemetry::ScopedSpan span (
      "cortext.encoder.encode",
      { telemetry::Attribute::String ("cortext.encoder.backend", "gemma2"),
        telemetry::Attribute::String ("cortext.encoder.modality", "text"),
        telemetry::Attribute::String ("cortext.encoder.role",
                                      RoleAttributeValue (role)),
        telemetry::Attribute::Int64 ("cortext.encoder.dim",
                                     impl_->config.output_dim) });
#if defined(CORTEXT_ENABLE_EMBEDDINGGEMMA2)
  std::lock_guard<std::mutex> lock (impl_->mutex);
  impl_->EncodeTextLocked (text, role, out_embedding);
  span.SetStatusOk ();
#else
  (void)text;
  (void)out_embedding;
  span.SetStatusError ("EmbeddingGemma-2 runtime disabled");
  throw std::runtime_error (
      "EmbeddingGemma2Encoder requires -DCORTEXT_ENABLE_EMBEDDINGGEMMA2=ON");
#endif
}

void
EmbeddingGemma2Encoder::EncodeAudio (const float *pcm, std::size_t num_samples,
                                     std::vector<float> &out_embedding)
{
  EncodeAudio (pcm, num_samples, out_embedding, EncodeRole::Document);
}

void
EmbeddingGemma2Encoder::EncodeAudio (const float *pcm, std::size_t num_samples,
                                     std::vector<float> &out_embedding,
                                     EncodeRole role)
{
  telemetry::ScopedSpan span (
      "cortext.encoder.encode",
      { telemetry::Attribute::String ("cortext.encoder.backend", "gemma2"),
        telemetry::Attribute::String ("cortext.encoder.modality", "audio"),
        telemetry::Attribute::String ("cortext.encoder.role",
                                      RoleAttributeValue (role)),
        telemetry::Attribute::Int64 ("cortext.encoder.dim",
                                     impl_->config.output_dim) });
#if defined(CORTEXT_ENABLE_EMBEDDINGGEMMA2)
  std::lock_guard<std::mutex> lock (impl_->mutex);
  impl_->EncodeAudioLocked (pcm, num_samples, out_embedding);
  span.SetStatusOk ();
#else
  (void)pcm;
  (void)num_samples;
  (void)out_embedding;
  span.SetStatusError ("EmbeddingGemma-2 runtime disabled");
  throw std::runtime_error (
      "EmbeddingGemma2Encoder requires -DCORTEXT_ENABLE_EMBEDDINGGEMMA2=ON");
#endif
}

void
EmbeddingGemma2Encoder::EncodeImage (const std::uint8_t *data, int width,
                                     int height, int channels,
                                     std::vector<float> &out_embedding)
{
  EncodeImage (data, width, height, channels, out_embedding,
               EncodeRole::Document);
}

void
EmbeddingGemma2Encoder::EncodeImage (const std::uint8_t *data, int width,
                                     int height, int channels,
                                     std::vector<float> &out_embedding,
                                     EncodeRole role)
{
  telemetry::ScopedSpan span (
      "cortext.encoder.encode",
      { telemetry::Attribute::String ("cortext.encoder.backend", "gemma2"),
        telemetry::Attribute::String ("cortext.encoder.modality", "image"),
        telemetry::Attribute::String ("cortext.encoder.role",
                                      RoleAttributeValue (role)),
        telemetry::Attribute::Int64 ("cortext.encoder.dim",
                                     impl_->config.output_dim) });
#if defined(CORTEXT_ENABLE_EMBEDDINGGEMMA2)
  std::lock_guard<std::mutex> lock (impl_->mutex);
  impl_->EncodeImageLocked (data, width, height, channels, out_embedding);
  span.SetStatusOk ();
#else
  (void)data;
  (void)width;
  (void)height;
  (void)channels;
  (void)out_embedding;
  span.SetStatusError ("EmbeddingGemma-2 runtime disabled");
  throw std::runtime_error (
      "EmbeddingGemma2Encoder requires -DCORTEXT_ENABLE_EMBEDDINGGEMMA2=ON");
#endif
}

void
EmbeddingGemma2Encoder::EncodeParts (const std::vector<ModalityPart> &parts,
                                     std::vector<float> &out_embedding,
                                     EncodeRole role)
{
  telemetry::ScopedSpan span (
      "cortext.encoder.encode",
      { telemetry::Attribute::String ("cortext.encoder.backend", "gemma2"),
        telemetry::Attribute::String ("cortext.encoder.modality", "multimodal"),
        telemetry::Attribute::String ("cortext.encoder.role",
                                      RoleAttributeValue (role)),
        telemetry::Attribute::Int64 ("cortext.encoder.dim",
                                     impl_->config.output_dim) });
#if defined(CORTEXT_ENABLE_EMBEDDINGGEMMA2)
  std::lock_guard<std::mutex> lock (impl_->mutex);
  impl_->EncodePartsLocked (parts, role, out_embedding);
  span.SetStatusOk ();
#else
  (void)parts;
  (void)out_embedding;
  span.SetStatusError ("EmbeddingGemma-2 runtime disabled");
  throw std::runtime_error (
      "EmbeddingGemma2Encoder requires -DCORTEXT_ENABLE_EMBEDDINGGEMMA2=ON");
#endif
}

void
EmbeddingGemma2Encoder::EncodeTextPositions (const std::string &text,
                                             std::vector<float> &out_embedding,
                                             EncoderPositions &out_positions)
{
  EncodeText (text, out_embedding, EncodeRole::Document);
  out_positions = {};
}

void
EmbeddingGemma2Encoder::EncodeTextPositions (const std::string &text,
                                             std::vector<float> &out_embedding,
                                             EncoderPositions &out_positions,
                                             EncodeRole role)
{
  EncodeText (text, out_embedding, role);
  out_positions = {};
}

void
EmbeddingGemma2Encoder::EncodeImagePositions (const std::uint8_t *data,
                                              int width, int height,
                                              int channels,
                                              std::vector<float> &out_embedding,
                                              EncoderPositions &out_positions)
{
  EncodeImage (data, width, height, channels, out_embedding,
               EncodeRole::Document);
  out_positions = {};
}

void
EmbeddingGemma2Encoder::EncodeImagePositions (const std::uint8_t *data,
                                              int width, int height,
                                              int channels,
                                              std::vector<float> &out_embedding,
                                              EncoderPositions &out_positions,
                                              EncodeRole role)
{
  EncodeImage (data, width, height, channels, out_embedding, role);
  out_positions = {};
}

void
EmbeddingGemma2Encoder::EncodeAudioPositions (const float *pcm,
                                              std::size_t num_samples,
                                              std::vector<float> &out_embedding,
                                              EncoderPositions &out_positions)
{
  EncodeAudio (pcm, num_samples, out_embedding, EncodeRole::Document);
  out_positions = {};
}

void
EmbeddingGemma2Encoder::EncodeAudioPositions (const float *pcm,
                                              std::size_t num_samples,
                                              std::vector<float> &out_embedding,
                                              EncoderPositions &out_positions,
                                              EncodeRole role)
{
  EncodeAudio (pcm, num_samples, out_embedding, role);
  out_positions = {};
}

} // namespace cortext
