#pragma once

#include <filesystem>
#include <string>

namespace cortext::models
{

/// @brief Identity pin of the embedding model that produced precomputed vectors.
///
/// Format:
///   "<backend_name>:b3-<blake3/16hex of model file>:dim<N>:pm=<prompt_mode>:mmproj=<b3-16hex|none>".
/// Every derived artifact (live database embeddings, label bank, embedded
/// centroids) is stamped with the fingerprint of the encoder, prompt mode, and
/// multimodal projector that produced it; the runtime hard-fails on mismatch
/// instead of silently comparing vectors across spaces.
std::string
ComputeEmbeddingModelPin (const std::string &backend_name,
                          const std::filesystem::path &model_path, int dim,
                          const std::string &prompt_mode = "asymmetric",
                          const std::filesystem::path &mmproj_path = {});

} // namespace cortext::models
