#include <cortext/models/embeddinggemma2_encoder.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace
{

struct Options
{
  int iterations = 50;
  int warmup = 5;
  int parallelism = 1;
  bool vary_text = false;
  std::string text
      = "This is a short embedding benchmark sentence for cortext.";
};

void
PrintUsage ()
{
  std::cout
      << "Usage: cortext_text_encoder_bench [options]\n"
      << "  --iterations <n>\n"
      << "  --warmup <n>\n"
      << "  --parallelism <n>\n"
      << "  --vary-text\n"
      << "  --text <string>\n";
}

Options
ParseArgs (int argc, char *argv[])
{
  Options opts;
  for (int i = 1; i < argc; ++i)
    {
      const std::string arg = argv[i];
      if (arg == "--iterations" && i + 1 < argc)
        {
          opts.iterations = std::stoi (argv[++i]);
        }
      else if (arg == "--warmup" && i + 1 < argc)
        {
          opts.warmup = std::stoi (argv[++i]);
        }
      else if (arg == "--parallelism" && i + 1 < argc)
        {
          opts.parallelism = std::stoi (argv[++i]);
        }
      else if (arg == "--vary-text")
        {
          opts.vary_text = true;
        }
      else if (arg == "--text" && i + 1 < argc)
        {
          opts.text = argv[++i];
        }
      else if (arg == "--help" || arg == "-h")
        {
          PrintUsage ();
          std::exit (0);
        }
      else
        {
          throw std::runtime_error ("Unknown argument: " + arg);
        }
    }
  opts.iterations = std::max (1, opts.iterations);
  opts.warmup = std::max (0, opts.warmup);
  opts.parallelism = std::max (1, opts.parallelism);
  return opts;
}

double
ElapsedMillis (std::chrono::steady_clock::time_point start,
               std::chrono::steady_clock::time_point end)
{
  return std::chrono::duration<double, std::milli> (end - start).count ();
}

void
EncodeOnce (cortext::Encoder &encoder, const Options &opts, int iteration,
            std::vector<float> &embedding)
{
  const std::string text = opts.vary_text
                               ? opts.text + " iteration "
                                     + std::to_string (iteration)
                               : opts.text;
  encoder.EncodeText (text, embedding);
}

std::unique_ptr<cortext::Encoder>
MakeEncoder (std::string &resolved_model)
{
  auto cfg = cortext::EmbeddingGemma2Config::FromEnvironment ();
  if (cfg.model_path.empty ())
    {
      throw std::runtime_error (
          "EmbeddingGemma-2 GGUF not found; set CORTEXT_GEMMA2_MODEL_PATH");
    }
  resolved_model = cfg.model_path;
  return std::make_unique<cortext::EmbeddingGemma2Encoder> (std::move (cfg));
}

} // namespace

int
main (int argc, char *argv[])
{
  try
    {
      const Options opts = ParseArgs (argc, argv);

      std::string resolved_model;
      std::unique_ptr<cortext::Encoder> encoder = MakeEncoder (resolved_model);

      std::vector<float> embedding;
      std::chrono::steady_clock::time_point start;
      std::chrono::steady_clock::time_point end;
      if (opts.parallelism == 1)
        {
          for (int i = 0; i < opts.warmup; ++i)
            {
              EncodeOnce (*encoder, opts, i, embedding);
            }

          start = std::chrono::steady_clock::now ();
          for (int i = 0; i < opts.iterations; ++i)
            {
              EncodeOnce (*encoder, opts, i, embedding);
            }
          end = std::chrono::steady_clock::now ();
        }
      else
        {
          std::vector<std::unique_ptr<cortext::Encoder>> encoders;
          std::vector<std::vector<float>> embeddings (
              static_cast<std::size_t> (opts.parallelism));
          encoders.reserve (static_cast<std::size_t> (opts.parallelism));
          encoders.push_back (std::move (encoder));
          for (int i = 1; i < opts.parallelism; ++i)
            {
              std::string worker_model;
              encoders.push_back (MakeEncoder (worker_model));
            }
          for (int worker = 0; worker < opts.parallelism; ++worker)
            {
              for (int i = 0; i < opts.warmup; ++i)
                {
                  EncodeOnce (
                      *encoders[static_cast<std::size_t> (worker)], opts, i,
                      embeddings[static_cast<std::size_t> (worker)]);
                }
            }
          std::atomic<int> next{ 0 };
          start = std::chrono::steady_clock::now ();
          std::vector<std::thread> threads;
          threads.reserve (static_cast<std::size_t> (opts.parallelism));
          for (int worker = 0; worker < opts.parallelism; ++worker)
            {
              threads.emplace_back ([&, worker] {
                for (;;)
                  {
                    const int iteration = next.fetch_add (
                        1, std::memory_order_relaxed);
                    if (iteration >= opts.iterations)
                      {
                        break;
                      }
                    EncodeOnce (
                        *encoders[static_cast<std::size_t> (worker)], opts,
                        iteration,
                        embeddings[static_cast<std::size_t> (worker)]);
                  }
              });
            }
          for (std::thread &thread : threads)
            {
              thread.join ();
            }
          end = std::chrono::steady_clock::now ();
          embedding = embeddings.front ();
        }

      const double total_ms = ElapsedMillis (start, end);
      const double mean_ms = total_ms / static_cast<double> (opts.iterations);
      const double embeds_per_sec = mean_ms > 0.0 ? 1000.0 / mean_ms : 0.0;
      double norm_sq = 0.0;
      double checksum = 0.0;
      for (std::size_t i = 0; i < embedding.size (); ++i)
        {
          const double value = static_cast<double> (embedding[i]);
          norm_sq += value * value;
          checksum += value * static_cast<double> (i + 1);
        }

      std::cout << std::fixed << std::setprecision (2);
      std::cout << "encoder=EmbeddingGemma-2\n";
      std::cout << "modality=text\n";
      std::cout << "resolved_model=" << resolved_model << "\n";
      std::cout << "iterations=" << opts.iterations << "\n";
      std::cout << "warmup=" << opts.warmup << "\n";
      std::cout << "parallelism=" << opts.parallelism << "\n";
      std::cout << "throughput_mode="
                << (opts.parallelism == 1 ? "serial"
                                          : "parallel_frame_workers")
                << "\n";
      std::cout << "vary_text=" << (opts.vary_text ? "true" : "false")
                << "\n";
      std::cout << "embedding_dim=" << embedding.size () << "\n";
      std::cout << "embedding_norm=" << std::sqrt (norm_sq) << "\n";
      std::cout << "embedding_checksum=" << checksum << "\n";
      std::cout << "total_ms=" << total_ms << "\n";
      std::cout << "mean_ms=" << mean_ms << "\n";
      std::cout << "embeddings_per_sec=" << embeds_per_sec << "\n";
      return 0;
    }
  catch (const std::exception &e)
    {
      std::cerr << "cortext_text_encoder_bench failed: " << e.what () << "\n";
      return 1;
    }
}
