# Cortext

[![Release](https://img.shields.io/github/v/release/augmem/cortext.cpp)](https://github.com/augmem/cortext.cpp/releases)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![npm](https://img.shields.io/npm/v/@augmem/cortext)](https://www.npmjs.com/package/@augmem/cortext)

Local multimodal memory for AI apps, agents, devices, and humans.

Cortext is a C++20 memory engine that ingests text, audio, and image signals,
stores durable memory traces in SQLite, and returns a small context packet of
relevant memories on later calls. It is designed for long-running assistants
and realtime applications that need memory without sending an entire history
window back to an LLM — and with zero LLM calls on either write or read paths.

This repository is the **C++ engine** (`augmem/cortext.cpp`). Language packages
live in sibling repos.

Links: [Releases](https://github.com/augmem/cortext.cpp/releases) /
[Python](https://github.com/augmem/cortext.py) /
[TypeScript](https://github.com/augmem/cortext.ts) /
[Go](https://github.com/augmem/cortext.go) /
[Dart](https://github.com/augmem/cortext.dart) /
[WASM](https://github.com/augmem/cortext.wasm) /
[Paper](docs/paper/_manuscript/index.md) /
[Roadmap](ROADMAP.md)

## Recent Changes

- **`v3.0.0`**: Pure modality-agnostic multimodal cutover on **EmbeddingGemma-2 Q8_0**
  (`google/embeddinggemma-2` / `ggml-org/embeddinggemma-2-GGUF`, Apache-2.0) running
  natively in-process via `llama.cpp v1.1.0` (`libllama` + `libmtmd` + `libggml`,
  embedded Metal GPU on macOS).
  - **Unified 512-dim MRL space** (`128/256/512/768` configurable via
    `CORTEXT_EMBEDDING_DIM`), `image_max_tokens=70`, dynamic auto-expanding
    context (`512 -> 1024 -> 2048 -> 4096 -> 8192`), lazy `mmproj` load on first
    image/audio signal, and asymmetric task prefixes on text only (zero prefix
    on standalone image/audio).
  - **Pure embedding-space geometry**: deleted AIST-87M, the trained
    late-interaction reranker, the FTS5 lexical sidecar, per-modality cross-modal
    z-score indexes, English-regex standing directives, and split text/audio
    affect centroids (`-14,588` lines). Replaced with unified 768d->MRL affect
    centroids, embedding-space standing directives, store-wide **Rank-1
    anisotropy projection** ($\beta = 0.70$), and **closed-form Regularized ZCA
    Whitening** with an exact adjoint Stage-1 ANN query (zero HNSW rebuilds).
  - **Storage & hydration**: `vec0` `chunk_size=128`, 64 MiB bounded BLAKE3
    `BlobLruCache`, batched `HydrateContext`, and generalized multimodal
    supersession hydration.
  - **Zero-shot SOTA**: **90.2%** on LoCoMo (beating Mem0 OSS 89.0% and
    Graphiti 81.0% under the exact same pipeline with 0 write-time LLM calls),
    **75.4%** on BEAM 100K AMB, and **56.5%** on MemLens-MM single-shot
    multimodal QA — 100% zero-shot with no trained reranker.
  - **Stable public API**: `include/cortext/cortext.hpp` and
    `include/cortext/capi.h` signatures are unchanged from `v2.0.0`.
- `v2.0.0`: Engine v5 — per-call evidence budget, `standing_memory` outside the
  retrieved ranking, `"mixed"` multimodal memories with per-blob `mimetype` and
  `timestamp`, text with caller media, and query reference time
  (`reference_ms` / `as_of`).
- `v1.2.0`: Public retention policies: `Natural` (default/episode), `Durable`
  (force turn store), `Boundary` (force edge), and `Ephemeral` (query without
  store).

## Quick Start

Choose the surface you need.

Python ([cortext.py](https://github.com/augmem/cortext.py) — GitHub Releases
wheelhouse, not bare default PyPI):

```bash
export CORTEXT_VERSION=3.0.0
pip install "cortext==${CORTEXT_VERSION}" \
  --find-links "https://github.com/augmem/cortext.py/releases/download/v${CORTEXT_VERSION}/index.html"
```

Node.js / TypeScript ([cortext.ts](https://github.com/augmem/cortext.ts)):

```bash
npm install @augmem/cortext
```

C++ from this engine repo (CMake automatically fetches and statically links
`llama.cpp v1.1.0` when `CORTEXT_LLAMA_CPP_PREFIX` is unset):

```bash
python3 scripts/download_model.py
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build -R cortext_tests --output-on-failure
```

Build the CLI:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCORTEXT_BUILD_TOOLS=ON
cmake --build build -j --target cortext_cli
./build/tools/cli/cortext_cli --help
```

Download the verified EmbeddingGemma-2 Q8_0 GGUF assets (`embeddinggemma-2-Q8_0.gguf`
and `mmproj-embeddinggemma-2-Q8_0.gguf`) into `models/embeddinggemma-2-GGUF/` with:

```bash
python3 scripts/download_model.py
```

Or pass `--text-only` if you only need the text backbone without image/audio
multimodal projection.

## Try It

`cortext_cli` is a small public-API smoke test and a useful local memory tool.
It writes durable memories to a SQLite file and supports ephemeral recall.

```bash
./build/tools/cli/cortext_cli --db bailey.db remember \
  "Bailey is allergic to bee stings and needs Benadryl within 10 minutes."

./build/tools/cli/cortext_cli --db bailey.db remember \
  "The vet appointment for Bailey is on July 12 at 9am with Dr. Okafor."

./build/tools/cli/cortext_cli --db bailey.db recall \
  "what should the vet know about the dog?"
```

Corrections supersede stale facts:

```bash
./build/tools/cli/cortext_cli --db bailey.db remember \
  "Correction: the vet appointment was moved to July 14 at 2pm."

./build/tools/cli/cortext_cli --db bailey.db recall \
  "when is the vet appointment?" --top 1
```

Other CLI commands:

```bash
./build/tools/cli/cortext_cli --db memory.db repl
./build/tools/cli/cortext_cli --db memory.db remember - < facts.txt
./build/tools/cli/cortext_cli --db memory.db consolidate

# Store a photo with its caption: the caption is embedded, the photo stored.
./build/tools/cli/cortext_cli --db memory.db --media bailey.jpg \
  --mime image/jpeg remember "Bailey at the beach"

# Fit recalled evidence in 2,000 bytes; recall as of a past moment.
./build/tools/cli/cortext_cli --db memory.db --evidence-budget 2000 \
  recall "what does Bailey like?"
./build/tools/cli/cortext_cli --db memory.db --reference-ms 1783463360158 \
  --as-of recall "when is the vet appointment?"
```

`recall` is ephemeral by default. Pass `--durable` if you also want the recall
query stored under the `cli/recall` source. `--reference-ms` and `--as-of`
apply to ephemeral recall only. Non-text payloads print as
`[mimetype, N bytes]`.

## Description

Cortext is built around a local, modality-agnostic feedback loop:

- **Durable memory:** signal metadata in SQLite, BLAKE3 content-addressed
  payloads in `sqlite-objstore` (with a 64 MiB bounded `BlobLruCache`), and
  vector retrieval through `sqlite-vec` (`chunk_size=128`) and an in-memory
  HNSW sparse route.
- **Unified multimodal embeddings:** text, audio, speech, and image inputs share
  one **EmbeddingGemma-2 Q8_0** 512-dim MRL space via in-process `llama.cpp v1.1.0`
  (`libllama` + `libmtmd` + `libggml`), with store-wide Rank-1 anisotropy
  projection and closed-form Regularized ZCA Whitening.
- **Zero-shot & modality-agnostic:** no trained reranker, no FTS5 lexical
  sidecar, no language-specific regexes, and zero LLM calls on write or read.
  Affect centroids and standing-directive detectors operate directly in
  EmbeddingGemma-2's unified space across text, spoken audio, and images.
- **Three control knobs:** Focus (F), Sensitivity (S), and Stability (T)
  derive segmentation thresholds, working memory, retrieval breadth,
  consolidation hints, and streaming pacing.
- **Graph-native context:** memories are connected by `supersedes` edges and
  hydrated with adjacent turns, superseded predecessors, superseding successors,
  and embedding-detected standing directives.
- **Small native surface:** C++ facade, stable C ABI (unchanged from `v2.0.0`),
  and bindings for Python, Go, JavaScript/TypeScript, Dart, and WebAssembly.
- **Research traceability:** experiments, ablations, negative results, and
  manuscript sections live in `docs/paper/` next to the implementation.

Use Cortext when an app or agent outlives its context window. Instead of
resending tens of thousands of history tokens or maintaining a separate RAG
pipeline, you ask Cortext for the current memory packet and inject the returned
retrieval results into your model or UI.

## Build

Requirements:

- C++20 compiler
- CMake 3.16+
- Git and Python 3.10+ for dependency/model bootstrap

Standard Release build (auto-fetches `llama.cpp v1.1.0` via CMake FetchContent
with static `libllama`/`libmtmd`/`libggml` and embedded Metal GPU on macOS):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build -R cortext_tests --output-on-failure
```

To link against a prebuilt `llama.cpp >= v1.1.0` install prefix instead of
FetchContent:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCORTEXT_LLAMA_CPP_PREFIX=/path/to/llama.cpp-v1.1.0-install
cmake --build build -j
```

Model-free CI-style gate (no GGUF download required):

```bash
./build/tests/cortext_tests '~[gemma2]' --reporter compact
```

Run EmbeddingGemma-2 integration tests (requires `scripts/download_model.py` or
`CORTEXT_GEMMA2_MODEL_PATH`):

```bash
./build/tests/cortext_tests '[gemma2]' --reporter compact
```

Build examples:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCORTEXT_BUILD_EXAMPLES=ON
cmake --build build -j --target cortext_topical_chat_analysis
./build/examples/topical_chat_analysis/cortext_topical_chat_analysis --help
```

Build the CLI with Zig (requires a prebuilt `llama.cpp >= v1.1.0` prefix):

```bash
zig build -Doptimize=ReleaseFast -Dshared=false -Dcli=true \
  -Dllama-cpp-prefix=/path/to/llama.cpp-v1.1.0-install
./zig-out/bin/cortext_cli --help
```

Important CMake options:

- `CORTEXT_LLAMA_CPP_PREFIX=""`: optional prefix containing prebuilt
  `llama.cpp >= v1.1.0` (`libllama`, `libmtmd`, `libggml`). When unset, CMake
  goes directly to pinned `FetchContent` (`llama.cpp v1.1.0`, commit
  `171527522610996f5f0acf12334e185156ca8f44`) by default; ambient system-prefix
  probing requires opt-in `-DCORTEXT_USE_SYSTEM_LLAMA_CPP=ON`.
- `CORTEXT_BUILD_TOOLS=ON`: build command-line tools (`cortext_cli`).
- `CORTEXT_BUILD_EXAMPLES=ON`: build examples and benchmark demos.
- `CORTEXT_BUILD_NODE_BINDINGS=ON`: build optional N-API addon (`ffi/node/`).
- `CORTEXT_DISABLE_OPENTELEMETRY=ON`: disable opt-out OpenTelemetry dependency.
- `CORTEXT_EXPERIMENT_HOOKS=OFF`: compile out eval-only ablation hooks.

## C++ API

<!-- C++ quickstart matching the ProcessText retention contract in include/cortext/cortext.hpp -->

```cpp
#include <cortext/cortext.hpp>

#include <iostream>
#include <string>

std::string MemoryText (const cortext::Cortext::Context::Memory &memory)
{
  std::string text;
  for (const auto &blob : memory.content)
    {
      if (!text.empty ())
        {
          text.push_back (' ');
        }
      text.append (blob.begin (), blob.end ());
    }
  return text;
}

int main ()
{
  cortext::Cortext::Config cfg;
  cfg.focus = 0.7;
  cfg.sensitivity = 0.5;
  cfg.stability = 0.8;

  auto engine = cortext::Cortext::Create (cfg, "memory.db");

  engine->ProcessText ("The garage door code is 8841.", "chat/main",
                       cortext::Retention::Durable);

  auto ctx = engine->ProcessText (
      "garage door code",
      "chat/query",
      cortext::Retention::Ephemeral);

  for (const auto &memory : ctx.retrieved_memory)
    {
      std::cout << memory.relevance << " " << MemoryText (memory) << "\n";
    }

  if (ctx.consolidation_state != cortext::ConsolidationState::None)
    {
      engine->Consolidate ();
    }

  engine->Flush ();
}
```

Public entrypoints (unchanged from `v2.0.0`):

- C++ API: `include/cortext/cortext.hpp`
- C API: `include/cortext/capi.h`

Core calls:

- `ProcessText`, `ProcessAudio`, `ProcessImage`: process a signal (default
  retention is `Natural` — no forced turn edge; storage via write gate).
- Media overloads (`ProcessText`, `ProcessAudio`, `ProcessImage` with
  `Cortext::Media`; C `cortext_process_{text,audio,image}_with_media*`) keep
  the canonical input for embedding and processing. Non-empty caller media
  replaces the stored payload and MIME type; empty media stores the canonical
  input, exactly like the calls without media.
- `Retention::Durable`: force turn boundary + force write (chat convenience).
- `Retention::Boundary`: force turn boundary only; write gate still applies.
- `Retention::Ephemeral`: process and retrieve without storing the input.
- `EmbedText`, `EmbedAudio`, `EmbedImage`: embedding-only calls that do not
  mutate memory state.
- `Consolidate`: explicit maintenance (seals/recenters the sparse HNSW route
  and refreshes the ZCA whitening operator).
- `Flush`: commit pending episode writes.
- `Reset`: reset volatile processor state while keeping durable memory.

## Context Packet

Processing calls return `Cortext::Context` in C++ and JSON through the C API
and language bindings.

Top-level fields include:

- `retrieved_memory`: long-term memories selected for the current signal.
- `standing_memory`: standing directives for a query ("Always ...", "I
  prefer ...", or spoken/multimodal equivalents), detected and ranked purely in
  EmbeddingGemma-2's unified embedding space outside the retrieved ranking.
  Each entry holds only the stored signals that state a directive, best first,
  within its own small byte budget. Place it ahead of `retrieved_memory`; it
  does not count against a cut of the retrieved list.
- `working_memory`: active short-term memory slots.
- `embedding`: the current signal embedding when requested.

Every process call takes an optional evidence budget in bytes (C++
`Cortext::EvidenceBudget`, C `cortext_process_json_options.evidence_budget_bytes`,
bindings `evidence_budget_bytes` / `evidenceBudgetBytes`). Unset, memories come
back whole. Set, `standing_memory` plus `retrieved_memory` (with attached
neighbours) fit within it: text counts its UTF-8 bytes and every other payload
480 bytes, grouped memories keep their members most similar to the query (the
best of each modality always), and more distinct memories are kept trimmed
before lower-ranked ones are left out. A reader budgeted in tokens converts
with its tokenizer's rate (8,000 tokens at 4.35 characters per token is 34,800
bytes of ASCII text).

A query (Ephemeral) call also takes an optional reference time (C++
`cortext::RetrievalTime{reference_ms, as_of}`, C
`cortext_process_json_options.has_reference_ms` / `reference_ms` / `as_of`).
Unset, retrieval is unchanged. Set, the long-term memories nearest that time
(past or future, by distance to each memory's `[start_ts, end_ts]`) join the
candidates through a temporal channel fused by reciprocal rank; nothing is
dropped for being later. With `as_of`, memories that start after the reference
time are hidden, as are later turns and restatements attached to retrieved
ones.

- `should_interrupt`, `interrupt_aborted`, `at_boundary`: realtime behavior.
- `consolidation_state`: ordered `None`, `Recommended`, or `Required`
  maintenance urgency derived from sparse-route growth and throughput range.
- `output`: scores, write decisions, operation timings, and storage ids.
- `encode_ms`, `process_ms`, `hydrate_ms`, `total_ms`: latency breakdown.

Each memory entry includes provenance, modality, stored content, retrieval
scores, and usage counts. `modality` is the signals' shared modality, or
`"mixed"` when one memory holds signals of different modalities (a turn's
text and its photo); a mixed memory returns every signal's payload. Each
`content[]` entry carries its own `mimetype`, and the memory's `mimetype` is
the MIME type of its first signal:

```json
{
  "id": 1,
  "source_id": "chat/main",
  "timestamp": 1783463360158,
  "modality": "text",
  "mimetype": "text/plain",
  "content": [
    {
      "base64": "VGhlIGdhcmFnZSBkb29yIGNvZGUgaXMgODg0MS4=",
      "mimetype": "text/plain",
      "size_bytes": 29,
      "timestamp": 1783463360158
    }
  ],
  "relevance": 0.96,
  "salience": 0.0,
  "contradiction": 0.0,
  "retrieved_count": 1,
  "used_count": 0
}
```

For C++ callers, `Memory::content` is already raw bytes, with
`Memory::content_mimetypes` in the same order. For JSON callers, decode
`content[].base64` according to `content[].mimetype`.

A retrieved memory can carry blobs from other memories (adjacent turns, the
older version of a fact it superseded, the newer version that superseded it —
across text, image, and audio payloads), so each blob has its own time:
`Memory::content_timestamps` (JSON `content[].timestamp`) is the stored signal
time in ms of each blob, in content order, 0 when unknown. The memory's
`timestamp` is the memory's own time.

## Language packages (standalone)

Language bindings are **not** vendored in this engine repository. Use:

| Language | Repo | Package |
| --- | --- | --- |
| Python | [augmem/cortext.py](https://github.com/augmem/cortext.py) | `cortext` (GitHub Releases wheelhouse) |
| TypeScript / Node | [augmem/cortext.ts](https://github.com/augmem/cortext.ts) | npm `@augmem/cortext` |
| Go | [augmem/cortext.go](https://github.com/augmem/cortext.go) | `github.com/augmem/cortext.go` |
| Dart | [augmem/cortext.dart](https://github.com/augmem/cortext.dart) | pub `cortext` |
| WebAssembly | [augmem/cortext.wasm](https://github.com/augmem/cortext.wasm) | npm `@augmem/cortext-wasm` |

This repo still builds optional **N-API** glue under `ffi/node/` (for producing
`cortext.node` artifacts consumed by `cortext.ts`). Shared multi-arch natives
and EmbeddingGemma-2 model shards ship as GitHub Release assets
(`cortext-assets-<version>.tar.gz`).

### Model manifest and release shards (for language bindings)

This repo tracks **only** `models/manifest.json` (`schema: augmem.cortext.models.v2`)
in Git as the authoritative checksum and shard-layout source of truth for
EmbeddingGemma-2 Q8_0 (`ggml-org/embeddinggemma-2-GGUF`, Apache-2.0):

- `embeddinggemma-2-Q8_0.gguf` (`309,855,456` bytes, 7 x 48 MiB chunks; required for all modalities)
- `mmproj-embeddinggemma-2-Q8_0.gguf` (`554,821,056` bytes, 12 x 48 MiB chunks; required for image and audio)

Binary GGUF files and 48 MiB shards are **not** committed to Git; shards ship in
GitHub Release assets (`cortext-assets-<version>.tar.gz`). Binding packages
should consume the published release tarball or download the verified whole
GGUFs directly — they must not re-implement sharding.

```bash
# Fetch and SHA-256-verify whole GGUFs into models/embeddinggemma-2-GGUF/:
python3 scripts/download_model.py

# Produce 48 MiB release shards + manifest under dist/release-assets/models/:
python3 scripts/shard_model.py --source-dir models/embeddinggemma-2-GGUF

# Reassemble and verify shards from an unpacked release tarball:
python3 scripts/shard_model.py --reassemble "$DEST" \
  --manifest "$ASSETS/models/manifest.json"
```

Optional surname/forename CSVs used by probe tools follow a no-LFS pattern
(`python3 scripts/shard_surnames.py`, full CSVs gitignored):

```text
data/surnames/manifest.json
data/surnames/chunks/*.part-*
data/surnames/country_codes.csv
data/surnames/LICENSE.txt
```

### Shared release assets (natives + model shards)

Self-contained multi-platform CMake shared libraries (with `llama.cpp v1.1.0`
statically linked and Metal GPU embedded on macOS) and the 48 MiB
EmbeddingGemma-2 shard tree are published on each GitHub Release so thin
installers can pull one canonical bundle:

```bash
# Build locally for the host platform + shard EmbeddingGemma-2 models:
python3 scripts/build_release_assets.py

# Outputs:
#   dist/release-assets/manifest.json
#   dist/release-assets/native/<tag>/...
#   dist/release-assets/models/...   (manifest + 48 MiB chunks)
#   dist/cortext-assets-<version>.tar.gz
#   dist/cortext-assets-<version>.tar.gz.sha256
```

On `v*` tags (and published releases), `.github/workflows/release-assets.yml`
builds all five CI platforms and uploads `cortext-assets-<version>.tar.gz` and
its `.sha256` to the release.

Unpacked layout for binding installers:

```text
manifest.json
native/manifest.json
native/linux-x86_64/libcortext.so
native/linux-aarch64/libcortext.so
native/macos-x86_64/libcortext.dylib
native/macos-aarch64/libcortext.dylib
native/windows-x86_64/cortext.dll
models/manifest.json
models/embeddinggemma-2-GGUF/chunks/embeddinggemma-2-Q8_0.gguf.part-000 .. part-006
models/embeddinggemma-2-GGUF/chunks/mmproj-embeddinggemma-2-Q8_0.gguf.part-000 .. part-011
```

Install assets for a binding package using the paths the runtime and bindings
read (`CORTEXT_LIBRARY_PATH`, `CORTEXT_MODEL_DIR`, `CORTEXT_GEMMA2_MODEL_PATH`,
`CORTEXT_GEMMA2_MMPROJ_PATH`):

```bash
ASSETS_VERSION=3.0.0   # or the release you want
ASSETS="$HOME/.cache/augmem/cortext/assets"
curl -fsSL -o cortext-assets.tgz \
  "https://github.com/augmem/cortext.cpp/releases/download/v${ASSETS_VERSION}/cortext-assets-${ASSETS_VERSION}.tar.gz"
mkdir -p "$ASSETS"
tar -xzf cortext-assets.tgz -C "$ASSETS"

# Shared library (pick the host platform tag):
#   linux-x86_64 | linux-aarch64 | macos-x86_64 | macos-aarch64 | windows-x86_64
export CORTEXT_LIBRARY_PATH="$ASSETS/native/linux-x86_64/libcortext.so"

# Reassemble and verify both GGUFs from the 48 MiB shards:
python3 scripts/shard_model.py --reassemble "$ASSETS/models" \
  --manifest "$ASSETS/models/manifest.json"
export CORTEXT_MODEL_DIR="$ASSETS/models"
```

## Runtime Model

Cortext `v3.0.0` runs **EmbeddingGemma-2 Q8_0** (`ggml-org/embeddinggemma-2-GGUF`,
Apache-2.0) natively in-process through `llama.cpp v1.1.0` (`libllama` +
`libmtmd` + `libggml`). Binary weights are external GGUF files (not embedded in
`libcortext`).

Model resolution order:

1. `CORTEXT_GEMMA2_MODEL_PATH` (explicit `.gguf` file path)
2. On-disk search roots (in order): `$CORTEXT_MODEL_DIR`,
   `$XDG_CACHE_HOME/cortext/models/embeddinggemma-2-GGUF` /
   `~/.cache/cortext/models/embeddinggemma-2-GGUF` (or
   `%LOCALAPPDATA%/cortext/models/embeddinggemma-2-GGUF` on Windows), then
   repo-local `models/embeddinggemma-2-GGUF` (and `../models/embeddinggemma-2-GGUF`,
   `../../models/embeddinggemma-2-GGUF`)
3. Companion multimodal projector (`mmproj-embeddinggemma-2-Q8_0.gguf`): resolved
   from `CORTEXT_GEMMA2_MMPROJ_PATH` or auto-detected as a sibling
   `mmproj-*.gguf` beside the text backbone. Loaded lazily on the first image or
   audio signal by default (`CORTEXT_GEMMA2_LAZY_MMPROJ=1`).

EmbeddingGemma-2 maps text, audio, and images into one unified Matryoshka
(MRL) space:

- Default dimension: **512** (`128`, `256`, `512`, or `768` via `CORTEXT_EMBEDDING_DIM`).
- Asymmetric task prefixes on text **only**: `"title: none | text: "` for
  documents and `"task: search result | query: "` for queries. Standalone image
  and audio inputs receive zero text prefix.
- Dynamic context window: starts at `n_ctx = 512` and auto-expands in
  power-of-2 buckets (`512 -> 1024 -> 2048 -> 4096 -> 8192`) for longer inputs.
- Audio inputs are 16 kHz mono float32 PCM. Image inputs are row-major RGB/RGBA
  bytes with explicit width, height, and channel count (default vision budget
  `image_max_tokens = 70`).

Every database pins the encoder fingerprint and dimension that produced its
embeddings. Opening a pre-v3 (256-dim) database with a v3 (512-dim
EmbeddingGemma-2) encoder fails loudly instead of silently comparing vectors
from different spaces.

Environment variables:

- `CORTEXT_GEMMA2_MODEL_PATH`: explicit EmbeddingGemma-2 text backbone GGUF path.
- `CORTEXT_GEMMA2_MMPROJ_PATH`: explicit multimodal projector GGUF path.
- `CORTEXT_MODEL_DIR`: root directory searched for `embeddinggemma-2-GGUF/`.
- `CORTEXT_EMBEDDING_DIM`: MRL output dimension (`128`, `256`, `512` default, `768`).
- `CORTEXT_GEMMA2_GPU_LAYERS`: transformer layers offloaded to GPU (default `99`).
- `CORTEXT_GEMMA2_THREADS`: worker thread count (`>= 1`; unset = automatic, clamped to `[1, max(64, 2*hw)]`).
- `CORTEXT_GEMMA2_CTX`: initial context length in tokens (default `512`).
- `CORTEXT_GEMMA2_IMAGE_MAX_TOKENS`: vision soft-token budget upper bound (default `70`).
- `CORTEXT_GEMMA2_LAZY_MMPROJ`: defer loading `mmproj` until first image/audio call (`1` default, `0` eager).
- `CORTEXT_GEMMA2_PROMPT_MODE`: text prefix policy (`asymmetric` default, `doc`, `raw`).
- `CORTEXT_GGML_LOG_LEVEL`: `llama.cpp`/GGML log verbosity (`none`, `error`, `warn`, `info`, `debug`).
- `CORTEXT_BLOB_CACHE_BYTES`: hydration BLAKE3 `BlobLruCache` byte capacity, bounded to `[0, min(4 GiB, SIZE_MAX)]` (default `64 MiB`).
- `CORTEXT_ANISOTROPY_BETA`: Rank-1 anisotropy projection strength in `[0.0, 1.0]` (default `0.70`; `0.0` disables).
- `CORTEXT_ZCA_ENABLED`: closed-form Regularized ZCA Whitening toggle (`1` default whenever `beta > 0`, `0` disables).
- `CORTEXT_ZCA_EPS`, `CORTEXT_ZCA_ADAPT_C`, `CORTEXT_ZCA_POWER`: ZCA regularization floor (`0.05`, clamped to `[1e-6, 100.0]`), adaptive scaling (`15.0`, clamped to `[0.0, 1e6]`), and power (`0.50`, clamped to `[0.0, 2.0]`). Out-of-range finite `CORTEXT_ANISOTROPY_BETA` / `CORTEXT_ZCA_*` values are clamped to safe bounds, while malformed strings (and non-finite values) fail fast with `std::invalid_argument`.
- `CORTEXT_SQLITE_*`, `CORTEXT_OBJSTORE_*`: storage tuning for packagers and profiling.

## Storage

Cortext separates metadata from payload storage:

- `cortext::Store` / `cortext::Transaction`: database boundary.
- `SQLiteStore`: built-in metadata store (`vec0` `chunk_size=128`).
- `cortext::ObjectStore` / `cortext::ObjectTransaction`: payload boundary.
- `SqlObjectStore`: built-in `sqlite-objstore` implementation, paired with a
  64 MiB bounded BLAKE3 `BlobLruCache` in `Cortext`.

Store and transaction instances are single-owner handles. Use a single writer
per database; Cortext does not merge concurrent writer state.

## Benchmarks

Cortext makes **zero LLM calls** to store or recall and uses **no trained
reranker** (100% zero-shot). Every score below comes from replaying each
benchmark's conversations into the engine as they happened: live ingest,
`Natural` retention, and consolidation when the engine recommends it. Then each
question is asked against the final store, and the retrieved context goes to an
answer model and a judge using each benchmark's published QA prompts. Both the
answer model and judge are `gpt-6.1-sol` at low reasoning effort, with a
34,800-byte evidence budget (about 8k tokens), measured on macOS arm64.

### Same pipeline, four runs: LoCoMo (1,540 questions, 100% zero-shot)

All systems ran on the same LoCoMo conversations (1,540 questions, categories
1–4) with the same answer model, judge, and 34,800-byte evidence budget.

| System | Accuracy | Multi-hop | Temporal | Single-hop | Open-domain | Recall p50 / p95 | LLM calls to store |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cortext v3.0.0** (EmbeddingGemma-2 + ZCA) | **90.2%** | **92.6%** | 87.5% | **93.3%** | **64.6%** | 19.5 / 25.0 ms | **0** |
| Mem0 OSS 2.2.1 | 89.0% | 91.8% | **89.1%** | 91.0% | 62.5% | 167 / 250 ms | 544 calls, 5.7M tokens |
| Cortext v2.0.0 (AIST+LI, historical) | 86.2% | 83.3% | 85.1% | 90.0% | **64.6%** | **9.7 / 13.7 ms** | **0** |
| Graphiti 0.31.1 (Zep's OSS engine) | 81.0% | 89.0% | 78.8% | 81.3% | 61.5% | 143 / 157 ms | 4,151 calls, 14.4M tokens |

Competitor setup:
- **Shared setup:** same extraction and answer model (`gpt-6.1-sol` low); local
  EmbeddingGemma-2 Q8_0 embedder (identical backbone to Cortext v3.0.0).
- **Mem0:** run per Mem0's eval convention (each session added from both
  speakers' perspectives with session dates injected; both speakers searched).
- **Graphiti:** one episode per session anchored to session time, hybrid search.

Cortext `v3.0.0` surpasses Mem0 OSS (+1.2 pp overall, leading on Multi-hop,
Single-hop, and Open-domain) and Graphiti (+9.2 pp) while making **zero**
write-time LLM calls and recalling ~8.5x faster than Mem0.

### Zero-Shot End-to-End QA Across Modalities (`v3.0.0`)

| Benchmark | Cortext v3.0.0 (100% zero-shot) | Recall p50 / p95 | Comparison |
| --- | ---: | ---: | --- |
| **LoCoMo** (1,540 q, text) | **90.2%** (1,389/1,540) | 19.5 / 25.0 ms | Same-pipeline: Mem0 OSS 89.0%, Cortext v2.0.0 86.2%, Graphiti 81.0% |
| **BEAM 100K AMB** (400 q, 1,051 nuggets) | **75.4%** (`pref` 95.0%, `extract` 90.4%, `instr` 90.0%, `temp` 75.0%, `update` 74.4%) | 23.8 / 77.9 ms | Published AMB: Hindsight 73.4%, Cortext v2.0.0 (AIST+LI) 72.2%, Honcho 63.0% |
| **MemLens-MM** (108 q, single-shot, 648 real images attached) | **56.5%** (61/108; gold image attached 71/90 = 78.9%; refusal 10/10 = 100.0%) | 83.4 / 90.3 ms | Published: Mem0 43.2% (text captions), MemOS 36.5%, MemAgent-7B 32.8% |

> **Protocol note on MemLens:** `v3.0.0`'s **56.5%** is a strict single-shot
> zero-shot evaluation over the 108-question MemLens-MM real-image set (648
> images attached directly to the answer model, no agent loop, no reranker
> training). The historical `v2.0.0` figure of 72.3% was measured on the
> 195-question multi-turn agentic MemLens subset with a reranker whose training
> set overlapped MemLens (zero-shot unseen 56 q: 78.6%); the two protocols are
> not directly comparable.

### Zero-Shot Retrieval Ablation (`v3.0.0 ZCA` vs `v2.0.0 AIST+LI`)

Exact same-corpus packet-retrieval comparison (`--top-k 100 --retention natural
--evidence-budget-bytes 34800`, 100% zero-shot):

| Benchmark / Slice | Metric | v2.0.0 (AIST+LI) | v3.0.0 Raw (512d) | v3.0.0 Rank-1 | **v3.0.0 ZCA** | Delta vs v2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LoCoMo (`n=1,533`) | `ev_8k` / `ev_rr` / `ev_any` | 72.80 / 59.80 / 89.17% | 77.69 / 65.90 / 88.45% | 79.78 / 68.15 / 89.76% | **82.00 / 70.62 / 91.00%** | **+9.20 / +10.82 / +1.83 pp** |
| LoCoMo-Img (`t2i`, `n=795`) | `hit@8k` / `rr` | 40.38 / 28.13% | 56.60 / 46.85% | 58.49 / 49.52% | **58.87 / 50.23%** | **+18.49 / +22.10 pp** |
| LoCoMo-Img (`qa`, `n=1,532`) | `hit@8k` / `rr` | 78.46 / 61.63% | 80.16 / 66.39% | 82.57 / 68.11% | **84.86 / 71.63%** | **+6.40 / +10.00 pp** |
| LoCoMo-Aud (`audio_ev`, `n=170`) | `hit@8k` / `rr` | 57.65 / 39.28% | 88.82 / 59.94% | 87.06 / 58.10% | **88.24 / 60.91%** | **+30.59 / +21.64 pp** |
| LoCoMo-Aud (`mixed_ev`, `n=15`) | `hit@8k` | 60.00% | 80.00% | 80.00% | **93.33%** | **+33.33 pp** |
| MemLens-MM (`t2i`, `n=90`) | `hit` / `rr` | 64.44 / 33.02% | 63.33 / 31.05% | 65.56 / 32.95% | **74.44 / 35.70%** | **+10.00 / +2.68 pp** |

### Historical `v2.0.0` Reference Runs

Historical `v2.0.0` (AIST-87M + late-interaction reranker) scores on additional
benchmarks (LongMemEval-S 93.8%, LongMemEval-M 78.0%, BEAM 1M/10M, DolphinBench
87.0%, and pre-v2 MSC packet-quality runs) are preserved with full overlap
disclosures in `docs/paper/sections/9_experimental.qmd` and
`docs/paper/_manuscript/index.md`.

## How It Works

```mermaid
flowchart TD
    input["input<br/>(text / audio / image)"] --> perception["EmbeddingGemma-2<br/>512d MRL"]
    perception --> accumulator[stream accumulator]
    accumulator --> wm[working memory]
    wm --> retrieval["Rank-1 + ZCA retrieval<br/>(adjoint Stage-1 ANN -> GEMM Stage-2)"]
    retrieval --> ctx[context out]
    wm --> consolidation["maintenance<br/>(route seal + ZCA refresh)"]
    consolidation --> ltm[long-term store]

    retrieval -. usage / prediction error .-> control
    ltm -. storage pressure .-> control

    control["homeostatic control<br/>F / S / T"]

    control -. segmentation / breadth / cadence .-> perception
    control -.-> accumulator
    control -.-> wm
    control -.-> consolidation
```

The production loop is composed from small operations in `src/operations/`.
Retrieval combines EmbeddingGemma-2 unified vectors, store-wide Rank-1
anisotropy projection, closed-form Regularized ZCA Whitening, multi-granularity
member scoring, optional reference-time seeds, supersession hydration, and
working-memory state.

## WebAssembly

`EmbeddingGemma2Encoder` requires a native (non-Emscripten) build in `v3.0.0`
(native C++, C, Python, Go, TypeScript/Node, and Dart builds are the `v3.0.0`
shipping targets). Browser WebAssembly support for EmbeddingGemma-2
(`llama.cpp` + `libmtmd` under Emscripten) is tracked as a post-`v3.0.0`
follow-up in [augmem/cortext.wasm](https://github.com/augmem/cortext.wasm).
`examples/web/` and `tests/wasm/smoke.mjs` are retained as the browser demo
and smoke harness for that upcoming `cortext.wasm` `v3.0` Emscripten build.

## Tradeoffs

- **Context reduction over maximal sufficiency.** Cortext is optimized to
  return a small, relevant packet. Full history can be more complete if you can
  afford the tokens and prefill latency.
- **Pinned local encoder.** Databases are tied to the embedding model
  fingerprint and dimension that produced them; upgrading from `v2.0.0`
  (256-dim AIST) to `v3.0.0` (512-dim EmbeddingGemma-2) requires re-ingesting
  into a fresh store.
- **External model weights.** `v3.0.0` loads EmbeddingGemma-2 Q8_0 GGUF assets
  from disk (`scripts/download_model.py` or `cortext-assets-3.0.0.tar.gz`)
  rather than embedding weights inside `libcortext`.
- **Single writer per database.** Multi-device sync and concurrent-writer merge
  are not implemented.
- **Source-backed traces.** Cortext stores and retrieves observed signals; it
  does not run an LLM fact extraction layer that rewrites memories.

## Repository Layout

- `include/`, `src/`: public headers and C++ implementation.
- `src/operations/`: control-loop, ZCA whitening, standing-directive, and
  memory pipeline operations.
- `tests/`: Catch2 test suite.
- `examples/`: benchmarks, demos, and smoke tests.
- `ffi/node/`: optional N-API addon source (`addon.cpp`) for Node package builds.
- `scripts/`, `tools/`: CLI, model download/sharding, release packaging,
  experiment harnesses, and offline utilities.
- `docs/paper/`: manuscript source, generated markdown, and artifacts.
- `models/`, `third_party/`: tracked `models/manifest.json` and vendored
  dependencies (`sqlite`, `sqlite-vec`, `sqlite-objstore`).

## Paper

The architecture, negative results, and experimental record are specified in
the manuscript:

```bash
QUARTO_DISABLE_GIT=1 QUARTO_DISABLE_GITHUB=1 quarto render docs/paper
```

Start with `docs/paper/_manuscript/index.md`, or edit source sections under
`docs/paper/sections/`.

## Motivation

Cortext began for a personal reason. In 2022, my father-in-law was diagnosed
with dementia. The long-term goal is memory augmentation that helps people
preserve continuity, confidence, and independence.

The same architecture is useful for long-horizon LLM memory, but the primary
motivation is human: a realtime system that notices what matters, surfaces
relevant context, and does not force the user to manage memory by hand.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
