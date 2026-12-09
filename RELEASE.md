# Cortext v3.0.0 Release Artifact

This tracked artifact prepares the `v3.0.0` release metadata. It does not create
the tag or publish the release.

## Release State

- Version: `3.0.0`. This is a major release because the runtime embedding model,
  default vector dimensionality (256d -> 512d MRL), storage schema, and model
  packaging format cut over cleanly to **EmbeddingGemma-2 Q8_0** on
  `llama.cpp v1.1.0`.
- Public facade vs. extension headers: the **facade** public headers
  (`include/cortext/cortext.hpp` and `include/cortext/capi.h`) are
  **byte-for-byte unchanged** from `v2.0.0`. Lower-level internal/extension
  C++ headers installed under `include/cortext/` carry breaking `v3.0.0`
  changes: `include/cortext/encoder/encoder.hpp`, removal of
  `include/cortext/models/aist_gguf_encoder.hpp` replaced by
  `include/cortext/models/embeddinggemma2_encoder.hpp`,
  `include/cortext/models/embedding_model_pin.hpp` (extended
  `ComputeEmbeddingModelPin` ABI signature with `prompt_mode` and `mmproj_path`
  parameters and breaking pin fingerprint format appending
  `:pm=<prompt_mode>:mmproj=<b3-16hex|none>`),
  `include/cortext/data/centroids.hpp`, `include/cortext/signal.hpp`,
  `include/cortext/processor.hpp` (including
  `SignalProcessor::Config::retrieval_geometry` for boundary-parsed Rank-1/ZCA
  config), `include/cortext/processor/operation_context.hpp` (ABI class layout
  change adding `query_anisotropy_projection_` and
  `SetQueryAnisotropyProjection` / `GetQueryAnisotropyProjection`),
  `include/cortext/processor/accumulator_state.hpp`,
  `include/cortext/processor/processor_context.hpp`, and
  `include/cortext/store/schema.hpp` (where `ApplyMigrations` default dimension
  changed from `256` to `512` and `ApplyMigrationsWithPostHook` supports atomic
  single-transaction migration + model-pin verification). In addition,
  `include/cortext/telemetry/telemetry.hpp` adds a backwards-compatible
  `AddCounter` overload accepting structured low-cardinality attributes.
- Release source: the integrated commit that the annotated `v3.0.0` tag points
  to. The GitHub release and shared native assets are rebuilt from that exact
  commit.
- Product surface: the C++ facade, the C ABI, the optional N-API/`ffi/node`
  addon, and the CLI. Language packages are published from the standalone
  sibling repositories (`cortext.py`, `cortext.ts`, `cortext.go`,
  `cortext.dart`, and `cortext.wasm`), each tracking this engine release.

## Highlights

- **Unified Multimodal Encoder (`EmbeddingGemma-2 Q8_0` via `llama.cpp v1.1.0`)**:
  - Native in-process `libllama` + `libmtmd` + `libggml` backend (CMake
    `FetchContent` `v1.1.0` with static embedding and embedded Metal GPU on
    macOS, or prebuilt prefix via `CORTEXT_LLAMA_CPP_PREFIX` / Zig
    `-Dllama-cpp-prefix`).
  - Defaults: **512-dim MRL** (`128/256/512/768` configurable via
    `CORTEXT_EMBEDDING_DIM`), `image_max_tokens=70`, dynamic auto-expanding
    context (`512 -> 1024 -> 2048 -> 4096 -> 8192`), lazy `mmproj` load on
    first image/audio signal, and official asymmetric task prefixes on text
    only (zero prefix on standalone image/audio).
- **Pure Modality-Agnostic Engine (`-14,588` lines in hard cutover)**:
  - Removed AIST-87M, the trained late-interaction reranker, the FTS5 lexical
    sidecar (`memory_text_index_internal`), per-modality cross-modal z-score
    indexes (`cross_modal_index_internal`), English-regex standing directives,
    and split 256-dim text/audio affect centroids.
  - Added unified 768d->MRL affect & emotion centroids
    (`src/data/gemma2_centroid_vectors.cpp`; 100% held-out text accuracy across
    128–768d, zero-shot audio valence `0.987` joy vs `0.006` anger).
  - Added modality-agnostic embedding-space standing directives
    (`src/operations/gemma2_standing_prototypes.cpp`; 1.00% real-chat FP rate,
    `+0.353` spoken-audio margin).
- **Store-Wide Rank-1 Anisotropy Projection + Closed-Form Regularized ZCA Whitening**:
  - Rank-1 anisotropy projection ($P = I - \beta \hat{\mu}\hat{\mu}^\top$,
    $\beta = 0.70$, 2 KB RAM, `0.42 us` update, 0 extra ANN lookups).
  - Closed-form Regularized ZCA Whitening ($W = (C + \varepsilon_{\text{eff}} I)^{-1/2}$
    over resident LTM + member vectors with adaptive trace-scaled
    $\varepsilon_{\text{eff}} = \operatorname{tr}(C)(0.05 + 15/N)$).
  - Exact adjoint Stage-1 ANN query ($q_{\text{ann}} = \operatorname{norm}(P W^2 (r_1(q) - \mu_{r1}))$)
    achieving 1.0000 Top-64 recall with **zero HNSW rebuilds**, lazy dirty
    rebuild + `Consolidate()` refresh, ~1 MB matrix, and ~1.1 ms Stage-2
    batched GEMM rescore.
- **Storage & Hydration Optimization**:
  - `sqlite-vec` `vec0` tables configured with `chunk_size=128` and dynamic
    dimensions.
  - 64 MiB bounded BLAKE3 `BlobLruCache` + batched `HydrateContext` +
    generalized multimodal supersession hydration (`AttachedContent`).
- **100% Zero-Shot End-to-End QA Gains (`gpt-6.1-sol` low, 34,800-byte budget)**:
  - **LoCoMo (1,540 q)**: **90.2%** (1,389/1,540; Multi-hop **92.6%**,
    Temporal **87.5%**, Single-hop **93.3%**, Open-domain **64.6%**, recall
    p50/p95 **19.5 / 25.0 ms**, **0** write-time LLM calls) — beating Mem0 OSS
    2.2.1 (**89.0%**, 544 LLM calls / 5.7M tokens), Cortext v2.0.0 (**86.2%**),
    and Graphiti 0.31.1 (**81.0%**, 4,151 LLM calls / 14.4M tokens) under the
    exact same pipeline.
  - **BEAM 100K AMB (400 q, 1,051 nuggets)**: **75.4%** (`preference_following`
    95.0%, `information_extraction` 90.4%, `instruction_following` 90.0%,
    `temporal_reasoning` 75.0%, `knowledge_update` 74.4%; recall p50/p95
    **23.8 / 77.9 ms**) vs Hindsight 73.4%, Cortext v2.0.0 72.2%, Honcho 63.0%.
  - **MemLens-MM (108 q, single-shot, 648 real images attached)**: **56.5%**
    (61/108; gold image attached 71/90 = 78.9%; refusal 10/10 = 100.0%; recall
    p50/p95 **83.4 / 90.3 ms**) vs published Mem0 43.2%, MemOS 36.5%,
    MemAgent-7B 32.8%.

## Breaking Changes & Migration

- **Encoder & vector-space cutover (re-ingest required):** `v3.0.0` replaces
  the 256-dim AIST-87M + late-interaction encoder with 512-dim MRL
  EmbeddingGemma-2 Q8_0. Existing `v2.0.0` databases are pinned to the old
  encoder fingerprint and dimension and will fail loudly on open; migrate by
  re-ingesting source signals into a fresh `v3.0.0` store.
- **External GGUF weights (no embedded shards in `libcortext`):** Git now
  tracks only `models/manifest.json` (`schema: augmem.cortext.models.v2`).
  Fetch whole GGUFs with `python3 scripts/download_model.py` or reassemble the
  48 MiB shards from `cortext-assets-3.0.0.tar.gz` via
  `python3 scripts/shard_model.py --reassemble`.
- **Environment variables:** configure model discovery and tuning via
  `CORTEXT_GEMMA2_MODEL_PATH`, `CORTEXT_GEMMA2_MMPROJ_PATH`,
  `CORTEXT_MODEL_DIR`, `CORTEXT_EMBEDDING_DIM`, `CORTEXT_GEMMA2_*`,
  `CORTEXT_ANISOTROPY_BETA`, and `CORTEXT_ZCA_*`. All legacy v2 model/reranker
  env vars and CMake embed/fetch flags are removed.
- **Removed subsystems:** FTS5 lexical sidecar, cross-modal z-score index,
  late-interaction reranker, and English-regex standing detector are removed.
- **Zig build requirement:** Zig builds now require
  `-Dllama-cpp-prefix=/path/to/llama.cpp-v1.1.0-install`; CMake builds fetch
  `llama.cpp v1.1.0` automatically when `CORTEXT_LLAMA_CPP_PREFIX` is unset.
- **WebAssembly:** Emscripten browser support for `EmbeddingGemma2Encoder` is
  deferred to the `cortext.wasm` `v3.0` follow-up; native C++, C, Python, Go,
  TypeScript/Node, and Dart builds are the `v3.0.0` shipping targets.
- **Public facade vs. lower-level extension headers:** the facade headers
  `include/cortext/cortext.hpp` and `include/cortext/capi.h` are byte-for-byte
  unchanged from `v2.0.0` and require zero call-site changes for facade/C ABI
  consumers. Consumers compiling directly against lower-level C++ extension
  headers under `include/cortext/` must update for the `v3.0.0` breaking
  changes listed under Release State (`encoder/encoder.hpp`,
  `models/aist_gguf_encoder.hpp` -> `models/embeddinggemma2_encoder.hpp`,
  `models/embedding_model_pin.hpp` ABI signature extended with `prompt_mode` &
  `mmproj_path` plus `:pm=<prompt_mode>:mmproj=<b3-16hex|none>` pin fingerprint
  format, `data/centroids.hpp`, `signal.hpp`, `processor.hpp` including
  `SignalProcessor::Config::retrieval_geometry`,
  `processor/operation_context.hpp` ABI class layout change adding
  `query_anisotropy_projection_` + `Set/GetQueryAnisotropyProjection`,
  `processor/accumulator_state.hpp`, `processor/processor_context.hpp`, and
  `store/schema.hpp` `ApplyMigrations` default dim `256 -> 512` plus
  `ApplyMigrationsWithPostHook`).
  `telemetry/telemetry.hpp` also carries a backwards-compatible additive
  `AddCounter` overload accepting structured low-cardinality attributes.

## Verification

- GitHub Actions CI (`.github/workflows/build.yml`) covers:
  - `ubuntu-native`, `macos-native` (embedded Metal), `arch-native`, and
    `ubuntu-sanitizers` (ASan + halting UBSan) running the model-free gate
    `./build/tests/cortext_tests '~[gemma2]' --reporter compact` (plus
    `'[gemma2][unit]'` under sanitizers).
  - `ubuntu-gemma2-integration` downloading verified EmbeddingGemma-2 Q8_0
    weights and running `[gemma2]` and `[gemma2][integration]` tests.
  - `model-manifest-check` validating `models/manifest.json` (`augmem.cortext.models.v2`)
    and `scripts/shard_model.py` roundtrip reassembly.
- Zero-shot retrieval ablation (`v3.0.0 ZCA` vs `v2.0.0 AIST+LI`) and
  end-to-end QA benchmarks (`LoCoMo`, `BEAM 100K AMB`, `MemLens-MM`) verified
  and recorded in `README.md` and `docs/paper/`.
- Manuscript regenerated cleanly with `quarto render docs/paper`.

## Packaging

- Release assets remain core-owned. The GitHub release includes
  `cortext-assets-3.0.0.tar.gz` and its `.sha256`, built by
  `.github/workflows/release-assets.yml` from the tagged tree.
- Native libraries (`linux-x86_64`, `linux-aarch64`, `macos-aarch64`,
  `macos-x86_64`, `windows-x86_64`) are built via CMake with `llama.cpp v1.1.0`
  statically linked (Metal GPU embedded on macOS) and verified to carry zero
  external `libllama`/`libmtmd`/`libggml` dynamic dependencies.
- Model assets ship as 48 MiB shards (7 parts for `embeddinggemma-2-Q8_0.gguf`,
  12 parts for `mmproj-embeddinggemma-2-Q8_0.gguf`) with exact byte-size and
  SHA-256 verification against `models/manifest.json`.

## Version Surfaces

The engine release surfaces report `3.0.0`:

- `CMakeLists.txt` project version
- `build.zig` `cortext_version` (the Zig library version is derived from it)
- `build.zig.zon` package version
- `models/manifest.json` `cortext_version`
- `README.md` asset download example (`ASSETS_VERSION`)

Language package versions are owned by their standalone sibling repositories.

## Publish Targets

- GitHub release tag: `v3.0.0`, with the engine and
  `cortext-assets-3.0.0.tar.gz` (+ `.sha256`).
- Language packages: see the sibling repositories `augmem/cortext.py`,
  `augmem/cortext.ts`, `augmem/cortext.go`, `augmem/cortext.dart`, and
  `augmem/cortext.wasm`.
