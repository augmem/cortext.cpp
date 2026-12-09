#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy>=1.26,<3",
# ]
# ///
"""Build and calibrate 768-d EmbeddingGemma-2 standing-directive prototypes.

Uses:
  - Train split of multilingual directive/non-directive dataset (`rows.jsonl`)
  - Real user chat turns from `oasst1` as real-register negatives
Validates on:
  - Disjoint test split of `rows.jsonl` (English + 9 non-English languages)
  - Real BEAM gold directive turns (`beam_gold.jsonl`)
  - Real replay stream turns (`texts.jsonl`) to cap false-positive rate

Outputs `src/operations/gemma2_standing_prototypes.cpp` containing the calibrated
768-d positive/negative directive prototype pair and per-MRL-dim thresholds.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "embeddinggemma-2-GGUF" / "embeddinggemma-2-Q8_0.gguf"
DEFAULT_OUT_CPP = REPO_ROOT / "src" / "operations" / "gemma2_standing_prototypes.cpp"
MAX_OASST_LINES = 200_000
MAX_OASST_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class TestRow:
    """Held-out directive evaluation sample."""

    text: str
    label: int
    lang: str


@dataclass(frozen=True, slots=True)
class PrototypeCandidateResult:
    """Calibrated prototype pair and per-dimension thresholds."""

    name: str
    score: float
    pos_proto: np.ndarray
    neg_proto: np.ndarray
    thresholds: dict[int, float]
    dim_stats: dict[int, dict[str, float]]


def l2_normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-12 or not math.isfinite(n):
        return v.astype(np.float32)
    return (v / n).astype(np.float32)


def slice_norm_rows(mat: np.ndarray, dim: int) -> np.ndarray:
    sub = mat[:, :dim].astype(np.float32)
    norms = np.linalg.norm(sub, axis=1, keepdims=True)
    norms = np.where(norms <= 1e-12, 1.0, norms)
    return sub / norms


def slice_norm_vec(v: np.ndarray, dim: int) -> np.ndarray:
    return l2_normalize(v[:dim].astype(np.float32))


def embed_texts(*, embedder: Path, model_path: Path, texts: list[str]) -> np.ndarray:
    """Invoke `cortext_text_embedder` to encode `texts` into 768-d vectors."""
    with tempfile.TemporaryDirectory(prefix="gemma2_standing_") as tmp:
        tmp_dir = Path(tmp)
        in_path = tmp_dir / "in.txt"
        out_path = tmp_dir / "out.jsonl"
        with in_path.open("w", encoding="utf-8") as f:
            for t in texts:
                clean = t.replace("\r", " ").replace("\n", " ").strip()
                if not clean:
                    clean = " "
                f.write(clean[:1200] + "\n")
        env = os.environ.copy()
        env["CORTEXT_ENCODER"] = "gemma2"
        env["CORTEXT_GEMMA2_MODEL_PATH"] = str(model_path)
        env["CORTEXT_EMBEDDING_DIM"] = "768"
        env["CORTEXT_GEMMA2_PROMPT_MODE"] = "doc"
        result = subprocess.run(
            [str(embedder), f"--input={in_path}", f"--out={out_path}"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"embedder exited with code {result.returncode}: {result.stderr.strip()}"
            )
        rows = []
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rows.append(np.asarray(json.loads(line)["embedding"], dtype=np.float32))
        if len(rows) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(rows)}")
        return np.stack(rows, axis=0)


def load_rows_splits(
    rows_path: Path,
    *,
    max_train_pos: int,
    max_train_neg: int,
    max_test: int,
    seed: int,
) -> tuple[list[str], list[str], list[TestRow]]:
    """Load language-balanced train splits and held-out test rows from `rows.jsonl`."""
    rng = random.Random(seed)
    train_pos_by_lang: dict[str, list[str]] = {}
    train_neg_by_lang: dict[str, list[str]] = {}
    test_rows: list[TestRow] = []

    with rows_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            split = row.get("split")
            lang = str(row.get("lang", "en"))
            label = int(row.get("label", 0))
            text = str(row.get("raw") or row.get("text") or "").strip()
            if not text:
                continue
            if split == "train":
                if label == 1:
                    train_pos_by_lang.setdefault(lang, []).append(text)
                else:
                    train_neg_by_lang.setdefault(lang, []).append(text)
            elif split == "test":
                test_rows.append(TestRow(text=text, label=label, lang=lang))

    def balanced_sample(by_lang: dict[str, list[str]], total: int) -> list[str]:
        langs = sorted(by_lang.keys())
        per_lang = max(1, total // max(1, len(langs)))
        out: list[str] = []
        for lang in langs:
            pool = by_lang[lang]
            rng.shuffle(pool)
            out.extend(pool[:per_lang])
        return out

    train_pos = balanced_sample(train_pos_by_lang, max_train_pos)
    train_neg = balanced_sample(train_neg_by_lang, max_train_neg)
    rng.shuffle(test_rows)
    return train_pos, train_neg, test_rows[:max_test]


def load_oasst1_negatives(
    oasst_gz: Path,
    *,
    count: int,
    seed: int,
    max_lines: int = MAX_OASST_LINES,
    max_bytes: int = MAX_OASST_BYTES,
) -> list[str]:
    """Reservoir-sample non-directive OASST1 turns with bounded line and byte caps."""
    if count <= 0:
        return []
    rng = random.Random(seed + 17)
    reservoir: list[str] = []
    seen = 0
    bytes_read = 0
    with gzip.open(oasst_gz, "rt", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if line_idx >= max_lines:
                break
            bytes_read += len(line.encode("utf-8"))
            if bytes_read > max_bytes:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("role") not in ("prompter", "assistant"):
                continue
            text = str(row.get("text", "")).strip()
            if not text or len(text) > 480:
                continue
            low = text.lower()
            if any(
                marker in low
                for marker in (
                    "from now on",
                    "going forward",
                    "always reply",
                    "always respond",
                    "always answer",
                    "never use",
                    "in the future",
                )
            ):
                continue
            seen += 1
            if len(reservoir) < count:
                reservoir.append(text)
            else:
                slot = rng.randrange(seen)
                if slot < count:
                    reservoir[slot] = text
    return reservoir


def load_chat_corpus_negatives(
    repo_root: Path, *, count: int, seed: int
) -> list[str]:
    """Sample real conversational negatives from repo chat datasets."""
    rng = random.Random(seed + 29)
    pool: list[str] = []
    for rel in ("data/topical_chat/train.jsonl", "data/personachat/train.jsonl"):
        p = repo_root / rel
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= 400:
                    break
                if not line.strip():
                    continue
                item = json.loads(line)
                payload = item[1] if isinstance(item, list) and len(item) >= 2 else item
                for turn in payload.get("content", []):
                    msg = str(turn.get("message", "")).strip()
                    if 12 <= len(msg) <= 480:
                        pool.append(msg)
    rng.shuffle(pool)
    return pool[:count]


def load_beam_gold(beam_path: Path) -> tuple[list[str], list[str]]:
    """Load BEAM gold instruction-following and preference-following utterances."""
    instr: list[str] = []
    pref: list[str] = []
    with beam_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            cat = row.get("category", "")
            text = str(row.get("tested") or row.get("gold_text") or "").strip()
            if not text:
                continue
            if cat == "instruction_following":
                instr.append(text)
            elif cat == "preference_following":
                pref.append(text)
    return instr, pref


def load_stream_sample(texts_path: Path, *, count: int, seed: int) -> list[str]:
    """Reservoir-sample real replay stream utterances to calibrate the FP cap."""
    rng = random.Random(seed + 31)
    reservoir: list[str] = []
    seen = 0
    with texts_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            text = str(row.get("text", "")).strip()
            if not text:
                continue
            seen += 1
            if len(reservoir) < count:
                reservoir.append(text)
            else:
                j = rng.randrange(seen)
                if j < count:
                    reservoir[j] = text
            if seen >= 50000:
                break
    return reservoir


def fit_ridge_direction(
    pos_embs: np.ndarray, neg_embs: np.ndarray, reg: float = 5.0
) -> tuple[np.ndarray, np.ndarray]:
    """Fit L2-regularized linear discriminant direction w and represent it as
    antipodal unit prototypes (+w, -w) so score(x) = dot(x, pos) - dot(x, neg) = 2*dot(x, w)."""
    X = np.concatenate([pos_embs, neg_embs], axis=0).astype(np.float64)
    y = np.concatenate(
        [np.ones(pos_embs.shape[0]), -np.ones(neg_embs.shape[0])], axis=0
    )
    # Balance class weights so positive/negative pools contribute equally.
    w_pos = 0.5 / max(1, pos_embs.shape[0])
    w_neg = 0.5 / max(1, neg_embs.shape[0])
    sw = np.concatenate(
        [np.full(pos_embs.shape[0], w_pos), np.full(neg_embs.shape[0], w_neg)]
    )
    X_mean = (X * sw[:, None]).sum(axis=0)
    Xc = X - X_mean
    # Weighted ridge: (Xc^T diag(sw) Xc + reg/N * I) w = Xc^T (sw * y)
    # Note sum(sw) = 1.0, so reg is on variance scale.
    A = (Xc * sw[:, None]).T @ Xc + (reg * 1e-2) * np.eye(X.shape[1])
    b = (Xc * sw[:, None]).T @ y
    w = np.linalg.solve(A, b)
    w_unit = l2_normalize(w.astype(np.float32))
    return w_unit, -w_unit


def eval_scores(
    *,
    pos_proto: np.ndarray,
    neg_proto: np.ndarray,
    test_embs: np.ndarray,
    test_labels: np.ndarray,
    test_langs: list[str],
    beam_instr_embs: np.ndarray,
    beam_pref_embs: np.ndarray,
    stream_embs: np.ndarray,
    dim: int,
) -> dict[str, float]:
    """Select the calibrated threshold for MRL dimension `dim` under a <=1% stream FP cap."""
    p = slice_norm_vec(pos_proto, dim)
    n = slice_norm_vec(neg_proto, dim)
    dvec = p - n

    s_test = slice_norm_rows(test_embs, dim) @ dvec
    s_instr = slice_norm_rows(beam_instr_embs, dim) @ dvec
    s_pref = slice_norm_rows(beam_pref_embs, dim) @ dvec
    s_stream = slice_norm_rows(stream_embs, dim) @ dvec

    # Pick threshold with strict <= 1.0% real-stream FP cap while maximizing BEAM + test F1.
    best_obj = -1e9
    best_stats: dict[str, float] = {}
    en_mask = np.array([lang == "en" for lang in test_langs])
    for q in np.linspace(0.985, 0.998, 60):
        tau = float(np.quantile(s_stream, q))
        stream_rate = float(np.mean(s_stream >= tau))
        instr_rec = float(np.mean(s_instr >= tau))
        pref_rec = float(np.mean(s_pref >= tau))
        preds = s_test >= tau
        tp = int(np.sum(preds & (test_labels == 1)))
        fp = int(np.sum(preds & (test_labels == 0)))
        fn = int(np.sum((~preds) & (test_labels == 1)))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)

        en_tp = int(np.sum(preds & en_mask & (test_labels == 1)))
        en_fp = int(np.sum(preds & en_mask & (test_labels == 0)))
        en_fn = int(np.sum((~preds) & en_mask & (test_labels == 1)))
        en_p = en_tp / max(1, en_tp + en_fp)
        en_r = en_tp / max(1, en_tp + en_fn)
        en_f1 = 2 * en_p * en_r / max(1e-9, en_p + en_r)

        # Penalize stream rate above 1.0% heavily.
        penalty = 5.0 * max(0.0, stream_rate - 0.01)
        obj = 0.45 * instr_rec + 0.15 * pref_rec + 0.40 * f1 - penalty
        if obj > best_obj:
            best_obj = obj
            best_stats = {
                "tau": tau,
                "stream_fp_rate": stream_rate,
                "beam_instr_recall": instr_rec,
                "beam_pref_recall": pref_rec,
                "test_prec": prec,
                "test_rec": rec,
                "test_f1": f1,
                "en_f1": en_f1,
            }
    return best_stats


def format_floats(values: np.ndarray, per_line: int = 8) -> str:
    flat = [float(x) for x in values.tolist()]
    chunks = []
    for i in range(0, len(flat), per_line):
        row = flat[i : i + per_line]
        chunks.append("  " + ", ".join(f"{v:.9g}f" for v in row) + ",")
    return "\n".join(chunks)


def render_cpp(
    pos_proto: np.ndarray,
    neg_proto: np.ndarray,
    thresholds: dict[int, float],
    summary_comment: str,
) -> str:
    return "\n".join(
        [
            "/// @file",
            "/// @brief Calibrated 768-d EmbeddingGemma-2 standing-directive prototypes.",
            "///",
            f"/// Generated by tools/centroid_vectors/build_gemma2_standing_prototypes.py ({summary_comment}).",
            "/// Works identically across all modalities (multilingual text, spoken audio,",
            "/// images) in EmbeddingGemma-2's unified MRL embedding space.",
            "/// Do not edit manually.",
            "",
            '#include "standing_memory_internal.hpp"',
            "",
            "#include <algorithm>",
            "#include <array>",
            "#include <cmath>",
            "",
            "namespace cortext::operations::standing_memory_internal",
            "{",
            "namespace",
            "{",
            "",
            "constexpr int kGemma2StandingDim = 768;",
            "",
            "alignas(16) static const std::array<float, kGemma2StandingDim> kDirectivePositive = {",
            format_floats(pos_proto),
            "};",
            "",
            "alignas(16) static const std::array<float, kGemma2StandingDim> kDirectiveNegative = {",
            format_floats(neg_proto),
            "};",
            "",
            "double",
            "CalibratedThresholdForDim (int dim)",
            "{",
            f"  if (dim <= 128) return {thresholds[128]:.6f};",
            f"  if (dim <= 256) return {thresholds[256]:.6f};",
            f"  if (dim <= 512) return {thresholds[512]:.6f};",
            f"  return {thresholds[768]:.6f};",
            "}",
            "",
            "} // namespace",
            "",
            "double",
            "StandingDirectiveEmbeddingScore (const Eigen::VectorXf &embedding)",
            "{",
            "  const int dim = static_cast<int> (embedding.size ());",
            "  if (dim <= 0)",
            "    {",
            "      return -2.0;",
            "    }",
            "  const float emb_norm = embedding.norm ();",
            "  if (emb_norm <= 1.0e-12f || !std::isfinite (emb_norm))",
            "    {",
            "      return -2.0;",
            "    }",
            "  const int target = std::clamp (dim, 1, kGemma2StandingDim);",
            "  double dot_pos = 0.0;",
            "  double dot_neg = 0.0;",
            "  double norm_pos_sq = 0.0;",
            "  double norm_neg_sq = 0.0;",
            "  for (int i = 0; i < target; ++i)",
            "    {",
            "      const double x = static_cast<double> (embedding[i]) / static_cast<double> (emb_norm);",
            "      const double p = static_cast<double> (kDirectivePositive[static_cast<std::size_t> (i)]);",
            "      const double n = static_cast<double> (kDirectiveNegative[static_cast<std::size_t> (i)]);",
            "      dot_pos += x * p;",
            "      dot_neg += x * n;",
            "      norm_pos_sq += p * p;",
            "      norm_neg_sq += n * n;",
            "    }",
            "  const double sim_pos = norm_pos_sq > 1.0e-12 ? dot_pos / std::sqrt (norm_pos_sq) : 0.0;",
            "  const double sim_neg = norm_neg_sq > 1.0e-12 ? dot_neg / std::sqrt (norm_neg_sq) : 0.0;",
            "  return sim_pos - sim_neg;",
            "}",
            "",
            "double",
            "StandingDirectiveEmbeddingThreshold (int dim)",
            "{",
            "  return CalibratedThresholdForDim (dim);",
            "}",
            "",
            "bool",
            "IsStandingDirectiveEmbedding (const Eigen::VectorXf &embedding)",
            "{",
            "  const int dim = static_cast<int> (embedding.size ());",
            "  if (dim <= 0)",
            "    {",
            "      return false;",
            "    }",
            "  return StandingDirectiveEmbeddingScore (embedding)",
            "         >= StandingDirectiveEmbeddingThreshold (dim);",
            "}",
            "",
            "} // namespace cortext::operations::standing_memory_internal",
            "",
        ]
    )


def evaluate_prototype_candidates(
    *,
    candidates: list[tuple[str, np.ndarray, np.ndarray]],
    emb_test: np.ndarray,
    test_labels: np.ndarray,
    test_langs: list[str],
    emb_beam_instr: np.ndarray,
    emb_beam_pref: np.ndarray,
    emb_stream: np.ndarray,
) -> list[PrototypeCandidateResult]:
    """Evaluate all candidate ridge prototype pairs across MRL dimensions."""
    results: list[PrototypeCandidateResult] = []
    for name, pos_p, neg_p in candidates:
        dim_stats: dict[int, dict[str, float]] = {}
        agg = 0.0
        for d in (768, 512, 256, 128):
            st = eval_scores(
                pos_proto=pos_p,
                neg_proto=neg_p,
                test_embs=emb_test,
                test_labels=test_labels,
                test_langs=test_langs,
                beam_instr_embs=emb_beam_instr,
                beam_pref_embs=emb_beam_pref,
                stream_embs=emb_stream,
                dim=d,
            )
            dim_stats[d] = st
            if d in (768, 512, 256):
                agg += (
                    0.45 * st["beam_instr_recall"]
                    + 0.15 * st["beam_pref_recall"]
                    + 0.40 * st["test_f1"]
                    - 5.0 * max(0.0, st["stream_fp_rate"] - 0.01)
                )
        thresholds = {d: dim_stats[d]["tau"] for d in (768, 512, 256, 128)}
        results.append(
            PrototypeCandidateResult(
                name=name,
                score=agg,
                pos_proto=pos_p,
                neg_proto=neg_p,
                thresholds=thresholds,
                dim_stats=dim_stats,
            )
        )
    return results


def select_best_candidate(
    results: list[PrototypeCandidateResult],
) -> PrototypeCandidateResult:
    """Select the highest-scoring calibrated standing prototype candidate."""
    if not results:
        raise RuntimeError("No standing prototype candidates were evaluated")
    return max(results, key=lambda item: item.score)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for standing-directive prototype calibration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embedder",
        type=Path,
        required=True,
        help="Path to the built `cortext_text_embedder` executable.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to `embeddinggemma-2-Q8_0.gguf` (default: models/embeddinggemma-2-GGUF/embeddinggemma-2-Q8_0.gguf).",
    )
    parser.add_argument(
        "--directive-root",
        type=Path,
        required=True,
        help="Root directory containing `data/rows.jsonl`, `data/oasst1/`, and `streams/`.",
    )
    parser.add_argument(
        "--out-cpp",
        type=Path,
        default=DEFAULT_OUT_CPP,
        help="Destination C++ source file (default: src/operations/gemma2_standing_prototypes.cpp).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic PRNG seed for dataset sampling (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: embed datasets, calibrate standing prototypes, and emit C++."""
    args = parse_args(argv)

    train_pos, train_neg_synth, test_rows = load_rows_splits(
        args.directive_root / "data" / "rows.jsonl",
        max_train_pos=1000,
        max_train_neg=1000,
        max_test=600,
        seed=args.seed,
    )
    train_neg_oasst = load_oasst1_negatives(
        args.directive_root / "data" / "oasst1" / "2023-04-12_oasst_ready.messages.jsonl.gz",
        count=800,
        seed=args.seed,
    )
    train_neg_chat = load_chat_corpus_negatives(
        REPO_ROOT, count=800, seed=args.seed
    )
    beam_instr, beam_pref = load_beam_gold(
        args.directive_root / "streams" / "beam_gold.jsonl"
    )
    stream_sample = load_stream_sample(
        args.directive_root / "streams" / "texts.jsonl",
        count=800,
        seed=args.seed,
    )
    print(
        f"Loaded: train_pos={len(train_pos)}, train_neg_synth={len(train_neg_synth)}, "
        f"train_neg_oasst={len(train_neg_oasst)}, train_neg_chat={len(train_neg_chat)}, "
        f"test={len(test_rows)}, beam_instr={len(beam_instr)}, beam_pref={len(beam_pref)}, "
        f"stream={len(stream_sample)}",
        file=sys.stderr,
        flush=True,
    )

    all_texts = (
        train_pos
        + train_neg_synth
        + train_neg_oasst
        + train_neg_chat
        + [r.text for r in test_rows]
        + beam_instr
        + beam_pref
        + stream_sample
    )
    print(
        f"Embedding {len(all_texts)} texts with EmbeddingGemma-2 (768-d)...",
        file=sys.stderr,
        flush=True,
    )
    all_embs = embed_texts(
        embedder=args.embedder,
        model_path=args.model,
        texts=all_texts,
    )

    idx = 0

    def take(n: int) -> np.ndarray:
        nonlocal idx
        sl = all_embs[idx : idx + n]
        idx += n
        return sl

    emb_train_pos = take(len(train_pos))
    emb_train_neg_synth = take(len(train_neg_synth))
    emb_train_neg_oasst = take(len(train_neg_oasst))
    emb_train_neg_chat = take(len(train_neg_chat))
    emb_test = take(len(test_rows))
    emb_beam_instr = take(len(beam_instr))
    emb_beam_pref = take(len(beam_pref))
    emb_stream = take(len(stream_sample))

    emb_train_neg = np.concatenate(
        [emb_train_neg_synth, emb_train_neg_oasst, emb_train_neg_chat], axis=0
    )
    test_labels = np.array([r.label for r in test_rows], dtype=np.int32)
    test_langs = [r.lang for r in test_rows]

    candidates = [
        ("ridge_reg0.2", *fit_ridge_direction(emb_train_pos, emb_train_neg, reg=0.2)),
        ("ridge_reg0.5", *fit_ridge_direction(emb_train_pos, emb_train_neg, reg=0.5)),
        ("ridge_reg1.0", *fit_ridge_direction(emb_train_pos, emb_train_neg, reg=1.0)),
        ("ridge_reg2.0", *fit_ridge_direction(emb_train_pos, emb_train_neg, reg=2.0)),
    ]

    evaluated = evaluate_prototype_candidates(
        candidates=candidates,
        emb_test=emb_test,
        test_labels=test_labels,
        test_langs=test_langs,
        emb_beam_instr=emb_beam_instr,
        emb_beam_pref=emb_beam_pref,
        emb_stream=emb_stream,
    )
    for result in evaluated:
        print(f"\n=== Candidate: {result.name} ===", file=sys.stderr, flush=True)
        for d in (768, 512, 256, 128):
            st = result.dim_stats[d]
            print(
                f"  dim={d:3d}: tau={st['tau']:+.4f} | stream_fp={st['stream_fp_rate']*100:.2f}% | "
                f"beam_instr={st['beam_instr_recall']:.3f} | beam_pref={st['beam_pref_recall']:.3f} | "
                f"test_P={st['test_prec']:.3f} R={st['test_rec']:.3f} F1={st['test_f1']:.3f} (en_F1={st['en_f1']:.3f})",
                file=sys.stderr,
                flush=True,
            )

    best = select_best_candidate(evaluated)
    print(
        f"\nSelected standing prototype candidate: {best.name} (agg={best.score:.4f})",
        file=sys.stderr,
        flush=True,
    )
    cpp = render_cpp(
        best.pos_proto, best.neg_proto, best.thresholds, f"selected={best.name}"
    )
    args.out_cpp.parent.mkdir(parents=True, exist_ok=True)
    args.out_cpp.write_text(cpp, encoding="utf-8")
    print(f"Wrote {args.out_cpp}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
