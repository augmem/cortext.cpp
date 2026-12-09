#!/usr/bin/env python3
"""Deterministic, hermetic unit tests for EmbeddingGemma-2 centroid & prototype tools.

Run with `PYTHONPATH=scripts:tools/centroid_vectors python3 -m unittest discover -s tests/python`.
"""

from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np

    HAS_NUMPY = True
except ModuleNotFoundError:
    HAS_NUMPY = False

if HAS_NUMPY:
    import build_gemma2_centroids
    import build_gemma2_standing_prototypes


@unittest.skipUnless(HAS_NUMPY, "numpy is required for centroid tool tests")
class CentroidToolsTests(unittest.TestCase):
    """Unit tests for `tools/centroid_vectors/build_gemma2_centroids.py`."""

    def test_l2_normalize_and_slice_norm(self) -> None:
        vec = np.array([3.0, 4.0, 0.0, 0.0, 12.0, 5.0], dtype=np.float32)
        normed = build_gemma2_centroids.l2_normalize(vec)
        self.assertAlmostEqual(float(np.linalg.norm(normed)), 1.0, places=5)

        zero = np.zeros(4, dtype=np.float32)
        zero_out = build_gemma2_centroids.l2_normalize(zero)
        self.assertTrue(np.all(np.isfinite(zero_out)))
        self.assertEqual(float(np.linalg.norm(zero_out)), 0.0)

        sliced = build_gemma2_centroids.slice_norm(v=vec, dim=2)
        self.assertEqual(sliced.shape, (2,))
        self.assertAlmostEqual(float(sliced[0]), 0.6, places=5)
        self.assertAlmostEqual(float(sliced[1]), 0.8, places=5)

    def test_build_centroids_and_render_cpp(self) -> None:
        dim = 768
        rng = np.random.default_rng(1234)

        train_emo_embs: dict[str, np.typing.NDArray[np.float32]] = {}
        for idx, emotion in enumerate(build_gemma2_centroids.EMOTIONS):
            base = np.zeros(dim, dtype=np.float32)
            base[idx] = 1.0
            noise = rng.normal(0.0, 0.02, size=(4, dim)).astype(np.float32)
            train_emo_embs[emotion] = base[None, :] + noise

        affect_keys = (
            "arousal_high",
            "arousal_low",
            "goal_aligned",
            "goal_unaligned",
            "violation_high",
            "violation_low",
        )
        train_aff_embs: dict[str, np.typing.NDArray[np.float32]] = {}
        for idx, key in enumerate(affect_keys):
            base = np.zeros(dim, dtype=np.float32)
            base[16 + idx] = 1.0
            noise = rng.normal(0.0, 0.02, size=(4, dim)).astype(np.float32)
            train_aff_embs[key] = base[None, :] + noise

        for contrastive in (True, False):
            with self.subTest(contrastive=contrastive):
                centroids = build_gemma2_centroids.build_centroids(
                    train_emo_embs=train_emo_embs,
                    train_aff_embs=train_aff_embs,
                    contrastive_emotions=contrastive,
                )
                self.assertEqual(len(centroids), 14)
                for key, vec in centroids.items():
                    self.assertEqual(vec.shape, (dim,), msg=key)
                    self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5, msg=key)
                self.assertTrue(
                    np.allclose(
                        centroids["valence_positive"], -centroids["valence_negative"], atol=1e-6
                    )
                )
                self.assertTrue(
                    np.allclose(centroids["goal_aligned"], -centroids["goal_unaligned"], atol=1e-6)
                )

                cpp = build_gemma2_centroids.render_cpp(
                    centroids=centroids, prompt_desc=f"contrastive={contrastive}"
                )
                self.assertIn("kGemma2ValencePositive", cpp)
                self.assertIn("kGemma2Anger", cpp)
                self.assertIn("GetEmbeddedCentroidsForDim", cpp)
                self.assertIn(f"contrastive={contrastive}", cpp)


@unittest.skipUnless(HAS_NUMPY, "numpy is required for standing prototype tests")
class StandingPrototypeToolsTests(unittest.TestCase):
    """Unit tests for `tools/centroid_vectors/build_gemma2_standing_prototypes.py`."""

    def test_load_oasst1_negatives_rejects_oversize_newline_free_line(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cortext-oasst-cap-") as tmp:
            gz_path = Path(tmp) / "giant_line.jsonl.gz"
            giant_payload = b'{"role":"prompter","text":"' + (b"x" * 4096) + b'"}'
            with gzip.open(gz_path, "wb") as handle:
                handle.write(giant_payload)

            with self.assertRaises(ValueError):
                build_gemma2_standing_prototypes.load_oasst1_negatives(
                    oasst_gz=gz_path,
                    count=5,
                    seed=42,
                    max_lines=100,
                    max_bytes=256,
                )

    def test_load_oasst1_negatives_filters_directives_and_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cortext-oasst-ok-") as tmp:
            gz_path = Path(tmp) / "oasst.jsonl.gz"
            records = [
                {"role": "prompter", "text": "From now on always reply in haiku."},
                {"role": "assistant", "text": "Sure, how can I help with your Python script?"},
                {"role": "prompter", "text": "What is the weather in Seattle today?"},
                {"role": "system", "text": "System message should be ignored."},
                {"role": "assistant", "text": "Here is a summary of your meeting notes."},
            ]
            with gzip.open(gz_path, "wb") as handle:
                for rec in records:
                    handle.write((json.dumps(rec) + "\n").encode("utf-8"))

            sample_a = build_gemma2_standing_prototypes.load_oasst1_negatives(
                oasst_gz=gz_path, count=2, seed=99
            )
            sample_b = build_gemma2_standing_prototypes.load_oasst1_negatives(
                oasst_gz=gz_path, count=2, seed=99
            )
            self.assertEqual(sample_a, sample_b)
            self.assertEqual(len(sample_a), 2)
            for text in sample_a:
                self.assertNotIn("from now on", text.lower())
                self.assertNotIn("System message", text)

    def test_load_rows_splits_bounded_reservoir_sampling_and_byte_cap(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cortext-rows-") as tmp:
            rows_path = Path(tmp) / "rows.jsonl"
            lines: list[str] = []
            for lang in ("en", "es"):
                for idx in range(25):
                    lines.append(
                        json.dumps(
                            {
                                "split": "train",
                                "lang": lang,
                                "label": 1,
                                "text": f"pos-{lang}-{idx}",
                            }
                        )
                    )
                    lines.append(
                        json.dumps(
                            {
                                "split": "train",
                                "lang": lang,
                                "label": 0,
                                "text": f"neg-{lang}-{idx}",
                            }
                        )
                    )
                    lines.append(
                        json.dumps(
                            {
                                "split": "test",
                                "lang": lang,
                                "label": idx % 2,
                                "text": f"test-{lang}-{idx}",
                            }
                        )
                    )
            rows_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            pos_a, neg_a, test_a = build_gemma2_standing_prototypes.load_rows_splits(
                rows_path=rows_path,
                max_train_pos=10,
                max_train_neg=8,
                max_test=12,
                seed=7,
            )
            pos_b, neg_b, test_b = build_gemma2_standing_prototypes.load_rows_splits(
                rows_path=rows_path,
                max_train_pos=10,
                max_train_neg=8,
                max_test=12,
                seed=7,
            )
            self.assertEqual(pos_a, pos_b)
            self.assertEqual(neg_a, neg_b)
            self.assertEqual(test_a, test_b)
            self.assertEqual(len(pos_a), 10)
            self.assertEqual(len(neg_a), 8)
            self.assertEqual(len(test_a), 12)

            # Enforcing tight byte cap rejects oversized input.
            with self.assertRaises(ValueError):
                build_gemma2_standing_prototypes.load_rows_splits(
                    rows_path=rows_path,
                    max_train_pos=10,
                    max_train_neg=8,
                    max_test=12,
                    seed=7,
                    max_bytes=64,
                )

    def test_load_beam_gold_and_stream_sample_caps(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cortext-beam-stream-") as tmp:
            root = Path(tmp)
            beam_path = root / "beam.jsonl"
            beam_lines = [
                json.dumps({"category": "instruction_following", "tested": f"instr-{i}"})
                for i in range(10)
            ] + [
                json.dumps({"category": "preference_following", "gold_text": f"pref-{i}"})
                for i in range(10)
            ]
            beam_path.write_text("\n".join(beam_lines) + "\n", encoding="utf-8")
            instr, pref = build_gemma2_standing_prototypes.load_beam_gold(
                beam_path=beam_path, max_items=4, seed=11
            )
            self.assertEqual(len(instr), 4)
            self.assertEqual(len(pref), 4)

            stream_path = root / "texts.jsonl"
            stream_lines = [json.dumps({"text": f"utterance-{i}"}) for i in range(30)]
            stream_path.write_text("\n".join(stream_lines) + "\n", encoding="utf-8")
            sampled = build_gemma2_standing_prototypes.load_stream_sample(
                texts_path=stream_path, count=5, seed=13, max_lines=20
            )
            self.assertEqual(len(sampled), 5)

            with self.assertRaises(ValueError):
                build_gemma2_standing_prototypes.load_stream_sample(
                    texts_path=stream_path, count=5, seed=13, max_bytes=32
                )

    def test_fit_ridge_direction_eval_scores_and_render_cpp(self) -> None:
        dim = 768
        rng = np.random.default_rng(2026)

        signal = np.zeros(dim, dtype=np.float32)
        signal[:128] = 1.0 / np.sqrt(128.0)

        def make_cluster(sign: float, count: int) -> np.typing.NDArray[np.float32]:
            raw = sign * signal[None, :] + rng.normal(0.0, 0.05, size=(count, dim)).astype(
                np.float32
            )
            return build_gemma2_standing_prototypes.slice_norm_rows(mat=raw, dim=dim)

        pos_train = make_cluster(1.0, 20)
        neg_train = make_cluster(-1.0, 20)
        pos_proto, neg_proto = build_gemma2_standing_prototypes.fit_ridge_direction(
            pos_embs=pos_train, neg_embs=neg_train, reg=1.0
        )

        self.assertEqual(pos_proto.shape, (dim,))
        self.assertAlmostEqual(float(np.linalg.norm(pos_proto)), 1.0, places=5)
        self.assertTrue(np.allclose(pos_proto, -neg_proto, atol=1e-6))

        test_pos = make_cluster(1.0, 10)
        test_neg = make_cluster(-1.0, 10)
        test_embs = np.concatenate([test_pos, test_neg], axis=0)
        test_labels = np.array([1] * 10 + [0] * 10, dtype=np.int32)
        test_langs = ["en"] * 5 + ["es"] * 5 + ["en"] * 5 + ["es"] * 5

        stream_embs = make_cluster(-1.0, 200)
        beam_instr = make_cluster(1.0, 8)
        beam_pref = make_cluster(1.0, 8)

        stats = build_gemma2_standing_prototypes.eval_scores(
            pos_proto=pos_proto,
            neg_proto=neg_proto,
            test_embs=test_embs,
            test_labels=test_labels,
            test_langs=test_langs,
            beam_instr_embs=beam_instr,
            beam_pref_embs=beam_pref,
            stream_embs=stream_embs,
            dim=256,
        )
        self.assertGreater(stats["test_f1"], 0.9)
        self.assertGreater(stats["beam_instr_recall"], 0.9)
        self.assertLessEqual(stats["stream_fp_rate"], 0.02)

        thresholds = {128: 0.123456, 256: 0.234567, 512: 0.345678, 768: 0.456789}
        cpp = build_gemma2_standing_prototypes.render_cpp(
            pos_proto=pos_proto,
            neg_proto=neg_proto,
            thresholds=thresholds,
            summary_comment="unit-test",
        )
        self.assertIn("kDirectivePositive", cpp)
        self.assertIn("kDirectiveNegative", cpp)
        self.assertIn("StandingDirectiveEmbeddingScore", cpp)
        self.assertIn("IsStandingDirectiveEmbedding", cpp)
        self.assertIn("0.123456", cpp)
        self.assertIn("0.456789", cpp)


if __name__ == "__main__":
    unittest.main()
