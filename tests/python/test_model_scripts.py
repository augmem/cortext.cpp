#!/usr/bin/env python3
"""Deterministic, hermetic unit tests for Cortext model and release scripts.

Run with `PYTHONPATH=scripts:tools/centroid_vectors python3 -m unittest discover -s tests/python`.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tarfile
import tempfile
import unittest
import urllib.request
from pathlib import Path
from typing import Any
from unittest import mock

import build_release_assets
import download_model
import run_ltm_ranking_benchmark
import shard_model

REPO_ROOT = Path(__file__).resolve().parents[2]


def _deterministic_bytes(length: int, *, step: int, bias: int) -> bytes:
    return bytes((i * step + bias) % 256 for i in range(length))


class _ChunkedResponse:
    """In-memory streaming response that tracks how many chunks were read."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks)
        self.reads = 0

    def read(self, _size: int = -1) -> bytes:
        if self.reads >= len(self._chunks):
            return b""
        data = self._chunks[self.reads]
        self.reads += 1
        return data

    def __enter__(self) -> _ChunkedResponse:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        return None


class _FakeOpener:
    """Minimal OpenerDirector stand-in for hermetic download tests."""

    def __init__(self, response: _ChunkedResponse) -> None:
        self._response = response
        self.requests: list[urllib.request.Request] = []

    def open(
        self,
        fullurl: urllib.request.Request,
        *,
        timeout: float | None = 120,
    ) -> _ChunkedResponse:
        del timeout
        self.requests.append(fullurl)
        return self._response


class DownloadModelTests(unittest.TestCase):
    """Unit tests for `scripts/download_model.py`."""

    def test_redirect_handler_rejects_non_https(self) -> None:
        handler = download_model.SecureHttpsRedirectHandler()
        req = download_model.build_request(
            "https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/main/model.gguf",
            token="hf_secret_token",
        )
        for bad_url in (
            "http://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/main/model.gguf",
            "ftp://cdn.example.com/model.gguf",
            "file:///etc/passwd",
        ):
            with self.subTest(bad_url=bad_url):
                with self.assertRaises(ValueError):
                    handler.redirect_request(req, None, 302, "Found", {}, bad_url)

    def test_redirect_handler_strips_secrets_cross_origin_and_keeps_same_origin(self) -> None:
        handler = download_model.SecureHttpsRedirectHandler()
        req = download_model.build_request(
            "https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/main/model.gguf",
            token="hf_secret_token",
        )
        req.add_header("Cookie", "session=topsecret")

        # Same-origin redirect keeps Authorization and Cookie.
        same = handler.redirect_request(
            req,
            None,
            302,
            "Found",
            {},
            "https://huggingface.co/other/path/model.gguf",
        )
        self.assertIsNotNone(same)
        assert same is not None
        self.assertEqual(same.get_header("Authorization"), "Bearer hf_secret_token")
        self.assertEqual(same.get_header("Cookie"), "session=topsecret")

        # Cross-host HTTPS redirect strips Authorization and Cookie.
        cross_host = handler.redirect_request(
            req,
            None,
            302,
            "Found",
            {},
            "https://cdn-lfs-us-1.hf.co/repos/blob/1234",
        )
        self.assertIsNotNone(cross_host)
        assert cross_host is not None
        self.assertIsNone(cross_host.get_header("Authorization"))
        self.assertIsNone(cross_host.get_header("Cookie"))
        self.assertNotIn("authorization", {k.lower() for k in cross_host.headers})
        self.assertNotIn("authorization", {k.lower() for k in cross_host.unredirected_hdrs})
        self.assertNotIn("cookie", {k.lower() for k in cross_host.headers})
        self.assertNotIn("cookie", {k.lower() for k in cross_host.unredirected_hdrs})

        # Cross-port HTTPS redirect strips Authorization and Cookie.
        cross_port = handler.redirect_request(
            req,
            None,
            302,
            "Found",
            {},
            "https://huggingface.co:8443/other/path/model.gguf",
        )
        self.assertIsNotNone(cross_port)
        assert cross_port is not None
        self.assertIsNone(cross_port.get_header("Authorization"))
        self.assertIsNone(cross_port.get_header("Cookie"))

    def test_build_request_uses_unredirected_auth_and_requires_https(self) -> None:
        req = download_model.build_request(
            "https://huggingface.co/org/repo/resolve/main/a.gguf",
            token="tok_123",
        )
        self.assertIn("Authorization", req.unredirected_hdrs)
        self.assertNotIn("Authorization", req.headers)
        with self.assertRaises(ValueError):
            download_model.build_request("http://huggingface.co/a.gguf", token="tok_123")

    def test_corrupt_cached_file_refused(self) -> None:
        payload = _deterministic_bytes(1024, step=17, bias=3)
        asset = download_model.ModelAsset(
            filename="model.gguf",
            rel_filename="sub/model.gguf",
            size=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            role="text_backbone",
            required_for=("text",),
        )
        with tempfile.TemporaryDirectory(prefix="cortext-dl-corrupt-") as tmp:
            dest_dir = Path(tmp)
            (dest_dir / asset.filename).write_bytes(b"\x00" * len(payload))
            with self.assertRaises(ValueError):
                download_model.download_asset(
                    asset=asset,
                    dest_dir=dest_dir,
                    base_url="https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/main",
                    force=False,
                    skip_verify=False,
                )

    def test_streaming_download_aborts_early_on_oversize_and_cleans_temp(self) -> None:
        expected = _deterministic_bytes(100, step=11, bias=5)
        asset = download_model.ModelAsset(
            filename="model.gguf",
            rel_filename="sub/model.gguf",
            size=len(expected),
            sha256=hashlib.sha256(expected).hexdigest(),
            role="text_backbone",
            required_for=("text",),
        )
        # Stream delivers 60 + 60 = 120 bytes (> 100); 3rd chunk must never be read.
        response = _ChunkedResponse([b"a" * 60, b"b" * 60, b"c" * 60])
        opener = _FakeOpener(response)

        with tempfile.TemporaryDirectory(prefix="cortext-dl-oversize-") as tmp:
            dest_dir = Path(tmp)
            with self.assertRaises(ValueError):
                download_model.download_asset(
                    asset=asset,
                    dest_dir=dest_dir,
                    base_url="https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/main",
                    force=True,
                    skip_verify=False,
                    token="tok_test",
                    opener=opener,
                )
            # Aborted on chunk 2 before reading chunk 3 (EOF).
            self.assertEqual(response.reads, 2)
            self.assertEqual(list(dest_dir.iterdir()), [])

    def test_source_repo_relpath_and_token_hardening(self) -> None:
        for bad_repo in (
            "./repo",
            "../repo",
            "org/.",
            "org/..",
            "org/repo\n",
            "org/repo?x=1",
            "org/repo#frag",
        ):
            with self.subTest(bad_repo=bad_repo):
                self.assertIsNone(download_model.SOURCE_REPO_RE.fullmatch(bad_repo))
        self.assertIsNotNone(
            download_model.SOURCE_REPO_RE.fullmatch("ggml-org/embeddinggemma-2-GGUF")
        )

        for bad_rel in (
            "sub/model.gguf?raw=1",
            "sub/model.gguf#frag",
            "sub/model.gguf\n",
            "sub/model.gguf\r",
            "sub/./model.gguf",
            "sub/../model.gguf",
        ):
            with self.subTest(bad_rel=bad_rel):
                with self.assertRaises(ValueError):
                    download_model._validate_manifest_relpath(raw=bad_rel, field_name="filename")

        for bad_token in ("tok\r\nX-Injected: 1", "tok\nnext", "tok\rnext"):
            with self.subTest(bad_token=bad_token):
                with self.assertRaises(ValueError):
                    download_model.build_request(
                        "https://huggingface.co/org/repo/resolve/main/a.gguf",
                        token=bad_token,
                    )

    def test_load_tracked_manifest_matches_models_manifest_json(self) -> None:
        manifest = download_model.load_manifest(REPO_ROOT / "models" / "manifest.json")
        self.assertEqual(manifest.source_repo, "ggml-org/embeddinggemma-2-GGUF")
        self.assertEqual(manifest.subdir_name, "embeddinggemma-2-GGUF")
        self.assertEqual(len(manifest.assets), 2)
        self.assertEqual(manifest.assets[0].filename, "embeddinggemma-2-Q8_0.gguf")
        self.assertTrue(manifest.assets[0].text_only)
        self.assertEqual(manifest.assets[1].filename, "mmproj-embeddinggemma-2-Q8_0.gguf")
        self.assertFalse(manifest.assets[1].text_only)


class ShardModelTests(unittest.TestCase):
    """Unit tests for `scripts/shard_model.py`."""

    def _create_synthetic_sources(self, src_dir: Path) -> tuple[bytes, bytes]:
        src_dir.mkdir(parents=True, exist_ok=True)
        payload_a = _deterministic_bytes(70_000, step=31, bias=7)
        payload_b = _deterministic_bytes(95_000, step=37, bias=13)
        (src_dir / "embeddinggemma-2-Q8_0.gguf").write_bytes(payload_a)
        (src_dir / "mmproj-embeddinggemma-2-Q8_0.gguf").write_bytes(payload_b)
        return payload_a, payload_b

    def test_deterministic_shard_and_reassemble_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cortext-shard-rt-") as tmp:
            root = Path(tmp)
            src = root / "src"
            sharded = root / "sharded"
            reassembled = root / "reassembled"
            payload_a, payload_b = self._create_synthetic_sources(src)

            shard_model.shard_models(
                output=sharded,
                manifest_only=None,
                version="3.0.0",
                chunk_size=32768,
                source_dir=src,
                verify_expected=False,
            )
            outputs = shard_model.reassemble_models(
                manifest_path=sharded / "manifest.json",
                dest_dir=reassembled,
            )
            self.assertEqual(len(outputs), 2)
            backbone_out = reassembled / "embeddinggemma-2-GGUF" / "embeddinggemma-2-Q8_0.gguf"
            mmproj_out = reassembled / "embeddinggemma-2-GGUF" / "mmproj-embeddinggemma-2-Q8_0.gguf"
            self.assertEqual(backbone_out.read_bytes(), payload_a)
            self.assertEqual(mmproj_out.read_bytes(), payload_b)

    def test_untrusted_manifest_rejects_traversal_and_unsafe_paths(self) -> None:
        bad_paths = [
            "",
            ".",
            "../escape.gguf",
            "embeddinggemma-2-GGUF/../../escape.gguf",
            "/etc/passwd",
        ]
        chunk_bytes = b"chunkdata"
        chunk_sha = hashlib.sha256(chunk_bytes).hexdigest()

        with tempfile.TemporaryDirectory(prefix="cortext-shard-trav-") as tmp:
            root = Path(tmp)
            dest = root / "dest"
            for field in ("asset", "chunk"):
                for bad in bad_paths:
                    with self.subTest(field=field, bad=bad):
                        manifest_path = root / f"manifest_{field}_{abs(hash(bad))}.json"
                        payload = {
                            "schema": shard_model.SCHEMA,
                            "cortext_version": "3.0.0",
                            "model_family": "embeddinggemma-2",
                            "source_repo": "ggml-org/embeddinggemma-2-GGUF",
                            "license": "Apache-2.0",
                            "chunk_size_bytes": 1024,
                            "note": "test",
                            "assets": [
                                {
                                    "filename": bad if field == "asset" else "sub/model.gguf",
                                    "role": "text_backbone",
                                    "required_for": ["text"],
                                    "size": len(chunk_bytes),
                                    "sha256": chunk_sha,
                                    "chunks": [
                                        {
                                            "filename": (
                                                bad if field == "chunk" else "sub/chunks/part-000"
                                            ),
                                            "size": len(chunk_bytes),
                                            "sha256": chunk_sha,
                                        }
                                    ],
                                }
                            ],
                        }
                        manifest_path.write_text(json.dumps(payload), encoding="utf-8")
                        with self.assertRaises(ValueError):
                            shard_model.reassemble_models(
                                manifest_path=manifest_path,
                                dest_dir=dest,
                            )

    def test_reassemble_rejects_truncated_corrupted_and_oversize_chunks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cortext-shard-badchunk-") as tmp:
            root = Path(tmp)
            src = root / "src"
            sharded = root / "sharded"
            self._create_synthetic_sources(src)
            shard_model.shard_models(
                output=sharded,
                manifest_only=None,
                version="3.0.0",
                chunk_size=32768,
                source_dir=src,
                verify_expected=False,
            )
            chunk0 = (
                sharded / "embeddinggemma-2-GGUF" / "chunks" / "embeddinggemma-2-Q8_0.gguf.part-000"
            )
            original = chunk0.read_bytes()

            # Truncated chunk
            chunk0.write_bytes(original[:-10])
            with self.assertRaises(ValueError):
                shard_model.reassemble_models(
                    manifest_path=sharded / "manifest.json",
                    dest_dir=root / "out_trunc",
                )

            # Corrupted chunk (same length, flipped byte)
            corrupted = bytearray(original)
            corrupted[0] ^= 0xFF
            chunk0.write_bytes(bytes(corrupted))
            with self.assertRaises(ValueError):
                shard_model.reassemble_models(
                    manifest_path=sharded / "manifest.json",
                    dest_dir=root / "out_corrupt",
                )

            # Oversize chunk (aborts immediately while streaming)
            chunk0.write_bytes(original + b"EXTRA_BYTES")
            with self.assertRaises(ValueError):
                shard_model.reassemble_models(
                    manifest_path=sharded / "manifest.json",
                    dest_dir=root / "out_over",
                )

    def test_failed_verification_preserves_existing_valid_shards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cortext-shard-preserve-") as tmp:
            root = Path(tmp)
            src = root / "src"
            sharded = root / "sharded"
            self._create_synthetic_sources(src)

            # First write valid synthetic shards with --skip-verify.
            shard_model.shard_models(
                output=sharded,
                manifest_only=None,
                version="3.0.0",
                chunk_size=32768,
                source_dir=src,
                verify_expected=False,
            )
            chunk_dir = sharded / "embeddinggemma-2-GGUF" / "chunks"
            before = {
                p.name: p.read_bytes()
                for p in sorted(chunk_dir.glob("embeddinggemma-2-Q8_0.gguf.part-*"))
            }
            self.assertGreater(len(before), 0)

            # Now overwrite source with wrong data and run WITH verify_expected=True.
            (src / "embeddinggemma-2-Q8_0.gguf").write_bytes(b"corrupted source payload")
            with self.assertRaises(ValueError):
                shard_model.shard_models(
                    output=sharded,
                    manifest_only=None,
                    version="3.0.0",
                    chunk_size=32768,
                    source_dir=src,
                    verify_expected=True,
                )

            # Pre-existing shards must be 100% intact and no staging directories left behind.
            after = {
                p.name: p.read_bytes()
                for p in sorted(chunk_dir.glob("embeddinggemma-2-Q8_0.gguf.part-*"))
            }
            self.assertEqual(after, before)
            leftover_stage = [p for p in chunk_dir.iterdir() if ".stage-" in p.name]
            self.assertEqual(leftover_stage, [])

    def test_detect_version_rejects_empty_explicit_version(self) -> None:
        with self.assertRaises(ValueError):
            shard_model.detect_version("")
        with self.assertRaises(ValueError):
            shard_model.detect_version("not-a-semver")
        self.assertEqual(shard_model.detect_version("v3.0.0"), "3.0.0")

    def test_load_manifest_rejects_duplicate_assets_and_chunk_size_mismatch(self) -> None:
        chunk_bytes = b"chunkdata"
        chunk_sha = hashlib.sha256(chunk_bytes).hexdigest()
        with tempfile.TemporaryDirectory(prefix="cortext-shard-validate-") as tmp:
            root = Path(tmp)

            # Duplicate asset basename across different relative paths.
            dup_payload = {
                "schema": shard_model.SCHEMA,
                "cortext_version": "3.0.0",
                "model_family": "embeddinggemma-2",
                "source_repo": "ggml-org/embeddinggemma-2-GGUF",
                "license": "Apache-2.0",
                "chunk_size_bytes": 1024,
                "note": "test",
                "assets": [
                    {
                        "filename": "sub/a/model.gguf",
                        "role": "text_backbone",
                        "required_for": ["text"],
                        "size": len(chunk_bytes),
                        "sha256": chunk_sha,
                        "chunks": [
                            {
                                "filename": "sub/chunks/part-000",
                                "size": len(chunk_bytes),
                                "sha256": chunk_sha,
                            }
                        ],
                    },
                    {
                        "filename": "sub/b/model.gguf",
                        "role": "multimodal_projector",
                        "required_for": ["image"],
                        "size": len(chunk_bytes),
                        "sha256": chunk_sha,
                        "chunks": [
                            {
                                "filename": "sub/chunks/part-001",
                                "size": len(chunk_bytes),
                                "sha256": chunk_sha,
                            }
                        ],
                    },
                ],
            }
            dup_path = root / "dup.json"
            dup_path.write_text(json.dumps(dup_payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                shard_model.load_manifest(dup_path)

            # Mismatched sum(chunk.size) != asset.size.
            mismatch_payload = {
                "schema": shard_model.SCHEMA,
                "cortext_version": "3.0.0",
                "model_family": "embeddinggemma-2",
                "source_repo": "ggml-org/embeddinggemma-2-GGUF",
                "license": "Apache-2.0",
                "chunk_size_bytes": 1024,
                "note": "test",
                "assets": [
                    {
                        "filename": "sub/model.gguf",
                        "role": "text_backbone",
                        "required_for": ["text"],
                        "size": len(chunk_bytes) + 5,
                        "sha256": chunk_sha,
                        "chunks": [
                            {
                                "filename": "sub/chunks/part-000",
                                "size": len(chunk_bytes),
                                "sha256": chunk_sha,
                            }
                        ],
                    }
                ],
            }
            mismatch_path = root / "mismatch.json"
            mismatch_path.write_text(json.dumps(mismatch_payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                shard_model.load_manifest(mismatch_path)


class BuildReleaseAssetsTests(unittest.TestCase):
    """Unit tests for `scripts/build_release_assets.py`."""

    def test_version_validation_rejects_traversal_and_invalid_strings(self) -> None:
        for bad in (
            "v/../../outside",
            "../outside",
            "3.0.0/../../pwn",
            "3.0",
            "3.0.0..1",
            "3.0.0;rm -rf /",
            "",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    build_release_assets.validate_version(bad)

        self.assertEqual(build_release_assets.validate_version("v3.0.0"), "3.0.0")
        self.assertEqual(build_release_assets.validate_version("3.0.1-rc.2"), "3.0.1-rc.2")

        with tempfile.TemporaryDirectory(prefix="cortext-dist-") as tmp:
            dist_dir = Path(tmp) / "dist"
            tarball = build_release_assets.resolve_default_tarball_path(
                version="v3.0.0", dist_dir=dist_dir
            )
            self.assertTrue(tarball.is_relative_to(dist_dir.resolve()))
            self.assertEqual(tarball.name, "cortext-assets-3.0.0.tar.gz")

    def test_write_tarball_rejects_symlinks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cortext-tar-sym-") as tmp:
            root = Path(tmp)
            tree = root / "tree"
            tree.mkdir()
            outside = root / "secret.txt"
            outside.write_text("secret", encoding="utf-8")
            os.symlink(outside, tree / "leak.txt")

            with self.assertRaises(ValueError):
                build_release_assets.write_tarball(
                    output=tree,
                    tarball=root / "out.tar.gz",
                )
            self.assertFalse((root / "out.tar.gz").exists())

    def test_write_tarball_is_deterministic_with_zero_metadata(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cortext-tar-repro-") as tmp:
            root = Path(tmp)
            tree = root / "tree"
            (tree / "native").mkdir(parents=True)
            (tree / "manifest.json").write_text('{"ok": true}\n', encoding="utf-8")
            (tree / "native" / "sample.bin").write_bytes(
                _deterministic_bytes(4096, step=29, bias=11)
            )

            tar_a = root / "a.tar.gz"
            tar_b = root / "b.tar.gz"
            build_release_assets.write_tarball(output=tree, tarball=tar_a)
            build_release_assets.write_tarball(output=tree, tarball=tar_b)

            raw_a = tar_a.read_bytes()
            raw_b = tar_b.read_bytes()
            # Gzip header bytes 4..8 are the 32-bit MTIME field (must be 0).
            self.assertEqual(raw_a[:2], b"\x1f\x8b")
            self.assertEqual(raw_a[4:8], b"\x00\x00\x00\x00")
            self.assertEqual(raw_a, raw_b)

            with tarfile.open(fileobj=io.BytesIO(raw_a), mode="r:gz") as tf:
                members = tf.getmembers()
                self.assertEqual(
                    [m.name for m in members],
                    ["manifest.json", "native/sample.bin"],
                )
                for member in members:
                    self.assertEqual(member.mtime, 0)
                    self.assertEqual(member.uid, 0)
                    self.assertEqual(member.gid, 0)
                    self.assertEqual(member.uname, "")
                    self.assertEqual(member.gname, "")


class BenchmarkAndMetadataTests(unittest.TestCase):
    """Hermetic unit tests for benchmark helpers and repository version SSOT."""

    def test_resolve_model_path_env_and_unset_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cortext-bench-model-") as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            fake_home.mkdir()

            explicit_model = root / "explicit.gguf"
            explicit_model.write_bytes(b"gguf")
            missing_model = root / "missing.gguf"

            with mock.patch.dict(
                os.environ,
                {"CORTEXT_GEMMA2_MODEL_PATH": str(explicit_model)},
                clear=False,
            ):
                self.assertEqual(
                    run_ltm_ranking_benchmark.resolve_model_path(),
                    explicit_model.resolve(),
                )

            with mock.patch.dict(
                os.environ,
                {"CORTEXT_GEMMA2_MODEL_PATH": str(missing_model)},
                clear=False,
            ):
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"CORTEXT_GEMMA2_MODEL_PATH is not a file",
                ):
                    run_ltm_ranking_benchmark.resolve_model_path()

            env_without_model = {
                k: v for k, v in os.environ.items() if k != "CORTEXT_GEMMA2_MODEL_PATH"
            }
            with (
                mock.patch.dict(os.environ, env_without_model, clear=True),
                mock.patch.object(Path, "home", return_value=fake_home),
            ):
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"set CORTEXT_GEMMA2_MODEL_PATH",
                ):
                    run_ltm_ranking_benchmark.resolve_model_path()

                cached_model = (
                    fake_home
                    / "Library"
                    / "Caches"
                    / "augmem"
                    / "cortext"
                    / "models"
                    / "embeddinggemma-2-GGUF"
                    / "embeddinggemma-2-Q8_0.gguf"
                )
                cached_model.parent.mkdir(parents=True)
                cached_model.write_bytes(b"cached-gguf")
                self.assertEqual(
                    run_ltm_ranking_benchmark.resolve_model_path(),
                    cached_model,
                )

    def test_pyproject_version_matches_cmake_and_manifest(self) -> None:
        pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        in_project = False
        pyproject_version: str | None = None
        for raw_line in pyproject_text.splitlines():
            line = raw_line.strip()
            if line.startswith("[") and line.endswith("]"):
                in_project = line == "[project]"
                continue
            if in_project:
                match = re.match(r'^version\s*=\s*"([^"]+)"\s*(?:#.*)?$', line)
                if match is not None:
                    pyproject_version = match.group(1)
                    break
        self.assertIsNotNone(pyproject_version, "missing [project].version in pyproject.toml")
        assert pyproject_version is not None

        cmake_text = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        cmake_match = re.search(
            r"project\s*\(\s*cortext\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+[^\s)]*)",
            cmake_text,
        )
        self.assertIsNotNone(cmake_match, "missing project(cortext VERSION ...) in CMakeLists.txt")
        assert cmake_match is not None
        cmake_version = cmake_match.group(1)

        manifest_data = json.loads(
            (REPO_ROOT / "models" / "manifest.json").read_text(encoding="utf-8")
        )
        manifest_version = manifest_data["cortext_version"]

        self.assertEqual(
            build_release_assets.validate_version(pyproject_version), pyproject_version
        )
        self.assertEqual(pyproject_version, cmake_version)
        self.assertEqual(pyproject_version, manifest_version)


if __name__ == "__main__":
    unittest.main()
