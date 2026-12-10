#!/usr/bin/env python3
"""Shard, manifest, and reassemble EmbeddingGemma-2 GGUF release assets.

Ownership: this repository is the authoritative source of truth for the
EmbeddingGemma-2 model shard layout and checksums (`models/manifest.json`).
48 MiB binary chunks are shipped inside GitHub Release assets
(`cortext-assets-<version>.tar.gz`) rather than committed to Git.

Expected asset metadata, byte sizes, and SHA-256 digests are loaded directly
from tracked `models/manifest.json` rather than duplicated in code.

Layout written under `--output` (default `dist/release-assets/models`):

  manifest.json
  embeddinggemma-2-GGUF/chunks/embeddinggemma-2-Q8_0.gguf.part-000 .. part-006
  embeddinggemma-2-GGUF/chunks/mmproj-embeddinggemma-2-Q8_0.gguf.part-000 .. part-011

Examples:
  python3 scripts/shard_model.py --source-dir models/embeddinggemma-2-GGUF
  python3 scripts/shard_model.py --source-dir /path/to/models --manifest-only models/manifest.json
  python3 scripts/shard_model.py --reassemble /tmp/models \
    --manifest dist/release-assets/models/manifest.json
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "dist" / "release-assets" / "models"
DEFAULT_TRACKED_MANIFEST = REPO_ROOT / "models" / "manifest.json"
DEFAULT_CHUNK_SIZE = 48 * 1024 * 1024  # 48 MiB -> 7 + 12 parts
READ_BLOCK_BYTES = 1024 * 1024
MAX_MANIFEST_BYTES = 4 * 1024 * 1024

SCHEMA = "augmem.cortext.models.v2"
SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")
VERSION_RE = re.compile(r"\A[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?\Z")
SAFE_SEGMENT_RE = re.compile(r"\A[A-Za-z0-9._-]+\Z")


@dataclass(frozen=True, slots=True)
class ChunkSpec:
    """Validated shard chunk entry from a model manifest."""

    filename: str
    size: int
    sha256: str


@dataclass(frozen=True, slots=True)
class AssetSpec:
    """Validated model asset entry from a model manifest."""

    basename: str
    subdir_name: str
    rel_filename: str
    role: str
    required_for: tuple[str, ...]
    size: int
    sha256: str
    chunks: tuple[ChunkSpec, ...]


@dataclass(frozen=True, slots=True)
class ModelManifest:
    """Validated representation of `models/manifest.json`."""

    schema: str
    cortext_version: str
    model_family: str
    source_repo: str
    license: str
    chunk_size_bytes: int
    note: str
    subdir_name: str
    assets: tuple[AssetSpec, ...]


def _require_positive_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"manifest field {field_name!r} must be a positive integer")
    return value


def _require_nonempty_str(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"manifest field {field_name!r} must be a non-empty string")
    return value


def _require_sha256(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not SHA256_HEX_RE.fullmatch(value):
        raise ValueError(f"manifest field {field_name!r} must be a 64-char hex sha256")
    return value


def validate_safe_relpath(raw: Any, *, field_name: str) -> PurePosixPath:
    """Validate that `raw` is a clean relative POSIX path without traversal segments."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"unsafe empty path in {field_name!r}")
    if "\x00" in raw or "\\" in raw or "\r" in raw or "\n" in raw:
        raise ValueError(f"illegal path characters in {field_name!r}: {raw!r}")
    if raw.startswith("/") or Path(raw).is_absolute():
        raise ValueError(f"absolute path not permitted in {field_name!r}: {raw!r}")
    for segment in raw.split("/"):
        if segment in ("", ".", "..") or not SAFE_SEGMENT_RE.fullmatch(segment):
            raise ValueError(f"unsafe path segment in {field_name!r}: {raw!r}")
    posix = PurePosixPath(raw)
    if posix.is_absolute() or not posix.parts:
        raise ValueError(f"invalid relative path in {field_name!r}: {raw!r}")
    return posix


def resolve_contained_path(root: Path, rel: PurePosixPath, *, label: str) -> Path:
    """Resolve `root / rel` and assert strict containment strictly inside `root`."""
    resolved_root = root.resolve()
    unjoined = resolved_root.joinpath(*rel.parts)
    if unjoined.is_symlink():
        raise ValueError(f"symlink not permitted for {label}: {rel}")
    resolved = unjoined.resolve()
    if resolved == resolved_root or not resolved.is_relative_to(resolved_root):
        raise ValueError(f"unsafe {label} path escapes root: {rel}")
    return resolved


def load_manifest(manifest_path: Path) -> ModelManifest:
    """Load and strictly validate a model manifest JSON within a 4 MiB read cap."""
    resolved = manifest_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"manifest not found: {resolved}")

    with resolved.open("rb") as handle:
        raw_bytes = handle.read(MAX_MANIFEST_BYTES + 1)
    if len(raw_bytes) > MAX_MANIFEST_BYTES:
        raise ValueError(f"manifest exceeds maximum size of {MAX_MANIFEST_BYTES} bytes: {resolved}")

    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"failed to parse manifest JSON {resolved}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"manifest root must be a JSON object: {resolved}")

    schema = payload.get("schema")
    if schema != SCHEMA:
        raise ValueError(f"unsupported manifest schema: {schema!r} (expected {SCHEMA!r})")

    cortext_version = _require_nonempty_str(
        value=payload.get("cortext_version"), field_name="cortext_version"
    )
    model_family = _require_nonempty_str(
        value=payload.get("model_family"), field_name="model_family"
    )
    source_repo = _require_nonempty_str(value=payload.get("source_repo"), field_name="source_repo")
    license_id = _require_nonempty_str(value=payload.get("license"), field_name="license")
    chunk_size_bytes = _require_positive_int(
        value=payload.get("chunk_size_bytes"), field_name="chunk_size_bytes"
    )
    note = _require_nonempty_str(value=payload.get("note"), field_name="note")

    raw_assets = payload.get("assets")
    if not isinstance(raw_assets, list) or not raw_assets:
        raise ValueError(f"manifest contains no assets: {resolved}")

    parsed_assets: list[AssetSpec] = []
    subdirs: set[str] = set()
    seen_rel_filenames: set[str] = set()
    seen_basenames: set[str] = set()
    for idx, raw_asset in enumerate(raw_assets):
        if not isinstance(raw_asset, dict):
            raise ValueError(f"manifest assets[{idx}] must be a JSON object")

        rel_posix = validate_safe_relpath(
            raw=raw_asset.get("filename"), field_name=f"assets[{idx}].filename"
        )
        if len(rel_posix.parts) < 2:
            raise ValueError(
                f"manifest assets[{idx}].filename must include subdir and basename: "
                f"{str(rel_posix)!r}"
            )
        rel_str = str(rel_posix)
        subdir = rel_posix.parts[0]
        basename = rel_posix.parts[-1]
        if rel_str in seen_rel_filenames:
            raise ValueError(f"duplicate asset filename in manifest: {rel_str!r}")
        if basename in seen_basenames:
            raise ValueError(f"duplicate asset basename in manifest: {basename!r}")
        seen_rel_filenames.add(rel_str)
        seen_basenames.add(basename)
        subdirs.add(subdir)

        role = _require_nonempty_str(value=raw_asset.get("role"), field_name=f"assets[{idx}].role")
        raw_required = raw_asset.get("required_for")
        if (
            not isinstance(raw_required, list)
            or not raw_required
            or not all(isinstance(item, str) and item.strip() for item in raw_required)
        ):
            raise ValueError(f"invalid required_for for assets[{idx}]")

        asset_size = _require_positive_int(
            value=raw_asset.get("size"), field_name=f"assets[{idx}].size"
        )
        asset_sha = _require_sha256(
            value=raw_asset.get("sha256"), field_name=f"assets[{idx}].sha256"
        )

        raw_chunks = raw_asset.get("chunks")
        if not isinstance(raw_chunks, list) or not raw_chunks:
            raise ValueError(f"asset {rel_str!r} has no chunks in {resolved}")

        parsed_chunks: list[ChunkSpec] = []
        for cidx, raw_chunk in enumerate(raw_chunks):
            if not isinstance(raw_chunk, dict):
                raise ValueError(f"manifest assets[{idx}].chunks[{cidx}] must be a JSON object")
            chunk_rel = validate_safe_relpath(
                raw=raw_chunk.get("filename"),
                field_name=f"assets[{idx}].chunks[{cidx}].filename",
            )
            chunk_size = _require_positive_int(
                value=raw_chunk.get("size"),
                field_name=f"assets[{idx}].chunks[{cidx}].size",
            )
            chunk_sha = _require_sha256(
                value=raw_chunk.get("sha256"),
                field_name=f"assets[{idx}].chunks[{cidx}].sha256",
            )
            parsed_chunks.append(
                ChunkSpec(filename=str(chunk_rel), size=chunk_size, sha256=chunk_sha)
            )

        chunk_size_sum = sum(chunk.size for chunk in parsed_chunks)
        if chunk_size_sum != asset_size:
            raise ValueError(
                f"chunk size sum mismatch for {rel_str!r}: "
                f"sum(chunks)={chunk_size_sum} != asset.size={asset_size}"
            )

        parsed_assets.append(
            AssetSpec(
                basename=basename,
                subdir_name=subdir,
                rel_filename=rel_str,
                role=role,
                required_for=tuple(raw_required),
                size=asset_size,
                sha256=asset_sha,
                chunks=tuple(parsed_chunks),
            )
        )

    if len(subdirs) != 1:
        raise ValueError(
            f"manifest assets must share a single model subdirectory, got {sorted(subdirs)!r}"
        )

    return ModelManifest(
        schema=schema,
        cortext_version=cortext_version,
        model_family=model_family,
        source_repo=source_repo,
        license=license_id,
        chunk_size_bytes=chunk_size_bytes,
        note=note,
        subdir_name=next(iter(subdirs)),
        assets=tuple(parsed_assets),
    )


def validate_version(raw: str) -> str:
    """Strip an optional leading `v` and strictly validate semver-like syntax."""
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"invalid version string: {raw!r}")
    version = raw[1:] if raw.startswith("v") else raw
    if "/" in version or "\\" in version or ".." in version or not VERSION_RE.fullmatch(version):
        raise ValueError(f"invalid version string: {raw!r}")
    return version


def detect_version(explicit: str | None) -> str:
    """Resolve the cortext version from CLI override, CMakeLists.txt, or git tags."""
    if explicit is not None:
        return validate_version(explicit)
    cmake = REPO_ROOT / "CMakeLists.txt"
    if cmake.is_file():
        text = cmake.read_text(encoding="utf-8")
        match = re.search(r"project\s*\(\s*cortext[^)]*VERSION\s+([0-9.]+)", text, re.I | re.S)
        if match:
            return validate_version(match.group(1))
    try:
        out = subprocess.check_output(
            ["git", "describe", "--tags", "--abbrev=0"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            return validate_version(out)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return "0.0.0-dev"


def resolve_source_files(
    source_dir: Path | None,
    *,
    manifest: ModelManifest,
    tracked_manifest_path: Path = DEFAULT_TRACKED_MANIFEST,
) -> dict[str, Path]:
    """Locate all required GGUF files under `source_dir`, downloading if absent."""
    candidates: list[Path] = []
    if source_dir is not None:
        resolved = source_dir.expanduser().resolve()
        candidates.append(resolved)
        candidates.append(resolved / manifest.subdir_name)
    else:
        candidates.append(REPO_ROOT / "models" / manifest.subdir_name)

    for candidate in candidates:
        files = {spec.basename: candidate / spec.basename for spec in manifest.assets}
        if all(path.is_file() for path in files.values()):
            return files

    if source_dir is not None:
        download_base = source_dir.expanduser().resolve()
        if download_base.name == manifest.subdir_name:
            download_base = download_base.parent
    else:
        download_base = REPO_ROOT / "models"

    print(
        f"source GGUF assets missing; running scripts/download_model.py "
        f"--output-dir {download_base}",
        file=sys.stderr,
        flush=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "download_model.py"),
            "--manifest",
            str(tracked_manifest_path),
            "--output-dir",
            str(download_base),
        ],
        cwd=REPO_ROOT,
        check=True,
    )

    final_dir = download_base / manifest.subdir_name
    files = {spec.basename: final_dir / spec.basename for spec in manifest.assets}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"required GGUF files missing after download: {', '.join(missing)}")
    return files


def stream_shard_asset(
    *,
    spec: AssetSpec,
    source_path: Path,
    chunk_size: int,
    output_root: Path | None,
    verify_expected: bool,
) -> dict[str, object]:
    """Stream `source_path` in `chunk_size` slices, staging parts until verification succeeds."""
    if chunk_size <= 0:
        raise ValueError(f"--chunk-size must be a positive integer (got {chunk_size})")
    if not source_path.is_file():
        raise FileNotFoundError(f"source asset missing: {source_path}")

    chunk_dir: Path | None = None
    stage_dir: Path | None = None
    staged_parts: list[tuple[Path, Path]] = []

    if output_root is not None:
        chunk_dir = output_root / spec.subdir_name / "chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        stage_dir = Path(tempfile.mkdtemp(prefix=f".{spec.basename}.stage-", dir=chunk_dir))

    whole_hash = hashlib.sha256()
    whole_size = 0
    chunks: list[dict[str, object]] = []
    part_index = 0

    try:
        with source_path.open("rb") as src:
            while True:
                part_hash = hashlib.sha256()
                part_size = 0
                part_name = f"{spec.basename}.part-{part_index:03d}"
                part_rel = f"{spec.subdir_name}/chunks/{part_name}"
                staged_tmp_path: Path | None = None
                keep_staged = False

                try:
                    with contextlib.ExitStack() as stack:
                        out_handle = None
                        if stage_dir is not None:
                            out_handle = stack.enter_context(
                                tempfile.NamedTemporaryFile(
                                    mode="wb",
                                    dir=stage_dir,
                                    prefix=f".{part_name}.",
                                    suffix=".tmp",
                                    delete=False,
                                )
                            )
                            staged_tmp_path = Path(out_handle.name)

                        remaining = chunk_size
                        while remaining > 0:
                            block = src.read(min(READ_BLOCK_BYTES, remaining))
                            if not block:
                                break
                            part_hash.update(block)
                            whole_hash.update(block)
                            if out_handle is not None:
                                out_handle.write(block)
                            block_len = len(block)
                            part_size += block_len
                            whole_size += block_len
                            remaining -= block_len

                    if part_size == 0:
                        break

                    if (
                        stage_dir is not None
                        and staged_tmp_path is not None
                        and chunk_dir is not None
                    ):
                        staged_final = stage_dir / part_name
                        os.replace(staged_tmp_path, staged_final)
                        keep_staged = True
                        staged_parts.append((staged_final, chunk_dir / part_name))
                finally:
                    if not keep_staged and staged_tmp_path is not None:
                        try:
                            staged_tmp_path.unlink(missing_ok=True)
                        except OSError as exc:
                            print(
                                f"warning: failed to remove temp shard {staged_tmp_path}: {exc}",
                                file=sys.stderr,
                                flush=True,
                            )

                digest = part_hash.hexdigest()
                chunks.append(
                    {
                        "filename": part_rel,
                        "size": part_size,
                        "sha256": digest,
                    }
                )
                action = "staged" if output_root is not None else "hashed"
                print(
                    f"{action} {part_rel} ({part_size / (1024 * 1024):.2f} MiB) {digest}",
                    file=sys.stderr,
                    flush=True,
                )
                part_index += 1

        if part_index == 0:
            raise ValueError(f"source asset is empty: {source_path}")

        whole_digest = whole_hash.hexdigest()
        if verify_expected:
            if whole_size != spec.size or whole_digest != spec.sha256:
                raise ValueError(
                    f"asset verification failed for {source_path}: "
                    f"got size={whole_size} sha256={whole_digest}, "
                    f"expected size={spec.size} sha256={spec.sha256}"
                )

        # Verification passed: atomically promote staged shards into place, then prune stale parts.
        if chunk_dir is not None:
            written_names: set[str] = set()
            for staged_file, final_path in staged_parts:
                os.replace(staged_file, final_path)
                written_names.add(final_path.name)
            for existing in chunk_dir.glob(f"{spec.basename}.part-*"):
                if existing.name not in written_names:
                    existing.unlink(missing_ok=True)

        return {
            "filename": spec.rel_filename,
            "role": spec.role,
            "required_for": list(spec.required_for),
            "sha256": whole_digest,
            "size": whole_size,
            "chunks": chunks,
        }
    finally:
        if stage_dir is not None and stage_dir.exists():
            try:
                shutil.rmtree(stage_dir)
            except OSError as exc:
                print(
                    f"warning: failed to remove staging directory {stage_dir}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )


def build_manifest_payload(
    *,
    manifest: ModelManifest,
    version: str,
    chunk_size: int,
    assets: list[dict[str, object]],
) -> dict[str, object]:
    """Build the JSON-serializable manifest dictionary matching schema v2."""
    return {
        "schema": manifest.schema,
        "cortext_version": version,
        "model_family": manifest.model_family,
        "source_repo": manifest.source_repo,
        "license": manifest.license,
        "chunk_size_bytes": chunk_size,
        "note": manifest.note,
        "assets": assets,
    }


def write_json_atomic(*, path: Path, payload: dict[str, object]) -> None:
    """Atomically write formatted JSON to `path` via a secure temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(json.dumps(payload, indent=2) + "\n")
        os.replace(tmp_path, path)
        replaced = True
    finally:
        if not replaced and tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError as exc:
                print(
                    f"warning: failed to remove temp manifest {tmp_path}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )


def shard_models(
    *,
    output: Path | None,
    manifest_only: Path | None,
    version: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    source_dir: Path | None = None,
    verify_expected: bool = True,
    tracked_manifest: Path = DEFAULT_TRACKED_MANIFEST,
) -> dict[str, object]:
    """Shard all models declared in `tracked_manifest` and emit `manifest.json`."""
    if chunk_size <= 0:
        raise ValueError(f"--chunk-size must be a positive integer (got {chunk_size})")

    manifest = load_manifest(tracked_manifest)
    source_files = resolve_source_files(
        source_dir=source_dir,
        manifest=manifest,
        tracked_manifest_path=tracked_manifest,
    )
    output_root = output.expanduser().resolve() if output is not None else None
    if output_root is not None:
        output_root.mkdir(parents=True, exist_ok=True)

    asset_entries: list[dict[str, object]] = []
    for spec in manifest.assets:
        entry = stream_shard_asset(
            spec=spec,
            source_path=source_files[spec.basename],
            chunk_size=chunk_size,
            output_root=output_root,
            verify_expected=verify_expected,
        )
        asset_entries.append(entry)

    payload = build_manifest_payload(
        manifest=manifest,
        version=version,
        chunk_size=chunk_size,
        assets=asset_entries,
    )

    manifest_path = (
        manifest_only.expanduser().resolve()
        if manifest_only is not None
        else (output_root / "manifest.json" if output_root is not None else None)
    )
    if manifest_path is None:
        raise RuntimeError("internal error: no manifest destination")

    write_json_atomic(path=manifest_path, payload=payload)
    print(f"wrote {manifest_path}", file=sys.stderr, flush=True)
    for entry in asset_entries:
        chunks_obj = entry["chunks"]
        chunk_count = len(chunks_obj) if isinstance(chunks_obj, list) else 0
        print(
            f"asset {entry['filename']}: size={entry['size']} "
            f"chunks={chunk_count} sha256={entry['sha256']}",
            file=sys.stderr,
            flush=True,
        )
    return payload


def reassemble_models(*, manifest_path: Path, dest_dir: Path) -> list[Path]:
    """Reassemble and verify all assets declared in `manifest_path` into `dest_dir`."""
    resolved_manifest = manifest_path.expanduser().resolve()
    manifest = load_manifest(resolved_manifest)

    manifest_root = resolved_manifest.parent
    dest_root = dest_dir.expanduser().resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    outputs: list[Path] = []
    for asset in manifest.assets:
        rel_posix = validate_safe_relpath(raw=asset.rel_filename, field_name="asset.filename")
        dest_path = resolve_contained_path(root=dest_root, rel=rel_posix, label="asset")
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        tmp_path: Path | None = None
        replaced = False
        whole_hash = hashlib.sha256()
        whole_size = 0

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=dest_path.parent,
                prefix=f".{dest_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as out:
                tmp_path = Path(out.name)
                for chunk in asset.chunks:
                    chunk_rel = validate_safe_relpath(
                        raw=chunk.filename, field_name="chunk.filename"
                    )
                    chunk_path = resolve_contained_path(
                        root=manifest_root, rel=chunk_rel, label="chunk"
                    )
                    if not chunk_path.is_file():
                        raise FileNotFoundError(f"missing chunk file: {chunk_path}")

                    part_hash = hashlib.sha256()
                    part_size = 0
                    with chunk_path.open("rb") as inp:
                        while True:
                            block = inp.read(READ_BLOCK_BYTES)
                            if not block:
                                break
                            block_len = len(block)
                            part_size += block_len
                            whole_size += block_len
                            if part_size > chunk.size:
                                raise ValueError(
                                    f"chunk exceeds declared size for {chunk_path}: "
                                    f"read {part_size} bytes > expected {chunk.size} bytes"
                                )
                            if whole_size > asset.size:
                                raise ValueError(
                                    f"reassembled asset exceeds declared size for "
                                    f"{asset.rel_filename}: "
                                    f"read {whole_size} bytes > expected {asset.size} bytes"
                                )
                            out.write(block)
                            part_hash.update(block)
                            whole_hash.update(block)

                    part_digest = part_hash.hexdigest()
                    if part_size != chunk.size or part_digest != chunk.sha256:
                        raise ValueError(
                            f"chunk verification failed for {chunk_path}: "
                            f"got size={part_size} sha256={part_digest}, "
                            f"expected size={chunk.size} sha256={chunk.sha256}"
                        )

            whole_digest = whole_hash.hexdigest()
            if whole_size != asset.size or whole_digest != asset.sha256:
                raise ValueError(
                    f"reassembled asset verification failed for {asset.rel_filename}: "
                    f"got size={whole_size} sha256={whole_digest}, "
                    f"expected size={asset.size} sha256={asset.sha256}"
                )
            if tmp_path is None:
                raise RuntimeError(
                    f"internal error: temp file was not created for {asset.rel_filename}"
                )
            os.replace(tmp_path, dest_path)
            replaced = True
            print(
                f"reassembled {dest_path} ({whole_size} bytes, "
                f"{len(asset.chunks)} chunks, sha256={whole_digest})",
                file=sys.stderr,
                flush=True,
            )
            outputs.append(dest_path)
        finally:
            if not replaced and tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError as exc:
                    print(
                        f"warning: failed to remove temp file {tmp_path}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )

    return outputs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for model sharding, manifest generation, and reassembly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing embeddinggemma-2-Q8_0.gguf and "
            "mmproj-embeddinggemma-2-Q8_0.gguf (default: models/embeddinggemma-2-GGUF; "
            "downloads automatically if missing)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=(
            "Destination models/ root for shards + manifest "
            "(default: dist/release-assets/models)."
        ),
    )
    parser.add_argument(
        "--manifest-only",
        type=Path,
        default=None,
        help=(
            "Compute exact chunk and whole-file hashes and write ONLY this manifest JSON "
            "(no .part-* files)."
        ),
    )
    parser.add_argument(
        "--reassemble",
        type=Path,
        default=None,
        help=(
            "Reassemble and verify all assets declared in --manifest into this "
            "destination directory."
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to manifest.json (required with --reassemble).",
    )
    parser.add_argument(
        "--tracked-manifest",
        type=Path,
        default=DEFAULT_TRACKED_MANIFEST,
        help="Path to tracked source-of-truth models/manifest.json used when sharding.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Bytes per shard part (default: {DEFAULT_CHUNK_SIZE} = 48 MiB).",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="cortext_version recorded in manifest (default: detect from CMakeLists.txt).",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip expected official GGUF size/SHA-256 verification (for synthetic tests).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for sharding or reassembling model assets."""
    args = parse_args(argv)
    try:
        if args.reassemble is not None:
            if args.manifest is None:
                raise ValueError("--reassemble requires --manifest <path>")
            reassemble_models(manifest_path=args.manifest, dest_dir=args.reassemble)
            return 0

        version = detect_version(args.version)
        if args.manifest_only is not None:
            shard_models(
                output=None,
                manifest_only=args.manifest_only,
                version=version,
                chunk_size=args.chunk_size,
                source_dir=args.source_dir,
                verify_expected=not args.skip_verify,
                tracked_manifest=args.tracked_manifest,
            )
            return 0

        shard_models(
            output=args.output,
            manifest_only=None,
            version=version,
            chunk_size=args.chunk_size,
            source_dir=args.source_dir,
            verify_expected=not args.skip_verify,
            tracked_manifest=args.tracked_manifest,
        )
    except (
        ValueError,
        FileNotFoundError,
        RuntimeError,
        OSError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
