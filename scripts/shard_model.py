#!/usr/bin/env python3
"""Shard, manifest, and reassemble EmbeddingGemma-2 GGUF release assets.

Ownership: this repository is the authoritative source of truth for the
EmbeddingGemma-2 model shard layout and checksums (`models/manifest.json`).
48 MiB binary chunks are shipped inside GitHub Release assets
(`cortext-assets-<version>.tar.gz`) rather than committed to Git.

Layout written under `--output` (default `dist/release-assets/models`):

  manifest.json
  embeddinggemma-2-GGUF/chunks/embeddinggemma-2-Q8_0.gguf.part-000 .. part-006
  embeddinggemma-2-GGUF/chunks/mmproj-embeddinggemma-2-Q8_0.gguf.part-000 .. part-011

Examples:
  python3 scripts/shard_model.py --source-dir models/embeddinggemma-2-GGUF
  python3 scripts/shard_model.py --source-dir /path/to/models --manifest-only models/manifest.json
  python3 scripts/shard_model.py --reassemble /tmp/models --manifest dist/release-assets/models/manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "dist" / "release-assets" / "models"
DEFAULT_SOURCE_DIR = REPO_ROOT / "models" / "embeddinggemma-2-GGUF"
DEFAULT_CHUNK_SIZE = 48 * 1024 * 1024  # 48 MiB -> 7 + 12 parts
READ_BLOCK_BYTES = 1024 * 1024

SCHEMA = "augmem.cortext.models.v2"
MODEL_FAMILY = "embeddinggemma-2"
SOURCE_REPO = "ggml-org/embeddinggemma-2-GGUF"
LICENSE = "Apache-2.0"
SUBDIR_NAME = "embeddinggemma-2-GGUF"
MANIFEST_NOTE = (
    "48 MiB EmbeddingGemma-2 GGUF shards are published in GitHub Release assets "
    "(cortext-assets-<version>.tar.gz) and are NOT committed to Git. "
    "This tracked models/manifest.json is the authoritative schema and checksum "
    "source of truth for release packaging and language-binding reassembly."
)


@dataclass(frozen=True, slots=True)
class AssetSpec:
    basename: str
    rel_filename: str
    role: str
    required_for: tuple[str, ...]
    expected_size: int
    expected_sha256: str


ASSET_SPECS: tuple[AssetSpec, ...] = (
    AssetSpec(
        basename="embeddinggemma-2-Q8_0.gguf",
        rel_filename=f"{SUBDIR_NAME}/embeddinggemma-2-Q8_0.gguf",
        role="text_backbone",
        required_for=("text", "image", "audio"),
        expected_size=309855456,
        expected_sha256="2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135",
    ),
    AssetSpec(
        basename="mmproj-embeddinggemma-2-Q8_0.gguf",
        rel_filename=f"{SUBDIR_NAME}/mmproj-embeddinggemma-2-Q8_0.gguf",
        role="multimodal_projector",
        required_for=("image", "audio"),
        expected_size=554821056,
        expected_sha256="0531309472a6bc6f4b146c3736eee7795ec9db1903c25490d3c937490cef6dd8",
    ),
)


def detect_version(explicit: str | None) -> str:
    if explicit:
        return explicit.lstrip("v")
    cmake = REPO_ROOT / "CMakeLists.txt"
    if cmake.is_file():
        text = cmake.read_text(encoding="utf-8")
        m = re.search(
            r"project\s*\(\s*cortext[^)]*VERSION\s+([0-9.]+)", text, re.I | re.S
        )
        if m:
            return m.group(1)
    try:
        out = subprocess.check_output(
            ["git", "describe", "--tags", "--abbrev=0"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            return out.lstrip("v")
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return "0.0.0-dev"


def resolve_source_files(source_dir: Path | None) -> dict[str, Path]:
    """Locate both required GGUF files under `source_dir`, downloading if absent."""
    candidates: list[Path] = []
    if source_dir is not None:
        resolved = source_dir.expanduser().resolve()
        candidates.append(resolved)
        candidates.append(resolved / SUBDIR_NAME)
    else:
        candidates.append(DEFAULT_SOURCE_DIR)

    for candidate in candidates:
        files = {spec.basename: candidate / spec.basename for spec in ASSET_SPECS}
        if all(path.is_file() for path in files.values()):
            return files

    # Missing source files: download via scripts/download_model.py.
    if source_dir is not None:
        download_base = source_dir.expanduser().resolve()
        if download_base.name == SUBDIR_NAME:
            download_base = download_base.parent
    else:
        download_base = REPO_ROOT / "models"

    print(
        f"source GGUF assets missing; running scripts/download_model.py "
        f"--output-dir {download_base}",
        flush=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "download_model.py"),
            "--output-dir",
            str(download_base),
        ],
        cwd=REPO_ROOT,
        check=True,
    )

    final_dir = download_base / SUBDIR_NAME
    files = {spec.basename: final_dir / spec.basename for spec in ASSET_SPECS}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"required GGUF files missing after download: {', '.join(missing)}")
    return files


def stream_shard_asset(
    spec: AssetSpec,
    source_path: Path,
    *,
    chunk_size: int,
    output_root: Path | None,
    verify_expected: bool,
) -> dict[str, object]:
    """Stream `source_path` in `chunk_size` slices, computing hashes and optionally writing parts."""
    if not source_path.is_file():
        raise SystemExit(f"source asset missing: {source_path}")

    chunk_dir: Path | None = None
    if output_root is not None:
        chunk_dir = output_root / SUBDIR_NAME / "chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        for stale in chunk_dir.glob(f"{spec.basename}.part-*"):
            stale.unlink()

    whole_hash = hashlib.sha256()
    whole_size = 0
    chunks: list[dict[str, object]] = []
    part_index = 0

    with source_path.open("rb") as src:
        while True:
            part_hash = hashlib.sha256()
            part_size = 0
            part_name = f"{spec.basename}.part-{part_index:03d}"
            part_rel = f"{SUBDIR_NAME}/chunks/{part_name}"
            part_path = (output_root / part_rel) if output_root is not None else None
            part_tmp = (
                (part_path.parent / f".{part_name}.tmp.{os.getpid()}")
                if part_path is not None
                else None
            )

            out_handle = part_tmp.open("wb") if part_tmp is not None else None
            try:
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
            finally:
                if out_handle is not None:
                    out_handle.close()

            if part_size == 0:
                if part_tmp is not None and part_tmp.exists():
                    part_tmp.unlink()
                break

            if part_tmp is not None and part_path is not None:
                os.replace(part_tmp, part_path)

            digest = part_hash.hexdigest()
            chunks.append(
                {
                    "filename": part_rel,
                    "size": part_size,
                    "sha256": digest,
                }
            )
            action = "wrote" if output_root is not None else "hashed"
            print(
                f"{action} {part_rel} ({part_size / (1024 * 1024):.2f} MiB) {digest}",
                flush=True,
            )
            part_index += 1

    if part_index == 0:
        raise SystemExit(f"source asset is empty: {source_path}")

    whole_digest = whole_hash.hexdigest()
    if verify_expected:
        if whole_size != spec.expected_size or whole_digest != spec.expected_sha256:
            raise SystemExit(
                f"asset verification failed for {source_path}: "
                f"got size={whole_size} sha256={whole_digest}, "
                f"expected size={spec.expected_size} sha256={spec.expected_sha256}"
            )

    return {
        "filename": spec.rel_filename,
        "role": spec.role,
        "required_for": list(spec.required_for),
        "sha256": whole_digest,
        "size": whole_size,
        "chunks": chunks,
    }


def build_manifest_payload(
    *,
    version: str,
    chunk_size: int,
    assets: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "schema": SCHEMA,
        "cortext_version": version,
        "model_family": MODEL_FAMILY,
        "source_repo": SOURCE_REPO,
        "license": LICENSE,
        "chunk_size_bytes": chunk_size,
        "note": MANIFEST_NOTE,
        "assets": assets,
    }


def write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def shard_models(
    *,
    output: Path | None,
    manifest_only: Path | None,
    version: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    source_dir: Path | None = None,
    verify_expected: bool = True,
) -> dict[str, object]:
    if chunk_size <= 0:
        raise SystemExit(f"--chunk-size must be a positive integer (got {chunk_size})")

    source_files = resolve_source_files(source_dir)
    output_root = output.expanduser().resolve() if output is not None else None
    if output_root is not None:
        output_root.mkdir(parents=True, exist_ok=True)

    asset_entries: list[dict[str, object]] = []
    for spec in ASSET_SPECS:
        entry = stream_shard_asset(
            spec,
            source_files[spec.basename],
            chunk_size=chunk_size,
            output_root=output_root,
            verify_expected=verify_expected,
        )
        asset_entries.append(entry)

    payload = build_manifest_payload(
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
        raise SystemExit("internal error: no manifest destination")

    write_json_atomic(manifest_path, payload)
    print(f"wrote {manifest_path}", flush=True)
    for entry in asset_entries:
        print(
            f"asset {entry['filename']}: size={entry['size']} "
            f"chunks={len(entry['chunks'])} sha256={entry['sha256']}",
            flush=True,
        )
    return payload


def reassemble_models(manifest_path: Path, dest_dir: Path) -> list[Path]:
    """Reassemble and verify all assets declared in `manifest_path` into `dest_dir`."""
    manifest_path = manifest_path.expanduser().resolve()
    if not manifest_path.is_file():
        raise SystemExit(f"manifest not found: {manifest_path}")

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema") != SCHEMA:
        raise SystemExit(
            f"unsupported manifest schema: {payload.get('schema')!r} (expected {SCHEMA!r})"
        )

    assets = payload.get("assets")
    if not isinstance(assets, list) or not assets:
        raise SystemExit(f"manifest contains no assets: {manifest_path}")

    manifest_root = manifest_path.parent
    dest_root = dest_dir.expanduser().resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    outputs: list[Path] = []
    for asset in assets:
        rel_filename = str(asset["filename"])
        expected_size = int(asset["size"])
        expected_sha = str(asset["sha256"])
        chunks = asset.get("chunks")
        if not isinstance(chunks, list) or not chunks:
            raise SystemExit(f"asset {rel_filename} has no chunks in {manifest_path}")

        dest_path = (dest_root / rel_filename).resolve()
        if not dest_path.is_relative_to(dest_root):
            raise SystemExit(f"unsafe asset path outside destination: {rel_filename}")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.parent / f".{dest_path.name}.tmp.{os.getpid()}"

        whole_hash = hashlib.sha256()
        whole_size = 0
        try:
            with tmp_path.open("wb") as out:
                for chunk in chunks:
                    chunk_rel = str(chunk["filename"])
                    chunk_expected_size = int(chunk["size"])
                    chunk_expected_sha = str(chunk["sha256"])
                    chunk_path = (manifest_root / chunk_rel).resolve()
                    if not chunk_path.is_relative_to(manifest_root):
                        raise SystemExit(f"unsafe chunk path: {chunk_rel}")
                    if not chunk_path.is_file():
                        raise SystemExit(f"missing chunk file: {chunk_path}")

                    part_hash = hashlib.sha256()
                    part_size = 0
                    with chunk_path.open("rb") as inp:
                        while True:
                            block = inp.read(READ_BLOCK_BYTES)
                            if not block:
                                break
                            out.write(block)
                            part_hash.update(block)
                            whole_hash.update(block)
                            part_size += len(block)
                            whole_size += len(block)

                    part_digest = part_hash.hexdigest()
                    if part_size != chunk_expected_size or part_digest != chunk_expected_sha:
                        raise SystemExit(
                            f"chunk verification failed for {chunk_path}: "
                            f"got size={part_size} sha256={part_digest}, "
                            f"expected size={chunk_expected_size} sha256={chunk_expected_sha}"
                        )

            whole_digest = whole_hash.hexdigest()
            if whole_size != expected_size or whole_digest != expected_sha:
                raise SystemExit(
                    f"reassembled asset verification failed for {rel_filename}: "
                    f"got size={whole_size} sha256={whole_digest}, "
                    f"expected size={expected_size} sha256={expected_sha}"
                )
            os.replace(tmp_path, dest_path)
            print(
                f"reassembled {dest_path} ({whole_size} bytes, "
                f"{len(chunks)} chunks, sha256={whole_digest})",
                flush=True,
            )
            outputs.append(dest_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    return outputs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
        help="Destination models/ root for shards + manifest (default: dist/release-assets/models).",
    )
    parser.add_argument(
        "--manifest-only",
        type=Path,
        default=None,
        help="Compute exact chunk and whole-file hashes and write ONLY this manifest JSON (no .part-* files).",
    )
    parser.add_argument(
        "--reassemble",
        type=Path,
        default=None,
        help="Reassemble and verify all assets declared in --manifest into this destination directory.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to manifest.json (required with --reassemble).",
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
    args = parse_args(argv)

    if args.reassemble is not None:
        if args.manifest is None:
            raise SystemExit("--reassemble requires --manifest <path>")
        reassemble_models(args.manifest, args.reassemble)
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
        )
        return 0

    shard_models(
        output=args.output,
        manifest_only=None,
        version=version,
        chunk_size=args.chunk_size,
        source_dir=args.source_dir,
        verify_expected=not args.skip_verify,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
