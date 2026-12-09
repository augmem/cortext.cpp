#!/usr/bin/env python3
"""Download and verify the official EmbeddingGemma-2 Q8_0 GGUF model assets.

Assets are fetched from Hugging Face (`ggml-org/embeddinggemma-2-GGUF`) into
`<output-dir>/embeddinggemma-2-GGUF/`:

  - embeddinggemma-2-Q8_0.gguf        (text backbone; required for all modalities)
  - mmproj-embeddinggemma-2-Q8_0.gguf (vision + audio multimodal projector)

Downloads are written atomically to a `.tmp` file, verified for exact byte size
and SHA-256 digest, and then renamed into place. Existing cached files are
always verified unless `--skip-verify` is explicitly passed.

Examples:
  python3 scripts/download_model.py
  python3 scripts/download_model.py --text-only
  python3 scripts/download_model.py --output-dir /path/to/models --force
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "models"
SUBDIR_NAME = "embeddinggemma-2-GGUF"
BASE_URL = "https://huggingface.co/ggml-org/embeddinggemma-2-GGUF/resolve/main"
READ_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class ModelAsset:
    filename: str
    size: int
    sha256: str
    role: str
    text_only: bool


ASSETS: tuple[ModelAsset, ...] = (
    ModelAsset(
        filename="embeddinggemma-2-Q8_0.gguf",
        size=309855456,
        sha256="2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135",
        role="text_backbone",
        text_only=True,
    ),
    ModelAsset(
        filename="mmproj-embeddinggemma-2-Q8_0.gguf",
        size=554821056,
        sha256="0531309472a6bc6f4b146c3736eee7795ec9db1903c25490d3c937490cef6dd8",
        role="multimodal_projector",
        text_only=False,
    ),
)


def digest_file(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(READ_CHUNK_BYTES)
            if not block:
                break
            h.update(block)
            total += len(block)
    return total, h.hexdigest()


def verify_file(path: Path, asset: ModelAsset) -> tuple[bool, str]:
    actual_size, actual_sha = digest_file(path)
    if actual_size != asset.size or actual_sha != asset.sha256:
        return (
            False,
            f"{path}: mismatch (got size={actual_size} sha256={actual_sha}, "
            f"expected size={asset.size} sha256={asset.sha256})",
        )
    return True, f"verified {path.name} ({actual_size} bytes, sha256={actual_sha})"


def build_request(url: str) -> urllib.request.Request:
    headers = {"User-Agent": "cortext-model-downloader/3.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    return urllib.request.Request(url, headers=headers)


def download_asset(
    asset: ModelAsset,
    dest_dir: Path,
    *,
    force: bool,
    skip_verify: bool,
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / asset.filename

    if dest.is_file() and not force:
        if skip_verify:
            print(f"cached (unverified) {dest}", flush=True)
            return dest
        ok, msg = verify_file(dest, asset)
        if not ok:
            raise SystemExit(
                f"refusing stale/corrupt cached model: {msg}\n"
                f"Re-run with --force to re-download, or --skip-verify to bypass."
            )
        print(f"cached {msg}", flush=True)
        return dest

    url = f"{BASE_URL}/{asset.filename}"
    tmp = dest_dir / f".{asset.filename}.tmp.{os.getpid()}"
    print(f"downloading {url} -> {dest}", flush=True)
    try:
        req = build_request(url)
        h = hashlib.sha256()
        total = 0
        last_reported_mib = -1
        with urllib.request.urlopen(req, timeout=120) as response, tmp.open("wb") as out:
            while True:
                chunk = response.read(READ_CHUNK_BYTES)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
                total += len(chunk)
                mib = total // (16 * 1024 * 1024)
                if mib != last_reported_mib:
                    last_reported_mib = mib
                    pct = (100.0 * total / asset.size) if asset.size > 0 else 0.0
                    print(
                        f"  {asset.filename}: {total / (1024 * 1024):.1f} / "
                        f"{asset.size / (1024 * 1024):.1f} MiB ({pct:.1f}%)",
                        flush=True,
                    )
        actual_sha = h.hexdigest()
        if not skip_verify and (total != asset.size or actual_sha != asset.sha256):
            raise SystemExit(
                f"downloaded file verification failed for {asset.filename}: "
                f"got size={total} sha256={actual_sha}, "
                f"expected size={asset.size} sha256={asset.sha256}"
            )
        os.replace(tmp, dest)
        print(
            f"downloaded {dest} ({total} bytes, sha256={actual_sha})",
            flush=True,
        )
        return dest
    except urllib.error.URLError as exc:
        raise SystemExit(f"failed to download {url}: {exc}") from exc
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Base directory where {SUBDIR_NAME}/ will be written (default: models).",
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Download only the text backbone (skip mmproj multimodal projector).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if files already exist on disk.",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip SHA-256 and byte-size verification (not recommended).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dest_dir = args.output_dir.expanduser().resolve() / SUBDIR_NAME
    selected = [a for a in ASSETS if (a.text_only or not args.text_only)]
    for asset in selected:
        download_asset(
            asset,
            dest_dir,
            force=args.force,
            skip_verify=args.skip_verify,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
