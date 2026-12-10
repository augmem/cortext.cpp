#!/usr/bin/env python3
"""Download and verify the official EmbeddingGemma-2 Q8_0 GGUF model assets.

Asset filenames, expected byte sizes, expected SHA-256 digests, and the source
Hugging Face repository are loaded directly from `models/manifest.json` so
there is a single source of truth across downloading, sharding, and CI.

Environment variables:
  HF_TOKEN / HUGGINGFACE_HUB_TOKEN  Optional Hugging Face Bearer token sent
                                    only to the initial HTTPS origin and
                                    stripped on cross-origin redirects.

Downloads are written atomically to a secure temporary file, verified for exact
byte size (aborting early on oversize streams) and SHA-256 digest, and then
renamed into place. Existing cached files are always verified unless
`--skip-verify` is explicitly passed.

Examples:
  python3 scripts/download_model.py
  python3 scripts/download_model.py --text-only
  python3 scripts/download_model.py --output-dir /path/to/models --force
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "models"
DEFAULT_MANIFEST_PATH = REPO_ROOT / "models" / "manifest.json"
EXPECTED_SCHEMA = "augmem.cortext.models.v2"
READ_CHUNK_BYTES = 1024 * 1024
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z")
SOURCE_REPO_RE = re.compile(r"\A(?!\.\.?/)[A-Za-z0-9._-]+/(?!\.\.?\Z)[A-Za-z0-9._-]+\Z")
SAFE_SEGMENT_RE = re.compile(r"\A[A-Za-z0-9._-]+\Z")
SENSITIVE_REDIRECT_HEADERS = frozenset({"authorization", "cookie"})


class UrlOpener(Protocol):
    """Structural protocol for URL openers compatible with `urllib.request.OpenerDirector`."""

    def open(
        self,
        fullurl: urllib.request.Request,
        *,
        timeout: float | None = ...,
    ) -> Any: ...


@dataclass(frozen=True, slots=True)
class ModelAsset:
    """Validated model asset entry loaded from `models/manifest.json`."""

    filename: str
    rel_filename: str
    size: int
    sha256: str
    role: str
    required_for: tuple[str, ...]

    @property
    def text_only(self) -> bool:
        """Return True when this asset is required for text-only operation."""
        return "text" in self.required_for


@dataclass(frozen=True, slots=True)
class DownloadManifest:
    """Validated subset of `models/manifest.json` required for downloading."""

    schema: str
    source_repo: str
    subdir_name: str
    assets: tuple[ModelAsset, ...]

    @property
    def base_url(self) -> str:
        """Return the canonical HTTPS Hugging Face resolve URL for this repo."""
        return f"https://huggingface.co/{self.source_repo}/resolve/main"


def _origin_key(url: str) -> tuple[str, str, int]:
    """Return a normalized (scheme, hostname, port) origin tuple for `url`."""
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower()
    if parsed.port is not None:
        port = parsed.port
    elif scheme == "https":
        port = 443
    elif scheme == "http":
        port = 80
    else:
        port = -1
    return scheme, hostname, port


class SecureHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler enforcing HTTPS-only targets and origin-scoped secrets."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        """Validate redirect scheme and strip auth/cookies across origins."""
        resolved_url = urllib.parse.urljoin(req.full_url, newurl)
        target = urllib.parse.urlsplit(resolved_url)
        if target.scheme.lower() != "https" or not target.hostname:
            raise ValueError(f"refusing non-HTTPS redirect target: {resolved_url!r}")

        redirected = super().redirect_request(req, fp, code, msg, headers, resolved_url)
        if redirected is None:
            return None

        same_origin = _origin_key(req.full_url) == _origin_key(resolved_url)
        if not same_origin:
            for hdr_dict in (redirected.headers, redirected.unredirected_hdrs):
                for key in list(hdr_dict):
                    if key.lower() in SENSITIVE_REDIRECT_HEADERS:
                        del hdr_dict[key]
            return redirected

        # Same-origin redirect: preserve sensitive headers including those
        # attached via add_unredirected_header() as defense in depth.
        for key, value in req.unredirected_hdrs.items():
            if key.lower() in SENSITIVE_REDIRECT_HEADERS and not redirected.has_header(key):
                redirected.add_unredirected_header(key, value)
        return redirected


def build_opener() -> urllib.request.OpenerDirector:
    """Build a urllib opener equipped with `SecureHttpsRedirectHandler`."""
    return urllib.request.build_opener(SecureHttpsRedirectHandler())


def _require_positive_int(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"manifest field {field_name!r} must be a positive integer")
    return value


def _validate_manifest_relpath(raw: Any, *, field_name: str) -> PurePosixPath:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"manifest field {field_name!r} must be a non-empty string")
    if "\x00" in raw or "\\" in raw or "\r" in raw or "\n" in raw:
        raise ValueError(f"manifest field {field_name!r} contains illegal path characters: {raw!r}")
    for segment in raw.split("/"):
        if segment in ("", ".", "..") or not SAFE_SEGMENT_RE.fullmatch(segment):
            raise ValueError(f"manifest field {field_name!r} contains unsafe path segment: {raw!r}")
    posix = PurePosixPath(raw)
    if posix.is_absolute() or not posix.parts:
        raise ValueError(f"manifest field {field_name!r} must be a relative path: {raw!r}")
    return posix


def load_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> DownloadManifest:
    """Load and strictly validate `models/manifest.json` within a 4 MiB read cap."""
    resolved = manifest_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"model manifest not found: {resolved}")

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
    if schema != EXPECTED_SCHEMA:
        raise ValueError(f"unsupported manifest schema {schema!r} (expected {EXPECTED_SCHEMA!r})")

    source_repo = payload.get("source_repo")
    if (
        not isinstance(source_repo, str)
        or not SOURCE_REPO_RE.fullmatch(source_repo)
        or any(segment in (".", "..") for segment in source_repo.split("/"))
    ):
        raise ValueError(f"invalid manifest source_repo: {source_repo!r}")

    raw_assets = payload.get("assets")
    if not isinstance(raw_assets, list) or not raw_assets:
        raise ValueError(f"manifest contains no assets: {resolved}")

    parsed_assets: list[ModelAsset] = []
    subdirs: set[str] = set()
    seen_filenames: set[str] = set()

    for idx, entry in enumerate(raw_assets):
        if not isinstance(entry, dict):
            raise ValueError(f"manifest assets[{idx}] must be a JSON object")
        rel_posix = _validate_manifest_relpath(
            raw=entry.get("filename"),
            field_name=f"assets[{idx}].filename",
        )
        if len(rel_posix.parts) != 2:
            raise ValueError(
                f"manifest assets[{idx}].filename must be '<subdir>/<file>', got {str(rel_posix)!r}"
            )
        subdir, basename = rel_posix.parts[0], rel_posix.parts[1]
        subdirs.add(subdir)
        if basename in seen_filenames:
            raise ValueError(f"duplicate asset filename in manifest: {basename!r}")
        seen_filenames.add(basename)

        size = _require_positive_int(value=entry.get("size"), field_name=f"assets[{idx}].size")
        sha256 = entry.get("sha256")
        if not isinstance(sha256, str) or not SHA256_HEX_RE.fullmatch(sha256):
            raise ValueError(f"invalid sha256 for assets[{idx}]: {sha256!r}")

        role = entry.get("role")
        if not isinstance(role, str) or not role.strip():
            raise ValueError(f"invalid role for assets[{idx}]: {role!r}")

        raw_required = entry.get("required_for")
        if (
            not isinstance(raw_required, list)
            or not raw_required
            or not all(isinstance(item, str) and item.strip() for item in raw_required)
        ):
            raise ValueError(f"invalid required_for for assets[{idx}]: {raw_required!r}")

        parsed_assets.append(
            ModelAsset(
                filename=basename,
                rel_filename=str(rel_posix),
                size=size,
                sha256=sha256,
                role=role,
                required_for=tuple(raw_required),
            )
        )

    if len(subdirs) != 1:
        raise ValueError(
            f"manifest assets must share a single model subdirectory, got {sorted(subdirs)!r}"
        )

    return DownloadManifest(
        schema=schema,
        source_repo=source_repo,
        subdir_name=next(iter(subdirs)),
        assets=tuple(parsed_assets),
    )


def digest_file(path: Path) -> tuple[int, str]:
    """Return `(byte_size, sha256_hex)` for the file at `path`."""
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while True:
            block = handle.read(READ_CHUNK_BYTES)
            if not block:
                break
            hasher.update(block)
            total += len(block)
    return total, hasher.hexdigest()


def verify_file(path: Path, asset: ModelAsset) -> tuple[bool, str]:
    """Verify `path` against `asset.size` and `asset.sha256`."""
    actual_size, actual_sha = digest_file(path)
    if actual_size != asset.size or actual_sha != asset.sha256:
        return (
            False,
            f"{path}: mismatch (got size={actual_size} sha256={actual_sha}, "
            f"expected size={asset.size} sha256={asset.sha256})",
        )
    return True, f"verified {path.name} ({actual_size} bytes, sha256={actual_sha})"


def build_request(url: str, *, token: str | None = None) -> urllib.request.Request:
    """Build an HTTPS `urllib.request.Request` with optional unredirected Bearer token."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ValueError(f"refusing non-HTTPS download URL: {url!r}")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "cortext-model-downloader/3.0"},
    )
    if token is not None:
        if "\r" in token or "\n" in token:
            raise ValueError("auth token must not contain CR or LF characters")
        cleaned = token.strip()
        if cleaned:
            req.add_unredirected_header("Authorization", f"Bearer {cleaned}")
    return req


def download_asset(
    asset: ModelAsset,
    dest_dir: Path,
    *,
    base_url: str,
    force: bool,
    skip_verify: bool,
    token: str | None = None,
    opener: UrlOpener | None = None,
) -> Path:
    """Download, verify, and atomically install `asset` under `dest_dir`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / asset.filename

    if dest.is_file() and not force:
        if skip_verify:
            print(f"cached (unverified) {dest}", file=sys.stderr, flush=True)
            return dest
        ok, msg = verify_file(path=dest, asset=asset)
        if not ok:
            raise ValueError(
                f"refusing stale/corrupt cached model: {msg}\n"
                "Re-run with --force to re-download, or --skip-verify to bypass."
            )
        print(f"cached {msg}", file=sys.stderr, flush=True)
        return dest

    url = f"{base_url.rstrip('/')}/{asset.filename}"
    active_opener: UrlOpener = opener if opener is not None else build_opener()
    req = build_request(url=url, token=token)
    print(f"downloading {url} -> {dest}", file=sys.stderr, flush=True)

    tmp_path: Path | None = None
    replaced = False
    try:
        hasher = hashlib.sha256()
        total = 0
        last_reported_mib = -1

        with active_opener.open(req, timeout=120) as response:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=dest.parent,
                prefix=f".{dest.name}.",
                suffix=".tmp",
                delete=False,
            ) as out:
                tmp_path = Path(out.name)
                while True:
                    chunk = response.read(READ_CHUNK_BYTES)
                    if not chunk:
                        break
                    total += len(chunk)
                    if not skip_verify and total > asset.size:
                        raise ValueError(
                            f"download exceeded expected size for {asset.filename}: "
                            f"received {total} bytes > expected {asset.size} bytes"
                        )
                    out.write(chunk)
                    hasher.update(chunk)
                    mib = total // (16 * 1024 * 1024)
                    if mib != last_reported_mib:
                        last_reported_mib = mib
                        pct = (100.0 * total / asset.size) if asset.size > 0 else 0.0
                        print(
                            f"  {asset.filename}: {total / (1024 * 1024):.1f} / "
                            f"{asset.size / (1024 * 1024):.1f} MiB ({pct:.1f}%)",
                            file=sys.stderr,
                            flush=True,
                        )

        actual_sha = hasher.hexdigest()
        if not skip_verify and (total != asset.size or actual_sha != asset.sha256):
            raise ValueError(
                f"downloaded file verification failed for {asset.filename}: "
                f"got size={total} sha256={actual_sha}, "
                f"expected size={asset.size} sha256={asset.sha256}"
            )
        if tmp_path is None:
            raise RuntimeError(f"internal error: temp file was not created for {asset.filename}")
        os.replace(tmp_path, dest)
        replaced = True
        print(
            f"downloaded {dest} ({total} bytes, sha256={actual_sha})",
            file=sys.stderr,
            flush=True,
        )
        return dest
    except urllib.error.URLError as exc:
        raise RuntimeError(f"failed to download {url}: {exc}") from exc
    finally:
        if not replaced and tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError as exc:
                print(
                    f"warning: failed to remove temporary file {tmp_path}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the model downloader."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Environment variables:\n"
            "  HF_TOKEN / HUGGINGFACE_HUB_TOKEN  Optional Hugging Face Bearer token "
            "(sent only to the initial HTTPS origin; stripped on cross-origin redirects)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to models/manifest.json defining expected assets and checksums.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "Base directory where the manifest model subdirectory will be written "
            "(default: models)."
        ),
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
    """CLI entrypoint: load manifest, read auth token once, and download assets."""
    args = parse_args(argv)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    try:
        manifest = load_manifest(args.manifest)
        dest_dir = args.output_dir.expanduser().resolve() / manifest.subdir_name
        selected = [asset for asset in manifest.assets if (asset.text_only or not args.text_only)]
        opener = build_opener()
        for asset in selected:
            download_asset(
                asset=asset,
                dest_dir=dest_dir,
                base_url=manifest.base_url,
                force=args.force,
                skip_verify=args.skip_verify,
                token=token,
                opener=opener,
            )
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
