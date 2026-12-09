#!/usr/bin/env python3
"""Build and package Cortext v3 release assets (CMake natives + EmbeddingGemma-2 shards).

Ownership: multi-platform shared libraries and EmbeddingGemma-2 model shards
belong to **this repo**. Model sharding is implemented exclusively in
`scripts/shard_model.py` (with `models/manifest.json` tracked as source of truth).
Language packages (cortext.py, cortext.go, cortext.ts, plugins, ...) consume the
unpacked release tarball rather than re-sharding GGUF weights.

Layout written under `--output` (default `dist/release-assets`):

  manifest.json
  native/
    manifest.json
    linux-x86_64/libcortext.so
    linux-aarch64/libcortext.so
    macos-aarch64/libcortext.dylib
    macos-x86_64/libcortext.dylib
    windows-x86_64/cortext.dll
    [windows-aarch64/cortext.dll]
  models/
    manifest.json
    embeddinggemma-2-GGUF/chunks/embeddinggemma-2-Q8_0.gguf.part-*
    embeddinggemma-2-GGUF/chunks/mmproj-embeddinggemma-2-Q8_0.gguf.part-*

Also writes a reproducible versioned tarball + checksum next to the tree
(unless `--skip-tarball`):

  dist/cortext-assets-<version>.tar.gz
  dist/cortext-assets-<version>.tar.gz.sha256

Examples:
  python3 scripts/build_release_assets.py
  python3 scripts/build_release_assets.py --build-host --llama-cpp-prefix /path/to/llama.cpp
  python3 scripts/build_release_assets.py \
      --version 3.0.0 \
      --import-native linux-x86_64=/path/to/libcortext.so \
      --import-native macos-aarch64=/path/to/libcortext.dylib \
      --model-dir models/embeddinggemma-2-GGUF
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "dist" / "release-assets"
DEFAULT_BUILD_ROOT = REPO_ROOT / "build" / "release-assets" / "cmake"
DEFAULT_CHUNK_SIZE = 48 * 1024 * 1024  # 48 MiB
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
SCHEMA_NATIVE = "augmem.cortext.native.v2"
SCHEMA_RELEASE = "augmem.cortext.release_assets.v2"
BUILD_SYSTEM = "cmake"
VERSION_RE = re.compile(r"\A[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?\Z")


@dataclass(frozen=True, slots=True)
class PlatformSpec:
    """Platform packaging specification for a Cortext shared library."""

    package_tag: str
    artifact_name: str
    search_names: tuple[str, ...]


PLATFORMS: dict[str, PlatformSpec] = {
    "linux-x86_64": PlatformSpec(
        package_tag="linux-x86_64",
        artifact_name="libcortext.so",
        search_names=("libcortext.so",),
    ),
    "linux-aarch64": PlatformSpec(
        package_tag="linux-aarch64",
        artifact_name="libcortext.so",
        search_names=("libcortext.so",),
    ),
    "macos-aarch64": PlatformSpec(
        package_tag="macos-aarch64",
        artifact_name="libcortext.dylib",
        search_names=("libcortext.dylib",),
    ),
    "macos-x86_64": PlatformSpec(
        package_tag="macos-x86_64",
        artifact_name="libcortext.dylib",
        search_names=("libcortext.dylib",),
    ),
    "windows-x86_64": PlatformSpec(
        package_tag="windows-x86_64",
        artifact_name="cortext.dll",
        search_names=("cortext.dll", "libcortext.dll"),
    ),
    "windows-aarch64": PlatformSpec(
        package_tag="windows-aarch64",
        artifact_name="cortext.dll",
        search_names=("cortext.dll", "libcortext.dll"),
    ),
}


def run(cmd: list[str], *, cwd: Path = REPO_ROOT) -> None:
    """Run a subprocess command, logging the command line to stderr."""
    print("+ " + " ".join(cmd), file=sys.stderr, flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def digest_file(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of `path`."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_json_bounded(path: Path) -> dict[str, Any]:
    """Read and parse a JSON object from `path` with a 4 MiB size cap."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"JSON file not found: {resolved}")
    with resolved.open("rb") as handle:
        raw_bytes = handle.read(MAX_MANIFEST_BYTES + 1)
    if len(raw_bytes) > MAX_MANIFEST_BYTES:
        raise ValueError(
            f"JSON file exceeds maximum size of {MAX_MANIFEST_BYTES} bytes: {resolved}"
        )
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"failed to parse JSON file {resolved}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {resolved}")
    return payload


def write_text_atomic(*, path: Path, text: str) -> None:
    """Atomically write UTF-8 `text` to `path` via a secure temporary file."""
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
            handle.write(text)
        os.replace(tmp_path, path)
        replaced = True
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


def validate_version(raw: str) -> str:
    """Strip an optional leading `v` and strictly validate semver-like syntax."""
    if not isinstance(raw, str) or not raw:
        raise ValueError(f"invalid version string: {raw!r}")
    version = raw[1:] if raw.startswith("v") else raw
    if "/" in version or "\\" in version or ".." in version or not VERSION_RE.fullmatch(version):
        raise ValueError(
            f"invalid version string {raw!r}; expected semver matching {VERSION_RE.pattern}"
        )
    return version


def resolve_default_tarball_path(*, version: str, dist_dir: Path | None = None) -> Path:
    """Resolve `dist/cortext-assets-<version>.tar.gz` and assert containment inside `dist/`."""
    validated = validate_version(version)
    dist_root = (dist_dir if dist_dir is not None else (REPO_ROOT / "dist")).resolve()
    tarball = (dist_root / f"cortext-assets-{validated}.tar.gz").resolve()
    if tarball == dist_root or not tarball.is_relative_to(dist_root):
        raise ValueError(f"unsafe default tarball path outside {dist_root}: {tarball}")
    return tarball


def detect_version(explicit: str | None) -> str:
    """Resolve and validate the version from CLI override, CMakeLists.txt, or git tags."""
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


def detect_host_tag() -> str:
    """Detect the canonical `<os>-<arch>` package tag for the current host."""
    sys_name = platform.system().lower()
    machine = platform.machine().lower()

    if machine in ("x86_64", "amd64"):
        arch = "x86_64"
    elif machine in ("arm64", "aarch64"):
        arch = "aarch64"
    else:
        raise RuntimeError(f"unsupported host CPU architecture: {machine!r}")

    if sys_name == "darwin":
        os_tag = "macos"
    elif sys_name == "linux":
        os_tag = "linux"
    elif sys_name == "windows":
        os_tag = "windows"
    else:
        raise RuntimeError(f"unsupported host operating system: {sys_name!r}")

    tag = f"{os_tag}-{arch}"
    if tag not in PLATFORMS:
        raise RuntimeError(f"unsupported host platform tag: {tag!r}")
    return tag


def find_built_shared_library(
    *,
    build_dir: Path,
    spec: PlatformSpec,
    build_type: str,
) -> Path:
    """Locate the built Cortext shared library inside a CMake build directory."""
    candidates: list[Path] = []
    search_dirs = [
        build_dir,
        build_dir / build_type,
        build_dir / "lib",
        build_dir / "bin",
        build_dir / "bin" / build_type,
    ]
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for name in spec.search_names:
            path = directory / name
            if path.is_file():
                candidates.append(path.resolve())
    if not candidates:
        raise FileNotFoundError(f"could not locate built {spec.artifact_name} under {build_dir}")
    return candidates[0]


def build_host_native(
    *,
    build_dir: Path,
    build_type: str,
    llama_cpp_prefix: Path | None,
) -> tuple[str, Path]:
    """Configure and build the current host's Cortext shared library via CMake."""
    tag = detect_host_tag()
    spec = PLATFORMS[tag]
    cmake_bin = shutil.which("cmake")
    if not cmake_bin:
        raise RuntimeError("cmake not found in PATH")

    target_build_dir = build_dir.expanduser().resolve() / tag
    target_build_dir.mkdir(parents=True, exist_ok=True)

    configure_cmd = [
        cmake_bin,
        "-S",
        str(REPO_ROOT),
        "-B",
        str(target_build_dir),
        f"-DCMAKE_BUILD_TYPE={build_type}",
        "-DBUILD_SHARED_LIBS=ON",
        "-DBUILD_TESTING=OFF",
        "-DCORTEXT_DISABLE_OPENTELEMETRY=ON",
    ]
    if llama_cpp_prefix is not None:
        configure_cmd.append(
            f"-DCORTEXT_LLAMA_CPP_PREFIX={llama_cpp_prefix.expanduser().resolve()}"
        )

    run(configure_cmd)

    build_cmd = [
        cmake_bin,
        "--build",
        str(target_build_dir),
        "--target",
        "cortext",
        "--config",
        build_type,
        "--parallel",
    ]
    run(build_cmd)

    artifact = find_built_shared_library(
        build_dir=target_build_dir,
        spec=spec,
        build_type=build_type,
    )
    return tag, artifact


def parse_import_spec(raw: str) -> tuple[str, Path]:
    """Parse and validate a `--import-native TAG=PATH` CLI argument."""
    if "=" not in raw:
        raise ValueError(f"invalid --import-native value {raw!r}; expected <platform-tag>=<path>")
    tag, path_str = raw.split("=", 1)
    tag = tag.strip()
    if tag not in PLATFORMS:
        supported = ", ".join(sorted(PLATFORMS))
        raise ValueError(f"unknown platform tag {tag!r}; supported: {supported}")
    src = Path(path_str).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"imported native binary does not exist: {src}")
    return tag, src


def install_natives(
    *,
    output: Path,
    native_map: dict[str, Path],
    build_type: str,
) -> dict[str, object]:
    """Stage platform shared libraries under `output/native` and emit `native/manifest.json`."""
    native_root = output / "native"
    if native_root.exists():
        shutil.rmtree(native_root)
    native_root.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict[str, object]] = []
    for tag in sorted(native_map):
        spec = PLATFORMS[tag]
        src = native_map[tag]
        dest_dir = native_root / tag
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / spec.artifact_name
        shutil.copy2(src, dest)
        size = dest.stat().st_size
        sha = digest_file(dest)
        print(
            f"native {tag}: {dest} ({size / (1024 * 1024):.2f} MiB) {sha}",
            file=sys.stderr,
            flush=True,
        )
        manifest_entries.append(
            {
                "package_tag": tag,
                "artifact": spec.artifact_name,
                "size": size,
                "sha256": sha,
            }
        )

    manifest: dict[str, object] = {
        "schema": SCHEMA_NATIVE,
        "build_system": BUILD_SYSTEM,
        "build_type": build_type,
        "targets": manifest_entries,
    }
    write_text_atomic(
        path=native_root / "manifest.json",
        text=json.dumps(manifest, indent=2) + "\n",
    )
    return manifest


def shard_models(
    *,
    output: Path,
    version: str,
    chunk_size: int,
    model_dir: Path | None,
) -> None:
    """Invoke `scripts/shard_model.py` to populate `output/models`."""
    if chunk_size <= 0:
        raise ValueError(f"--chunk-size must be a positive integer (got {chunk_size})")
    models_root = output / "models"
    if models_root.exists():
        shutil.rmtree(models_root)
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "shard_model.py"),
        "--output",
        str(models_root),
        "--version",
        version,
        "--chunk-size",
        str(chunk_size),
    ]
    if model_dir is not None:
        cmd.extend(["--source-dir", str(model_dir.expanduser().resolve())])
    run(cmd)


def write_top_manifest(*, output: Path, version: str) -> None:
    """Combine `native/manifest.json` and `models/manifest.json` into top-level `manifest.json`."""
    native_manifest_path = output / "native" / "manifest.json"
    models_manifest_path = output / "models" / "manifest.json"
    if not native_manifest_path.is_file():
        raise FileNotFoundError(f"missing native manifest: {native_manifest_path}")
    if not models_manifest_path.is_file():
        raise FileNotFoundError(f"missing models manifest: {models_manifest_path}")

    native_manifest = read_json_bounded(native_manifest_path)
    models_manifest = read_json_bounded(models_manifest_path)
    payload = {
        "schema": SCHEMA_RELEASE,
        "cortext_version": version,
        "build_system": BUILD_SYSTEM,
        "layout": {
            "native": "native/",
            "models": "models/",
        },
        "native": native_manifest,
        "models": models_manifest,
    }
    write_text_atomic(
        path=output / "manifest.json",
        text=json.dumps(payload, indent=2) + "\n",
    )


def _normalize_tarinfo(info: tarfile.TarInfo) -> tarfile.TarInfo:
    """Normalize archive entry metadata so tarball output is byte-reproducible."""
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    return info


def write_tarball(*, output: Path, tarball: Path) -> None:
    """Create a reproducible, symlink-free `.tar.gz` archive of `output` at `tarball`."""
    output_root = output.expanduser().resolve()
    tarball_path = tarball.expanduser().resolve()
    tarball_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=tarball_path.parent,
            prefix=f".{tarball_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as raw_handle:
            tmp_path = Path(raw_handle.name)
            skip_paths = {tarball_path, Path(f"{tarball_path}.sha256"), tmp_path}
            # Q8_0 weights are high-entropy; compresslevel=1 keeps tarball creation
            # fast in CI while still compressing native libraries and JSON manifests.
            # Fixed filename="" and mtime=0 make gzip headers deterministic.
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw_handle,
                compresslevel=1,
                mtime=0,
            ) as gz_handle:
                with tarfile.open(fileobj=gz_handle, mode="w") as tar:
                    for path in sorted(output_root.rglob("*")):
                        if path.is_symlink():
                            raise ValueError(
                                f"refusing to include symlink in release tarball: {path}"
                            )
                        if path.is_dir():
                            continue
                        if not path.is_file():
                            continue
                        resolved = path.resolve()
                        if not resolved.is_relative_to(output_root):
                            raise ValueError(
                                f"refusing to include path outside output tree: {path}"
                            )
                        if resolved in skip_paths:
                            continue
                        tar.add(
                            path,
                            arcname=path.relative_to(output_root).as_posix(),
                            recursive=False,
                            filter=_normalize_tarinfo,
                        )
        if tmp_path is None:
            raise RuntimeError("internal error: tarball temp file was not created")
        os.replace(tmp_path, tarball_path)
        replaced = True
    finally:
        if not replaced and tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError as exc:
                print(
                    f"warning: failed to remove temp tarball {tmp_path}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
    print(
        f"wrote {tarball_path} ({tarball_path.stat().st_size / (1024 * 1024):.2f} MiB)",
        file=sys.stderr,
        flush=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for release asset packaging."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for the unpacked asset tree (default: dist/release-assets).",
    )
    parser.add_argument(
        "--version",
        default=None,
        help=(
            "Version string recorded in manifests and tarball name "
            "(default: detect from CMakeLists.txt)."
        ),
    )
    parser.add_argument(
        "--build-host",
        action="store_true",
        help=(
            "Build the current host platform's shared library via CMake "
            "(default when no --import-native is given)."
        ),
    )
    parser.add_argument(
        "--import-native",
        action="append",
        default=[],
        metavar="TAG=PATH",
        help=(
            "Import a prebuilt platform shared library (repeatable), e.g. "
            "--import-native linux-x86_64=/path/to/libcortext.so."
        ),
    )
    parser.add_argument(
        "--llama-cpp-prefix",
        type=Path,
        default=None,
        help="Optional prebuilt llama.cpp >= v1.1.0 prefix passed to CMake when building host.",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=DEFAULT_BUILD_ROOT,
        help="CMake build root for --build-host (default: build/release-assets/cmake).",
    )
    parser.add_argument(
        "--build-type",
        default="Release",
        choices=("Release", "RelWithDebInfo", "MinSizeRel", "Debug"),
        help="CMake build type for --build-host (default: Release).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing EmbeddingGemma-2 GGUFs "
            "(forwarded to scripts/shard_model.py --source-dir)."
        ),
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Model shard part size in bytes (default: {DEFAULT_CHUNK_SIZE} = 48 MiB).",
    )
    parser.add_argument(
        "--skip-natives",
        action="store_true",
        help="Skip building/importing natives (reuse existing output/native).",
    )
    parser.add_argument(
        "--skip-models",
        action="store_true",
        help="Skip sharding models (reuse existing output/models).",
    )
    parser.add_argument(
        "--skip-tarball",
        action="store_true",
        help="Do not write dist/cortext-assets-<version>.tar.gz and .sha256.",
    )
    parser.add_argument(
        "--tarball",
        type=Path,
        default=None,
        help="Override output tarball path.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building and packaging Cortext release assets."""
    args = parse_args(argv)
    try:
        version = detect_version(args.version)
        output = args.output.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        print(f"version={version}", file=sys.stderr, flush=True)
        print(f"output={output}", file=sys.stderr, flush=True)

        if args.chunk_size <= 0:
            raise ValueError(f"--chunk-size must be a positive integer (got {args.chunk_size})")

        if not args.skip_natives:
            native_map: dict[str, Path] = {}
            for spec_str in args.import_native:
                tag, path = parse_import_spec(spec_str)
                if tag in native_map:
                    raise ValueError(f"duplicate --import-native entry for tag {tag!r}")
                native_map[tag] = path

            should_build_host = args.build_host or not native_map
            if should_build_host:
                host_tag, host_artifact = build_host_native(
                    build_dir=args.build_dir,
                    build_type=args.build_type,
                    llama_cpp_prefix=args.llama_cpp_prefix,
                )
                native_map[host_tag] = host_artifact

            if not native_map:
                raise RuntimeError("no native libraries built or imported")

            install_natives(
                output=output,
                native_map=native_map,
                build_type=args.build_type,
            )
        elif not (output / "native" / "manifest.json").is_file():
            raise FileNotFoundError(
                "--skip-natives requires an existing native tree under --output"
            )

        if not args.skip_models:
            shard_models(
                output=output,
                version=version,
                chunk_size=args.chunk_size,
                model_dir=args.model_dir,
            )
        elif not (output / "models" / "manifest.json").is_file():
            raise FileNotFoundError("--skip-models requires an existing models tree under --output")

        write_top_manifest(output=output, version=version)

        if not args.skip_tarball:
            tarball = (
                args.tarball.expanduser().resolve()
                if args.tarball is not None
                else resolve_default_tarball_path(version=version)
            )
            write_tarball(output=output, tarball=tarball)
            sums = Path(f"{tarball}.sha256")
            write_text_atomic(
                path=sums,
                text=f"{digest_file(tarball)}  {tarball.name}\n",
            )
            print(f"wrote {sums}", file=sys.stderr, flush=True)

        print("release assets ready", file=sys.stderr, flush=True)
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
