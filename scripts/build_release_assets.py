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

Also writes a versioned tarball + checksum next to the tree (unless `--skip-tarball`):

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
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "dist" / "release-assets"
DEFAULT_BUILD_ROOT = REPO_ROOT / "build" / "release-assets" / "cmake"
DEFAULT_CHUNK_SIZE = 48 * 1024 * 1024  # 48 MiB
SCHEMA_NATIVE = "augmem.cortext.native.v2"
SCHEMA_RELEASE = "augmem.cortext.release_assets.v2"
BUILD_SYSTEM = "cmake"


@dataclass(frozen=True, slots=True)
class PlatformSpec:
    package_tag: str
    artifact_name: str
    search_names: tuple[str, ...]


PLATFORMS: dict[str, PlatformSpec] = {
    "linux-x86_64": PlatformSpec(
        "linux-x86_64", "libcortext.so", ("libcortext.so",)
    ),
    "linux-aarch64": PlatformSpec(
        "linux-aarch64", "libcortext.so", ("libcortext.so",)
    ),
    "macos-aarch64": PlatformSpec(
        "macos-aarch64", "libcortext.dylib", ("libcortext.dylib",)
    ),
    "macos-x86_64": PlatformSpec(
        "macos-x86_64", "libcortext.dylib", ("libcortext.dylib",)
    ),
    "windows-x86_64": PlatformSpec(
        "windows-x86_64", "cortext.dll", ("cortext.dll", "libcortext.dll")
    ),
    "windows-aarch64": PlatformSpec(
        "windows-aarch64", "cortext.dll", ("cortext.dll", "libcortext.dll")
    ),
}


def run(cmd: list[str], *, cwd: Path = REPO_ROOT) -> None:
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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


def detect_host_tag() -> str:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()

    if machine in ("x86_64", "amd64"):
        arch = "x86_64"
    elif machine in ("arm64", "aarch64"):
        arch = "aarch64"
    else:
        raise SystemExit(f"unsupported host CPU architecture: {machine!r}")

    if sys_name == "darwin":
        os_tag = "macos"
    elif sys_name == "linux":
        os_tag = "linux"
    elif sys_name == "windows":
        os_tag = "windows"
    else:
        raise SystemExit(f"unsupported host operating system: {sys_name!r}")

    tag = f"{os_tag}-{arch}"
    if tag not in PLATFORMS:
        raise SystemExit(f"unsupported host platform tag: {tag!r}")
    return tag


def find_built_shared_library(build_dir: Path, spec: PlatformSpec, build_type: str) -> Path:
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
        raise FileNotFoundError(
            f"could not locate built {spec.artifact_name} under {build_dir}"
        )
    return candidates[0]


def build_host_native(
    *,
    build_dir: Path,
    build_type: str,
    llama_cpp_prefix: Path | None,
) -> tuple[str, Path]:
    tag = detect_host_tag()
    spec = PLATFORMS[tag]
    cmake_bin = shutil.which("cmake")
    if not cmake_bin:
        raise SystemExit("cmake not found in PATH")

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

    artifact = find_built_shared_library(target_build_dir, spec, build_type)
    return tag, artifact


def parse_import_spec(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise SystemExit(
            f"invalid --import-native value {raw!r}; expected <platform-tag>=<path>"
        )
    tag, path_str = raw.split("=", 1)
    tag = tag.strip()
    if tag not in PLATFORMS:
        supported = ", ".join(sorted(PLATFORMS))
        raise SystemExit(f"unknown platform tag {tag!r}; supported: {supported}")
    src = Path(path_str).expanduser().resolve()
    if not src.is_file():
        raise SystemExit(f"imported native binary does not exist: {src}")
    return tag, src


def install_natives(
    output: Path,
    native_map: dict[str, Path],
    *,
    build_type: str,
) -> dict[str, object]:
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

    manifest = {
        "schema": SCHEMA_NATIVE,
        "build_system": BUILD_SYSTEM,
        "build_type": build_type,
        "targets": manifest_entries,
    }
    (native_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def shard_models(
    output: Path,
    *,
    version: str,
    chunk_size: int,
    model_dir: Path | None,
) -> None:
    if chunk_size <= 0:
        raise SystemExit(f"--chunk-size must be a positive integer (got {chunk_size})")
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


def write_top_manifest(output: Path, version: str) -> None:
    native_manifest_path = output / "native" / "manifest.json"
    models_manifest_path = output / "models" / "manifest.json"
    if not native_manifest_path.is_file():
        raise SystemExit(f"missing native manifest: {native_manifest_path}")
    if not models_manifest_path.is_file():
        raise SystemExit(f"missing models manifest: {models_manifest_path}")

    native_manifest = json.loads(native_manifest_path.read_text(encoding="utf-8"))
    models_manifest = json.loads(models_manifest_path.read_text(encoding="utf-8"))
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
    (output / "manifest.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def write_tarball(output: Path, tarball: Path) -> None:
    tarball = tarball.expanduser().resolve()
    tarball.parent.mkdir(parents=True, exist_ok=True)
    tmp = tarball.parent / f".{tarball.name}.tmp.{os.getpid()}"
    skip_paths = {tarball, Path(str(tarball) + ".sha256"), tmp}
    try:
        # Q8_0 weights are high-entropy; compresslevel=1 keeps tarball creation
        # fast in CI while still compressing native libraries and JSON manifests.
        with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:
            for path in sorted(output.rglob("*")):
                if not path.is_file():
                    continue
                if path.resolve() in skip_paths:
                    continue
                tar.add(path, arcname=path.relative_to(output).as_posix())
        os.replace(tmp, tarball)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    print(
        f"wrote {tarball} ({tarball.stat().st_size / (1024 * 1024):.2f} MiB)",
        flush=True,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
        help="Version string recorded in manifests and tarball name (default: detect from CMakeLists.txt).",
    )
    parser.add_argument(
        "--build-host",
        action="store_true",
        help="Build the current host platform's shared library via CMake (default when no --import-native is given).",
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
        help="Directory containing EmbeddingGemma-2 GGUFs (forwarded to scripts/shard_model.py --source-dir).",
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
    args = parse_args(argv)
    version = detect_version(args.version)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"version={version}", flush=True)
    print(f"output={output}", flush=True)

    if args.chunk_size <= 0:
        raise SystemExit(f"--chunk-size must be a positive integer (got {args.chunk_size})")

    if not args.skip_natives:
        native_map: dict[str, Path] = {}
        for spec_str in args.import_native:
            tag, path = parse_import_spec(spec_str)
            if tag in native_map:
                raise SystemExit(f"duplicate --import-native entry for tag {tag!r}")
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
            raise SystemExit("no native libraries built or imported")

        install_natives(output, native_map, build_type=args.build_type)
    elif not (output / "native" / "manifest.json").is_file():
        raise SystemExit("--skip-natives requires an existing native tree under --output")

    if not args.skip_models:
        shard_models(
            output,
            version=version,
            chunk_size=args.chunk_size,
            model_dir=args.model_dir,
        )
    elif not (output / "models" / "manifest.json").is_file():
        raise SystemExit("--skip-models requires an existing models tree under --output")

    write_top_manifest(output, version)

    if not args.skip_tarball:
        tarball = (
            args.tarball.expanduser().resolve()
            if args.tarball is not None
            else (REPO_ROOT / "dist" / f"cortext-assets-{version}.tar.gz")
        )
        write_tarball(output, tarball)
        sums = Path(str(tarball) + ".sha256")
        sums.write_text(f"{digest_file(tarball)}  {tarball.name}\n", encoding="utf-8")
        print(f"wrote {sums}", flush=True)

    print("release assets ready", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
