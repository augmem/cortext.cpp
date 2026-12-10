const std = @import("std");

const cortext_version = "3.0.0";

const sqlite_header_template = @embedFile("third_party/sqlite/src/sqlite.h.in");

const cortext_cpp_sources = &.{
    "src/store.cpp",
    "src/store/extension_loader.cpp",
    "src/store/object_store.cpp",
    "src/store/schema.cpp",
    "src/store/schema_legacy_migrations.cpp",
    "src/internal/cancellation.cpp",
    "src/processor/operation_context.cpp",
    "src/signal_processor.cpp",
    "src/signal_filter.cpp",
    "src/cortext.cpp",
    "src/core/thread_config.cpp",
    "src/core/embedding_arena.cpp",
    "src/capi.cpp",
    "src/telemetry/telemetry.cpp",
    "src/data/centroids.cpp",
    "src/data/gemma2_centroid_vectors.cpp",
    "src/operations/centroids.cpp",
    "src/operations/focus.cpp",
    "src/operations/recent_context.cpp",
    "src/operations/sensitivity.cpp",
    "src/operations/uncertainty.cpp",
    "src/operations/signal_history.cpp",
    "src/operations/coherence.cpp",
    "src/operations/blend.cpp",
    "src/operations/metrics.cpp",
    "src/operations/effective_focus.cpp",
    "src/operations/focus_spread.cpp",
    "src/operations/boundary.cpp",
    "src/operations/memory_usage_record.cpp",
    "src/operations/working_memory.cpp",
    "src/operations/interrupt_gate.cpp",
    "src/operations/embedding_prediction_error.cpp",
    "src/operations/constructive_recall_internal.cpp",
    "src/operations/graph_retrieval.cpp",
    "src/operations/zca_whitening_internal.cpp",
    "src/operations/member_vector_index_internal.cpp",
    "src/operations/sparse_retrieval_route_internal.cpp",
    "src/operations/sparse_retrieval_route_sqlite_internal.cpp",
    "src/operations/retrieval_trace_state.cpp",
    "src/operations/gemma2_standing_prototypes.cpp",
    "src/operations/temporal_seed_internal.cpp",
    "src/operations/neuromodulators.cpp",
    "src/operations/signal_metrics_persistence.cpp",
    "src/operations/write_gate.cpp",
    "src/operations/memory_storage.cpp",
    "src/operations/detect_memory_usage.cpp",
    "src/operations/drift_accumulation.cpp",
    "src/operations/streaming_pacing.cpp",
    "src/operations/accumulator_scores.cpp",
    "src/operations/accumulator.cpp",
    "src/operations/accumulator_reset.cpp",
    "src/operations/capacity_flush.cpp",
    "src/models/embedding_model_pin.cpp",
    "src/models/embeddinggemma2_encoder.cpp",
};

const objstore_c_sources = &.{
    "third_party/sqlite-objstore/src/objstore.c",
    "third_party/sqlite-objstore/src/backend_registry.c",
    "third_party/sqlite-objstore/src/backend_fs_common.c",
    "third_party/sqlite-objstore/src/backend_portable.c",
    "third_party/sqlite-objstore/src/objstore_vtab.c",
    "third_party/sqlite-objstore/src/objstore_txn.c",
    "third_party/sqlite-objstore/src/object_manager.c",
    "third_party/sqlite-objstore/src/blake3_hash.c",
    "third_party/sqlite-objstore/third_party/blake3/blake3.c",
    "third_party/sqlite-objstore/third_party/blake3/blake3_dispatch.c",
    "third_party/sqlite-objstore/third_party/blake3/blake3_portable.c",
    "third_party/sqlite-objstore/src/backend_opfs.c",
    "third_party/sqlite-objstore/src/backend_vfs.c",
    "third_party/sqlite-objstore/src/backend_file.c",
    "third_party/sqlite-objstore/src/backend_sqlite.c",
};

const sqlite_c_sources = &.{
    "third_party/sqlite/src/alter.c",
    "third_party/sqlite/src/analyze.c",
    "third_party/sqlite/src/attach.c",
    "third_party/sqlite/src/auth.c",
    "third_party/sqlite/src/backup.c",
    "third_party/sqlite/src/bitvec.c",
    "third_party/sqlite/src/btmutex.c",
    "third_party/sqlite/src/btree.c",
    "third_party/sqlite/src/build.c",
    "third_party/sqlite/src/callback.c",
    "third_party/sqlite/src/carray.c",
    "third_party/sqlite/src/complete.c",
    "third_party/sqlite/src/date.c",
    "third_party/sqlite/src/dbpage.c",
    "third_party/sqlite/src/dbstat.c",
    "third_party/sqlite/src/delete.c",
    "third_party/sqlite/src/expr.c",
    "third_party/sqlite/src/fault.c",
    "third_party/sqlite/src/fkey.c",
    "third_party/sqlite/src/func.c",
    "third_party/sqlite/src/global.c",
    "third_party/sqlite/src/hash.c",
    "third_party/sqlite/src/insert.c",
    "third_party/sqlite/src/json.c",
    "third_party/sqlite/src/legacy.c",
    "third_party/sqlite/src/loadext.c",
    "third_party/sqlite/src/main.c",
    "third_party/sqlite/src/malloc.c",
    "third_party/sqlite/src/mem0.c",
    "third_party/sqlite/src/mem1.c",
    "third_party/sqlite/src/mem2.c",
    "third_party/sqlite/src/mem3.c",
    "third_party/sqlite/src/mem5.c",
    "third_party/sqlite/src/memdb.c",
    "third_party/sqlite/src/memjournal.c",
    "third_party/sqlite/src/mutex.c",
    "third_party/sqlite/src/mutex_noop.c",
    "third_party/sqlite/src/mutex_unix.c",
    "third_party/sqlite/src/mutex_w32.c",
    "third_party/sqlite/src/notify.c",
    "third_party/sqlite/src/os.c",
    "third_party/sqlite/src/os_kv.c",
    "third_party/sqlite/src/os_unix.c",
    "third_party/sqlite/src/os_win.c",
    "third_party/sqlite/src/pager.c",
    "third_party/sqlite/src/pcache.c",
    "third_party/sqlite/src/pcache1.c",
    "third_party/sqlite/src/pragma.c",
    "third_party/sqlite/src/prepare.c",
    "third_party/sqlite/src/printf.c",
    "third_party/sqlite/src/random.c",
    "third_party/sqlite/src/resolve.c",
    "third_party/sqlite/src/rowset.c",
    "third_party/sqlite/src/select.c",
    "third_party/sqlite/src/status.c",
    "third_party/sqlite/src/table.c",
    "third_party/sqlite/src/threads.c",
    "third_party/sqlite/src/tokenize.c",
    "third_party/sqlite/src/treeview.c",
    "third_party/sqlite/src/trigger.c",
    "third_party/sqlite/src/update.c",
    "third_party/sqlite/src/upsert.c",
    "third_party/sqlite/src/utf.c",
    "third_party/sqlite/src/util.c",
    "third_party/sqlite/src/vacuum.c",
    "third_party/sqlite/src/vdbe.c",
    "third_party/sqlite/src/vdbeapi.c",
    "third_party/sqlite/src/vdbeaux.c",
    "third_party/sqlite/src/vdbeblob.c",
    "third_party/sqlite/src/vdbemem.c",
    "third_party/sqlite/src/vdbesort.c",
    "third_party/sqlite/src/vdbetrace.c",
    "third_party/sqlite/src/vdbevtab.c",
    "third_party/sqlite/src/vtab.c",
    "third_party/sqlite/src/wal.c",
    "third_party/sqlite/src/walker.c",
    "third_party/sqlite/src/where.c",
    "third_party/sqlite/src/wherecode.c",
    "third_party/sqlite/src/whereexpr.c",
    "third_party/sqlite/src/window.c",
};

const sqlite_vec_header =
    \\#ifndef SQLITE_VEC_H
    \\#define SQLITE_VEC_H
    \\
    \\#ifndef SQLITE_CORE
    \\#include "sqlite3ext.h"
    \\#else
    \\#include "sqlite3.h"
    \\#endif
    \\
    \\#ifdef SQLITE_VEC_STATIC
    \\  #define SQLITE_VEC_API
    \\#else
    \\  #ifdef _WIN32
    \\    #define SQLITE_VEC_API __declspec(dllexport)
    \\  #else
    \\    #define SQLITE_VEC_API
    \\  #endif
    \\#endif
    \\
    \\#define SQLITE_VEC_VERSION "v0.0.0"
    \\#define SQLITE_VEC_DATE ""
    \\#define SQLITE_VEC_SOURCE ""
    \\#define SQLITE_VEC_VERSION_MAJOR 0
    \\#define SQLITE_VEC_VERSION_MINOR 0
    \\#define SQLITE_VEC_VERSION_PATCH 0
    \\
    \\#ifdef __cplusplus
    \\extern "C" {
    \\#endif
    \\
    \\SQLITE_VEC_API int sqlite3_vec_init(sqlite3 *db, char **pzErrMsg,
    \\                  const sqlite3_api_routines *pApi);
    \\
    \\#ifdef __cplusplus
    \\}  /* end of the 'extern "C"' block */
    \\#endif
    \\
    \\#endif /* ifndef SQLITE_VEC_H */
    \\
;

const sqlite_ctime_source =
    \\/* Generated by cortext Zig fallback when tclsh is unavailable. */
    \\#ifndef SQLITE_OMIT_COMPILEOPTION_DIAGS
    \\const char **sqlite3CompileOptions(int *pnOpt){
    \\  static const char *azCompileOpt[] = { 0 };
    \\  if( pnOpt ) *pnOpt = 0;
    \\  return azCompileOpt;
    \\}
    \\#endif
    \\
;

const sqlite_opcodes_source =
    \\/* Generated by cortext Zig fallback when tclsh is unavailable. */
    \\#if !defined(SQLITE_OMIT_EXPLAIN) || defined(SQLITE_ENABLE_BYTECODE_VTAB)
    \\const char *sqlite3OpcodeName(int i){
    \\  (void)i;
    \\  return "OP_Unknown";
    \\}
    \\#endif
    \\
;

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const shared = b.option(bool, "shared", "Build libcortext as a shared library") orelse true;
    const build_cli = b.option(bool, "cli", "Build and install the cortext_cli executable") orelse true;
    const build_node_addon = b.option(bool, "node-addon", "Build and install the Node-API addon") orelse false;
    const node_include = b.option([]const u8, "node-include", "Directory containing node_api.h for Node-API addon builds");
    const node_lib = b.option([]const u8, "node-lib", "Windows node.exe import library for Node-API addon builds");
    const llama_cpp_prefix = b.option([]const u8, "llama-cpp-prefix", "Prefix containing prebuilt llama.cpp >= v1.1.0 (include/ and lib/)") orelse
        fail(b, "Cortext v3 Zig builds require -Dllama-cpp-prefix=/path/to/llama.cpp-v1.1.0-install (or build with CMake for automatic FetchContent)");

    const eigen = b.dependency("eigen", .{});
    const hnswlib = b.dependency("hnswlib", .{});
    const nlohmann_json = b.dependency("nlohmann_json", .{});

    const mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .link_libcpp = true,
    });

    const lib = b.addLibrary(.{
        .name = "cortext",
        .linkage = if (shared) .dynamic else .static,
        .root_module = mod,
        .version = std.SemanticVersion.parse(cortext_version) catch unreachable,
    });

    // Keep Zig consumers on the same pinned hnswlib safety contract as the
    // CMake build without mutating Zig's shared package cache.
    const prepare_hnswlib = b.addSystemCommand(&.{"cmake"});
    prepare_hnswlib.addPrefixedDirectoryArg(
        "-DHNSWLIB_SOURCE_DIR=",
        hnswlib.path(""),
    );
    const patched_hnswlib = prepare_hnswlib.addPrefixedOutputDirectoryArg(
        "-DHNSWLIB_OUTPUT_DIR=",
        "hnswlib-patched",
    );
    prepare_hnswlib.addArg("-P");
    prepare_hnswlib.addFileArg(b.path("cmake/PrepareHnswlibForZig.cmake"));
    prepare_hnswlib.addFileInput(b.path("cmake/hnswlib-prefetch-bounds.patch"));

    mod.addIncludePath(b.path("include"));
    mod.addIncludePath(b.path("src"));
    mod.addIncludePath(b.path("third_party/sqlite/src"));
    mod.addIncludePath(b.path("third_party/sqlite-objstore/include"));
    mod.addIncludePath(b.path("third_party/sqlite-objstore/third_party/blake3"));
    mod.addSystemIncludePath(eigen.path(""));
    mod.addSystemIncludePath(patched_hnswlib);
    mod.addSystemIncludePath(nlohmann_json.path("include"));

    const llama_inc = b.fmt("{s}/include", .{llama_cpp_prefix});
    const llama_lib_dir = b.fmt("{s}/lib", .{llama_cpp_prefix});
    mod.addIncludePath(.{ .cwd_relative = llama_inc });
    mod.addLibraryPath(.{ .cwd_relative = llama_lib_dir });
    mod.addRPath(.{ .cwd_relative = llama_lib_dir });
    mod.linkSystemLibrary("llama", .{ .use_pkg_config = .no });
    mod.linkSystemLibrary("mtmd", .{ .use_pkg_config = .no });
    mod.linkSystemLibrary("ggml", .{ .use_pkg_config = .no });
    mod.linkSystemLibrary("ggml-base", .{ .use_pkg_config = .no });
    if (target.result.os.tag == .macos) {
        mod.linkFramework("Accelerate", .{});
    }

    const generated = b.addWriteFiles();
    _ = generated.add("sqlite3.h", sqliteHeader(b));
    _ = generated.add("third_party/sqlite-vec/sqlite-vec.h", sqlite_vec_header);
    const ctime_c = generated.add("ctime.c", sqlite_ctime_source);
    const opcodes_c = generated.add("opcodes.c", sqlite_opcodes_source);
    mod.addIncludePath(generated.getDirectory());
    mod.addIncludePath(generated.getDirectory().path(b, "third_party/sqlite-vec"));

    const lemon_mod = b.createModule(.{
        .target = b.graph.host,
        .optimize = .ReleaseFast,
        .link_libc = true,
    });
    lemon_mod.addCSourceFile(.{
        .file = b.path("third_party/sqlite/tool/lemon.c"),
        .flags = &.{"-w"},
    });
    const lemon = b.addExecutable(.{
        .name = "sqlite_lemon",
        .root_module = lemon_mod,
    });
    const keyword_mod = b.createModule(.{
        .target = b.graph.host,
        .optimize = .ReleaseFast,
        .link_libc = true,
    });
    keyword_mod.addCSourceFile(.{
        .file = b.path("third_party/sqlite/tool/mkkeywordhash.c"),
        .flags = &.{"-w"},
    });
    const mkkeywordhash = b.addExecutable(.{
        .name = "sqlite_mkkeywordhash",
        .root_module = keyword_mod,
    });
    const parse_gen = b.addSystemCommand(&.{
        "sh",
        "-c",
        "out_dir=$1; lemon=$(realpath \"$2\"); parse_y=$3; lempar=$4; parse_c=$5; parse_h=$6; cp \"$parse_y\" \"$out_dir/parse.y\" && cd \"$out_dir\" && \"$lemon\" -T\"$lempar\" parse.y && cp parse.c \"$parse_c\" && cp parse.h \"$parse_h\"",
        "sqlite-parse-gen",
    });
    _ = parse_gen.addOutputDirectoryArg("sqlite-parse");
    parse_gen.addArtifactArg(lemon);
    parse_gen.addFileArg(b.path("third_party/sqlite/src/parse.y"));
    parse_gen.addFileArg(b.path("third_party/sqlite/tool/lempar.c"));
    const parse_c = parse_gen.addOutputFileArg("parse.c");
    const parse_h = parse_gen.addOutputFileArg("parse.h");
    mod.addIncludePath(parse_h.dirname());

    const opcode_gen = b.addSystemCommand(&.{"python3"});
    opcode_gen.addFileArg(b.path("third_party/sqlite/tool/mkopcodeh.py"));
    opcode_gen.addFileArg(parse_h);
    opcode_gen.addFileArg(b.path("third_party/sqlite/src/vdbe.c"));
    const opcodes_h = opcode_gen.addOutputFileArg("opcodes.h");
    mod.addIncludePath(opcodes_h.dirname());

    const pragma_gen = b.addSystemCommand(&.{"python3"});
    pragma_gen.addFileArg(b.path("third_party/sqlite/tool/mkpragmatab.py"));
    const pragma_h = pragma_gen.addOutputFileArg("pragma.h");
    pragma_gen.addFileArg(b.path("third_party/sqlite/tool/mkpragmatab.tcl"));
    mod.addIncludePath(pragma_h.dirname());

    const keyword_gen = b.addSystemCommand(&.{"python3"});
    keyword_gen.addFileArg(b.path("third_party/sqlite/tool/run_to_file.py"));
    const keyword_h = keyword_gen.addOutputFileArg("keywordhash.h");
    keyword_gen.addArtifactArg(mkkeywordhash);
    mod.addIncludePath(keyword_h.dirname());

    mod.addCMacro("SQLITE_CORE", "1");
    mod.addCMacro("SQLITE_THREADSAFE", "1");
    mod.addCMacro("SQLITE_ENABLE_JSON1", "1");
    mod.addCMacro("SQLITE_ENABLE_MATH_FUNCTIONS", "1");
    mod.addCMacro("SQLITE_ENABLE_PREUPDATE_HOOK", "1");
    mod.addCMacro("SQLITE_ENABLE_FTS5", "1");
    mod.addCMacro("CORTEXT_EMBED_VEC", "1");
    mod.addCMacro("SQLITE_VEC_OMIT_FS", "1");
    mod.addCMacro("CORTEXT_EMBED_OBJSTORE", "1");
    mod.addCMacro("CORTEXT_DISABLE_OPENTELEMETRY", "1");
    mod.addCMacro("CORTEXT_ENABLE_EMBEDDINGGEMMA2", "1");
    mod.addCMacro("CORTEXT_ENABLE_AUDIO", "1");
    mod.addCMacro("CORTEXT_ENABLE_IMAGE", "1");
    mod.addCMacro("CORTEXT_VERSION", b.fmt("\"{s}\"", .{cortext_version}));
    mod.addCMacro("BLAKE3_NO_SSE2", "1");
    mod.addCMacro("BLAKE3_NO_SSE41", "1");
    mod.addCMacro("BLAKE3_NO_AVX2", "1");
    mod.addCMacro("BLAKE3_NO_AVX512", "1");
    if (shared) {
        mod.addCMacro("CORTEXT_BUILDING_SHARED", "1");
    }
    if (target.result.os.tag == .macos) {
        mod.addCMacro("_DARWIN_C_SOURCE", "1");
        mod.addCMacro("EIGEN_ALLOCA", "__builtin_alloca");
    }
    if (target.result.os.tag == .windows and
        (target.result.cpu.arch == .x86_64 or target.result.cpu.arch == .x86))
    {
        mod.addCMacro("EIGEN_DONT_VECTORIZE", "1");
    }

    const cxx_flags = &.{
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
    };
    mod.addCSourceFiles(.{ .files = cortext_cpp_sources, .flags = cxx_flags });
    mod.addCSourceFiles(.{ .files = sqlite_c_sources, .flags = &.{"-w"} });
    mod.addCSourceFile(.{ .file = parse_c, .flags = &.{"-w"} });
    mod.addCSourceFile(.{ .file = b.path("third_party/sqlite/ext/fts5/fts5.c"), .flags = &.{"-w"} });
    mod.addCSourceFile(.{ .file = ctime_c, .flags = &.{"-w"} });
    mod.addCSourceFile(.{ .file = opcodes_c, .flags = &.{"-w"} });
    mod.addCSourceFiles(.{ .files = &.{"third_party/sqlite-vec/sqlite-vec.c"}, .flags = &.{"-w"} });
    mod.addCSourceFiles(.{ .files = objstore_c_sources, .flags = &.{"-w"} });
    if (target.result.cpu.arch.isAARCH64()) {
        mod.addCSourceFiles(.{ .files = &.{"third_party/sqlite-objstore/third_party/blake3/blake3_neon.c"}, .flags = &.{"-w"} });
    }

    if (target.result.os.tag != .windows) {
        mod.linkSystemLibrary("m", .{});
        mod.linkSystemLibrary("pthread", .{});
    } else {
        mod.linkSystemLibrary("shell32", .{});
    }
    if (target.result.os.tag == .linux) {
        mod.linkSystemLibrary("dl", .{});
    }

    b.installDirectory(.{
        .source_dir = b.path("include"),
        .install_dir = .header,
        .install_subdir = "",
        .include_extensions = &.{ ".h", ".hpp" },
    });
    b.installArtifact(lib);

    const check_step = b.step("check", "Build libcortext without installing");
    check_step.dependOn(&lib.step);

    if (build_cli) {
        const cli_mod = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .link_libcpp = true,
        });
        cli_mod.addIncludePath(b.path("include"));
        cli_mod.addCSourceFile(.{
            .file = b.path("tools/cli/main.cpp"),
            .flags = cxx_flags,
        });
        cli_mod.linkLibrary(lib);
        const cli = b.addExecutable(.{
            .name = "cortext_cli",
            .root_module = cli_mod,
        });
        b.installArtifact(cli);
        check_step.dependOn(&cli.step);
    }

    if (build_node_addon) {
        const node_include_dir = node_include orelse fail(b, "-Dnode-addon=true requires -Dnode-include=/path/to/node/include");
        const addon_mod = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .link_libcpp = true,
        });
        addon_mod.addIncludePath(b.path("include"));
        addon_mod.addIncludePath(.{ .cwd_relative = node_include_dir });
        addon_mod.addCMacro("NAPI_VERSION", "8");
        addon_mod.addCSourceFile(.{
            .file = b.path("ffi/node/addon.cpp"),
            .flags = cxx_flags,
        });
        if (target.result.os.tag == .windows) {
            const node_import_lib = node_lib orelse fail(b, "Windows -Dnode-addon=true requires -Dnode-lib=/path/to/node.lib");
            addon_mod.addObjectFile(.{ .cwd_relative = node_import_lib });
        }
        addon_mod.linkLibrary(lib);
        const addon = b.addLibrary(.{
            .name = "cortext_node",
            .linkage = .dynamic,
            .root_module = addon_mod,
        });
        if (target.result.os.tag != .windows) {
            addon.linker_allow_shlib_undefined = true;
        }
        b.installArtifact(addon);
        check_step.dependOn(&addon.step);
    }
}

fn fail(b: *std.Build, comptime message: []const u8) noreturn {
    std.log.err(message, .{});
    b.invalid_user_input = true;
    @panic(message);
}

fn sqliteHeader(b: *std.Build) []const u8 {
    var out: []u8 = b.allocator.dupe(u8, sqlite_header_template) catch @panic("OOM");
    out = replaceAll(b, out, "--VERS--", "3.51.0");
    out = replaceAll(b, out, "--VERSION-NUMBER--", "3051000");
    out = replaceAll(b, out, "--SOURCE-ID--", "cortext-third-party-sqlite");
    out = replaceAll(b, out, "--SCM-BRANCH--", "cortext");
    out = replaceAll(b, out, "--SCM-TAGS--", "");
    out = replaceAll(b, out, "--SCM-DATETIME--", "");
    return b.fmt("{s}\n#endif /* SQLITE3_H */\n", .{out});
}

fn replaceAll(b: *std.Build, input: []u8, needle: []const u8, replacement: []const u8) []u8 {
    return std.mem.replaceOwned(u8, b.allocator, input, needle, replacement) catch @panic("OOM");
}
