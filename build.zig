const std = @import("std");

fn addNativeObjcLib(
    b: *std.Build,
    name: []const u8,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
) *std.Build.Step.Compile {
    const lib = b.addLibrary(.{
        .linkage = .static,
        .name = name,
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    const objc_files = [_][]const u8{
        "src/metal_infer/metal_runtime.m",
        "src/metal_infer/qwen38_verify.m",
        "src/metal_infer/inkling2_verify.m",
        "src/metal_infer/dflash2_native.m",
        "src/metal_infer/ane_split.m",
        "src/metal_infer/qwen4_verify.m",
        "src/metal_infer/qwen3_omni_verify.m",
        "src/metal_infer/muse_glimmer_verify.m",
        "src/metal_infer/gemma4_verify.m",
        "src/metal_infer/metal_shim.m",
        "src/metal_infer/ane_shim.m",
        "src/vision/imageio_decode.m",
    };
    for (objc_files) |f| {
        lib.root_module.addCSourceFile(.{
            .file = b.path(f),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
    }
    return lib;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Version embedded into the binary: -Dversion override, else
    // `git describe` (v0.0.8, v0.0.8-3-gabcdef, ...), else a dev fallback.
    const version_string = b.option(
        []const u8,
        "version",
        "Version string embedded into the dmlx binary",
    ) orelse blk: {
        var code: u8 = 0;
        const out = b.runAllowFail(
            &.{ "git", "describe", "--tags", "--always", "--dirty" },
            &code,
            .ignore,
        ) catch break :blk "0.4.0-dev";
        break :blk std.mem.trim(u8, out, " \n\r\t");
    };
    const build_options = b.addOptions();
    build_options.addOption([]const u8, "version", version_string);

    const zig_regex = b.dependency("zig_regex", .{
        .target = target,
        .optimize = optimize,
    });

    // Single shared Objective-C static library (compiled ONCE across CLI & test suites).
    const native_objc_lib = addNativeObjcLib(b, "dmlx-native-objc", target, optimize);

    // --- native_loader load bench (run standalone) ---
    const load_bench = b.addExecutable(.{
        .name = "load-bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/native_loader/load_bench.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const run_load_bench = b.addRunArtifact(load_bench);
    const run_load_bench_step = b.step("run-load-bench", "Run native loader weight benchmark");
    run_load_bench_step.dependOn(&run_load_bench.step);

    const native_loader_test = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/native_loader/test_loader.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const run_native_loader_test = b.addRunArtifact(native_loader_test);
    const native_loader_test_step = b.step("test-native-loader", "Test native safetensors loader");
    native_loader_test_step.dependOn(&run_native_loader_test.step);

    // --- Pure-Zig scalar/batch numerical oracle self-test ---
    const batch_oracle_test = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/metal_infer/batch_oracle.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const run_batch_oracle_test = b.addRunArtifact(batch_oracle_test);
    const batch_oracle_test_step = b.step(
        "test-batch-oracle",
        "Test scalar/batch tensor comparison oracle",
    );
    batch_oracle_test_step.dependOn(&run_batch_oracle_test.step);

    // --- Pure-Zig phase-aware chunk planner table tests ---
    const native_chunk_planner_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/native_chunk_planner.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const run_native_chunk_planner_tests = b.addRunArtifact(native_chunk_planner_tests);
    const native_chunk_planner_test_step = b.step(
        "test-native-chunk-planner",
        "Test phase, capacity, memory, tail, and size-one chunk planning",
    );
    native_chunk_planner_test_step.dependOn(&run_native_chunk_planner_tests.step);

    // --- CLI argument parser focused tests ---
    const cli_args_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/cli_flags.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    const run_cli_args_tests = b.addRunArtifact(cli_args_tests);
    const cli_args_test_step = b.step("test-cli-args", "Run focused CLI argument parser tests");
    cli_args_test_step.dependOn(&run_cli_args_tests.step);

    // --- Main Library Unit Tests (`zig build test` / `zig build test-lib`) ---
    const test_filter = b.option([]const u8, "test-filter", "Filter library unit tests by name substring");
    const lib_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/tests.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
        .filters = if (test_filter) |f| &.{f} else &.{},
    });
    lib_tests.root_module.addImport("build_options", build_options.createModule());
    lib_tests.root_module.addImport("regex", zig_regex.module("regex"));
    lib_tests.root_module.linkLibrary(native_objc_lib);
    lib_tests.root_module.addCSourceFile(.{
        .file = b.path("src/audio/macos_tts.m"),
        .flags = &.{ "-fobjc-arc", "-Wno-deprecated-declarations" },
        .language = .objective_c,
    });
    lib_tests.root_module.linkFramework("IOSurface", .{});
    lib_tests.root_module.linkFramework("Metal", .{});
    lib_tests.root_module.linkFramework("Foundation", .{});
    lib_tests.root_module.linkFramework("ImageIO", .{});
    lib_tests.root_module.linkFramework("CoreGraphics", .{});
    lib_tests.root_module.linkFramework("Accelerate", .{});
    lib_tests.root_module.linkFramework("ApplicationServices", .{});
    lib_tests.root_module.linkFramework("AudioToolbox", .{});

    const run_lib_tests = b.addRunArtifact(lib_tests);
    if (b.args) |args| {
        run_lib_tests.addArgs(args);
    }
    const test_lib_step = b.step("test-lib", "Run library unit tests only (supports -- --test-filter ...)");
    test_lib_step.dependOn(&run_lib_tests.step);

    const test_step = b.step("test", "Run all unit and Metal integration tests");
    test_step.dependOn(&run_lib_tests.step);
    test_step.dependOn(&run_native_chunk_planner_tests.step);
    test_step.dependOn(&run_batch_oracle_test.step);
    test_step.dependOn(&run_cli_args_tests.step);

    // --- Main CLI (`dmlx`) ---
    const cli = b.addExecutable(.{
        .name = "dmlx",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    cli.root_module.addImport("regex", zig_regex.module("regex"));
    cli.root_module.addImport("build_options", build_options.createModule());
    cli.root_module.linkLibrary(native_objc_lib);
    cli.root_module.addCSourceFile(.{
        .file = b.path("src/audio/macos_tts.m"),
        .flags = &.{ "-fobjc-arc", "-Wno-deprecated-declarations" },
        .language = .objective_c,
    });
    cli.root_module.linkFramework("IOSurface", .{});
    cli.root_module.linkFramework("Metal", .{});
    cli.root_module.linkFramework("Foundation", .{});
    cli.root_module.linkFramework("ImageIO", .{});
    cli.root_module.linkFramework("CoreGraphics", .{});
    cli.root_module.linkFramework("Accelerate", .{});
    cli.root_module.linkFramework("ApplicationServices", .{});
    cli.root_module.linkFramework("AudioToolbox", .{});
    cli.headerpad_max_install_names = true;
    b.installArtifact(cli);

    // --- Zero-MLX Pure Native CLI (`zig build native-only`) & Focused Tests ---
    const native_cli = b.addExecutable(.{
        .name = "dmlx-native",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/native_main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    native_cli.root_module.addImport("build_options", build_options.createModule());
    native_cli.root_module.addImport("regex", zig_regex.module("regex"));

    const native_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/native_tests.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
        .filters = if (test_filter) |f| &.{f} else &.{},
    });
    native_tests.root_module.addImport("build_options", build_options.createModule());
    native_tests.root_module.addImport("regex", zig_regex.module("regex"));

    inline for (.{ native_cli, native_tests }) |nt| {
        nt.root_module.linkLibrary(native_objc_lib);
        nt.root_module.linkFramework("Metal", .{});
        nt.root_module.linkFramework("Foundation", .{});
        nt.root_module.linkFramework("Accelerate", .{});
        nt.root_module.linkFramework("IOSurface", .{});
        nt.root_module.linkFramework("ImageIO", .{});
        nt.root_module.linkFramework("CoreGraphics", .{});
    }
    const install_native_cli = b.addInstallArtifact(native_cli, .{});
    const native_only_step = b.step("native-only", "Build pure Zero-MLX dmlx-native binary");
    native_only_step.dependOn(&install_native_cli.step);

    const run_native_tests = b.addRunArtifact(native_tests);
    const native_test_step = b.step("test-native-only", "Run focused native Metal/ANE unit tests");
    native_test_step.dependOn(&run_native_tests.step);

    const check_shaders_cmd = b.addSystemCommand(&.{ "bash", "scripts/check_shaders.sh" });
    const check_shaders_step = b.step("check-shaders", "Validate pure-ASCII and xcrun metal syntax across all .metal shaders");
    check_shaders_step.dependOn(&check_shaders_cmd.step);
}
