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
        "src/metal_infer/metal_shim.m",
        "src/metal_infer/ane_shim.m",
        "src/vision/imageio_decode.m",
    };
    const objc_flags: []const []const u8 = if (optimize == .Debug)
        &.{ "-fobjc-arc", "-Werror=format", "-DDMLX_METAL_SAFE_DEFAULTS=1" }
    else
        &.{ "-fobjc-arc", "-Werror=format" };
    for (objc_files) |f| {
        lib.root_module.addCSourceFile(.{
            .file = b.path(f),
            .flags = objc_flags,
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

    // Stable version constant for test targets so git commits / dirty-tree
    // changes do not invalidate Zig's compilation cache for unit tests.
    const test_build_options = b.addOptions();
    test_build_options.addOption([]const u8, "version", "0.4.0-test");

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
    const test_filter = b.option([]const u8, "test-filter", "Filter unit tests by comma-separated name substrings");
    const test_filters: []const []const u8 = blk_f: {
        const raw = test_filter orelse break :blk_f &.{};
        var list: std.ArrayList([]const u8) = .empty;
        var it = std.mem.splitScalar(u8, raw, ',');
        while (it.next()) |part| {
            const trimmed = std.mem.trim(u8, part, " \t");
            if (trimmed.len > 0) list.append(b.allocator, trimmed) catch @panic("OOM");
        }
        break :blk_f list.items;
    };
    const lib_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/tests.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
        .filters = test_filters,
    });
    lib_tests.root_module.addImport("build_options", test_build_options.createModule());
    lib_tests.root_module.linkLibrary(native_objc_lib);
    lib_tests.root_module.addCSourceFile(.{
        .file = b.path("src/audio/macos_tts.m"),
        .flags = &.{ "-fobjc-arc", "-Werror=format", "-Wno-deprecated-declarations" },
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
    cli.root_module.addImport("build_options", build_options.createModule());
    cli.root_module.linkLibrary(native_objc_lib);
    cli.root_module.addCSourceFile(.{
        .file = b.path("src/audio/macos_tts.m"),
        .flags = &.{ "-fobjc-arc", "-Werror=format", "-Wno-deprecated-declarations" },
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

    // --- Focused Core Metal/ANE/Runner Unit Tests (`zig build test-core`) ---
    const native_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/native_tests.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
        .filters = test_filters,
    });
    native_tests.root_module.addImport("build_options", test_build_options.createModule());
    native_tests.root_module.linkLibrary(native_objc_lib);
    native_tests.root_module.linkFramework("Metal", .{});
    native_tests.root_module.linkFramework("Foundation", .{});
    native_tests.root_module.linkFramework("Accelerate", .{});
    native_tests.root_module.linkFramework("IOSurface", .{});
    native_tests.root_module.linkFramework("ImageIO", .{});
    native_tests.root_module.linkFramework("CoreGraphics", .{});

    const run_native_tests = b.addRunArtifact(native_tests);
    const test_core_step = b.step("test-core", "Run focused Metal/ANE/runner core unit tests (supports -Dtest-filter)");
    test_core_step.dependOn(&run_native_tests.step);
    const native_test_step = b.step("test-native-only", "Alias for test-core");
    native_test_step.dependOn(&run_native_tests.step);

    const test_scripts_cmd = b.addSystemCommand(&.{ "python3", "-m", "unittest", "scripts/test_triage_benchmark.py", "scripts/test_run_agent_e2e.py" });
    const test_scripts_step = b.step("test-scripts", "Run Python benchmark, triage, and agent-E2E self-tests");
    test_scripts_step.dependOn(&test_scripts_cmd.step);

    const check_invariants_cmd = b.addSystemCommand(&.{ "bash", "scripts/check_invariants.sh" });
    const check_invariants_step = b.step("check-invariants", "Enforce static architecture, concurrency, and I/O invariants");
    check_invariants_step.dependOn(&check_invariants_cmd.step);

    const check_shaders_cmd = b.addSystemCommand(&.{ "bash", "scripts/check_shaders.sh" });
    const check_shaders_step = b.step("check-shaders", "Validate pure-ASCII and xcrun metal syntax across all .metal shaders");
    check_shaders_step.dependOn(&check_shaders_cmd.step);
}
