const std = @import("std");

/// MLX C++ access used by the ANE split (src/metal_infer/mlx_gpu_stream.cpp).
fn addMlxGpuStream(b: *std.Build, module: *std.Build.Module) void {
    const prefix = b.graph.environ_map.get("MLX_C_PREFIX") orelse "/opt/homebrew";
    const mlx_prefix = b.graph.environ_map.get("MLX_PREFIX") orelse "/opt/homebrew";
    const inc = b.pathJoin(&.{ prefix, "include" });
    const metal_cpp = b.pathJoin(&.{ prefix, "include", "metal_cpp" });
    const mlx_inc = b.pathJoin(&.{ mlx_prefix, "include" });
    const mlx_metal_cpp = b.pathJoin(&.{ mlx_prefix, "include", "metal_cpp" });
    module.addCSourceFile(.{
        .file = b.path("src/metal_infer/mlx_gpu_stream.cpp"),
        .flags = &.{
            "-std=c++20",
            b.fmt("-I{s}", .{inc}),
            b.fmt("-I{s}", .{metal_cpp}),
            b.fmt("-I{s}", .{mlx_inc}),
            b.fmt("-I{s}", .{mlx_metal_cpp}),
        },
        .language = .cpp,
    });
    module.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ prefix, "lib" }) });
    module.addLibraryPath(.{ .cwd_relative = b.pathJoin(&.{ mlx_prefix, "lib" }) });
    module.linkSystemLibrary("mlx", .{});
    module.link_libcpp = true;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    // Production defaults to compiled-in/runtime-disabled telemetry. The explicit
    // define prevents command-line and non-Zig builds from silently disagreeing.
    const gpu_timestamp_probe = b.option(
        bool,
        "gpu_timestamp_probe",
        "Compile the production GPU timestamp probe (default: true)",
    ) orelse true;
    const production_gpu_timestamp_probe_flag = if (gpu_timestamp_probe)
        "-DDMLX_GPU_TIMESTAMP_PROBE=1"
    else
        "-DDMLX_GPU_TIMESTAMP_PROBE=0";
    const decode_timeline_probe = b.option(
        bool,
        "decode_timeline_probe",
        "Compile the bounded decode timeline probe (default: false)",
    ) orelse false;
    const decode_timeline_probe_flag = if (decode_timeline_probe)
        "-DDMLX_DECODE_TIMELINE_PROBE=1"
    else
        "-DDMLX_DECODE_TIMELINE_PROBE=0";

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
    const enable_mlx = b.option(
        bool,
        "enable_mlx",
        "Enable legacy MLX runtime integration (default: false; pure Zero-MLX dmlx binary by default)",
    ) orelse false;
    const build_options = b.addOptions();
    build_options.addOption([]const u8, "version", version_string);
    build_options.addOption(bool, "enable_mlx", enable_mlx);
    const mlx_enabled_options = b.addOptions();
    mlx_enabled_options.addOption([]const u8, "version", version_string);
    mlx_enabled_options.addOption(bool, "enable_mlx", true);

    const zig_regex = b.dependency("zig_regex", .{
        .target = target,
        .optimize = optimize,
    });

    // mlx-zig handles mlx-c discovery and linking (only linked when enable_mlx=true or for legacy/test targets)
    const mlx_z_dep = b.dependency("mlx_z", .{
        .target = target,
        .optimize = optimize,
    });
    const mlx_z_module = mlx_z_dep.module("mlx");
    const mlx_disabled_module = b.createModule(.{
        .root_source_file = b.path("src/mlx_disabled.zig"),
        .target = target,
        .optimize = optimize,
    });
    const dmlx_internal_module = b.createModule(.{
        .root_source_file = b.path("src/internal.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    dmlx_internal_module.addImport("mlx", mlx_z_module);
    dmlx_internal_module.addIncludePath(b.path("src/metal_infer"));
    dmlx_internal_module.addIncludePath(b.path("src/vision"));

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

    // --- Scalar/batch numerical oracle self-test (no model or Metal) ---
    const batch_oracle_test = b.addExecutable(.{
        .name = "test-batch-oracle",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    batch_oracle_test.root_module.addCSourceFile(.{
        .file = b.path("src/metal_infer/batch_oracle.c"),
        .flags = &.{ "-std=c11", "-DDMLX_BATCH_ORACLE_SELF_TEST" },
        .language = .c,
    });
    const run_batch_oracle_test = b.addRunArtifact(batch_oracle_test);

    const batch_capture_test = b.addExecutable(.{
        .name = "test-batch-capture",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    batch_capture_test.root_module.addCSourceFile(.{
        .file = b.path("src/metal_infer/batch_oracle.c"),
        .flags = &.{"-std=c11"},
        .language = .c,
    });
    batch_capture_test.root_module.addCSourceFile(.{
        .file = b.path("src/metal_infer/test_batch_oracle.c"),
        .flags = &.{ "-std=c11", "-DDMLX_BATCH_CAPTURE_SELF_TEST" },
        .language = .c,
    });
    batch_capture_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/engine.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .objective_c });
    batch_capture_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/metal_runtime.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    batch_capture_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/routing_trace.c"), .flags = &.{"-std=c11"}, .language = .c });
    batch_capture_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mla_attention.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    batch_capture_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mhc.c"), .flags = &.{}, .language = .c });
    batch_capture_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mach_compat.c"), .flags = &.{}, .language = .c });
    batch_capture_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_engine.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    batch_capture_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_attention.c"), .flags = &.{}, .language = .c });
    batch_capture_test.root_module.linkFramework("Metal", .{});
    batch_capture_test.root_module.linkFramework("Foundation", .{});
    batch_capture_test.root_module.linkFramework("Accelerate", .{});
    const run_batch_capture_test = b.addRunArtifact(batch_capture_test);

    // --- Privacy-safe routing trace writer self-test (no model or Metal) ---
    const routing_trace_test = b.addExecutable(.{
        .name = "test-routing-trace",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    routing_trace_test.root_module.addCSourceFile(.{
        .file = b.path("src/metal_infer/routing_trace.c"),
        .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror" },
        .language = .c,
    });
    routing_trace_test.root_module.addCSourceFile(.{
        .file = b.path("src/metal_infer/test_routing_trace.c"),
        .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror" },
        .language = .c,
    });
    const run_routing_trace_test = b.addRunArtifact(routing_trace_test);
    const routing_trace_test_step = b.step(
        "test-routing-trace",
        "Test bounded privacy-safe routing trace schema, ordering, and drops",
    );
    routing_trace_test_step.dependOn(&run_routing_trace_test.step);

    // --- Wave-2 bounded workspace and KV transaction self-test ---
    const mla_transaction_test = b.addExecutable(.{
        .name = "test-mla-transaction",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    mla_transaction_test.root_module.addCSourceFile(.{
        .file = b.path("src/metal_infer/test_mla_transaction.c"),
        .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror" },
        .language = .c,
    });
    mla_transaction_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/engine.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .objective_c });
    mla_transaction_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/metal_runtime.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    mla_transaction_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/routing_trace.c"), .flags = &.{"-std=c11"}, .language = .c });
    mla_transaction_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mla_attention.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    mla_transaction_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mhc.c"), .flags = &.{}, .language = .c });
    mla_transaction_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mach_compat.c"), .flags = &.{}, .language = .c });
    mla_transaction_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_engine.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    mla_transaction_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_attention.c"), .flags = &.{}, .language = .c });
    mla_transaction_test.root_module.linkFramework("Metal", .{});
    mla_transaction_test.root_module.linkFramework("Foundation", .{});
    mla_transaction_test.root_module.linkFramework("Accelerate", .{});
    const run_mla_transaction_test = b.addRunArtifact(mla_transaction_test);
    const mla_transaction_test_step = b.step(
        "test-mla",
        "Test explicit batch config, bounded workspace, and KV transaction metadata",
    );
    mla_transaction_test_step.dependOn(&run_mla_transaction_test.step);

    // --- Q2 Layer I/O / GPU dependency partition tests (Task 2.1) ---
    const q2_partition_test = b.addExecutable(.{
        .name = "test-q2-layer-partition",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    q2_partition_test.root_module.addCSourceFile(.{
        .file = b.path("src/metal_infer/test_q2_layer_partition.c"),
        .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror", "-DDMLX_EXACT_Q4_IO_TESTING", "-DDMLX_EXACT_Q4_PRODUCER_TESTING" },
        .language = .c,
    });
    q2_partition_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/engine.c"), .flags = &.{ "-Wno-deprecated-declarations", "-DDMLX_EXACT_Q4_IO_TESTING", "-DDMLX_EXACT_Q4_PRODUCER_TESTING" }, .language = .objective_c });
    q2_partition_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/metal_runtime.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    q2_partition_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/routing_trace.c"), .flags = &.{"-std=c11"}, .language = .c });
    q2_partition_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mla_attention.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    q2_partition_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mhc.c"), .flags = &.{}, .language = .c });
    q2_partition_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mach_compat.c"), .flags = &.{}, .language = .c });
    q2_partition_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_engine.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    q2_partition_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_attention.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    q2_partition_test.root_module.linkFramework("Metal", .{});
    q2_partition_test.root_module.linkFramework("Foundation", .{});
    q2_partition_test.root_module.linkFramework("Accelerate", .{});
    const run_q2_partition_test = b.addRunArtifact(q2_partition_test);
    const q2_partition_test_step = b.step(
        "test-q2-layer-partition",
        "Test Q2 layer I/O/GPU dependency partition model and ordering invariants",
    );
    q2_partition_test_step.dependOn(&run_q2_partition_test.step);

    // --- Topology-preserving attention stage timestamp self-test ---
    const attention_stage_timestamp_test = b.addExecutable(.{
        .name = "test-attention-stage-timestamp",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    attention_stage_timestamp_test.root_module.addCSourceFile(.{
        .file = b.path("src/metal_infer/test_attention_stage_timestamp.c"),
        .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror", "-DDMLX_EXACT_Q4_PRODUCER_TESTING" },
        .language = .c,
    });
    attention_stage_timestamp_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/engine.c"), .flags = &.{ "-Wno-deprecated-declarations", "-DDMLX_EXACT_Q4_PRODUCER_TESTING" }, .language = .objective_c });
    attention_stage_timestamp_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/metal_runtime.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    attention_stage_timestamp_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/routing_trace.c"), .flags = &.{"-std=c11"}, .language = .c });
    attention_stage_timestamp_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mla_attention.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    attention_stage_timestamp_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mhc.c"), .flags = &.{}, .language = .c });
    attention_stage_timestamp_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mach_compat.c"), .flags = &.{}, .language = .c });
    attention_stage_timestamp_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_engine.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    attention_stage_timestamp_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_attention.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    attention_stage_timestamp_test.root_module.linkFramework("Metal", .{});
    attention_stage_timestamp_test.root_module.linkFramework("Foundation", .{});
    attention_stage_timestamp_test.root_module.linkFramework("Accelerate", .{});
    const run_attention_stage_timestamp_test = b.addRunArtifact(attention_stage_timestamp_test);
    const attention_stage_timestamp_test_step = b.step(
        "test-attention-stage-timestamp",
        "Test attention stage timestamp mapping, validation, reset, and overflow",
    );
    attention_stage_timestamp_test_step.dependOn(&run_attention_stage_timestamp_test.step);

    // --- Exact-Q4 bounded producer storage/publication self-test ---
    // The disabled-overhead gate is a paired timing measurement; it is only
    // meaningful at production optimization. Pin ReleaseFast so a default
    // (Debug) `zig build test` does not spuriously fail the 1% gate.
    const exact_q4_producer_test = b.addExecutable(.{
        .name = "test-exact-q4-producer",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = .ReleaseFast,
            .link_libc = true,
        }),
    });
    exact_q4_producer_test.root_module.addCSourceFile(.{
        .file = b.path("src/metal_infer/test_exact_q4_producer.c"),
        .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror", "-DDMLX_EXACT_Q4_PRODUCER_TESTING", "-DDMLX_GPU_TIMESTAMP_PROBE=1" },
        .language = .c,
    });
    exact_q4_producer_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/engine.c"), .flags = &.{ "-Wno-deprecated-declarations", "-DDMLX_EXACT_Q4_PRODUCER_TESTING", "-DDMLX_GPU_TIMESTAMP_PROBE=1" }, .language = .objective_c });
    exact_q4_producer_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/metal_runtime.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    exact_q4_producer_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/routing_trace.c"), .flags = &.{"-std=c11"}, .language = .c });
    exact_q4_producer_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mla_attention.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    exact_q4_producer_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mhc.c"), .flags = &.{}, .language = .c });
    exact_q4_producer_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mach_compat.c"), .flags = &.{}, .language = .c });
    exact_q4_producer_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_engine.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    exact_q4_producer_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_attention.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    exact_q4_producer_test.root_module.linkFramework("Metal", .{});
    exact_q4_producer_test.root_module.linkFramework("Foundation", .{});
    exact_q4_producer_test.root_module.linkFramework("Accelerate", .{});
    const run_exact_q4_producer_test = b.addRunArtifact(exact_q4_producer_test);
    const exact_q4_producer_test_step = b.step(
        "test-exact-q4-producer",
        "Test bounded exact-Q4 producer lifecycle and publication",
    );
    exact_q4_producer_test_step.dependOn(&run_exact_q4_producer_test.step);

    // --- GPU timestamp probe compiled-out ABI/lifecycle self-test ---
    const gpu_timestamp_probe_disabled_test = b.addExecutable(.{
        .name = "test-gpu-timestamp-probe-disabled",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    gpu_timestamp_probe_disabled_test.root_module.addCSourceFile(.{
        .file = b.path("src/metal_infer/test_gpu_timestamp_probe_disabled.c"),
        .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror", "-DDMLX_GPU_TIMESTAMP_PROBE=0" },
        .language = .c,
    });
    gpu_timestamp_probe_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/engine.c"), .flags = &.{ "-Wno-deprecated-declarations", "-DDMLX_GPU_TIMESTAMP_PROBE=0" }, .language = .objective_c });
    gpu_timestamp_probe_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/metal_runtime.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    gpu_timestamp_probe_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/routing_trace.c"), .flags = &.{"-std=c11"}, .language = .c });
    gpu_timestamp_probe_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mla_attention.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    gpu_timestamp_probe_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mhc.c"), .flags = &.{}, .language = .c });
    gpu_timestamp_probe_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mach_compat.c"), .flags = &.{}, .language = .c });
    gpu_timestamp_probe_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_engine.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    gpu_timestamp_probe_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_attention.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    gpu_timestamp_probe_disabled_test.root_module.linkFramework("Metal", .{});
    gpu_timestamp_probe_disabled_test.root_module.linkFramework("Foundation", .{});
    gpu_timestamp_probe_disabled_test.root_module.linkFramework("Accelerate", .{});
    const run_gpu_timestamp_probe_disabled_test = b.addRunArtifact(gpu_timestamp_probe_disabled_test);
    const gpu_timestamp_probe_disabled_test_step = b.step(
        "test-gpu-timestamp-probe-disabled",
        "Test compiled-out GPU timestamp public API stubs",
    );
    gpu_timestamp_probe_disabled_test_step.dependOn(&run_gpu_timestamp_probe_disabled_test.step);

    // --- Exact-Q4 scalar expert-source / per-read I/O self-test ---
    const exact_q4_io_test = b.addExecutable(.{
        .name = "test-exact-q4-io",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    exact_q4_io_test.root_module.addCSourceFile(.{
        .file = b.path("src/metal_infer/test_exact_q4_io.c"),
        .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror", "-DDMLX_EXACT_Q4_IO_TESTING", "-DDMLX_EXACT_Q4_PRODUCER_TESTING" },
        .language = .c,
    });
    exact_q4_io_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/engine.c"), .flags = &.{ "-Wno-deprecated-declarations", "-DDMLX_EXACT_Q4_IO_TESTING", "-DDMLX_EXACT_Q4_PRODUCER_TESTING" }, .language = .objective_c });
    exact_q4_io_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/metal_runtime.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    exact_q4_io_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/routing_trace.c"), .flags = &.{"-std=c11"}, .language = .c });
    exact_q4_io_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mla_attention.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    exact_q4_io_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mhc.c"), .flags = &.{}, .language = .c });
    exact_q4_io_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mach_compat.c"), .flags = &.{}, .language = .c });
    exact_q4_io_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_engine.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    exact_q4_io_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_attention.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    exact_q4_io_test.root_module.linkFramework("Metal", .{});
    exact_q4_io_test.root_module.linkFramework("Foundation", .{});
    exact_q4_io_test.root_module.linkFramework("Accelerate", .{});
    const run_exact_q4_io_test = b.addRunArtifact(exact_q4_io_test);
    const exact_q4_io_test_step = b.step(
        "test-exact-q4-io",
        "Test scalar exact-Q4 expert-source and per-read I/O lifecycle",
    );
    exact_q4_io_test_step.dependOn(&run_exact_q4_io_test.step);

    // --- Exact-Q4 transactional scalar stage and MLA sidecar self-test ---
    const exact_q4_stages_test = b.addExecutable(.{
        .name = "test-exact-q4-stages",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    exact_q4_stages_test.root_module.addCSourceFile(.{
        .file = b.path("src/metal_infer/test_exact_q4_stages.c"),
        .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror", "-DDMLX_EXACT_Q4_PRODUCER_TESTING" },
        .language = .c,
    });
    exact_q4_stages_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/engine.c"), .flags = &.{ "-Wno-deprecated-declarations", "-DDMLX_EXACT_Q4_PRODUCER_TESTING" }, .language = .objective_c });
    exact_q4_stages_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/metal_runtime.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    exact_q4_stages_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/routing_trace.c"), .flags = &.{"-std=c11"}, .language = .c });
    exact_q4_stages_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mla_attention.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    exact_q4_stages_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mhc.c"), .flags = &.{}, .language = .c });
    exact_q4_stages_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mach_compat.c"), .flags = &.{}, .language = .c });
    exact_q4_stages_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_engine.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    exact_q4_stages_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_attention.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    exact_q4_stages_test.root_module.linkFramework("Metal", .{});
    exact_q4_stages_test.root_module.linkFramework("Foundation", .{});
    exact_q4_stages_test.root_module.linkFramework("Accelerate", .{});
    const run_exact_q4_stages_test = b.addRunArtifact(exact_q4_stages_test);
    const exact_q4_stages_test_step = b.step(
        "test-exact-q4-stages",
        "Test transactional scalar stages and MLA path sidecar",
    );
    exact_q4_stages_test_step.dependOn(&run_exact_q4_stages_test.step);

    // Model-backed in-process oracle: production loader + scalar and current
    // batch APIs, with dynamically owned checkpoint captures.
    const batch_model_test = b.addExecutable(.{
        .name = "test-batch-oracle-model",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/dev_tests/test_batch_oracle_model.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    batch_model_test.root_module.addImport("mlx", mlx_z_module);
    batch_model_test.root_module.addImport("dmlx_internal", dmlx_internal_module);
    batch_model_test.root_module.addImport("regex", zig_regex.module("regex"));
    batch_model_test.root_module.addCSourceFile(.{
        .file = b.path("src/metal_infer/batch_oracle.c"),
        .flags = &.{"-std=c11"},
        .language = .c,
    });
    batch_model_test.root_module.addCSourceFile(.{
        .file = b.path("src/metal_infer/test_batch_oracle.c"),
        .flags = &.{"-std=c11"},
        .language = .c,
    });
    batch_model_test.root_module.addCSourceFile(.{ .file = b.path("src/models/moe_metal_wrapper.c"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    batch_model_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/engine.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .objective_c });
    batch_model_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/metal_runtime.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    batch_model_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/routing_trace.c"), .flags = &.{"-std=c11"}, .language = .c });
    batch_model_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mla_attention.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    batch_model_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mhc.c"), .flags = &.{}, .language = .c });
    batch_model_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mach_compat.c"), .flags = &.{}, .language = .c });
    batch_model_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_engine.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    batch_model_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_attention.c"), .flags = &.{}, .language = .c });
    batch_model_test.root_module.linkFramework("Metal", .{});
    batch_model_test.root_module.linkFramework("Foundation", .{});
    batch_model_test.root_module.linkFramework("Accelerate", .{});
    const run_batch_model_test = b.addRunArtifact(batch_model_test);

    // Reuse the same model-backed executable for Task 1.3. This separate run
    // step accepts `zig build ... -- --output <path>` without changing the
    // argument-free Task 1.2 model test.
    const run_batch_oracle_model = b.addRunArtifact(batch_model_test);
    if (b.args) |args| {
        run_batch_oracle_model.addArgs(args);
    }
    const run_batch_oracle_model_step = b.step(
        "run-batch-oracle-model",
        "Run final-logits and chunk-partition oracle against the real model",
    );
    run_batch_oracle_model_step.dependOn(&run_batch_oracle_model.step);

    const batch_oracle_test_step = b.step(
        "test-batch-oracle",
        "Test scalar/batch tensor comparison, capture ordering, and real model checkpoints",
    );
    batch_oracle_test_step.dependOn(&run_batch_oracle_test.step);
    batch_oracle_test_step.dependOn(&run_batch_capture_test.step);
    batch_oracle_test_step.dependOn(&run_batch_model_test.step);

    // --- Qwen4-35B-A3B oracle alignment + tokenizer parity harness ---
    const qwen4_oracle_dump = b.addExecutable(.{
        .name = "qwen4-oracle-dump",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/dev_tests/test_qwen4_oracle_dump.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    qwen4_oracle_dump.root_module.addImport("mlx", mlx_z_module);
    qwen4_oracle_dump.root_module.addImport("dmlx_internal", dmlx_internal_module);
    qwen4_oracle_dump.root_module.addImport("regex", zig_regex.module("regex"));
    qwen4_oracle_dump.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/qwen4_ane.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    qwen4_oracle_dump.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/qwen4_verify.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    qwen4_oracle_dump.root_module.addIncludePath(b.path("src/metal_infer"));
    addMlxGpuStream(b, qwen4_oracle_dump.root_module);
    for ([_][]const u8{ "Metal", "Foundation", "IOSurface" }) |fw| qwen4_oracle_dump.root_module.linkFramework(fw, .{});
    const install_qwen4_oracle = b.addInstallArtifact(qwen4_oracle_dump, .{});
    const build_qwen4_oracle_step = b.step("qwen4-oracle", "Build qwen4-oracle-dump binary");
    build_qwen4_oracle_step.dependOn(&install_qwen4_oracle.step);
    const run_qwen4_oracle_dump = b.addRunArtifact(qwen4_oracle_dump);
    if (b.args) |args| {
        run_qwen4_oracle_dump.addArgs(args);
    }
    const run_qwen4_oracle_dump_step = b.step(
        "run-qwen4-oracle",
        "Verify Qwen4-35B-A3B tokenizer parity, per-layer hidden stats, and 16-step greedy rollout against PR #2141 oracle",
    );
    run_qwen4_oracle_dump_step.dependOn(&run_qwen4_oracle_dump.step);

    // --- Tokenizer parity harness (real tokenizer.json vs HF golden) ---
    const tok_parity = b.addExecutable(.{
        .name = "tokenizer-parity",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/tokenizer_parity.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    tok_parity.root_module.addImport("mlx", mlx_z_module);
    const run_tok_parity = b.addRunArtifact(tok_parity);
    if (b.args) |args| {
        run_tok_parity.addArgs(args);
    }
    const run_tok_parity_step = b.step(
        "run-tokenizer-parity",
        "Encode golden strings with the real tokenizer.json and diff against HF tokenizers ids",
    );
    run_tok_parity_step.dependOn(&run_tok_parity.step);

    // --- Micro-benchmarks, oracles, and debug probes ---
    const mlx_tools = [_]MlxToolSpec{
        .{ .name = "glm53-oracle-dump", .root = "src/dev_tests/test_glm53_oracle_dump.zig", .step = "run-glm53-oracle-dump", .desc = "Dump GLM-5.3 oracle segments to artifacts/glm53_oracle", .link_moe = true },
        .{ .name = "qwen38-oracle-dump", .root = "src/dev_tests/test_qwen38_oracle_dump.zig", .step = "run-qwen38-oracle", .desc = "Dump Qwen3.8 oracle segments to artifacts/qwen38_oracle_zig", .link_moe = true },
        .{ .name = "qwen38-vision-oracle", .root = "src/dev_tests/test_qwen38_vision_oracle.zig", .step = "test-qwen38-vision-oracle", .desc = "Run Qwen3.8 vision oracle parity gates", .link_moe = true, .link_vision = true },
        .{ .name = "inkling2-vision-oracle", .root = "src/dev_tests/test_inkling2_vision_oracle.zig", .step = "test-inkling2-vision-oracle", .desc = "Compare Inkling vision features with official MLX oracle", .link_vision = true },
        .{ .name = "qwen38-profile", .root = "src/dev_tests/test_qwen38_profile.zig", .step = "run-qwen38-profile", .desc = "Profile Qwen3.8 decode: baseline ms/token + per-section breakdown", .link_moe = true },
        .{ .name = "dbg-addrms", .root = "src/dbg/dbg_addrms.zig", .step = "run-dbg-addrms", .desc = "debug scratch" },
        .{ .name = "dbg-mtp-drift", .root = "src/dbg/dbg_mtp_drift.zig", .step = "run-dbg-mtp-drift", .desc = "decode vs verify logits drift probe" },
        .{ .name = "dbg-mtp-load", .root = "src/dbg/dbg_mtp_load.zig", .step = "run-dbg-mtp-load", .desc = "smoke-load MTP drafter checkpoint" },
        .{ .name = "dbg-mtp-chain", .root = "src/dbg/dbg_mtp_chain.zig", .step = "run-dbg-mtp-chain", .desc = "chained-draft probe vs mlx_vlm reference" },
    };
    for (mlx_tools) |spec| {
        addMlxToolExe(b, target, optimize, mlx_z_module, dmlx_internal_module, spec);
    }

    const test_ane_split = b.addExecutable(.{
        .name = "test-ane-split",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/dev_tests/test_ane_split.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    test_ane_split.root_module.addImport("mlx", mlx_z_module);
    test_ane_split.root_module.addImport("dmlx_internal", dmlx_internal_module);
    test_ane_split.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/ane_split.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    test_ane_split.root_module.addIncludePath(b.path("src/metal_infer"));
    addMlxGpuStream(b, test_ane_split.root_module);
    for ([_][]const u8{ "Metal", "Foundation", "IOSurface" }) |fw| test_ane_split.root_module.linkFramework(fw, .{});
    const run_test_ane_split = b.addRunArtifact(test_ane_split);
    if (b.args) |args| run_test_ane_split.addArgs(args);
    const run_test_ane_split_step = b.step("run-test-ane-split", "ANE FFN split engine gate on real layer-0 weights");
    run_test_ane_split_step.dependOn(&run_test_ane_split.step);

    // --- Wave-5 bounded phase-aware chunk planner table tests (pure Zig) ---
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

    // --- Bounded decode timeline producer focused tests (Task 1.1) ---
    const decode_timeline_test = b.addExecutable(.{
        .name = "test-decode-timeline-producer",
        .root_module = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true }),
    });
    decode_timeline_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/test_decode_timeline_producer.c"), .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror", "-DDMLX_DECODE_TIMELINE_PROBE=1" }, .language = .c });
    decode_timeline_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/engine.c"), .flags = &.{ "-Wno-deprecated-declarations", "-DDMLX_DECODE_TIMELINE_PROBE=1" }, .language = .objective_c });
    decode_timeline_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/metal_runtime.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    decode_timeline_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/routing_trace.c"), .flags = &.{"-std=c11"}, .language = .c });
    decode_timeline_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mla_attention.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    decode_timeline_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mhc.c"), .flags = &.{}, .language = .c });
    decode_timeline_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mach_compat.c"), .flags = &.{}, .language = .c });
    decode_timeline_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_engine.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    decode_timeline_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_attention.c"), .flags = &.{}, .language = .c });
    decode_timeline_test.root_module.linkFramework("Metal", .{});
    decode_timeline_test.root_module.linkFramework("Foundation", .{});
    decode_timeline_test.root_module.linkFramework("Accelerate", .{});
    const run_decode_timeline_test = b.addRunArtifact(decode_timeline_test);
    const decode_timeline_test_step = b.step("test-decode-timeline", "Test bounded decode timeline producer and schema");
    decode_timeline_test_step.dependOn(&run_decode_timeline_test.step);

    const decode_timeline_disabled_test = b.addExecutable(.{
        .name = "test-decode-timeline-probe-disabled",
        .root_module = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true }),
    });
    decode_timeline_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/test_decode_timeline_probe_disabled.c"), .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror", "-DDMLX_DECODE_TIMELINE_PROBE=0" }, .language = .c });
    decode_timeline_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/engine.c"), .flags = &.{ "-Wno-deprecated-declarations", "-DDMLX_DECODE_TIMELINE_PROBE=0" }, .language = .objective_c });
    decode_timeline_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/metal_runtime.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    decode_timeline_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/routing_trace.c"), .flags = &.{"-std=c11"}, .language = .c });
    decode_timeline_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mla_attention.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    decode_timeline_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mhc.c"), .flags = &.{}, .language = .c });
    decode_timeline_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mach_compat.c"), .flags = &.{}, .language = .c });
    decode_timeline_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_engine.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    decode_timeline_disabled_test.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_attention.c"), .flags = &.{}, .language = .c });
    decode_timeline_disabled_test.root_module.linkFramework("Metal", .{});
    decode_timeline_disabled_test.root_module.linkFramework("Foundation", .{});
    decode_timeline_disabled_test.root_module.linkFramework("Accelerate", .{});
    const run_decode_timeline_disabled_test = b.addRunArtifact(decode_timeline_disabled_test);
    const decode_timeline_disabled_test_step = b.step("test-decode-timeline-disabled", "Test compiled-out decode timeline stubs");
    decode_timeline_disabled_test_step.dependOn(&run_decode_timeline_disabled_test.step);

    // --- Library ---
    const lib = b.addLibrary(.{
        .name = "dmlx_lib",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/root.zig"),
            .target = target,
            .optimize = optimize,
        }),
        .linkage = .static,
    });
    lib.root_module.addImport("mlx", mlx_z_module);
    lib.root_module.addImport("build_options", build_options.createModule());
    lib.root_module.addImport("regex", zig_regex.module("regex"));
    if (enable_mlx) b.installArtifact(lib);

    // --- Tests ---
    const test_filter = b.option([]const u8, "test-filter", "Filter library unit tests by name substring");
    const lib_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/tests.zig"),
            .target = target,
            .optimize = optimize,
        }),
        .filters = if (test_filter) |f| &.{f} else &.{},
    });
    lib_tests.root_module.addImport("mlx", mlx_z_module);
    lib_tests.root_module.addImport("build_options", mlx_enabled_options.createModule());
    lib_tests.root_module.addImport("regex", zig_regex.module("regex"));
    // Metal MoE C wrapper — needed for test compilation
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/models/moe_metal_wrapper.c"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/engine.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/routing_trace.c"), .flags = &.{"-std=c11"}, .language = .c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mla_attention.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/qwen38_verify.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/inkling2_verify.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dflash2_native.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/ane_ffn.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/ane_split.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/qwen4_ane.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/qwen4_verify.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/qwen3_omni_verify.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/code2wav_native.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/muse_glimmer_verify.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/metal_runtime.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/multimodal_native.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/vit_ane.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/gpu_keepalive.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/metal_prefill_gemm.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/metal_gqa_decode.m"), .flags = &.{"-fobjc-arc"}, .language = .objective_c });
    lib_tests.root_module.linkFramework("IOSurface", .{});
    addMlxGpuStream(b, lib_tests.root_module);
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mhc.c"), .flags = &.{}, .language = .c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mach_compat.c"), .flags = &.{}, .language = .c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/cpu_sme.c"), .flags = &.{"-std=c11"}, .language = .c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_engine.c"), .flags = &.{"-Wno-deprecated-declarations"}, .language = .c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/dspark_attention.c"), .flags = &.{}, .language = .c });
    lib_tests.root_module.addCSourceFile(.{ .file = b.path("src/vision/stb_image_impl.c"), .flags = &.{"-std=c11"}, .language = .c });
    lib_tests.root_module.addCSourceFile(.{
        .file = b.path("src/vision/imageio_decode.m"),
        .flags = &.{"-fobjc-arc"},
        .language = .objective_c,
    });
    lib_tests.root_module.addCSourceFile(.{
        .file = b.path("src/audio/macos_tts.m"),
        .flags = &.{ "-fobjc-arc", "-Wno-deprecated-declarations" },
        .language = .objective_c,
    });
    lib_tests.root_module.linkFramework("Metal", .{});
    lib_tests.root_module.linkFramework("Foundation", .{});
    lib_tests.root_module.linkFramework("ImageIO", .{});
    lib_tests.root_module.linkFramework("CoreGraphics", .{});
    lib_tests.root_module.linkFramework("Accelerate", .{});
    lib_tests.root_module.linkFramework("CoreML", .{});
    lib_tests.root_module.linkFramework("ApplicationServices", .{});
    lib_tests.root_module.linkFramework("AudioToolbox", .{});
    const run_lib_tests = b.addRunArtifact(lib_tests);
    if (b.args) |args| {
        run_lib_tests.addArgs(args);
    }
    const test_lib_step = b.step("test-lib", "Run library unit tests only (supports -- --test-filter ...)");
    test_lib_step.dependOn(&run_lib_tests.step);
    const test_step = b.step("test", "Run library tests");
    test_step.dependOn(&run_lib_tests.step);
    test_step.dependOn(&run_native_chunk_planner_tests.step);
    test_step.dependOn(&run_exact_q4_producer_test.step);
    test_step.dependOn(&run_exact_q4_io_test.step);
    test_step.dependOn(&run_exact_q4_stages_test.step);
    test_step.dependOn(&run_decode_timeline_test.step);
    test_step.dependOn(&run_decode_timeline_disabled_test.step);
    // test-exact-q4-producer carries a paired GPU timing gate (disabled
    // overhead must stay within 1% of baseline) that is squeezed when the
    // 95s library test binary and the other self-tests run concurrently
    // (standalone: 3/3; under full-suite load: intermittent 1%-gate trips).
    // Pin it to run after the heavy steps finish instead of weakening the
    // threshold. The standalone `zig build test-exact-q4-producer` step is
    // unaffected.
    run_exact_q4_producer_test.step.dependOn(&run_lib_tests.step);
    run_exact_q4_producer_test.step.dependOn(&run_native_chunk_planner_tests.step);
    run_exact_q4_producer_test.step.dependOn(&run_exact_q4_io_test.step);
    run_exact_q4_producer_test.step.dependOn(&run_exact_q4_stages_test.step);
    run_exact_q4_producer_test.step.dependOn(&run_decode_timeline_test.step);
    run_exact_q4_producer_test.step.dependOn(&run_decode_timeline_disabled_test.step);

    // --- Example ---
    const example = b.addExecutable(.{
        .name = "example",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/example.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    example.root_module.addImport("mlx", mlx_z_module);
    example.root_module.addImport("build_options", build_options.createModule());
    example.root_module.addImport("regex", zig_regex.module("regex"));
    if (enable_mlx) b.installArtifact(example);

    // --- CLI ---
    const cli = b.addExecutable(.{
        .name = "dmlx",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    cli.root_module.addImport("mlx", if (enable_mlx) mlx_z_module else mlx_disabled_module);
    cli.root_module.addImport("regex", zig_regex.module("regex"));
    cli.root_module.addImport("build_options", build_options.createModule());
    // Leave room for install_name_tool to rewrite dylib references when packaging.
    cli.headerpad_max_install_names = true;
    b.installArtifact(cli);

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

    // --- Zero-MLX Pure Native CLI (`zig build native-only` or `-Denable_mlx=false`) ---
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
        const objc_files = [_][]const u8{
            "src/metal_infer/qwen38_verify.m",
            "src/metal_infer/inkling2_verify.m",
            "src/metal_infer/dflash2_native.m",
            "src/metal_infer/ane_ffn.m",
            "src/metal_infer/ane_split.m",
            "src/metal_infer/qwen4_ane.m",
            "src/metal_infer/qwen4_verify.m",
            "src/metal_infer/qwen3_omni_verify.m",
            "src/metal_infer/muse_glimmer_verify.m",
            "src/metal_infer/metal_runtime.m",
            "src/metal_infer/multimodal_native.m",
            "src/metal_infer/vit_ane.m",
            "src/metal_infer/gpu_keepalive.m",
            "src/metal_infer/metal_prefill_gemm.m",
            "src/metal_infer/metal_gqa_decode.m",
            "src/vision/imageio_decode.m",
        };
        for (objc_files) |f| {
            nt.root_module.addCSourceFile(.{
                .file = b.path(f),
                .flags = &.{"-fobjc-arc"},
                .language = .objective_c,
            });
        }
        nt.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/mach_compat.c"), .flags = &.{}, .language = .c });
        nt.root_module.addCSourceFile(.{ .file = b.path("src/metal_infer/cpu_sme.c"), .flags = &.{"-std=c11"}, .language = .c });
        nt.root_module.addCSourceFile(.{ .file = b.path("src/vision/stb_image_impl.c"), .flags = &.{"-std=c11"}, .language = .c });
        nt.root_module.linkFramework("Metal", .{});
        nt.root_module.linkFramework("Foundation", .{});
        nt.root_module.linkFramework("Accelerate", .{});
        nt.root_module.linkFramework("IOSurface", .{});
        nt.root_module.linkFramework("ImageIO", .{});
        nt.root_module.linkFramework("CoreGraphics", .{});
        nt.root_module.linkFramework("CoreML", .{});
    }
    const install_native_cli = b.addInstallArtifact(native_cli, .{});
    const native_only_step = b.step("native-only", "Build pure Zero-MLX dmlx-native binary (no libmlx/libmlxc)");
    native_only_step.dependOn(&install_native_cli.step);

    const run_native_tests = b.addRunArtifact(native_tests);
    const native_test_step = b.step("test-native-only", "Run Zero-MLX native unit tests (no libmlx/libmlxc)");
    native_test_step.dependOn(&run_native_tests.step);

    // Optional isolated `dmlx-audio` sidecar plugin binary (Whisper STT + Kokoro TTS).
    const audio_plugin = b.addExecutable(.{
        .name = "dmlx-audio",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/audio_plugin_main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    audio_plugin.root_module.addImport("mlx", mlx_z_module);
    audio_plugin.root_module.addImport("regex", zig_regex.module("regex"));
    audio_plugin.root_module.addImport("build_options", mlx_enabled_options.createModule());
    audio_plugin.root_module.linkFramework("Metal", .{});
    audio_plugin.root_module.linkFramework("Foundation", .{});
    audio_plugin.root_module.linkFramework("Accelerate", .{});
    audio_plugin.headerpad_max_install_names = true;
    const install_audio_plugin = b.addInstallArtifact(audio_plugin, .{});
    const audio_plugin_step = b.step("audio-plugin", "Build standalone dmlx-audio sidecar plugin (Whisper STT + Kokoro TTS)");
    audio_plugin_step.dependOn(&install_audio_plugin.step);

    // Metal MoE + Metal inference engine
    inline for (.{ lib, example, cli }) |target_step| {
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/models/moe_metal_wrapper.c"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/engine.c"),
            .flags = &.{ "-Wno-deprecated-declarations", production_gpu_timestamp_probe_flag, decode_timeline_probe_flag },
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/routing_trace.c"),
            .flags = &.{"-std=c11"},
            .language = .c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/mla_attention.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/qwen38_verify.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/inkling2_verify.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/dflash2_native.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/ane_ffn.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/ane_split.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/qwen4_ane.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/qwen4_verify.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/qwen3_omni_verify.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/code2wav_native.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/muse_glimmer_verify.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/metal_runtime.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/multimodal_native.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/vit_ane.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/gpu_keepalive.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/metal_prefill_gemm.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/metal_gqa_decode.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.linkFramework("IOSurface", .{});
        if (target_step != cli or enable_mlx) {
            addMlxGpuStream(b, target_step.root_module);
        }
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/mhc.c"),
            .flags = &.{},
            .language = .c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/mach_compat.c"),
            .flags = &.{},
            .language = .c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/cpu_sme.c"),
            .flags = &.{"-std=c11"},
            .language = .c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/dspark_engine.c"),
            .flags = &.{"-Wno-deprecated-declarations"},
            .language = .c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/metal_infer/dspark_attention.c"),
            .flags = &.{},
            .language = .c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/vision/stb_image_impl.c"),
            .flags = &.{"-std=c11"},
            .language = .c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/vision/imageio_decode.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
        target_step.root_module.addCSourceFile(.{
            .file = b.path("src/audio/macos_tts.m"),
            .flags = &.{ "-fobjc-arc", "-Wno-deprecated-declarations" },
            .language = .objective_c,
        });
        target_step.root_module.linkFramework("Metal", .{});
        target_step.root_module.linkFramework("Foundation", .{});
        target_step.root_module.linkFramework("ImageIO", .{});
        target_step.root_module.linkFramework("CoreGraphics", .{});
        target_step.root_module.linkFramework("Accelerate", .{});
        target_step.root_module.linkFramework("CoreML", .{});
        target_step.root_module.linkFramework("ApplicationServices", .{});
        target_step.root_module.linkFramework("AudioToolbox", .{});
    }
}

const MlxToolSpec = struct {
    name: []const u8,
    root: []const u8,
    step: []const u8,
    desc: []const u8,
    link_moe: bool = false,
    link_vision: bool = false,
};

fn addMlxToolExe(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    mlx_z_module: *std.Build.Module,
    dmlx_internal_module: *std.Build.Module,
    spec: MlxToolSpec,
) void {
    const exe = b.addExecutable(.{
        .name = spec.name,
        .root_module = b.createModule(.{
            .root_source_file = b.path(spec.root),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    exe.root_module.addImport("mlx", mlx_z_module);
    exe.root_module.addImport("dmlx_internal", dmlx_internal_module);
    if (spec.link_moe) {
        exe.root_module.addCSourceFile(.{
            .file = b.path("src/models/moe_metal_wrapper.c"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
    }
    if (spec.link_vision) {
        exe.root_module.addCSourceFile(.{
            .file = b.path("src/vision/stb_image_impl.c"),
            .flags = &.{"-std=c11"},
            .language = .c,
        });
        exe.root_module.addCSourceFile(.{
            .file = b.path("src/vision/imageio_decode.m"),
            .flags = &.{"-fobjc-arc"},
            .language = .objective_c,
        });
    }
    if (spec.link_moe or spec.link_vision) {
        exe.root_module.linkFramework("Metal", .{});
        exe.root_module.linkFramework("Foundation", .{});
    }
    if (spec.link_vision) {
        exe.root_module.linkFramework("ImageIO", .{});
        exe.root_module.linkFramework("CoreGraphics", .{});
    }
    const run = b.addRunArtifact(exe);
    if (b.args) |args| run.addArgs(args);
    const step = b.step(spec.step, spec.desc);
    step.dependOn(&run.step);
}
