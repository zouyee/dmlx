// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

/// Benchmark: load all weights and report time + memory.
/// Run with: zig build run-load-bench
const std = @import("std");
const loader_mod = @import("loader.zig");

pub fn main() !void {
    var gpa = std.heap.DebugAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const env_path = if (std.c.getenv("DMLX_DSV4_MODEL_DIR")) |p| std.mem.span(p) else null;
    const default_path = if (env_path == null) blk: {
        const home = std.mem.span(std.c.getenv("HOME") orelse return error.MissingHome);
        break :blk try std.fs.path.join(allocator, &.{ home, "models", "DeepSeek-V4-Flash-4bit" });
    } else null;
    defer if (default_path) |p| allocator.free(p);
    const model_path = env_path orelse default_path.?;

    var l = try loader_mod.NativeEngineLoader.init(allocator, model_path);
    defer l.deinit();

    const cfg = try l.loadConfig();
    std.debug.print("Config: {d} layers, vocab {d}, {d} experts\n", .{
        cfg.num_hidden_layers, cfg.vocab_size, cfg.n_routed_experts,
    });

    // 60s timeout
    std.debug.print("Loading weights (timeout=60s)...\n", .{});
    var store = try l.loadWeights(cfg, 60_000);
    defer store.deinit();

    std.debug.print("Load complete.\n", .{});
    std.debug.print("  embed[0..3]: {d:.4} {d:.4} {d:.4}\n", .{
        store.embed_f32[0], store.embed_f32[1], store.embed_f32[2],
    });
    std.debug.print("  lm_head[0..3]: {d:.4} {d:.4} {d:.4}\n", .{
        store.lm_head_f32[0], store.lm_head_f32[1], store.lm_head_f32[2],
    });
    std.debug.print("  final_norm[0..3]: {d:.4} {d:.4} {d:.4}\n", .{
        store.weights.final_norm[0], store.weights.final_norm[1], store.weights.final_norm[2],
    });
}
