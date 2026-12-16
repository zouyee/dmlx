// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

//! Unified Runtime Configuration — single source of truth for all runtime
//! policy knobs (memory guards, speculative batching, audio/realtime, server).
//!
//! Resolution contract:
//!   1. Explicit CLI flag (when passed) always wins.
//!   2. Explicit environment variable overrides automatic hardware defaults.
//!   3. Automatic hardware-scaled defaults apply when neither is set.
//!
//! `dmlx doctor` inspects this exact module so diagnostics always match runtime
//! behavior.

const std = @import("std");
const memory_mod = @import("memory.zig");

pub const SpecBatchLimit = struct {
    max_slots: usize,
    explicit: bool,
    source: []const u8,
};

pub const WiredLimit = struct {
    bytes: ?usize,
    explicit: bool,
    source: []const u8,
};

pub const CacheClearLimit = struct {
    bytes: usize,
    explicit: bool,
    source: []const u8,
};

pub const BatchNodesConfig = struct {
    nodes: usize,
    explicit: bool,
    source: []const u8,
};

pub fn envStr(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.span(raw);
    return if (s.len > 0) s else null;
}

pub fn envUsize(name: [*:0]const u8) ?usize {
    const s = envStr(name) orelse return null;
    return std.fmt.parseInt(usize, s, 10) catch null;
}

pub fn envFlagSet(name: [*:0]const u8) bool {
    return std.c.getenv(name) != null;
}

// ------------------------------------------------------------------
// Memory & Guard policies
// ------------------------------------------------------------------

/// Single source of truth for the MLX GPU wired memory limit (shared by server
/// startup `mlx_set_wired_limit`, `EngineLoop.canAdmitConcurrentSlot`, and
/// `dmlx doctor`). Priority: `DMLX_NO_WIRED_LIMIT` > `DMLX_WIRED_LIMIT_MB` >
/// auto 75% of physical RAM.
pub fn wiredLimit() WiredLimit {
    if (envFlagSet("DMLX_NO_WIRED_LIMIT")) {
        return .{ .bytes = null, .explicit = true, .source = "DMLX_NO_WIRED_LIMIT" };
    }
    if (envUsize("DMLX_WIRED_LIMIT_MB")) |mb| {
        if (mb == 0) return .{ .bytes = null, .explicit = true, .source = "DMLX_WIRED_LIMIT_MB=0" };
        return .{ .bytes = mb * 1024 * 1024, .explicit = true, .source = "DMLX_WIRED_LIMIT_MB" };
    }
    const sys_mem = memory_mod.getSystemMemoryBytes();
    if (sys_mem == 0) return .{ .bytes = null, .explicit = false, .source = "unknown" };
    return .{ .bytes = (sys_mem / 4) * 3, .explicit = false, .source = "auto" };
}

/// Adaptive MLX buffer-pool clear threshold scaled by physical RAM.
pub fn cacheClearThreshold() CacheClearLimit {
    const gib: usize = 1024 * 1024 * 1024;
    if (envUsize("DMLX_ENGINE_CACHE_CLEAR_GB")) |gb| {
        const val = if (gb == 0) std.math.maxInt(usize) else gb * gib;
        return .{ .bytes = val, .explicit = true, .source = "DMLX_ENGINE_CACHE_CLEAR_GB" };
    }
    const total = memory_mod.getSystemMemoryBytes();
    const bytes: usize = if (total == 0 or total >= 60 * gib) 8 * gib else 2 * gib;
    return .{ .bytes = bytes, .explicit = false, .source = "auto" };
}

// ------------------------------------------------------------------
// Speculative Batching policies (DFlash2 / DSpine / MTP)
// ------------------------------------------------------------------

/// Adaptive default max concurrent slots for speculative batching scaled by
/// Mac unified memory.
pub fn adaptiveSpecMaxBatchSlots(total_ram_bytes: usize) usize {
    const gib: usize = 1024 * 1024 * 1024;
    if (total_ram_bytes == 0) return 4;
    if (total_ram_bytes >= 120 * gib) return 32;
    if (total_ram_bytes >= 60 * gib) return 16;
    if (total_ram_bytes >= 44 * gib) return 8;
    if (total_ram_bytes >= 30 * gib) return 4;
    return 2;
}

/// Resolve effective max concurrent slots for speculative batching.
/// Priority: CLI `--spec-max-batch` > `DMLX_SPEC_MAX_BATCH` >
/// legacy `DMLX_MTP_MAX_BATCH` > adaptive RAM tier. Clamped to [1, cap].
pub fn specMaxBatchSlots(explicit_cli: ?usize, cap: usize) SpecBatchLimit {
    const hi = @max(@as(usize, 1), cap);
    if (explicit_cli) |n| {
        return .{ .max_slots = @max(@as(usize, 1), @min(n, hi)), .explicit = true, .source = "--spec-max-batch" };
    }
    if (envUsize("DMLX_SPEC_MAX_BATCH")) |n| {
        return .{ .max_slots = @max(@as(usize, 1), @min(n, hi)), .explicit = true, .source = "DMLX_SPEC_MAX_BATCH" };
    }
    if (envUsize("DMLX_MTP_MAX_BATCH")) |n| {
        return .{ .max_slots = @max(@as(usize, 1), @min(n, hi)), .explicit = true, .source = "DMLX_MTP_MAX_BATCH" };
    }
    const auto_n = adaptiveSpecMaxBatchSlots(memory_mod.getSystemMemoryBytes());
    return .{ .max_slots = @max(@as(usize, 1), @min(auto_n, hi)), .explicit = false, .source = "auto" };
}

/// Adaptive per-slot draft node count for N-slot speculative verify.
/// Reduces MoE active-expert inflation at B=3..4 (keeping S<=16 tile16 sweet
/// spot) while preserving high acceptance at B=2 and B=8.
pub fn adaptiveSpecBatchNodes(active_count: usize, max_total_rows: usize) usize {
    if (active_count == 0) return 1;
    const row_budget = max_total_rows / active_count;
    const max_from_budget = if (row_budget > 1) row_budget - 1 else 1;
    const target: usize = if (active_count <= 2)
        5
    else if (active_count <= 4)
        3
    else
        5;
    return @max(@as(usize, 1), @min(target, max_from_budget));
}

/// Resolve per-slot draft node count. Explicit `DMLX_SPEC_BATCH_NODES` (or
/// legacy `DMLX_DF2_BATCH_NODES`) overrides the adaptive curve.
pub fn specBatchNodes(active_count: usize, max_total_rows: usize) BatchNodesConfig {
    const row_budget = if (active_count > 0) max_total_rows / active_count else max_total_rows;
    const max_from_budget = if (row_budget > 1) row_budget - 1 else 1;
    if (envUsize("DMLX_SPEC_BATCH_NODES")) |n| {
        return .{
            .nodes = @max(@as(usize, 1), @min(@min(n, 7), max_from_budget)),
            .explicit = true,
            .source = "DMLX_SPEC_BATCH_NODES",
        };
    }
    if (envUsize("DMLX_DF2_BATCH_NODES")) |n| {
        return .{
            .nodes = @max(@as(usize, 1), @min(@min(n, 7), max_from_budget)),
            .explicit = true,
            .source = "DMLX_DF2_BATCH_NODES",
        };
    }
    return .{
        .nodes = adaptiveSpecBatchNodes(active_count, max_total_rows),
        .explicit = false,
        .source = "auto",
    };
}

/// Estimate additional unified memory needed to admit one concurrent
/// speculative slot (GDN/PLE/DFlash2 base state + KV slab for `prompt_tokens`).
/// Used to price cached prefix restoration and burst admission before allocation.
pub fn estimateConcurrentSlotBytes(prompt_tokens: usize) usize {
    const base_state_bytes: usize = 96 * 1024 * 1024; // ~96 MiB GDN + DFlash2 ring + PLE
    const kv_bytes_per_tok: usize = 32 * 1024; // conservative 32 KiB/tok BF16 KV budget
    return base_state_bytes +| (prompt_tokens *| kv_bytes_per_tok);
}

/// Metal command buffer watchdog timeout in milliseconds (`DMLX_METAL_TIMEOUT_MS`,
/// default 30000 ms, clamped to [1000, 300000]).
pub fn metalTimeoutMs() u32 {
    const raw = envUsize("DMLX_METAL_TIMEOUT_MS") orelse 30000;
    return @intCast(@max(@as(usize, 1000), @min(raw, 300000)));
}

// ------------------------------------------------------------------
// Audio & Realtime policies
// ------------------------------------------------------------------

/// Optional local directory path for the native `mlx-c` Whisper STT model
/// (`DMLX_NATIVE_STT_MODEL`). When unset, auto-discovers installed
/// `whisper-large-v3-turbo` from the dmlx model catalog.
pub fn nativeSttModel() ?[]const u8 {
    return envStr("DMLX_NATIVE_STT_MODEL");
}

/// Optional local directory path for the native `mlx-c` Kokoro TTS model
/// (`DMLX_NATIVE_TTS_MODEL`). When unset, auto-discovers installed
/// `kokoro-82m` from the dmlx model catalog.
pub fn nativeTtsModel() ?[]const u8 {
    return envStr("DMLX_NATIVE_TTS_MODEL");
}

pub fn ttsCmd() ?[]const u8 {
    return envStr("DMLX_TTS_CMD");
}

/// Optional neural TTS model ID/path executed via `mlx_audio.tts.generate`
/// (e.g. `mlx-community/Kokoro-82M-bf16`). Takes effect when `DMLX_TTS_CMD` is unset.
pub fn ttsModel() ?[]const u8 {
    return envStr("DMLX_TTS_MODEL");
}

pub fn sttCmd() ?[]const u8 {
    return envStr("DMLX_STT_CMD");
}

/// Optional neural STT model ID/path executed via `mlx_audio.stt.generate`
/// (e.g. `mlx-community/whisper-large-v3-turbo-asr-fp16`). Takes effect when
/// `DMLX_STT_CMD` is unset.
pub fn sttModel() ?[]const u8 {
    return envStr("DMLX_STT_MODEL");
}

/// Optional Python executable used by the persistent `mlx-audio` neural worker
/// (`DMLX_MLX_AUDIO_PYTHON`). When unset, auto-resolved from the shebang of
/// `mlx_audio.tts.generate` / `mlx_audio.stt.generate` or `python3`.
pub fn mlxAudioPython() ?[]const u8 {
    return envStr("DMLX_MLX_AUDIO_PYTHON");
}

pub fn whisperModel() ?[]const u8 {
    return envStr("DMLX_WHISPER_MODEL");
}

pub fn realtimeAudioChunkBytes() usize {
    const raw = envUsize("DMLX_REALTIME_AUDIO_CHUNK_BYTES") orelse 16384;
    return @max(@as(usize, 4096), @min(raw, 65536));
}

pub fn realtimeSentenceTtsEnabled() bool {
    return !envFlagSet("DMLX_NO_REALTIME_STREAM_TTS");
}

// ------------------------------------------------------------------
// Server & Catalog policies
// ------------------------------------------------------------------

pub fn modelHome() ?[]const u8 {
    return envStr("DMLX_MODEL_HOME");
}

pub fn allowLocalImages() bool {
    return envFlagSet("DMLX_ALLOW_LOCAL_IMAGES");
}

pub fn warmupMaxTokens() ?usize {
    return envUsize("DMLX_WARMUP_MAX_TOKENS");
}

// ------------------------------------------------------------------
// Tests
// ------------------------------------------------------------------

test "adaptiveSpecMaxBatchSlots scales with Mac unified RAM" {
    const gib: usize = 1024 * 1024 * 1024;
    try std.testing.expectEqual(@as(usize, 2), adaptiveSpecMaxBatchSlots(24 * gib));
    try std.testing.expectEqual(@as(usize, 4), adaptiveSpecMaxBatchSlots(32 * gib));
    try std.testing.expectEqual(@as(usize, 8), adaptiveSpecMaxBatchSlots(48 * gib));
    try std.testing.expectEqual(@as(usize, 16), adaptiveSpecMaxBatchSlots(64 * gib));
    try std.testing.expectEqual(@as(usize, 32), adaptiveSpecMaxBatchSlots(128 * gib));
}

test "specMaxBatchSlots prioritizes explicit CLI over auto" {
    const explicit = specMaxBatchSlots(12, 32);
    try std.testing.expectEqual(@as(usize, 12), explicit.max_slots);
    try std.testing.expect(explicit.explicit);
    const clamped = specMaxBatchSlots(64, 32);
    try std.testing.expectEqual(@as(usize, 32), clamped.max_slots);
}

test "adaptiveSpecBatchNodes targets MoE sweet spots and respects row budget" {
    try std.testing.expectEqual(@as(usize, 5), adaptiveSpecBatchNodes(2, 64));
    try std.testing.expectEqual(@as(usize, 3), adaptiveSpecBatchNodes(4, 64));
    try std.testing.expectEqual(@as(usize, 5), adaptiveSpecBatchNodes(8, 64));
    try std.testing.expectEqual(@as(usize, 3), adaptiveSpecBatchNodes(16, 64));
    try std.testing.expectEqual(@as(usize, 1), adaptiveSpecBatchNodes(32, 64));
}
