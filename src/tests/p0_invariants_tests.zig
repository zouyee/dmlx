// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const generation = @import("../generation.zig");
const metrics_mod = @import("../metrics.zig");
const native_cal = @import("../models/common/native_calibration.zig");
const lrfu_mod = @import("../models/common/lrfu_expert_cache.zig");
const qwen4_adapter = @import("../models/qwen4/adapter.zig");
const qwen38_adapter = @import("../models/qwen38/adapter.zig");
const inkling2_adapter = @import("../models/inkling2/adapter.zig");
const muse_adapter = @import("../models/muse_glimmer/adapter.zig");
const omni_adapter = @import("../models/qwen3_omni/adapter.zig");
const gemma4_adapter = @import("../models/gemma4/adapter.zig");
const dsv4_adapter = @import("../models/deepseek_v4/adapter.zig");
const qwen4_runner = @import("../models/qwen4/native_runner.zig");
const qwen38_runner = @import("../models/qwen38/native_runner.zig");
const omni_runner = @import("../models/qwen3_omni/native_runner.zig");
const gemma4_runner = @import("../models/gemma4/native_runner.zig");
const muse_runner = @import("../models/muse_glimmer/native_runner.zig");
const inkling2_runner = @import("../models/inkling2/native_runner.zig");
const generic_runner = @import("../models/common/generic_runner.zig");
const dsv4_runner = @import("../models/deepseek_v4/runner.zig");
const audio_backend = @import("../audio/backend.zig");
const openai_mod = @import("../server/openai.zig");
const rt_controls = @import("../server/realtime_controls.zig");
const rt_session = @import("../server/realtime_session.zig");
const rt_proto = @import("../server/realtime_protocol.zig");

fn readFileBytes(allocator: std.mem.Allocator, path: [:0]const u8) ![]u8 {
    const f = std.c.fopen(path, "rb") orelse return error.FileNotFound;
    defer _ = std.c.fclose(f);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var chunk: [4096]u8 = undefined;
    while (true) {
        const n = std.c.fread(&chunk, 1, chunk.len, f);
        if (n == 0) break;
        try out.appendSlice(allocator, chunk[0..n]);
    }
    return out.toOwnedSlice(allocator);
}

fn checkAsciiOnly(allocator: std.mem.Allocator, path: [:0]const u8) !void {
    const data = try readFileBytes(allocator, path);
    defer allocator.free(data);
    for (data, 0..) |b, i| {
        if (b >= 0x80) {
            std.debug.print("Non-ASCII byte 0x{x:0>2} at offset {d} in {s}\n", .{ b, i, path });
            return error.NonAsciiInMetalHeader;
        }
    }
}

test "p0: standalone Metal shaders and headers contain ASCII only" {
    const alloc = std.testing.allocator;
    const dir = std.c.opendir("src/metal_infer/shaders") orelse return error.DirOpenFailed;
    defer _ = std.c.closedir(dir);

    var checked: usize = 0;
    while (std.c.readdir(dir)) |entry| {
        const name_z: [*:0]const u8 = @ptrCast(&entry.name);
        const name = std.mem.span(name_z);
        if (!std.mem.endsWith(u8, name, ".metal")) continue;

        const full_path = try std.fmt.allocPrintSentinel(alloc, "src/metal_infer/shaders/{s}", .{name}, 0);
        defer alloc.free(full_path);
        try checkAsciiOnly(alloc, full_path);
        checked += 1;
    }
    try checkAsciiOnly(alloc, "src/metal_infer/metal_common.h");
    try checkAsciiOnly(alloc, "src/metal_infer/metal_shim.h");
    try checkAsciiOnly(alloc, "src/metal_infer/ane_common.h");
    try checkAsciiOnly(alloc, "src/metal_infer/ane_shim.h");
    try checkAsciiOnly(alloc, "src/metal_infer/shaders.h");
    try checkAsciiOnly(alloc, "src/models/moe_kernel.metal");
    try std.testing.expect(checked >= 20);
}

fn expectStopTokensValid(stops: []const u32, expected_eos: []const u32) !void {
    try std.testing.expect(stops.len > 0);
    for (stops, 0..) |tok, i| {
        for (stops[i + 1 ..]) |other| {
            try std.testing.expect(tok != other);
        }
    }
    var has_intersection = false;
    for (stops) |tok| {
        if (std.mem.indexOfScalar(u32, expected_eos, tok) != null) {
            has_intersection = true;
            break;
        }
    }
    try std.testing.expect(has_intersection);
}

test "p0: explicit adapter stop_tokens intersect model family EOS ids" {
    // Qwen4: <|im_end|>=248046, <|endoftext|>=248044
    try expectStopTokensValid(&qwen4_adapter.qwen4_stop_tokens, &.{ 248046, 248044 });
    try std.testing.expectEqual(generation.ToolCallProtocol.standard_xml, qwen4_adapter.qwen4_stop_protocol.tool_protocol);
    // Qwen3.8: <|im_end|>=248046, <|endoftext|>=248044
    try expectStopTokensValid(&qwen38_adapter.qwen38_stop_tokens, &.{ 248046, 248044 });
    try std.testing.expectEqual(generation.ToolCallProtocol.standard_xml, qwen38_adapter.qwen38_stop_protocol.tool_protocol);
    // Inkling-2-Mini: <|return|>=200006
    try expectStopTokensValid(&inkling2_adapter.inkling2_stop_tokens, &.{200006});
    try std.testing.expectEqual(generation.ToolCallProtocol.inkling_channel, inkling2_adapter.inkling2_stop_protocol.tool_protocol);
    // Muse-Glimmer-1.5: <|end_of_text|>=200001, <|eot|>=200008
    try expectStopTokensValid(&muse_adapter.muse_stop_tokens, &.{ 200001, 200008 });
    try std.testing.expectEqual(generation.ToolCallProtocol.muse_channel, muse_adapter.muse_stop_protocol.tool_protocol);
    try std.testing.expectEqual(@as(?u32, 200007), muse_adapter.muse_stop_protocol.tool_call_end_token);
    // Qwen3-Omni: <|im_end|>=151645, <|endoftext|>=151643
    try expectStopTokensValid(&omni_adapter.omni_stop_tokens, &.{ 151645, 151643 });
    try std.testing.expectEqual(generation.ToolCallProtocol.standard_xml, omni_adapter.qwen3_omni_stop_protocol.tool_protocol);
    // Gemma 4: <eos>=1, <turn|>=106, <|tool_response>=50
    try expectStopTokensValid(&gemma4_adapter.gemma4_stop_tokens, &.{ 1, 106, 50 });
    try std.testing.expectEqual(generation.ToolCallProtocol.gemma4_channel, gemma4_adapter.gemma4_stop_protocol.tool_protocol);
    try std.testing.expectEqual(@as(?u32, 50), gemma4_adapter.gemma4_stop_protocol.tool_call_end_token);
    // DeepSeek-V4: <|end_of_sentence|>=1
    try expectStopTokensValid(&dsv4_adapter.dsv4_stop_tokens, &.{1});
    try std.testing.expectEqual(generation.ToolCallProtocol.standard_xml, dsv4_adapter.dsv4_stop_protocol.tool_protocol);
}

test "p1: metrics render exposes MTP rounds, verify seconds, and acceptance gauges" {
    var m = metrics_mod.Metrics.init();
    m.addMtpRound(7, 5, 12_500);
    m.addMtpRound(7, 3, 10_500);
    const body = try m.render(std.testing.allocator, 0, 100, 100);
    defer std.testing.allocator.free(body);
    try std.testing.expect(std.mem.indexOf(u8, body, "dmlx_mtp_drafts_total 14\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "dmlx_mtp_accepted_drafts_total 8\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "dmlx_mtp_rounds_total 2\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "dmlx_mtp_verify_seconds_sum 0.023000\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "dmlx_mtp_avg_accepted_drafts 4.0000\n") != null);
}

test "p1: NativeCalibration.shouldPairBatch gates regressive B=2 MoE pairing" {
    var cal = native_cal.NativeCalibration.init(std.testing.allocator, "test_moe_gate");
    defer cal.deinit();
    cal.enabled = true;
    cal.persist_enabled = false;
    // Warmup: < 4 samples must allow pairing so costs can be measured.
    try std.testing.expect(cal.shouldPairBatch(2, 7, 7));
    for (0..5) |_| {
        cal.observe(1, 7, 20.0, 4.0); // B=1: ~20 ms
        cal.observe(2, 7, 45.0, 4.0); // B=2: 45 ms (> 2 * 20 ms -> net regression)
    }
    try std.testing.expect(!cal.shouldPairBatch(2, 7, 7));

    // When B=2 is clearly faster than 2x B=1, pairing is allowed.
    var cal_fast = native_cal.NativeCalibration.init(std.testing.allocator, "test_moe_fast");
    defer cal_fast.deinit();
    cal_fast.enabled = true;
    cal_fast.persist_enabled = false;
    for (0..5) |_| {
        cal_fast.observe(1, 7, 20.0, 4.0);
        cal_fast.observe(2, 7, 30.0, 4.0); // 1.33x aggregate throughput gain
    }
    try std.testing.expect(cal_fast.shouldPairBatch(2, 7, 7));
}

test "p2: LrfuExpertCache draft-guided prefetch warms next layer without disrupting active pins" {
    var cache = try lrfu_mod.LrfuExpertCache.init(std.testing.allocator, 8, 16384);
    defer cache.deinit();

    // Active layer 0 pins experts 1 and 2.
    var active_plan = try cache.partitionAndPin(0, &.{ 1, 2 });
    cache.completeMissing(&active_plan, true);

    // Draft-guided prefetch for layer 1 experts 10 and 11 while layer 0 is still pinned.
    const pf = cache.planPrefetch(1, &.{ 10, 11, 10 });
    try std.testing.expectEqual(@as(usize, 2), pf.count);
    cache.completePrefetch(&pf, true);
    cache.unpinPlan(&active_plan);

    // Now layer 1 executes: both prefetched experts must be 100% resident hits (0 misses).
    const before_misses = cache.stats().misses;
    var l1_plan = try cache.partitionAndPin(1, &.{ 10, 11 });
    defer cache.unpinPlan(&l1_plan);
    try std.testing.expectEqual(@as(usize, 2), l1_plan.resident_count);
    try std.testing.expectEqual(@as(usize, 0), l1_plan.missing_count);
    try std.testing.expectEqual(before_misses, cache.stats().misses);
    try std.testing.expectEqual(@as(u64, 2), cache.stats().prefetches);
}

test "p0: parseWav handles u32-overflowing sample_rate without panic" {
    var wav: [46]u8 = .{0} ** 46;
    @memcpy(wav[0..4], "RIFF");
    std.mem.writeInt(u32, wav[4..8], 38, .little);
    @memcpy(wav[8..12], "WAVE");
    @memcpy(wav[12..16], "fmt ");
    std.mem.writeInt(u32, wav[16..20], 16, .little);
    std.mem.writeInt(u16, wav[20..22], 1, .little); // PCM
    std.mem.writeInt(u16, wav[22..24], 2, .little); // channels = 2
    std.mem.writeInt(u32, wav[24..28], 0xFFFF_FFFF, .little); // sample_rate overflow trigger
    std.mem.writeInt(u16, wav[34..36], 16, .little); // 16-bit
    @memcpy(wav[36..40], "data");
    std.mem.writeInt(u32, wav[40..44], 2, .little);
    const parsed = audio_backend.parseWav(&wav);
    try std.testing.expect(parsed != null);
    try std.testing.expect(std.math.isFinite(parsed.?.duration_sec));
}

test "p2: openai validateSampling rejects zero max_tokens, negative/NaN temperature, and non-positive repetition_penalty" {
    const base: openai_mod.ChatCompletionRequest = .{
        .model = "test",
        .messages = &.{},
    };
    var r = base;
    r.max_tokens = 0;
    try std.testing.expectError(error.InvalidMaxTokens, openai_mod.validateSampling(r));

    r = base;
    r.max_completion_tokens = 0;
    try std.testing.expectError(error.InvalidMaxTokens, openai_mod.validateSampling(r));

    r = base;
    r.temperature = -0.1;
    try std.testing.expectError(error.InvalidTemperature, openai_mod.validateSampling(r));

    r = base;
    r.temperature = std.math.nan(f32);
    try std.testing.expectError(error.InvalidTemperature, openai_mod.validateSampling(r));

    r = base;
    r.repetition_penalty = 0.0;
    try std.testing.expectError(error.InvalidRepetitionPenalty, openai_mod.validateSampling(r));
}

test "p2: ActionStuckBreaker rejects multiplication overflow and RealtimeSession preserves UTF-8 on recordAction" {
    const dummy = [_]u8{0} ** 16;
    try std.testing.expectError(
        error.InvalidFrame,
        rt_controls.ActionStuckBreaker.makeThumbFromRgb(&dummy, std.math.maxInt(usize), 2),
    );

    var sess = try rt_session.RealtimeSession.init(std.testing.allocator);
    defer sess.deinit();
    // 100 repetitions of 3-byte UTF-8 char = 300 bytes (> 240 byte cap)
    const ch = "中";
    var buf: [300]u8 = undefined;
    for (0..100) |i| @memcpy(buf[i * 3 .. i * 3 + 3], ch);
    sess.recordAction(&buf);
    try std.testing.expectEqual(@as(usize, 1), sess.recent_actions.items.len);
    const recorded = sess.recent_actions.items[0];
    try std.testing.expect(recorded.len <= 240);
    try std.testing.expect(std.unicode.utf8ValidateSlice(recorded));
}

test "p2: realtime_protocol ignores non-finite temperature values" {
    var parsed = rt_proto.parseClientJson(
        std.testing.allocator,
        "{\"type\":\"session.update\",\"session\":{\"temperature\":1e400}}",
    );
    defer parsed.deinit(std.testing.allocator);
    switch (parsed) {
        .session_update => |su| try std.testing.expect(su.temperature == null),
        else => return error.UnexpectedEvent,
    }
}

test "p2: LrfuExpertCache rejects external unready prefetch slot" {
    var cache = try lrfu_mod.LrfuExpertCache.init(std.testing.allocator, 4, 4096);
    defer cache.deinit();
    const pf = cache.planPrefetch(0, &.{7});
    try std.testing.expectEqual(@as(usize, 1), pf.count);
    // Intentionally omit completePrefetch(&pf, true)
    try std.testing.expectError(error.UnreadyPrefetchSlot, cache.partitionAndPin(0, &.{7}));
    cache.completePrefetch(&pf, false);
}

test "p0: qwen3_omni exposes full native RealtimeOps contract and Talker codec sampler blocks special IDs" {
    const cfg = omni_adapter.config_mod.Qwen3OmniConfig{};
    const rt_ops = omni_adapter.buildRealtimeOps(cfg);
    try std.testing.expectEqualStrings("qwen3_omni", rt_ops.backend_name);
    try std.testing.expect(rt_ops.supports_audio);
    try std.testing.expect(rt_ops.supports_vision);
    try std.testing.expect(rt_ops.preloadMultimodal != null);
    try std.testing.expectEqual(@as(u32, 151652), rt_ops.vision_start_token_id);
    try std.testing.expectEqual(@as(u32, 151655), rt_ops.image_token_id);
    try std.testing.expectEqual(@as(u32, 151653), rt_ops.vision_end_token_id);
    try std.testing.expectEqual(@as(u32, 151669), rt_ops.audio_start_token_id);
    try std.testing.expectEqual(@as(u32, 151675), rt_ops.audio_token_id);
    try std.testing.expectEqual(@as(u32, 151670), rt_ops.audio_end_token_id);

    // Ensure sampleCodec0 blocks special IDs [2048..3072) except codec_eos_token_id (2150).
    var logits = [_]f32{-100.0} ** 3072;
    logits[2049] = 50.0; // blocked special ID
    logits[2148] = 50.0; // blocked codec_pad_id
    logits[42] = 10.0; // valid audio code
    var prng = std.Random.DefaultPrng.init(12345);
    const sampled = try omni_adapter.talker_native_runner_mod.sampleCodec0(
        std.testing.allocator,
        &logits,
        &.{},
        cfg.talker.codec_eos_token_id,
        prng.random(),
    );
    try std.testing.expectEqual(@as(u32, 42), sampled);

    // EOS (2150) remains selectable when dominant.
    logits[cfg.talker.codec_eos_token_id] = 60.0;
    const sampled_eos = try omni_adapter.talker_native_runner_mod.sampleCodec0(
        std.testing.allocator,
        &logits,
        &.{},
        cfg.talker.codec_eos_token_id,
        prng.random(),
    );
    try std.testing.expectEqual(cfg.talker.codec_eos_token_id, sampled_eos);
}

test "p0: all 8 native model families expose unified multi-slot continuous-batching and lifecycle contract" {
    const runners = .{
        qwen4_runner.Qwen4NativeRunner,
        qwen38_runner.Qwen38NativeRunner,
        omni_runner.Qwen3OmniNativeRunner,
        gemma4_runner.Gemma4NativeRunner,
        muse_runner.MuseGlimmerNativeRunner,
        inkling2_runner.Inkling2NativeRunner,
        generic_runner.GenericNativeRunner,
        dsv4_runner.Dsv4NativeRunner,
    };
    const required_decls = .{
        "prefillSlot",
        "prefillSlotChunk",
        "stepBatchSpeculative",
        "stepBatchSpeculativeSampled",
        "releaseSlot",
        "estimateConcurrentSlotBytes",
        "reclaimIdleMemory",
        "configurePrefixCache",
        "lastCachedPromptTokens",
        "setCancelFlag",
    };
    inline for (runners) |R| {
        inline for (required_decls) |decl| {
            try std.testing.expect(@hasDecl(R, decl));
        }
    }
    try std.testing.expect(@hasDecl(generic_runner.GenericNativeRunner, "activeMaxSlots"));
    try std.testing.expect(@hasDecl(dsv4_runner.Dsv4NativeRunner, "activeMaxSlots"));
}
