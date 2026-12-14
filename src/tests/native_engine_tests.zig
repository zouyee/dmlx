// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const metal = @import("../metal_infer/engine.zig");
const sampling_mod = @import("../sampling.zig");
const native_engine = @import("../native_engine.zig");

const NativeEngine = native_engine.NativeEngine;
const DSparkVerifyRequestState = native_engine.DSparkVerifyRequestState;
const DSparkVerifyRequestTransaction = native_engine.DSparkVerifyRequestTransaction;
const DSparkPostCommitSampleKind = native_engine.DSparkPostCommitSampleKind;
const runDSparkVerificationScope = native_engine.runDSparkVerificationScope;
const finalizeDSparkVerification = native_engine.finalizeDSparkVerification;

test "DSpark request transaction commits A=0,1,middle,B prefixes" {
    const staged_tokens = [_]u32{ 101, 102, 103, 104 };
    const staged_hidden = [_]f32{
        10, 11, 12, 13,
        20, 21, 22, 23,
        30, 31, 32, 33,
        40, 41, 42, 43,
    };
    for ([_]usize{ 0, 1, 2, 4 }) |accepted| {
        var token_buffer = [_]u32{0} ** 8;
        var current_hidden = [_]f32{ 1, 2, 3, 4 };
        var original_hidden: [4]f32 = undefined;
        var state = DSparkVerifyRequestState{
            .position = 7,
            .token_cursor = 2,
            .emitted_tokens = 2,
            .token_buffer = &token_buffer,
            .current_hidden = &current_hidden,
        };
        var sampler = sampling_mod.SamplerConfig.init(0x5a17);
        var transaction = try DSparkVerifyRequestTransaction.begin(
            &state,
            &sampler,
            &staged_tokens,
            &staged_hidden,
            &original_hidden,
        );
        for (0..staged_tokens.len) |row| {
            _ = sampler.prng.random().int(u64);
            try transaction.recordSampledRow(row, &sampler);
        }
        try transaction.commitPrefix(accepted, &state, &sampler);
        try std.testing.expect(!transaction.active);
        try std.testing.expectEqual(@as(usize, 7 + accepted), state.position);
        try std.testing.expectEqual(@as(usize, 2 + accepted), state.token_cursor);
        try std.testing.expectEqualSlices(
            u32,
            staged_tokens[0..accepted],
            token_buffer[2 .. 2 + accepted],
        );
        if (accepted == 0) {
            try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 2, 3, 4 }, &current_hidden);
        } else {
            const start = (accepted - 1) * 4;
            try std.testing.expectEqualSlices(f32, staged_hidden[start..][0..4], &current_hidden);
        }

        var expected_sampler = sampling_mod.SamplerConfig.init(0x5a17);
        for (0..accepted) |_| _ = expected_sampler.prng.random().int(u64);
        try std.testing.expectEqual(
            expected_sampler.prng.random().int(u64),
            sampler.prng.random().int(u64),
        );
    }
}

test "DSpark request transaction abort restores state and honors emission floor" {
    const staged_tokens = [_]u32{ 201, 202, 203 };
    const staged_hidden = [_]f32{
        10, 11, 12, 13,
        20, 21, 22, 23,
        30, 31, 32, 33,
    };
    var token_buffer = [_]u32{0} ** 8;
    var current_hidden = [_]f32{ 1, 2, 3, 4 };
    var original_hidden: [4]f32 = undefined;
    var state = DSparkVerifyRequestState{
        .position = 9,
        .token_cursor = 3,
        .emitted_tokens = 3,
        .token_buffer = &token_buffer,
        .current_hidden = &current_hidden,
    };
    var sampler = sampling_mod.SamplerConfig.init(77);
    var transaction = try DSparkVerifyRequestTransaction.begin(
        &state,
        &sampler,
        &staged_tokens,
        &staged_hidden,
        &original_hidden,
    );
    _ = sampler.prng.random().int(u64);
    try transaction.recordSampledRow(0, &sampler);
    state.position = 12;
    state.token_cursor = 5;
    @memset(state.current_hidden, 99);
    try transaction.abort(&state, &sampler);
    try std.testing.expectEqual(@as(usize, 9), state.position);
    try std.testing.expectEqual(@as(usize, 3), state.token_cursor);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 2, 3, 4 }, &current_hidden);

    var floor_storage: [4]f32 = undefined;
    var floor_transaction = try DSparkVerifyRequestTransaction.begin(
        &state,
        &sampler,
        &staged_tokens,
        &staged_hidden,
        &floor_storage,
    );
    state.emitted_tokens += 1;
    try std.testing.expectError(
        error.ExternalEmissionAdvanced,
        floor_transaction.abort(&state, &sampler),
    );
    try std.testing.expect(floor_transaction.active);
    state.emitted_tokens -= 1;
    try floor_transaction.abort(&state, &sampler);
}

test "DSpark request transaction rejects hidden aliases and failed commit is atomic" {
    const one_token = [_]u32{301};
    var token_buffer = [_]u32{7} ** 8;
    var current_hidden = [_]f32{ 1, 2, 3, 4 };
    var separate_snapshot: [4]f32 = undefined;
    var separate_staged = [_]f32{ 10, 11, 12, 13 };
    var state = DSparkVerifyRequestState{
        .position = 11,
        .token_cursor = 2,
        .emitted_tokens = 2,
        .token_buffer = &token_buffer,
        .current_hidden = &current_hidden,
    };
    var sampler = sampling_mod.SamplerConfig.init(91);

    try std.testing.expectError(
        error.InvalidVerifyRequestState,
        DSparkVerifyRequestTransaction.begin(
            &state,
            &sampler,
            &one_token,
            &separate_staged,
            &current_hidden,
        ),
    );
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 2, 3, 4 }, &current_hidden);

    try std.testing.expectError(
        error.InvalidVerifyRequestState,
        DSparkVerifyRequestTransaction.begin(
            &state,
            &sampler,
            &one_token,
            &current_hidden,
            &separate_snapshot,
        ),
    );
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 2, 3, 4 }, &current_hidden);

    var transaction = try DSparkVerifyRequestTransaction.begin(
        &state,
        &sampler,
        &one_token,
        &separate_staged,
        &separate_snapshot,
    );
    _ = sampler.prng.random().int(u64);
    try transaction.recordSampledRow(0, &sampler);
    state.position += 1;
    @memset(state.current_hidden, 88);
    var expected_sampler = sampler;
    try std.testing.expectError(
        error.InvalidVerifyCommit,
        transaction.commitPrefix(1, &state, &sampler),
    );
    try std.testing.expect(transaction.active);
    try std.testing.expectEqualSlices(u32, &([_]u32{7} ** 8), &token_buffer);
    try std.testing.expectEqualSlices(f32, &([_]f32{88} ** 4), &current_hidden);
    try std.testing.expectEqual(
        expected_sampler.prng.random().int(u64),
        sampler.prng.random().int(u64),
    );

    state.position = 11;
    try transaction.abort(&state, &sampler);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 2, 3, 4 }, &current_hidden);
}

test "DSpark verification scope restores accumulation and phase after forward failure" {
    const MockVerificationContext = struct {
        accumulate: bool = true,
        phase: metal.TelemetryPhase = .decode,
        forward_calls: usize = 0,

        pub fn setAccumulate(self: *@This(), enabled: bool) void {
            self.accumulate = enabled;
        }

        pub fn setPhase(self: *@This(), phase: metal.TelemetryPhase) void {
            self.phase = phase;
        }

        pub fn forwardBatch(self: *@This()) !void {
            self.forward_calls += 1;
            try std.testing.expect(!self.accumulate);
            try std.testing.expectEqual(metal.TelemetryPhase.verify, self.phase);
            return error.InjectedForwardFailure;
        }
    };

    var context = MockVerificationContext{};
    try std.testing.expectError(
        error.InjectedForwardFailure,
        runDSparkVerificationScope(&context),
    );
    try std.testing.expect(context.accumulate);
    try std.testing.expectEqual(metal.TelemetryPhase.decode, context.phase);
    try std.testing.expectEqual(@as(usize, 1), context.forward_calls);
}

test "DSpark request transaction commits anchor hidden for A=0 but abort restores prior hidden" {
    const staged_tokens = [_]u32{ 401, 402 };
    const staged_hidden = [_]f32{ 20, 21, 30, 31 };
    const anchor_hidden = [_]f32{ 10, 11 };
    var token_buffer = [_]u32{0} ** 6;
    var current_hidden = [_]f32{ 1, 2 };
    var original_hidden: [2]f32 = undefined;
    var state = DSparkVerifyRequestState{
        .position = 5,
        .token_cursor = 2,
        .emitted_tokens = 2,
        .token_buffer = &token_buffer,
        .current_hidden = &current_hidden,
    };
    var sampler = sampling_mod.SamplerConfig.init(123);
    var transaction = try DSparkVerifyRequestTransaction.begin(
        &state,
        &sampler,
        &staged_tokens,
        &staged_hidden,
        &original_hidden,
    );
    try transaction.setCommittedBaseHidden(&anchor_hidden);
    try transaction.commitPrefix(0, &state, &sampler);
    try std.testing.expectEqualSlices(f32, &anchor_hidden, &current_hidden);
    try std.testing.expectEqual(@as(usize, 5), state.position);
    try std.testing.expectEqual(@as(usize, 2), state.token_cursor);

    current_hidden = .{ 3, 4 };
    var abort_snapshot: [2]f32 = undefined;
    var abort_transaction = try DSparkVerifyRequestTransaction.begin(
        &state,
        &sampler,
        &staged_tokens,
        &staged_hidden,
        &abort_snapshot,
    );
    try abort_transaction.setCommittedBaseHidden(&anchor_hidden);
    @memset(&current_hidden, 99);
    try abort_transaction.abort(&state, &sampler);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 3, 4 }, &current_hidden);
}

test "production DSpark finalizer covers rejection, full acceptance, bonus and post-commit publication" {
    const MockFinalizeContext = struct {
        staged_tokens: [3]u32 = .{ 501, 502, 503 },
        token_buffer: [8]u32 = [_]u32{0} ** 8,
        cursor: usize = 2,
        remaining: usize = 6,
        eos_token: u32 = 999,
        dspark_committed: ?usize = null,
        target_committed: ?usize = null,
        request_committed: ?usize = null,
        owners_committed: bool = false,
        appended: bool = false,
        published_too_early: bool = false,
        sample_kind: ?DSparkPostCommitSampleKind = null,
        sampled_random: ?u64 = null,
        appended_token: ?u32 = null,
        correction_token: u32 = 701,
        bonus_token: u32 = 702,
        sampler: std.Random.DefaultPrng,
        original_prng: std.Random.DefaultPrng,
        row_prng: [3]std.Random.DefaultPrng,
        events: [16]u8 = [_]u8{0} ** 16,
        event_count: usize = 0,
        published_tokens: [4]u32 = [_]u32{0} ** 4,
        published_count: usize = 0,

        fn push(self: *@This(), event: u8) void {
            std.debug.assert(self.event_count < self.events.len);
            self.events[self.event_count] = event;
            self.event_count += 1;
        }

        pub fn commitDSpark(self: *@This(), count: usize) !void {
            if (self.event_count != 0) return error.InvalidMockCommitOrder;
            self.dspark_committed = count;
            self.push('D');
        }

        pub fn commitTarget(self: *@This(), rows: usize) !void {
            if (self.event_count != 1 or self.events[0] != 'D')
                return error.InvalidMockCommitOrder;
            self.target_committed = rows;
            self.push('T');
        }

        pub fn commitRequest(self: *@This(), count: usize) !void {
            if (self.event_count != 2 or self.events[1] != 'T' or
                count > self.staged_tokens.len or count > self.remaining or
                count > self.token_buffer.len - self.cursor)
            {
                return error.InvalidMockCommitOrder;
            }
            @memcpy(
                self.token_buffer[self.cursor..][0..count],
                self.staged_tokens[0..count],
            );
            self.cursor += count;
            self.remaining -= count;
            self.sampler = if (count == 0)
                self.original_prng
            else
                self.row_prng[count - 1];
            self.request_committed = count;
            self.owners_committed = true;
            self.push('R');
        }

        pub fn canAppend(self: *const @This()) bool {
            return self.remaining > 0 and self.cursor < self.token_buffer.len;
        }

        pub fn samplePostCommit(
            self: *@This(),
            kind: DSparkPostCommitSampleKind,
            row: usize,
        ) !u32 {
            if (!self.owners_committed or row > self.staged_tokens.len)
                return error.SampleBeforeCommit;
            self.sample_kind = kind;
            self.sampled_random = self.sampler.random().int(u64);
            self.push(if (kind == .correction) 'C' else 'B');
            return if (kind == .correction) self.correction_token else self.bonus_token;
        }

        pub fn appendToken(self: *@This(), token: u32) !void {
            if (!self.owners_committed or !self.canAppend())
                return error.AppendBeforeCommit;
            self.token_buffer[self.cursor] = token;
            self.cursor += 1;
            self.remaining -= 1;
            self.appended = true;
            self.appended_token = token;
            self.push('A');
        }

        pub fn isEos(self: *const @This(), token: u32) bool {
            return token == self.eos_token;
        }

        fn callback(raw: *anyopaque, token: u32, is_final: bool) void {
            _ = is_final;
            const self: *@This() = @ptrCast(@alignCast(raw));
            if (!self.owners_committed or !self.appended) {
                self.published_too_early = true;
            }
            std.debug.assert(self.published_count < self.published_tokens.len);
            self.published_tokens[self.published_count] = token;
            self.published_count += 1;
            self.push('P');
        }
    };

    const Scenario = struct {
        fn run(
            accepted: usize,
            rejection_row: ?usize,
            expected_kind: DSparkPostCommitSampleKind,
            expected_appended_token: u32,
        ) !void {
            var context = MockFinalizeContext{
                .sampler = std.Random.DefaultPrng.init(600),
                .original_prng = std.Random.DefaultPrng.init(600),
                .row_prng = .{
                    std.Random.DefaultPrng.init(700),
                    std.Random.DefaultPrng.init(701),
                    std.Random.DefaultPrng.init(702),
                },
            };
            const publish_start = context.cursor;
            const outcome = try finalizeDSparkVerification(
                &context,
                context.staged_tokens.len,
                accepted,
                rejection_row,
                false,
            );

            try std.testing.expectEqual(accepted, context.dspark_committed.?);
            try std.testing.expectEqual(accepted + 1, context.target_committed.?);
            try std.testing.expectEqual(accepted, context.request_committed.?);
            try std.testing.expectEqual(expected_kind, context.sample_kind.?);
            try std.testing.expectEqual(expected_appended_token, context.appended_token.?);
            try std.testing.expectEqual(accepted + 1, outcome.generated);
            try std.testing.expect(!outcome.hit_eos);
            try std.testing.expectEqualSlices(u8, "DTR", context.events[0..3]);
            try std.testing.expectEqual(
                if (expected_kind == .correction) @as(u8, 'C') else @as(u8, 'B'),
                context.events[3],
            );
            try std.testing.expectEqual(@as(u8, 'A'), context.events[4]);

            var expected_prng = std.Random.DefaultPrng.init(700 + accepted - 1);
            try std.testing.expectEqual(
                expected_prng.random().int(u64),
                context.sampled_random.?,
            );

            NativeEngine.publishCommittedDSparkTokens(
                &context.token_buffer,
                publish_start,
                context.cursor,
                context.remaining,
                context.eos_token,
                MockFinalizeContext.callback,
                &context,
            );
            try std.testing.expect(!context.published_too_early);
            try std.testing.expectEqual(outcome.generated, context.published_count);
            try std.testing.expectEqualSlices(
                u32,
                context.token_buffer[publish_start..context.cursor],
                context.published_tokens[0..context.published_count],
            );
            for (context.events[5..context.event_count]) |event| {
                try std.testing.expectEqual(@as(u8, 'P'), event);
            }
        }
    };

    // A=1 rejects row 1 and samples a correction from row-0's committed PRNG.
    try Scenario.run(1, 1, .correction, 701);
    // A=B commits all three drafts, then samples and publishes the bonus token.
    try Scenario.run(3, null, .bonus, 702);
}
