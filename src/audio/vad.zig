// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");

pub const VadEvent = enum {
    none,
    speech_started,
    speech_stopped,
};

pub const VadConfig = struct {
    sample_rate: u32 = 24000,
    start_rms: f32 = 0.022,
    hold_rms: f32 = 0.008,
    min_silence_ms: u32 = 650,
    min_speech_ms: u32 = 250,
    barge_in_rms: f32 = 0.035,
    barge_in_min_ms: u32 = 100,
};

/// Hysteresis energy VAD + sustained barge-in detector.
/// Extracted from `src/server/realtime.zig` so Silero VAD v6 can plug into the
/// exact same state-machine interface without coupling to WebSocket framing.
pub const EnergyVad = struct {
    cfg: VadConfig = .{},
    speaking: bool = false,
    speech_ms: u32 = 0,
    silence_ms: u32 = 0,
    barge_in_ms: u32 = 0,

    pub fn reset(self: *EnergyVad) void {
        self.speaking = false;
        self.speech_ms = 0;
        self.silence_ms = 0;
        self.barge_in_ms = 0;
    }

    pub fn computeRmsPcm16(pcm16_le: []const u8) f32 {
        const n_samples = pcm16_le.len / 2;
        if (n_samples == 0) return 0.0;
        var sum_sq: f64 = 0.0;
        for (0..n_samples) |i| {
            const s = std.mem.readInt(i16, pcm16_le[i * 2 ..][0..2], .little);
            const f = @as(f64, @floatFromInt(s)) / 32768.0;
            sum_sq += f * f;
        }
        return @floatCast(@sqrt(sum_sq / @as(f64, @floatFromInt(n_samples))));
    }

    /// Feed one PCM16 chunk and return whether speech started or stopped.
    pub fn feedPcm16(self: *EnergyVad, pcm16_le: []const u8) VadEvent {
        const n_samples = pcm16_le.len / 2;
        if (n_samples == 0) return .none;
        const chunk_ms: u32 = @intCast((n_samples * 1000) / self.cfg.sample_rate);
        const rms = computeRmsPcm16(pcm16_le);

        if (!self.speaking) {
            if (rms >= self.cfg.start_rms) {
                self.speaking = true;
                self.speech_ms = chunk_ms;
                self.silence_ms = 0;
                return .speech_started;
            }
            return .none;
        }

        if (rms >= self.cfg.hold_rms) {
            self.speech_ms += chunk_ms;
            self.silence_ms = 0;
            return .none;
        }

        self.silence_ms += chunk_ms;
        if (self.silence_ms >= self.cfg.min_silence_ms) {
            self.speaking = false;
            self.silence_ms = 0;
            const had_enough = self.speech_ms >= self.cfg.min_speech_ms;
            self.speech_ms = 0;
            return if (had_enough) .speech_stopped else .none;
        }
        return .none;
    }

    /// Detect sustained user speech during assistant playback (hardware AEC active).
    pub fn checkBargeIn(self: *EnergyVad, pcm16_le: []const u8) bool {
        const n_samples = pcm16_le.len / 2;
        if (n_samples == 0) return false;
        const chunk_ms: u32 = @intCast((n_samples * 1000) / self.cfg.sample_rate);
        const rms = computeRmsPcm16(pcm16_le);
        if (rms >= self.cfg.barge_in_rms) {
            self.barge_in_ms += chunk_ms;
            if (self.barge_in_ms >= self.cfg.barge_in_min_ms) {
                self.barge_in_ms = 0;
                return true;
            }
        } else {
            self.barge_in_ms = 0;
        }
        return false;
    }
};

test "EnergyVad hysteresis start, hold, and silence stop" {
    var vad = EnergyVad{ .cfg = .{ .sample_rate = 1000, .min_silence_ms = 200, .min_speech_ms = 100 } };
    var loud: [200]u8 = undefined; // 100 samples = 100 ms
    var quiet: [200]u8 = .{0} ** 200;
    for (0..100) |i| {
        std.mem.writeInt(i16, loud[i * 2 ..][0..2], 2000, .little);
    }

    try std.testing.expectEqual(VadEvent.none, vad.feedPcm16(&quiet));
    try std.testing.expectEqual(VadEvent.speech_started, vad.feedPcm16(&loud));
    try std.testing.expectEqual(VadEvent.none, vad.feedPcm16(&quiet));
    try std.testing.expectEqual(VadEvent.speech_stopped, vad.feedPcm16(&quiet));
}
