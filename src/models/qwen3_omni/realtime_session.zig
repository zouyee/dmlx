// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

//! Pure-Zig zero-MLX full-duplex `/v1/realtime` session for Qwen3-Omni:
//! Audio-in (`AudioTowerNative`) + Vision-in (`QwenVitNative` + 3x DeepStack)
//! -> Thinker 48L MoE (isolated BF16 KV) -> Talker 20L MoE + CodePredictor 5L
//! -> `Code2WavNativeRunner` 24 kHz streaming PCM16, with mid-stream barge-in.

const std = @import("std");
const HostTensor = @import("../../host_tensor.zig").HostTensor;
const generation = @import("../../generation.zig");
const mel_mod = @import("../../audio/mel.zig");
const st_mod = @import("../../native_loader/safetensors.zig");
const qwen38_mrope = @import("../qwen38/mrope.zig");
const qwen38_preprocess = @import("../../vision/qwen38_preprocess.zig");
const qwen_vit_native = @import("../../vision/qwen_vit_native.zig");
const native_runner_mod = @import("native_runner.zig");
const audio_tower_mod = @import("audio_tower_native.zig");
const talker_mod = @import("talker_native_runner.zig");
const code2wav_mod = @import("code2wav_native_runner.zig");

const Qwen3OmniNativeRunner = native_runner_mod.Qwen3OmniNativeRunner;
const NativeKvLayer = native_runner_mod.NativeKvLayer;

/// Talker KV holds `[user conditioning rows] + [9-token assistant prefix] + one row per
/// audio frame (+ tts_eos)`. Bounding user rows keeps every turn inside Talker KV capacity.
pub const talker_kv_capacity: usize = 4096;
const talker_prefix_rows: usize = 9;
const talker_tail_margin: usize = 16;

pub fn talkerUserRowBudget(max_audio_frames: usize) usize {
    const reserved = talker_prefix_rows + max_audio_frames + talker_tail_margin;
    return if (reserved >= talker_kv_capacity) 0 else talker_kv_capacity - reserved;
}

/// Pure-Zig encoded vision payload (merged embeddings + 3 DeepStack residual tensors).
pub const EncodedImageNative = struct {
    embeds_bf16: []u16,
    deepstack_bf16: [3][]u16,
    n_image_pad: usize,
    grid_thw_merge: [3]i32,

    pub fn deinit(self: *EncodedImageNative, allocator: std.mem.Allocator) void {
        allocator.free(self.embeds_bf16);
        for (&self.deepstack_bf16) |*ds| {
            if (ds.len > 0) allocator.free(ds.*);
            ds.* = &.{};
        }
        self.embeds_bf16 = &.{};
        self.n_image_pad = 0;
    }

    pub fn clone(self: *const EncodedImageNative, allocator: std.mem.Allocator) !EncodedImageNative {
        const embeds = try allocator.dupe(u16, self.embeds_bf16);
        errdefer allocator.free(embeds);
        var ds: [3][]u16 = .{ &.{}, &.{}, &.{} };
        errdefer for (ds) |buf| if (buf.len > 0) allocator.free(buf);
        for (0..3) |i| {
            if (self.deepstack_bf16[i].len > 0) {
                ds[i] = try allocator.dupe(u16, self.deepstack_bf16[i]);
            }
        }
        return .{
            .embeds_bf16 = embeds,
            .deepstack_bf16 = ds,
            .n_image_pad = self.n_image_pad,
            .grid_thw_merge = self.grid_thw_merge,
        };
    }
};

/// Shared lazy/preloaded native multimodal towers owned by the Qwen3-Omni adapter.
/// Caller must hold the adapter mutex when invoking `ensure*` or `preload`.
pub const MultimodalTowers = struct {
    audio_tower: ?*audio_tower_mod.AudioTowerNative = null,
    vision_tower: ?*qwen_vit_native.QwenVitNative = null,
    talker: ?*talker_mod.TalkerNativeRunner = null,
    code2wav: ?*code2wav_mod.Code2WavNativeRunner = null,

    pub fn deinit(self: *MultimodalTowers) void {
        if (self.code2wav) |cw| cw.deinit();
        if (self.talker) |tk| tk.deinit();
        if (self.vision_tower) |vt| vt.deinit();
        if (self.audio_tower) |at| at.deinit();
        self.* = .{};
    }

    pub fn ensureAudioTower(
        self: *MultimodalTowers,
        allocator: std.mem.Allocator,
        runner: *Qwen3OmniNativeRunner,
        model_path: []const u8,
    ) !*audio_tower_mod.AudioTowerNative {
        if (self.audio_tower) |at| return at;
        var idx = try st_mod.buildIndex(allocator, model_path);
        defer idx.deinit();
        var pool = st_mod.FdPool.init(allocator);
        defer pool.deinit();
        const at = try audio_tower_mod.AudioTowerNative.load(allocator, &runner.rt, &idx, &pool, runner.cfg.audio);
        self.audio_tower = at;
        std.log.info("[qwen3_omni] loaded native AudioTower ({d} layers, d_model={d})", .{
            runner.cfg.audio.encoder_layers,
            runner.cfg.audio.d_model,
        });
        return at;
    }

    pub fn ensureVisionTower(
        self: *MultimodalTowers,
        allocator: std.mem.Allocator,
        runner: *Qwen3OmniNativeRunner,
        model_path: []const u8,
    ) !*qwen_vit_native.QwenVitNative {
        if (self.vision_tower) |vt| return vt;
        var idx = try st_mod.buildIndex(allocator, model_path);
        defer idx.deinit();
        var pool = st_mod.FdPool.init(allocator);
        defer pool.deinit();
        const vc = runner.cfg.vision;
        const vit = try qwen_vit_native.QwenVitNative.load(allocator, &runner.rt, &idx, &pool, .{
            .depth = vc.depth,
            .hidden = vc.hidden_size,
            .heads = 16,
            .intermediate = vc.intermediate_size,
            .patch = vc.patch_size,
            .temporal_patch = 2,
            .merge = vc.spatial_merge_size,
            .out_hidden = vc.out_hidden_size,
            .num_pos = 2304,
            .in_ch = 3,
            .deepstack_layers = &vc.deepstack_visual_indexes,
            .prefix = "thinker.vision_tower",
        });
        self.vision_tower = vit;
        std.log.info("[qwen3_omni] loaded native VisionTower ({d} blocks + 3x DeepStack)", .{vc.depth});
        return vit;
    }

    pub fn ensureTalkerAndVocoder(
        self: *MultimodalTowers,
        allocator: std.mem.Allocator,
        runner: *Qwen3OmniNativeRunner,
        model_path: []const u8,
    ) !struct { talker: *talker_mod.TalkerNativeRunner, code2wav: *code2wav_mod.Code2WavNativeRunner } {
        if (self.talker == null or self.code2wav == null) {
            var idx = try st_mod.buildIndex(allocator, model_path);
            defer idx.deinit();
            var pool = st_mod.FdPool.init(allocator);
            defer pool.deinit();

            if (self.talker == null) {
                const tk = try talker_mod.TalkerNativeRunner.load(allocator, &runner.rt, &idx, &pool, runner.cfg.talker);
                self.talker = tk;
                std.log.info("[qwen3_omni] loaded native Talker MoE ({d} layers) + CodePredictor (5 layers)", .{
                    runner.cfg.talker.num_hidden_layers,
                });
            }
            if (self.code2wav == null) {
                const cw = try code2wav_mod.Code2WavNativeRunner.load(allocator, &runner.rt, &idx, &pool, runner.cfg.code2wav);
                self.code2wav = cw;
                warmupCode2Wav(allocator, cw);
                std.log.info("[qwen3_omni] loaded native Code2Wav vocoder (24 kHz, 1920 samples/frame)", .{});
            }
        }
        return .{ .talker = self.talker.?, .code2wav = self.code2wav.? };
    }

    /// Preloads AudioTower, Talker, and Code2Wav once on server startup using a single
    /// safetensors index. Keeps VisionTower lazy until the first image arrives.
    pub fn preload(
        self: *MultimodalTowers,
        allocator: std.mem.Allocator,
        runner: *Qwen3OmniNativeRunner,
        model_path: []const u8,
    ) void {
        var idx = st_mod.buildIndex(allocator, model_path) catch |err| {
            std.log.warn("[qwen3_omni] preload index failed ({s}); using lazy multimodal load", .{@errorName(err)});
            return;
        };
        defer idx.deinit();
        var pool = st_mod.FdPool.init(allocator);
        defer pool.deinit();

        if (self.audio_tower == null) {
            if (audio_tower_mod.AudioTowerNative.load(allocator, &runner.rt, &idx, &pool, runner.cfg.audio)) |at| {
                self.audio_tower = at;
                std.log.info("[qwen3_omni] preloaded native AudioTower ({d} layers, d_model={d})", .{
                    runner.cfg.audio.encoder_layers,
                    runner.cfg.audio.d_model,
                });
            } else |err| {
                std.log.warn("[qwen3_omni] preload AudioTower skipped ({s})", .{@errorName(err)});
            }
        }
        if (self.talker == null) {
            if (talker_mod.TalkerNativeRunner.load(allocator, &runner.rt, &idx, &pool, runner.cfg.talker)) |tk| {
                self.talker = tk;
                std.log.info("[qwen3_omni] preloaded native Talker MoE ({d} layers) + CodePredictor", .{
                    runner.cfg.talker.num_hidden_layers,
                });
            } else |err| {
                std.log.warn("[qwen3_omni] preload Talker skipped ({s})", .{@errorName(err)});
            }
        }
        if (self.code2wav == null) {
            if (code2wav_mod.Code2WavNativeRunner.load(allocator, &runner.rt, &idx, &pool, runner.cfg.code2wav)) |cw| {
                self.code2wav = cw;
                warmupCode2Wav(allocator, cw);
                std.log.info("[qwen3_omni] preloaded native Code2Wav vocoder (24 kHz, 1920 samples/frame)", .{});
            } else |err| {
                std.log.warn("[qwen3_omni] preload Code2Wav skipped ({s})", .{@errorName(err)});
            }
        }
    }
};

fn warmupCode2Wav(allocator: std.mem.Allocator, cw: *code2wav_mod.Code2WavNativeRunner) void {
    const pcm = allocator.alloc(f32, code2wav_mod.samples_per_frame) catch return;
    defer allocator.free(pcm);
    const zero_frame = [_]u32{0} ** 16;
    cw.reset();
    cw.decodeFrames(&zero_frame, 1, pcm) catch |err| {
        std.log.warn("[qwen3_omni] Code2Wav warmup decode skipped ({s})", .{@errorName(err)});
    };
    cw.reset();
}

/// Callback interface used by `Qwen3OmniRealtimeSession` to serialize Metal access
/// against concurrent HTTP requests on the shared `Qwen3OmniAdapter`.
pub const AdapterBridge = struct {
    ctx: *anyopaque,
    runner: *Qwen3OmniNativeRunner,
    towers: *MultimodalTowers,
    model_path: []const u8,
    lockFn: *const fn (ctx: *anyopaque) void,
    unlockFn: *const fn (ctx: *anyopaque) void,

    fn lock(self: AdapterBridge) void {
        self.lockFn(self.ctx);
    }

    fn unlock(self: AdapterBridge) void {
        self.unlockFn(self.ctx);
    }
};

pub const Qwen3OmniRealtimeSession = struct {
    allocator: std.mem.Allocator,
    bridge: AdapterBridge,
    thinker_kv: [native_runner_mod.MAX_LAYERS]NativeKvLayer = @splat(.{}),
    pos: i32 = 0,
    rope_delta: i32 = 0,

    // Cached projected Talker special vectors & 8-token assistant prefix (initialized lazily on first voice turn).
    talker_prefix_ready: bool = false,
    cached_speaker_codec_id: u32 = 2301,
    tts_bos_bf16: [1024]u16 = .{0} ** 1024,
    tts_eos_bf16: [1024]u16 = .{0} ** 1024,
    tts_pad_bf16: [1024]u16 = .{0} ** 1024,
    talker_asst_prefix_8: [8 * 1024]u16 = .{0} ** (8 * 1024),
    talker_codec_bos_bf16: [1024]u16 = .{0} ** 1024,

    speaker_codec_id: u32 = 2301, // "chelsie" default
    tool_call_token_id: u32 = 151657, // "<tool_call>"
    max_reply_tokens: usize = 512,
    max_audio_frames: usize = 1500,
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: usize = 50,
    cancel: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    rng_state: std.Random.DefaultPrng,

    pub fn init(allocator: std.mem.Allocator, bridge: AdapterBridge, seed: u64) !Qwen3OmniRealtimeSession {
        var sess = Qwen3OmniRealtimeSession{
            .allocator = allocator,
            .bridge = bridge,
            .rng_state = std.Random.DefaultPrng.init(seed),
        };
        errdefer sess.deinit();

        bridge.lock();
        defer bridge.unlock();
        for (&sess.thinker_kv) |*k| try k.ensureCap(&bridge.runner.rt, 2048, 0);
        return sess;
    }

    pub fn deinit(self: *Qwen3OmniRealtimeSession) void {
        self.bridge.lock();
        defer self.bridge.unlock();
        for (&self.thinker_kv) |*k| k.deinit(&self.bridge.runner.rt);
    }

    pub fn requestCancel(self: *Qwen3OmniRealtimeSession) void {
        self.cancel.store(true, .release);
    }

    pub fn clearCancel(self: *Qwen3OmniRealtimeSession) void {
        self.cancel.store(false, .release);
    }

    pub fn resetConversation(self: *Qwen3OmniRealtimeSession) void {
        self.pos = 0;
        self.rope_delta = 0;
        for (&self.thinker_kv) |*k| k.state_epoch +%= 1;
    }

    pub fn kvLen(self: *const Qwen3OmniRealtimeSession) usize {
        return @intCast(@max(self.pos, 0));
    }

    pub fn setVoice(self: *Qwen3OmniRealtimeSession, voice: []const u8) void {
        self.speaker_codec_id = resolveSpeakerCodecId(voice);
    }

    pub fn setSampling(self: *Qwen3OmniRealtimeSession, temperature: f32, top_p: f32, top_k: usize) void {
        self.temperature = if (std.math.isFinite(temperature) and temperature > 0.0) temperature else 0.0;
        self.top_p = if (std.math.isFinite(top_p)) std.math.clamp(top_p, 0.01, 1.0) else 1.0;
        self.top_k = if (top_k > 0) @min(top_k, 256) else 50;
    }

    /// O(1) rollback of isolated Thinker KV to `target_pos` (clamped to current length).
    /// Bumps `state_epoch` on all layers so downstream caches invalidate cleanly.
    pub fn rollbackKv(self: *Qwen3OmniRealtimeSession, target_pos: usize) void {
        const cur = self.kvLen();
        if (target_pos >= cur) return;
        self.pos = @intCast(target_pos);
        for (&self.thinker_kv) |*k| k.state_epoch +%= 1;
    }

    /// Append tokens (e.g. `<|im_end|>\n` turn closure) directly to Thinker KV without
    /// running the LM head (`compute_last_logits = false`).
    pub fn appendTokens(self: *Qwen3OmniRealtimeSession, tokens: []const u32) !void {
        if (tokens.len == 0) return;
        const h_dim: usize = self.bridge.runner.cfg.thinker.hidden_size;
        if (h_dim != 2048) return error.UnsupportedQwen3OmniShape;
        const embeds = try self.allocator.alloc(u16, tokens.len * h_dim);
        defer self.allocator.free(embeds);
        for (tokens, 0..) |tid, i| {
            self.bridge.runner.embedTokenBf16(tid, embeds[i * h_dim ..][0..2048]);
        }
        self.bridge.lock();
        defer self.bridge.unlock();
        _ = try self.bridge.runner.prefillRealtimeEmbeds(
            &self.thinker_kv,
            &self.pos,
            self.rope_delta,
            embeds,
            null,
            null,
            &.{},
            null,
            null,
            false,
            null,
            null,
        );
    }

    fn ensureTalkerPrefixLocked(self: *Qwen3OmniRealtimeSession, talker: *talker_mod.TalkerNativeRunner) !void {
        if (self.talker_prefix_ready and self.cached_speaker_codec_id == self.speaker_codec_id) return;
        const cfg = self.bridge.runner.cfg;
        // tts_bos (151672), tts_eos (151673), tts_pad (151671), <|im_start|>, "assistant" (77091), "\n" (198)
        const special_ids = [_]u32{ 151672, 151673, 151671, cfg.im_start_token_id, 77091, 198 };
        var sp_emb: [6 * 2048]u16 = undefined;
        for (special_ids, 0..) |tid, i| {
            self.bridge.runner.embedTokenBf16(tid, sp_emb[i * 2048 ..][0..2048]);
        }
        var sp_proj: [6 * 1024]u16 = undefined;
        try talker.projectText(&sp_emb, &sp_proj);

        @memcpy(&self.tts_bos_bf16, sp_proj[0..1024]);
        @memcpy(&self.tts_eos_bf16, sp_proj[1024..2048]);
        @memcpy(&self.tts_pad_bf16, sp_proj[2048..3072]);

        // Rows 0..3: text_proj([<|im_start|>, assistant, \n]) + 0
        @memcpy(self.talker_asst_prefix_8[0 .. 3 * 1024], sp_proj[3 * 1024 .. 6 * 1024]);

        // Rows 3..7: tts_pad + codec_emb([nothink, think_bos, think_eos, speaker])
        // Row 7:     tts_bos + codec_emb(codec_pad)
        const codec_special_5 = [_]u32{
            cfg.talker.codec_nothink_id,
            cfg.talker.codec_think_bos_id,
            cfg.talker.codec_think_eos_id,
            self.speaker_codec_id,
            cfg.talker.codec_pad_id,
        };
        var c_emb: [1024]u16 = undefined;
        for (codec_special_5, 0..) |cid, idx| {
            talker.embedCodecBf16(cid, &c_emb);
            const text_src: *const [1024]u16 = if (idx < 4) &self.tts_pad_bf16 else &self.tts_bos_bf16;
            const dst = self.talker_asst_prefix_8[(3 + idx) * 1024 ..][0..1024];
            addBf16Vec1024(text_src, &c_emb, dst);
        }

        talker.embedCodecBf16(cfg.talker.codec_bos_id, &self.talker_codec_bos_bf16);
        self.cached_speaker_codec_id = self.speaker_codec_id;
        self.talker_prefix_ready = true;
    }

    /// Encode raw PCM16 mono audio (e.g. 24 kHz from `/v1/realtime`) via pure-Zig Mel + `AudioTowerNative`.
    /// Returns `[N_audio, 2048]` float32 `HostTensor`.
    pub fn encodeAudioPcm16(
        self: *Qwen3OmniRealtimeSession,
        pcm16_le: []const u8,
        sample_rate_hz: u32,
    ) !HostTensor {
        const samples_16k = try mel_mod.pcm16ToMono16k(self.allocator, pcm16_le, sample_rate_hz, 1);
        defer self.allocator.free(samples_16k);
        if (samples_16k.len == 0) return error.EmptyAudio;

        const raw_frames = @max(@as(usize, 2), (samples_16k.len + mel_mod.hop_length - 1) / mel_mod.hop_length);
        const target_frames = if (raw_frames % 2 == 1) raw_frames + 1 else raw_frames;
        const cfg = self.bridge.runner.cfg;

        var mel_res = try mel_mod.computeLogMelSpectrogramFrames(
            self.allocator,
            samples_16k,
            cfg.audio.num_mel_bins,
            target_frames,
        );
        defer mel_res.deinit(self.allocator);

        const audio_f32 = blk: {
            self.bridge.lock();
            defer self.bridge.unlock();
            const at = try self.bridge.towers.ensureAudioTower(self.allocator, self.bridge.runner, self.bridge.model_path);
            break :blk try at.forward(mel_res.data, mel_res.n_frames);
        };
        defer self.allocator.free(audio_f32);

        const out_dim = cfg.audio.output_dim;
        if (out_dim == 0 or audio_f32.len == 0 or audio_f32.len % out_dim != 0) return error.InvalidAudioOutput;
        const n_tokens = audio_f32.len / out_dim;
        return HostTensor.fromData(self.allocator, f32, audio_f32, &.{ @intCast(n_tokens), @intCast(out_dim) });
    }

    /// Encode image bytes via `qwen38_preprocess` + `QwenVitNative` (+ 3x DeepStack mergers).
    pub fn encodeImageBytes(
        self: *Qwen3OmniRealtimeSession,
        allocator: std.mem.Allocator,
        image_bytes: []const u8,
        max_pixels: i64,
    ) !EncodedImageNative {
        qwen38_preprocess.setMaxPixelsOverride(max_pixels);
        defer qwen38_preprocess.setMaxPixelsOverride(null);

        var pp = try qwen38_preprocess.preprocessImageBytesCpu(allocator, image_bytes);
        defer pp.deinit(allocator);

        const grid_t: usize = @intCast(pp.grid_thw[0]);
        const grid_h: usize = @intCast(pp.grid_thw[1]);
        const grid_w: usize = @intCast(pp.grid_thw[2]);
        const merge: i32 = @intCast(self.bridge.runner.cfg.vision.spatial_merge_size);

        var vout = blk: {
            self.bridge.lock();
            defer self.bridge.unlock();
            const vt = try self.bridge.towers.ensureVisionTower(self.allocator, self.bridge.runner, self.bridge.model_path);
            break :blk try vt.forward(pp.pixels_f32, grid_t, grid_h, grid_w);
        };
        defer vout.deinit();

        const embeds_bf16 = try f32SliceToBf16(allocator, vout.embeds);
        errdefer allocator.free(embeds_bf16);

        var ds_bf16: [3][]u16 = .{ &.{}, &.{}, &.{} };
        errdefer for (ds_bf16) |buf| if (buf.len > 0) allocator.free(buf);
        const n_ds = @min(@as(usize, 3), vout.deepstack.len);
        for (0..n_ds) |di| {
            ds_bf16[di] = try f32SliceToBf16(allocator, vout.deepstack[di]);
        }

        return .{
            .embeds_bf16 = embeds_bf16,
            .deepstack_bf16 = ds_bf16,
            .n_image_pad = vout.n_merged,
            .grid_thw_merge = .{ pp.grid_thw[0], @divExact(pp.grid_thw[1], merge), @divExact(pp.grid_thw[2], merge) },
        };
    }

    /// Run a full streaming Thinker -> Talker -> Code2Wav turn over isolated Thinker KV.
    /// Caller clears stale cancellation via `clearCancel()` when starting the turn
    /// (before AudioTower/VisionTower) so mid-encode barge-in is never lost.
    pub fn runTurn(
        self: *Qwen3OmniRealtimeSession,
        prompt_ids: []const u32,
        audio_embeds: ?HostTensor,
        encoded_images: []const *const EncodedImageNative,
        enable_voice_out: bool,
        callbacks: generation.RealtimeTurnCallbacks,
    ) !generation.RealtimeTurnResult {
        if (prompt_ids.len == 0) return error.EmptyTokens;

        const pre_turn_pos = self.kvLen();
        const pre_turn_rope_delta = self.rope_delta;

        if (self.cancel.load(.acquire)) {
            return .{
                .text_tokens = try self.allocator.alloc(u32, 0),
                .audio_frames = 0,
                .cancelled = true,
                .stopped_for_tool_call = false,
                .prompt_end_kv_pos = pre_turn_pos,
            };
        }

        const cfg = self.bridge.runner.cfg;
        const h_dim: usize = cfg.thinker.hidden_size;
        if (h_dim != 2048) return error.UnsupportedQwen3OmniShape;

        // 1. Build BF16 Thinker input embeddings with optional Vision & Audio splicing.
        const cur_embeds = try self.allocator.alloc(u16, prompt_ids.len * h_dim);
        defer self.allocator.free(cur_embeds);
        for (prompt_ids, 0..) |tid, i| {
            self.bridge.runner.embedTokenBf16(tid, cur_embeds[i * h_dim ..][0..2048]);
        }

        var ds_spans: [8]native_runner_mod.DeepstackSpan = undefined;
        var n_ds_spans: usize = 0;
        var img_search_from: usize = 0;
        for (encoded_images) |img| {
            if (findPadSpanFrom(prompt_ids, cfg.image_token_id, img_search_from)) |span| {
                const use_n = @min(span.len, img.n_image_pad);
                if (use_n > 0) {
                    @memcpy(
                        cur_embeds[span.start * h_dim .. (span.start + use_n) * h_dim],
                        img.embeds_bf16[0 .. use_n * h_dim],
                    );
                    if (n_ds_spans < ds_spans.len and img.deepstack_bf16[0].len >= use_n * h_dim and
                        img.deepstack_bf16[1].len >= use_n * h_dim and img.deepstack_bf16[2].len >= use_n * h_dim)
                    {
                        ds_spans[n_ds_spans] = .{
                            .start = span.start,
                            .len = use_n,
                            .embeds_bf16 = .{
                                img.deepstack_bf16[0][0 .. use_n * h_dim],
                                img.deepstack_bf16[1][0 .. use_n * h_dim],
                                img.deepstack_bf16[2][0 .. use_n * h_dim],
                            },
                        };
                        n_ds_spans += 1;
                    }
                    img_search_from = span.start + use_n;
                }
            }
        }

        if (audio_embeds) |a_emb| {
            if (findPadSpanFrom(prompt_ids, cfg.audio_token_id, 0)) |span| {
                const a_f32 = try a_emb.dataSlice(f32);
                const n_audio_rows: usize = a_f32.len / h_dim;
                const use_n = @min(span.len, n_audio_rows);
                for (0..use_n * h_dim) |idx| {
                    cur_embeds[span.start * h_dim + idx] = f32ToBf16(a_f32[idx]);
                }
            }
        }

        // 2. Build 3D MRoPE cos/sin [S, 64] when one or more images are present.
        var mrope_cos: ?[]f32 = null;
        var mrope_sin: ?[]f32 = null;
        defer if (mrope_cos) |b| self.allocator.free(b);
        defer if (mrope_sin) |b| self.allocator.free(b);
        var delta_add: i32 = 0;

        if (encoded_images.len > 0) {
            const blocks = try self.allocator.alloc([3]i32, encoded_images.len);
            defer self.allocator.free(blocks);
            for (encoded_images, 0..) |img, bi| blocks[bi] = img.grid_thw_merge;

            var mres = try qwen38_mrope.computePositionIds(
                self.allocator,
                prompt_ids,
                blocks,
                cfg.image_token_id,
                cfg.vision_start_token_id,
            );
            defer mres.deinit(self.allocator);

            const base_pos: i32 = self.pos + self.rope_delta;
            if (base_pos != 0) {
                for (mres.position_ids) |ch| {
                    for (ch) |*p| p.* += base_pos;
                }
            }

            const cos_buf = try self.allocator.alloc(f32, prompt_ids.len * 64);
            errdefer self.allocator.free(cos_buf);
            const sin_buf = try self.allocator.alloc(f32, prompt_ids.len * 64);
            errdefer self.allocator.free(sin_buf);
            fillMropeCosSin64(
                .{ mres.position_ids[0], mres.position_ids[1], mres.position_ids[2] },
                cfg.thinker.mrope_section,
                cfg.thinker.rope_theta,
                cos_buf,
                sin_buf,
            );
            mrope_cos = cos_buf;
            mrope_sin = sin_buf;
            delta_add = mres.rope_delta;
        }

        // 3. Prefill Thinker on isolated BF16 KV and optionally tap layer-24 hidden states.
        const tapped_bf16: ?[]u16 = if (enable_voice_out)
            try self.allocator.alloc(u16, prompt_ids.len * h_dim)
        else
            null;
        defer if (tapped_bf16) |tb| self.allocator.free(tb);

        const use_sampling = self.temperature > 0.0;
        const thinker_logits_bf16: ?[]u16 = if (use_sampling)
            try self.allocator.alloc(u16, cfg.thinker.vocab_size)
        else
            null;
        defer if (thinker_logits_bf16) |lb| self.allocator.free(lb);

        var next_tok = blk: {
            self.bridge.lock();
            defer self.bridge.unlock();
            const prefill_tok = self.bridge.runner.prefillRealtimeEmbeds(
                &self.thinker_kv,
                &self.pos,
                self.rope_delta,
                cur_embeds,
                mrope_cos,
                mrope_sin,
                ds_spans[0..n_ds_spans],
                if (enable_voice_out) cfg.talker.accept_hidden_layer else null,
                tapped_bf16,
                true,
                thinker_logits_bf16,
                &self.cancel,
            ) catch |err| {
                if (err == error.Cancelled) {
                    self.rope_delta = pre_turn_rope_delta;
                    return .{
                        .text_tokens = try self.allocator.alloc(u32, 0),
                        .audio_frames = 0,
                        .cancelled = true,
                        .stopped_for_tool_call = false,
                        .prompt_end_kv_pos = pre_turn_pos,
                    };
                }
                return err;
            };
            break :blk prefill_tok;
        };
        if (use_sampling) {
            next_tok = try sampleBf16Logits(
                thinker_logits_bf16.?,
                self.temperature,
                self.top_p,
                self.top_k,
                self.rng_state.random(),
            );
        }
        self.rope_delta += delta_add;
        const prompt_end_kv_pos = self.kvLen();

        // 4. Prepare Talker + Code2Wav streaming state if voice output is requested.
        var talker_ptr: ?*talker_mod.TalkerNativeRunner = null;
        var speech_stream: ?code2wav_mod.NativeSpeechStream = null;
        defer if (speech_stream) |*ss| ss.deinit();

        if (enable_voice_out and !self.cancel.load(.acquire)) {
            self.bridge.lock();
            defer self.bridge.unlock();
            const tv = try self.bridge.towers.ensureTalkerAndVocoder(self.allocator, self.bridge.runner, self.bridge.model_path);
            try self.ensureTalkerPrefixLocked(tv.talker);
            tv.talker.reset();
            talker_ptr = tv.talker;
            speech_stream = code2wav_mod.NativeSpeechStream.init(self.allocator, tv.code2wav);
        }

        const talker_logits_bf16: ?[]u16 = if (enable_voice_out)
            try self.allocator.alloc(u16, cfg.talker.vocab_size)
        else
            null;
        defer if (talker_logits_bf16) |b| self.allocator.free(b);
        const talker_logits_f32: ?[]f32 = if (enable_voice_out)
            try self.allocator.alloc(f32, cfg.talker.vocab_size)
        else
            null;
        defer if (talker_logits_f32) |b| self.allocator.free(b);

        var c0_history: std.ArrayListUnmanaged(u32) = .empty;
        defer c0_history.deinit(self.allocator);
        var pending_text_tokens: std.ArrayListUnmanaged(u32) = .empty;
        defer pending_text_tokens.deinit(self.allocator);
        var pending_text_idx: usize = 0;

        var out_tokens: std.ArrayListUnmanaged(u32) = .empty;
        errdefer out_tokens.deinit(self.allocator);
        var frame_text_tokens: std.ArrayListUnmanaged(u32) = .empty;
        errdefer frame_text_tokens.deinit(self.allocator);

        var talker_active = enable_voice_out and talker_ptr != null;
        var talker_prefilled = false;
        var talker_eos_fed = false;
        var talker_prev_hidden: [1024]u16 = undefined;
        var talker_sum_embed: [1024]u16 = undefined;
        var audio_frames: usize = 0;
        var stopped_for_tool_call = false;
        var thinker_done = false;
        var need_thinker_step = false;
        const turn_close_tokens = [_]u32{ cfg.im_end_token_id, 198 };

        // 5. Synchronous streaming Thinker + Talker + Code2Wav loop.
        while (!thinker_done or (talker_active and audio_frames < self.max_audio_frames)) {
            if (callbacks.on_poll) |poll_cb| poll_cb(callbacks.ctx);
            if (self.cancel.load(.acquire)) {
                const spoken_tokens = if (enable_voice_out) pending_text_idx else out_tokens.items.len;
                const in_kv = self.kvLen() -| prompt_end_kv_pos;
                const kept_tokens = @min(spoken_tokens, in_kv);
                self.rollbackKv(prompt_end_kv_pos + kept_tokens);
                self.appendTokens(&turn_close_tokens) catch |err| {
                    std.log.warn("[qwen3_omni] close interrupted turn failed: {}", .{err});
                };
                return .{
                    .text_tokens = try out_tokens.toOwnedSlice(self.allocator),
                    .audio_frames = audio_frames,
                    .cancelled = true,
                    .stopped_for_tool_call = stopped_for_tool_call,
                    .prompt_end_kv_pos = prompt_end_kv_pos,
                    .spoken_text_tokens = kept_tokens,
                    .frame_text_tokens = try frame_text_tokens.toOwnedSlice(self.allocator),
                };
            }

            // Emit the already-computed Thinker token before stepping Talker so
            // first_audio never waits for an extra Thinker step.
            if (!thinker_done and !need_thinker_step) {
                if (next_tok == cfg.im_end_token_id or next_tok == 151643 or out_tokens.items.len >= self.max_reply_tokens) {
                    thinker_done = true;
                } else {
                    try out_tokens.append(self.allocator, next_tok);
                    if (callbacks.on_text_token) |cb| try cb(callbacks.ctx, next_tok);

                    if (next_tok == self.tool_call_token_id) {
                        talker_active = false;
                        stopped_for_tool_call = true;
                    } else if (talker_active) {
                        try pending_text_tokens.append(self.allocator, next_tok);
                    }
                    need_thinker_step = true;
                }
            }

            // Step Talker once at least 1 spoken text token is queued (or Thinker finished).
            if (talker_active and !self.cancel.load(.acquire) and (pending_text_idx < pending_text_tokens.items.len or thinker_done)) {
                const tk = talker_ptr.?;
                const ss = &speech_stream.?;
                const logits_bf = talker_logits_bf16.?;
                const logits_f = talker_logits_f32.?;

                if (!talker_prefilled) {
                    if (pending_text_tokens.items.len == 0) {
                        talker_active = false;
                        continue;
                    }
                    const first_tok = pending_text_tokens.items[0];
                    pending_text_idx = 1;

                    // Assemble `[projected_user_rows, assistant_9_tok_prefix]`.
                    const user_rows = prompt_ids.len;
                    const keep_rows = @min(user_rows, talkerUserRowBudget(self.max_audio_frames));
                    const total_prefill = keep_rows + talker_prefix_rows;
                    const prefill_buf = try self.allocator.alloc(u16, total_prefill * 1024);
                    defer self.allocator.free(prefill_buf);

                    var first_tok_emb: [2048]u16 = undefined;
                    self.bridge.runner.embedTokenBf16(first_tok, &first_tok_emb);
                    var first_tok_proj: [1024]u16 = undefined;

                    {
                        self.bridge.lock();
                        defer self.bridge.unlock();
                        if (keep_rows > 0) {
                            const tap_slice = tapped_bf16.?[(user_rows - keep_rows) * h_dim .. user_rows * h_dim];
                            try tk.projectHidden(tap_slice, prefill_buf[0 .. keep_rows * 1024]);
                        }
                        try tk.projectText(&first_tok_emb, &first_tok_proj);
                    }

                    if (self.cancel.load(.acquire)) continue;

                    const asst_dst = prefill_buf[keep_rows * 1024 ..];
                    @memcpy(asst_dst[0 .. 8 * 1024], &self.talker_asst_prefix_8);
                    addBf16Vec1024(&first_tok_proj, &self.talker_codec_bos_bf16, asst_dst[8 * 1024 ..][0..1024]);

                    {
                        self.bridge.lock();
                        defer self.bridge.unlock();
                        try tk.prefillTalker(prefill_buf, &talker_prev_hidden, logits_bf);
                    }
                    talker_prefilled = true;

                    bf16SliceToF32(logits_bf, logits_f);
                    const c0 = try talker_mod.sampleCodec0(
                        self.allocator,
                        logits_f,
                        c0_history.items,
                        cfg.talker.codec_eos_token_id,
                        self.rng_state.random(),
                    );
                    if (c0 == cfg.talker.codec_eos_token_id) {
                        talker_active = false;
                        continue;
                    }
                    try c0_history.append(self.allocator, c0);
                    if (self.cancel.load(.acquire)) continue;
                    try self.predictAndEmitAudio(tk, ss, c0, &talker_prev_hidden, &talker_sum_embed, callbacks);
                    audio_frames += 1;
                    try frame_text_tokens.append(self.allocator, @intCast(pending_text_idx));
                } else {
                    var feed_tok: ?u32 = null;
                    var feed_eos = false;
                    if (pending_text_idx < pending_text_tokens.items.len) {
                        feed_tok = pending_text_tokens.items[pending_text_idx];
                        pending_text_idx += 1;
                    } else if (thinker_done and !talker_eos_fed) {
                        feed_eos = true;
                        talker_eos_fed = true;
                    }

                    var talker_in_bf16: [1024]u16 = undefined;
                    var tok_proj_bf16: [1024]u16 = undefined;
                    var text_add: *const [1024]u16 = &self.tts_pad_bf16;
                    if (feed_tok) |tid| {
                        var tok_emb: [2048]u16 = undefined;
                        self.bridge.runner.embedTokenBf16(tid, &tok_emb);
                        self.bridge.lock();
                        defer self.bridge.unlock();
                        try tk.projectText(&tok_emb, &tok_proj_bf16);
                        text_add = &tok_proj_bf16;
                    } else if (feed_eos) {
                        text_add = &self.tts_eos_bf16;
                    }
                    addBf16Vec1024(&talker_sum_embed, text_add, &talker_in_bf16);

                    {
                        self.bridge.lock();
                        defer self.bridge.unlock();
                        try tk.stepTalker(&talker_in_bf16, &talker_prev_hidden, logits_bf);
                    }

                    bf16SliceToF32(logits_bf, logits_f);
                    const c0 = try talker_mod.sampleCodec0(
                        self.allocator,
                        logits_f,
                        c0_history.items,
                        cfg.talker.codec_eos_token_id,
                        self.rng_state.random(),
                    );
                    if (c0 == cfg.talker.codec_eos_token_id) {
                        talker_active = false;
                        continue;
                    }
                    try c0_history.append(self.allocator, c0);
                    if (self.cancel.load(.acquire)) continue;
                    try self.predictAndEmitAudio(tk, ss, c0, &talker_prev_hidden, &talker_sum_embed, callbacks);
                    audio_frames += 1;
                    try frame_text_tokens.append(self.allocator, @intCast(pending_text_idx));
                }
            }

            if (!thinker_done and need_thinker_step and !self.cancel.load(.acquire)) {
                {
                    self.bridge.lock();
                    defer self.bridge.unlock();
                    next_tok = try self.bridge.runner.decodeRealtimeStepBf16(
                        &self.thinker_kv,
                        &self.pos,
                        self.rope_delta,
                        next_tok,
                        thinker_logits_bf16,
                    );
                }
                if (use_sampling) {
                    next_tok = try sampleBf16Logits(
                        thinker_logits_bf16.?,
                        self.temperature,
                        self.top_p,
                        self.top_k,
                        self.rng_state.random(),
                    );
                }
                need_thinker_step = false;
            }
        }

        // 6. Flush remaining buffered audio frames on normal turn completion.
        if (enable_voice_out and !stopped_for_tool_call and !self.cancel.load(.acquire)) {
            if (speech_stream) |*ss| {
                const tail_pcm = blk: {
                    self.bridge.lock();
                    defer self.bridge.unlock();
                    break :blk try ss.flush();
                };
                if (tail_pcm) |pcm| {
                    defer self.allocator.free(pcm);
                    try emitPcm16(self.allocator, pcm, callbacks);
                }
            }
        }

        // Close the assistant turn cleanly with `<|im_end|>\n` so the next turn's
        // `<|im_start|>user\n` aligns strictly with Qwen3-Omni's chat template.
        self.appendTokens(&turn_close_tokens) catch |err| {
            std.log.warn("[qwen3_omni] close completed turn failed: {}", .{err});
        };

        const final_tokens = try out_tokens.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(final_tokens);
        return .{
            .text_tokens = final_tokens,
            .audio_frames = audio_frames,
            .cancelled = false,
            .stopped_for_tool_call = stopped_for_tool_call,
            .prompt_end_kv_pos = prompt_end_kv_pos,
            .spoken_text_tokens = final_tokens.len,
            .frame_text_tokens = try frame_text_tokens.toOwnedSlice(self.allocator),
        };
    }

    fn predictAndEmitAudio(
        self: *Qwen3OmniRealtimeSession,
        tk: *talker_mod.TalkerNativeRunner,
        ss: *code2wav_mod.NativeSpeechStream,
        c0: u32,
        past_hidden_bf16: *const [1024]u16,
        out_sum_embed_bf16: *[1024]u16,
        callbacks: generation.RealtimeTurnCallbacks,
    ) !void {
        var frame: [16]u32 = undefined;
        frame[0] = c0;
        const maybe_pcm = blk: {
            self.bridge.lock();
            defer self.bridge.unlock();
            try tk.predictCodebooks(past_hidden_bf16, c0, frame[1..16], out_sum_embed_bf16);
            break :blk try ss.pushFrame(frame);
        };
        if (maybe_pcm) |pcm| {
            defer self.allocator.free(pcm);
            try emitPcm16(self.allocator, pcm, callbacks);
        }
    }
};

pub const PadSpan = struct {
    start: usize,
    len: usize,
};

pub fn findPadSpanFrom(prompt_ids: []const u32, pad_token_id: u32, search_from: usize) ?PadSpan {
    var first_pad: ?usize = null;
    var pad_count: usize = 0;
    var idx = search_from;
    while (idx < prompt_ids.len) : (idx += 1) {
        if (prompt_ids[idx] == pad_token_id) {
            if (first_pad == null) first_pad = idx;
            pad_count += 1;
        } else if (first_pad != null) {
            break;
        }
    }
    const fp = first_pad orelse return null;
    if (pad_count == 0) return null;
    return .{ .start = fp, .len = pad_count };
}

pub fn fillMropeCosSin64(
    position_ids: [3][]const i32,
    mrope_section: [3]u32,
    rope_theta: f32,
    cos_out: []f32,
    sin_out: []f32,
) void {
    const seq_len = position_ids[0].len;
    var selector: [64]u2 = undefined;
    qwen38_mrope.interleavedPositionSelectorRuntime(mrope_section, &selector);

    const theta: f64 = @floatCast(rope_theta);
    var inv_freq: [64]f64 = undefined;
    for (0..64) |i| {
        inv_freq[i] = 1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / 128.0);
    }

    for (0..seq_len) |t| {
        const row = t * 64;
        for (0..64) |i| {
            const ch = selector[i];
            const ang = @as(f64, @floatFromInt(position_ids[ch][t])) * inv_freq[i];
            cos_out[row + i] = @floatCast(@cos(ang));
            sin_out[row + i] = @floatCast(@sin(ang));
        }
    }
}

fn emitPcm16(allocator: std.mem.Allocator, pcm_f32: []const f32, callbacks: generation.RealtimeTurnCallbacks) !void {
    const cb = callbacks.on_audio_pcm16 orelse return;
    if (pcm_f32.len == 0) return;
    const bytes = try allocator.alloc(u8, pcm_f32.len * 2);
    defer allocator.free(bytes);
    for (pcm_f32, 0..) |s, i| {
        const clamped = std.math.clamp(s, -1.0, 1.0);
        const v: i16 = @intFromFloat(@round(clamped * 32767.0));
        std.mem.writeInt(i16, bytes[i * 2 ..][0..2], v, .little);
    }
    try cb(callbacks.ctx, bytes);
}

inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const lsb = (bits >> 16) & 1;
    return @truncate((bits +% (0x7FFF +% lsb)) >> 16);
}

fn addBf16Vec1024(a: *const [1024]u16, b: *const [1024]u16, dst: *[1024]u16) void {
    for (0..1024) |i| {
        dst[i] = f32ToBf16(bf16ToF32(a[i]) + bf16ToF32(b[i]));
    }
}

fn bf16SliceToF32(src: []const u16, dst: []f32) void {
    for (src, dst) |s, *d| d.* = bf16ToF32(s);
}

fn f32SliceToBf16(allocator: std.mem.Allocator, src: []const f32) ![]u16 {
    const out = try allocator.alloc(u16, src.len);
    for (src, out) |s, *d| d.* = f32ToBf16(s);
    return out;
}

/// Map Qwen3-Omni native speaker names and OpenAI Realtime voice aliases to Talker codec IDs
/// (`spk_id` from Qwen3-Omni config.json: chelsie=2301, ethan=2302, aiden=2303).
pub fn resolveSpeakerCodecId(voice: []const u8) u32 {
    if (std.ascii.eqlIgnoreCase(voice, "ethan") or
        std.ascii.eqlIgnoreCase(voice, "echo") or
        std.ascii.eqlIgnoreCase(voice, "onyx") or
        std.ascii.eqlIgnoreCase(voice, "verse"))
    {
        return 2302;
    }
    if (std.ascii.eqlIgnoreCase(voice, "aiden") or
        std.ascii.eqlIgnoreCase(voice, "ash") or
        std.ascii.eqlIgnoreCase(voice, "ballad") or
        std.ascii.eqlIgnoreCase(voice, "sage"))
    {
        return 2303;
    }
    return 2301;
}

/// Zero-allocation top-K / nucleus top-P categorical sampler over BF16 Thinker logits.
/// Uses a stack-backed binary min-heap (`k <= 256`) for O(V log k) worst-case selection
/// with O(1) rejection of non-top-K vocabulary entries.
pub fn sampleBf16Logits(
    logits_bf16: []const u16,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    rand: std.Random,
) !u32 {
    if (logits_bf16.len == 0) return error.EmptyLogits;
    const Entry = struct { id: u32, val: f32 };
    const k = @min(@max(top_k, 1), @min(logits_bf16.len, 256));
    var top_buf: [256]Entry = undefined;
    const top = top_buf[0..k];
    for (top) |*e| e.* = .{ .id = 0, .val = -std.math.inf(f32) };

    for (logits_bf16, 0..) |b, i| {
        const v = bf16ToF32(b);
        if (!std.math.isFinite(v) or v <= top[0].val) continue;
        // Replace min-heap root and sift down in O(log k).
        top[0] = .{ .id = @intCast(i), .val = v };
        var pos: usize = 0;
        while (true) {
            const left = pos * 2 + 1;
            if (left >= k) break;
            const right = left + 1;
            const smallest = if (right < k and top[right].val < top[left].val) right else left;
            if (top[pos].val <= top[smallest].val) break;
            const tmp = top[pos];
            top[pos] = top[smallest];
            top[smallest] = tmp;
            pos = smallest;
        }
    }

    // Sort top-K descending (k <= 256).
    std.mem.sort(Entry, top, {}, struct {
        fn cmp(_: void, a: Entry, b: Entry) bool {
            return a.val > b.val;
        }
    }.cmp);

    if (temperature <= 0.0 or !std.math.isFinite(top[0].val)) return top[0].id;
    const inv_t = 1.0 / temperature;
    const max_v = top[0].val;

    var probs_buf: [256]f32 = undefined;
    const probs = probs_buf[0..k];
    var sum_exp: f32 = 0.0;
    var valid_n: usize = 0;
    for (top, 0..) |e, i| {
        if (!std.math.isFinite(e.val)) break;
        const p = @exp((e.val - max_v) * inv_t);
        probs[i] = p;
        sum_exp += p;
        valid_n = i + 1;
    }
    if (valid_n == 0 or sum_exp <= 0.0) return top[0].id;

    // Apply nucleus top-P cutoff over sorted probabilities.
    const clamped_p = std.math.clamp(top_p, 0.01, 1.0);
    var keep_n: usize = 1;
    var cum: f32 = probs[0] / sum_exp;
    while (keep_n < valid_n and cum < clamped_p) : (keep_n += 1) {
        cum += probs[keep_n] / sum_exp;
    }

    var kept_sum: f32 = 0.0;
    for (probs[0..keep_n]) |p| kept_sum += p;
    var r = rand.float(f32) * kept_sum;
    for (0..keep_n) |i| {
        r -= probs[i];
        if (r <= 0.0) return top[i].id;
    }
    return top[keep_n - 1].id;
}

test "resolveSpeakerCodecId maps Qwen3-Omni speakers and OpenAI aliases" {
    try std.testing.expectEqual(@as(u32, 2301), resolveSpeakerCodecId("chelsie"));
    try std.testing.expectEqual(@as(u32, 2301), resolveSpeakerCodecId("alloy"));
    try std.testing.expectEqual(@as(u32, 2302), resolveSpeakerCodecId("ethan"));
    try std.testing.expectEqual(@as(u32, 2302), resolveSpeakerCodecId("Echo"));
    try std.testing.expectEqual(@as(u32, 2303), resolveSpeakerCodecId("aiden"));
    try std.testing.expectEqual(@as(u32, 2303), resolveSpeakerCodecId("ash"));
}

test "sampleBf16Logits respects top-k and nucleus top-p" {
    var logits = [_]u16{f32ToBf16(-10.0)} ** 32;
    logits[7] = f32ToBf16(5.0);
    logits[19] = f32ToBf16(4.8);
    var rng = std.Random.DefaultPrng.init(42);

    var saw_7 = false;
    var saw_19 = false;
    for (0..40) |_| {
        const tok = try sampleBf16Logits(&logits, 0.9, 0.95, 2, rng.random());
        try std.testing.expect(tok == 7 or tok == 19);
        if (tok == 7) saw_7 = true;
        if (tok == 19) saw_19 = true;
    }
    try std.testing.expect(saw_7 and saw_19);
}

test "talker user row budget keeps prefix plus full reply inside talker KV" {
    const budget = talkerUserRowBudget(1500);
    try std.testing.expectEqual(talker_kv_capacity - 9 - 1500 - 16, budget);
    try std.testing.expect(budget + talker_prefix_rows + 1500 + talker_tail_margin <= talker_kv_capacity);
    try std.testing.expectEqual(@as(usize, 0), talkerUserRowBudget(talker_kv_capacity));
}

test "findPadSpanFrom locates multiple image spans sequentially" {
    const ids = [_]u32{ 1, 151655, 151655, 151655, 2, 151655, 151655, 3 };
    const s1 = findPadSpanFrom(&ids, 151655, 0).?;
    try std.testing.expectEqual(@as(usize, 1), s1.start);
    try std.testing.expectEqual(@as(usize, 3), s1.len);
    const s2 = findPadSpanFrom(&ids, 151655, s1.start + s1.len).?;
    try std.testing.expectEqual(@as(usize, 5), s2.start);
    try std.testing.expectEqual(@as(usize, 2), s2.len);
    try std.testing.expect(findPadSpanFrom(&ids, 151655, s2.start + s2.len) == null);
}

test "fillMropeCosSin64 produces unit-norm interleaved cos/sin pairs" {
    const p0 = [_]i32{ 0, 1, 2 };
    const p1 = [_]i32{ 0, 3, 4 };
    const p2 = [_]i32{ 0, 5, 6 };
    var cos_buf: [3 * 64]f32 = undefined;
    var sin_buf: [3 * 64]f32 = undefined;
    fillMropeCosSin64(.{ &p0, &p1, &p2 }, .{ 24, 20, 20 }, 1_000_000.0, &cos_buf, &sin_buf);
    for (0..3 * 64) |i| {
        const norm = cos_buf[i] * cos_buf[i] + sin_buf[i] * sin_buf[i];
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), norm, 1e-5);
    }
    // At position 0, cos == 1 and sin == 0 across all 64 pairs.
    for (0..64) |i| {
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), cos_buf[i], 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), sin_buf[i], 1e-6);
    }
}

test "EncodedImageNative clone copies embeddings and deepstack independently" {
    const alloc = std.testing.allocator;
    var img = EncodedImageNative{
        .embeds_bf16 = try alloc.dupe(u16, &.{ 0x3f80, 0x4000 }),
        .deepstack_bf16 = .{
            try alloc.dupe(u16, &.{ 0x3f80, 0x3f80 }),
            try alloc.dupe(u16, &.{ 0x4000, 0x4000 }),
            try alloc.dupe(u16, &.{ 0x4040, 0x4040 }),
        },
        .n_image_pad = 1,
        .grid_thw_merge = .{ 1, 1, 1 },
    };
    defer img.deinit(alloc);

    var copy = try img.clone(alloc);
    defer copy.deinit(alloc);
    copy.embeds_bf16[0] = 0;
    try std.testing.expectEqual(@as(u16, 0x3f80), img.embeds_bf16[0]);
    try std.testing.expectEqualSlices(u16, img.deepstack_bf16[2], copy.deepstack_bf16[2]);
}
