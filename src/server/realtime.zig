// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

//! OpenAI `/v1/realtime`-compatible WebSocket stateful vision/text session.
//!
//! Keeps the model's live KV/conv/drafter state resident across turns so
//! real-time desktop agents can stream changed frames and instructions with
//! incremental prefill, low-latency speculative decoding, automatic context
//! compaction, and round-boundary barge-in cancellation.

const std = @import("std");
const mlx = @import("mlx");
const root = @import("../root.zig");
const generation_mod = @import("../generation.zig");
const vision_prompt = @import("../vision_prompt.zig");
const engine = @import("../engine/root.zig");
const state_mod = @import("state.zig");
const utils_mod = @import("utils.zig");
const ws = @import("websocket.zig");

const ServerState = state_mod.ServerState;

const default_context_budget: usize = 8192;
const default_max_output_tokens: usize = 256;
const max_ws_payload_bytes: usize = 16 * 1024 * 1024;
const max_recent_actions: usize = 8;
const vision_cache_capacity: usize = 4;

fn retainArray(src: mlx.array.Array) !mlx.array.Array {
    var dst = mlx.c.c.mlx_array_new();
    errdefer _ = mlx.c.c.mlx_array_free(dst);
    try mlx.c.check(mlx.c.c.mlx_array_set(&dst, src.inner));
    return .{ .inner = dst };
}

/// Content-addressed LRU cache of materialized ViT features in Unified Memory.
/// Decouples Stage-1 vision encoding from Stage-2 LLM prefill (sglang-omni style):
/// repeated or eagerly pre-encoded frames resolve via zero-copy MLX refcount retain.
const VisionFeatureCache = struct {
    const Entry = struct {
        hash: u64,
        byte_len: usize,
        features: mlx.array.Array,
        blocks: [][3]i32,
        blocks_text: []u8,
        n_pads: usize,
        identity: u64,

        fn deinit(self: *Entry, allocator: std.mem.Allocator) void {
            self.features.deinit();
            allocator.free(self.blocks);
            allocator.free(self.blocks_text);
        }
    };

    const LookupOut = struct {
        data: generation_mod.VisionData,
        blocks_text: []u8,
        cached: bool,
        encode_ms: f64,
    };

    entries: std.ArrayList(Entry) = .empty,

    fn deinit(self: *VisionFeatureCache, allocator: std.mem.Allocator) void {
        for (self.entries.items) |*e| e.deinit(allocator);
        self.entries.deinit(allocator);
    }

    fn clear(self: *VisionFeatureCache, allocator: std.mem.Allocator) void {
        for (self.entries.items) |*e| e.deinit(allocator);
        self.entries.clearRetainingCapacity();
    }

    fn keyHash(bytes: []const u8) u64 {
        return std.hash.Wyhash.hash(0, bytes);
    }

    fn findIndex(self: *const VisionFeatureCache, hash: u64, byte_len: usize) ?usize {
        for (self.entries.items, 0..) |e, i| {
            if (e.hash == hash and e.byte_len == byte_len) return i;
        }
        return null;
    }

    fn cloneEntry(allocator: std.mem.Allocator, e: *const Entry) !LookupOut {
        var feats = try retainArray(e.features);
        errdefer feats.deinit();
        const blocks = try allocator.dupe([3]i32, e.blocks);
        errdefer allocator.free(blocks);
        const blocks_text = try allocator.dupe(u8, e.blocks_text);
        return .{
            .data = .{ .features = feats, .blocks = blocks, .identity = e.identity },
            .blocks_text = blocks_text,
            .cached = true,
            .encode_ms = 0.0,
        };
    }

    fn put(self: *VisionFeatureCache, allocator: std.mem.Allocator, hash: u64, byte_len: usize, proc: *const vision_prompt.ProcessedImages) !void {
        if (self.findIndex(hash, byte_len)) |idx| {
            const existing = self.entries.orderedRemove(idx);
            try self.entries.append(allocator, existing);
            return;
        }
        var feats = try retainArray(proc.data.features);
        errdefer feats.deinit();
        const blocks = try allocator.dupe([3]i32, proc.data.blocks);
        errdefer allocator.free(blocks);
        const blocks_text = try allocator.dupe(u8, proc.blocks_text);
        errdefer allocator.free(blocks_text);
        if (self.entries.items.len >= vision_cache_capacity) {
            var oldest = self.entries.orderedRemove(0);
            oldest.deinit(allocator);
        }
        try self.entries.append(allocator, .{
            .hash = hash,
            .byte_len = byte_len,
            .features = feats,
            .blocks = blocks,
            .blocks_text = blocks_text,
            .n_pads = proc.n_pads,
            .identity = proc.data.identity,
        });
    }

    fn getOrEncode(
        self: *VisionFeatureCache,
        allocator: std.mem.Allocator,
        state: *ServerState,
        img_bytes: []const u8,
    ) !LookupOut {
        const hash = keyHash(img_bytes);
        if (self.findIndex(hash, img_bytes.len)) |idx| {
            // Promote to MRU
            const entry = self.entries.orderedRemove(idx);
            try self.entries.append(allocator, entry);
            return cloneEntry(allocator, &self.entries.items[self.entries.items.len - 1]);
        }
        const vops = state.vtable.vision orelse return error.VisionNotSupported;
        const vt0 = monotonicNs();
        const imgs = [_]generation_mod.VisionImage{.{ .bytes = img_bytes }};
        var proc = try vision_prompt.processImages(allocator, state.ctx, vops, state.vtable.ptr, &imgs);
        errdefer proc.deinit(allocator);
        // Do not call `eval()` on the WebSocket worker thread (MLX's thread-local
        // stream map rejects cross-thread eval of compiled ViT graphs). Because
        // `VisionFeatureCache` retains the same MLX ArrayDesc via `mlx_array_set`,
        // once the engine thread evaluates it, all subsequent cache hits reuse
        // the already-materialized UMA buffer with zero ViT work.
        const encode_ms = @as(f64, @floatFromInt(monotonicNs() - vt0)) / 1e6;
        self.put(allocator, hash, img_bytes.len, &proc) catch |err| {
            std.log.debug("[Realtime] vision cache put skipped: {}", .{err});
        };
        const out_blocks_text = proc.blocks_text;
        proc.blocks_text = &.{};
        return .{
            .data = proc.data,
            .blocks_text = out_blocks_text,
            .cached = false,
            .encode_ms = encode_ms,
        };
    }

    fn preEncode(self: *VisionFeatureCache, allocator: std.mem.Allocator, state: *ServerState, img_bytes: []const u8) void {
        const hash = keyHash(img_bytes);
        if (self.findIndex(hash, img_bytes.len) != null) return;
        const vops = state.vtable.vision orelse return;
        const imgs = [_]generation_mod.VisionImage{.{ .bytes = img_bytes }};
        var proc = vision_prompt.processImages(allocator, state.ctx, vops, state.vtable.ptr, &imgs) catch |err| {
            std.log.debug("[Realtime] eager vision pre-encode skipped: {}", .{err});
            return;
        };
        defer proc.deinit(allocator);
        self.put(allocator, hash, img_bytes.len, &proc) catch |err| {
            std.log.debug("[Realtime] eager vision cache put skipped: {}", .{err});
        };
    }
};

const ActionRecord = struct {
    text: []u8,
};

const RealtimeSession = struct {
    allocator: std.mem.Allocator,
    instructions: []u8,
    reasoning_effort: []u8,
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: usize = 50,
    max_output_tokens: usize = default_max_output_tokens,
    context_budget: usize = default_context_budget,

    // Live incremental session tracking
    session_active: bool = false,
    session_tokens: usize = 0,
    last_emitted_token: ?u32 = null,
    last_was_stopped: bool = true,
    response_seq: u64 = 0,

    // Pending user turn accumulated from `conversation.item.create`
    pending_text: std.ArrayList(u8) = .empty,
    pending_image: ?[]u8 = null,

    // Rolling context for automatic compaction (latest frame + recent assistant actions)
    latest_frame_bytes: ?[]u8 = null,
    recent_actions: std.ArrayList(ActionRecord) = .empty,
    vision_cache: VisionFeatureCache = .{},

    fn init(allocator: std.mem.Allocator) !RealtimeSession {
        return .{
            .allocator = allocator,
            .instructions = try allocator.dupe(u8, "You are a real-time macOS desktop assistant. Respond concisely with structured JSON actions."),
            .reasoning_effort = try allocator.dupe(u8, "none"),
        };
    }

    fn deinit(self: *RealtimeSession) void {
        self.allocator.free(self.instructions);
        self.allocator.free(self.reasoning_effort);
        self.pending_text.deinit(self.allocator);
        if (self.pending_image) |img| self.allocator.free(img);
        if (self.latest_frame_bytes) |img| self.allocator.free(img);
        for (self.recent_actions.items) |rec| self.allocator.free(rec.text);
        self.recent_actions.deinit(self.allocator);
        self.vision_cache.deinit(self.allocator);
    }

    fn resetLiveState(self: *RealtimeSession) void {
        self.session_active = false;
        self.session_tokens = 0;
        self.last_emitted_token = null;
        self.last_was_stopped = true;
        self.pending_text.clearRetainingCapacity();
        if (self.pending_image) |img| {
            self.allocator.free(img);
            self.pending_image = null;
        }
        if (self.latest_frame_bytes) |img| {
            self.allocator.free(img);
            self.latest_frame_bytes = null;
        }
        for (self.recent_actions.items) |rec| self.allocator.free(rec.text);
        self.recent_actions.clearRetainingCapacity();
        self.vision_cache.clear(self.allocator);
    }

    fn recordAction(self: *RealtimeSession, text: []const u8) void {
        const trimmed = std.mem.trim(u8, text, " \t\r\n");
        if (trimmed.len == 0) return;
        const limit = @min(trimmed.len, 240);
        const copy = self.allocator.dupe(u8, trimmed[0..limit]) catch return;
        if (self.recent_actions.items.len >= max_recent_actions) {
            const oldest = self.recent_actions.orderedRemove(0);
            self.allocator.free(oldest.text);
        }
        self.recent_actions.append(self.allocator, .{ .text = copy }) catch {
            self.allocator.free(copy);
        };
    }

    fn buildCompactedSystem(self: *const RealtimeSession, allocator: std.mem.Allocator) ![]u8 {
        if (self.recent_actions.items.len == 0) {
            return allocator.dupe(u8, self.instructions);
        }
        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);
        try out.appendSlice(allocator, self.instructions);
        try out.appendSlice(allocator, "\n\nRecent actions summary:\n");
        for (self.recent_actions.items, 0..) |rec, i| {
            try out.print(allocator, "- Step {d}: {s}\n", .{ i + 1, rec.text });
        }
        return out.toOwnedSlice(allocator);
    }
};

fn monotonicNs() u64 {
    return std.c.mach_absolute_time() * 125 / 3;
}

/// Decode a `data:image/...;base64,<payload>` URL or raw base64 string into bytes.
pub fn decodeBase64Image(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    var b64 = raw;
    if (std.mem.startsWith(u8, raw, "data:")) {
        const comma = std.mem.indexOfScalar(u8, raw, ',') orelse return error.BadImageUrl;
        if (std.mem.indexOf(u8, raw[0..comma], ";base64") == null) return error.BadImageUrl;
        b64 = raw[comma + 1 ..];
    }
    const max_len = std.base64.standard.Decoder.calcSizeForSlice(b64) catch return error.BadImageUrl;
    const out = try allocator.alloc(u8, max_len);
    errdefer allocator.free(out);
    std.base64.standard.Decoder.decode(out, b64) catch return error.BadImageUrl;
    return out;
}

fn sendError(fd: std.posix.fd_t, io: std.Io, allocator: std.mem.Allocator, code: []const u8, message: []const u8) void {
    var esc_msg = std.ArrayList(u8).empty;
    defer esc_msg.deinit(allocator);
    utils_mod.jsonEscapeInto(&esc_msg, allocator, message) catch return;
    const payload = std.fmt.allocPrint(
        allocator,
        "{{\"type\":\"error\",\"error\":{{\"code\":\"{s}\",\"message\":\"{s}\"}}}}",
        .{ code, esc_msg.items },
    ) catch return;
    defer allocator.free(payload);
    ws.writeTextFrame(fd, io, payload) catch |err| {
        std.log.debug("[Realtime] sendError write failed: {}", .{err});
    };
}

fn sendSessionEvent(fd: std.posix.fd_t, io: std.Io, allocator: std.mem.Allocator, state: *const ServerState, session: *const RealtimeSession, event_type: []const u8) !void {
    var esc_model = std.ArrayList(u8).empty;
    defer esc_model.deinit(allocator);
    try utils_mod.jsonEscapeInto(&esc_model, allocator, state.model_name);
    const has_vision = state.vtable.vision != null;
    const has_incremental = if (state.vtable.mtp) |m| m.appendText != null else false;
    const payload = try std.fmt.allocPrint(
        allocator,
        "{{\"type\":\"{s}\",\"session\":{{\"model\":\"{s}\",\"vision\":{},\"incremental_session\":{},\"context_budget\":{d},\"max_response_output_tokens\":{d},\"temperature\":{d:.3}}}}}",
        .{ event_type, esc_model.items, has_vision, has_incremental, session.context_budget, session.max_output_tokens, session.temperature },
    );
    defer allocator.free(payload);
    try ws.writeTextFrame(fd, io, payload);
}

fn applySessionUpdate(session: *RealtimeSession, root_obj: std.json.ObjectMap) !void {
    const sess_val = root_obj.get("session") orelse return;
    if (sess_val != .object) return;
    const obj = sess_val.object;
    if (obj.get("instructions")) |v| {
        if (v == .string) {
            const copy = try session.allocator.dupe(u8, v.string);
            session.allocator.free(session.instructions);
            session.instructions = copy;
        }
    }
    if (obj.get("reasoning_effort")) |v| {
        if (v == .string) {
            const copy = try session.allocator.dupe(u8, v.string);
            session.allocator.free(session.reasoning_effort);
            session.reasoning_effort = copy;
        }
    }
    if (obj.get("temperature")) |v| {
        switch (v) {
            .float => |f| session.temperature = @floatCast(@max(0.0, f)),
            .integer => |n| session.temperature = @floatFromInt(@max(0, n)),
            else => {},
        }
    }
    if (obj.get("top_p")) |v| {
        switch (v) {
            .float => |f| session.top_p = @floatCast(std.math.clamp(f, 0.01, 1.0)),
            .integer => |n| session.top_p = if (n >= 1) 1.0 else 0.5,
            else => {},
        }
    }
    if (obj.get("top_k")) |v| {
        if (v == .integer and v.integer >= 0) session.top_k = @intCast(v.integer);
    }
    if (obj.get("max_response_output_tokens")) |v| {
        if (v == .integer and v.integer > 0) session.max_output_tokens = @intCast(@min(v.integer, 4096));
    }
    if (obj.get("context_budget")) |v| {
        if (v == .integer and v.integer >= 1024) session.context_budget = @intCast(v.integer);
    }
}

fn ingestConversationItem(session: *RealtimeSession, root_obj: std.json.ObjectMap) !void {
    const item_val = root_obj.get("item") orelse return error.MissingItem;
    if (item_val != .object) return error.InvalidItem;
    const content_val = item_val.object.get("content") orelse return;
    if (content_val != .array) return error.InvalidContent;

    for (content_val.array.items) |part| {
        if (part != .object) continue;
        const ptype = if (part.object.get("type")) |t| (if (t == .string) t.string else "") else "";
        if (std.mem.eql(u8, ptype, "input_text") or std.mem.eql(u8, ptype, "text")) {
            if (part.object.get("text")) |tv| {
                if (tv == .string and tv.string.len > 0) {
                    if (session.pending_text.items.len > 0) try session.pending_text.append(session.allocator, '\n');
                    try session.pending_text.appendSlice(session.allocator, tv.string);
                }
            }
        } else if (std.mem.eql(u8, ptype, "input_image") or std.mem.eql(u8, ptype, "image_url")) {
            var raw_img: ?[]const u8 = null;
            if (part.object.get("image_url")) |iv| {
                if (iv == .string) raw_img = iv.string else if (iv == .object) {
                    if (iv.object.get("url")) |uv| if (uv == .string) {
                        raw_img = uv.string;
                    };
                }
            } else if (part.object.get("image")) |iv| {
                if (iv == .string) raw_img = iv.string;
            }
            if (raw_img) |r| {
                const decoded = try decodeBase64Image(session.allocator, r);
                if (session.pending_image) |old| session.allocator.free(old);
                session.pending_image = decoded;
                // Keep a copy of the newest frame for automatic compaction.
                const latest_copy = try session.allocator.dupe(u8, decoded);
                if (session.latest_frame_bytes) |old| session.allocator.free(old);
                session.latest_frame_bytes = latest_copy;
            }
        }
    }
}

/// Format an incremental user turn (for `continue_mtp_session = true`) matching
/// the model's chat template without re-emitting the system prompt.
fn formatIncrementalTurn(
    allocator: std.mem.Allocator,
    template_type: root.tokenizer.ChatTemplateType,
    close_prev_assistant: bool,
    image_block: ?[]const u8,
    user_text: []const u8,
    skip_thinking: bool,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    switch (template_type) {
        .inkling => {
            if (close_prev_assistant) {
                try out.appendSlice(allocator, "<|end_message|><|content_model_end_sampling|>");
            }
            if (image_block) |ib| {
                try out.appendSlice(allocator, "<|message_user|>");
                try out.appendSlice(allocator, ib);
                try out.appendSlice(allocator, "<|end_message|>");
            }
            if (user_text.len > 0 or image_block == null) {
                try out.appendSlice(allocator, "<|message_user|><|content_text|>");
                try out.appendSlice(allocator, if (user_text.len > 0) user_text else "Observe the updated screen and output the next action.");
                try out.appendSlice(allocator, "<|end_message|>");
            }
            if (skip_thinking) {
                try out.appendSlice(allocator, "<|message_model|><|content_text|>");
            }
        },
        .qwen4 => {
            if (close_prev_assistant) {
                try out.appendSlice(allocator, "<|im_end|>\n");
            }
            try out.appendSlice(allocator, "<|im_start|>user\n");
            if (image_block) |ib| try out.appendSlice(allocator, ib);
            try out.appendSlice(allocator, if (user_text.len > 0) user_text else "Observe the updated screen and output the next action.");
            try out.appendSlice(allocator, "<|im_end|>\n<|im_start|>assistant\n<think>");
            if (skip_thinking) {
                try out.appendSlice(allocator, "</think>");
            }
        },
        else => {
            if (close_prev_assistant) {
                try out.appendSlice(allocator, "<|im_end|>\n");
            }
            try out.appendSlice(allocator, "<|im_start|>user\n");
            if (image_block) |ib| try out.appendSlice(allocator, ib);
            try out.appendSlice(allocator, if (user_text.len > 0) user_text else "Observe the updated screen and output the next action.");
            try out.appendSlice(allocator, "<|im_end|>\n<|im_start|>assistant\n");
            if (skip_thinking) {
                try out.appendSlice(allocator, "<think>\n\n</think>\n\n");
            }
        },
    }
    return out.toOwnedSlice(allocator);
}

/// Strip Inkling internal message/content control tokens from streamed text deltas
/// so clients receive clean action text/JSON directly.
fn stripControlTokens(allocator: std.mem.Allocator, input: []const u8) ![]u8 {
    const markers = [_][]const u8{
        "<|message_model|>",
        "<|content_text|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    };
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < input.len) {
        var matched = false;
        for (markers) |m| {
            if (std.mem.startsWith(u8, input[i..], m)) {
                i += m.len;
                matched = true;
                break;
            }
        }
        if (!matched) {
            try out.append(allocator, input[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(allocator);
}

const BuiltTurn = struct {
    tokens: []u32,
    vision: ?generation_mod.VisionData,
    continue_session: bool,
    compacted: bool,
    vision_ms: f64,
    vision_cached: bool,

    fn deinit(self: *BuiltTurn, allocator: std.mem.Allocator) void {
        allocator.free(self.tokens);
        if (self.vision) |*v| v.deinit(allocator);
    }
};

fn buildTurnPrompt(
    allocator: std.mem.Allocator,
    state: *ServerState,
    session: *RealtimeSession,
    use_img_bytes: ?[]const u8,
    user_text: []const u8,
) !BuiltTurn {
    const can_append_text = if (state.vtable.mtp) |m| m.appendText != null else false;
    const can_append_vision = if (state.vtable.mtp) |m| m.appendVision != null else false;

    // Check if we must compact the live session to stay within `context_budget`.
    const est_img_tokens: usize = if (use_img_bytes != null) 512 else 0;
    const est_text_tokens: usize = (user_text.len / 3) + 32;
    const will_exceed = session.session_active and
        (session.session_tokens + est_img_tokens + est_text_tokens + session.max_output_tokens > session.context_budget);
    const compacted = will_exceed;
    if (compacted) {
        session.session_active = false;
        session.session_tokens = 0;
        session.last_emitted_token = null;
        session.last_was_stopped = true;
    }

    // On compaction, attach the newest known frame if this turn carried no image.
    const effective_img_bytes = use_img_bytes orelse if (compacted) session.latest_frame_bytes else null;

    var vision_ms: f64 = 0.0;
    var vision_cached = false;
    var vision_data: ?generation_mod.VisionData = null;
    errdefer if (vision_data) |*v| v.deinit(allocator);
    var image_block: ?[]u8 = null;
    defer if (image_block) |ib| allocator.free(ib);

    if (effective_img_bytes) |img_bytes| {
        const res = try session.vision_cache.getOrEncode(allocator, state, img_bytes);
        vision_ms = res.encode_ms;
        vision_cached = res.cached;
        vision_data = res.data;
        image_block = res.blocks_text;
    }

    const want_continue = session.session_active and
        (if (vision_data != null) can_append_vision else can_append_text);

    var tokens_list = std.ArrayList(u32).empty;
    errdefer tokens_list.deinit(allocator);

    const skip_thinking = std.mem.eql(u8, session.reasoning_effort, "none");
    const inkling_skip_thinking = state.chat_template.template_type == .inkling and skip_thinking;

    if (want_continue) {
        if (session.last_emitted_token) |lt| {
            try tokens_list.append(allocator, lt);
        }
        const close_prev = !session.last_was_stopped;
        const turn_str = try formatIncrementalTurn(allocator, state.chat_template.template_type, close_prev, image_block, user_text, skip_thinking);
        defer allocator.free(turn_str);
        const enc = try state.tokenizer_strategy.encode(turn_str, false, allocator);
        defer allocator.free(enc);
        try tokens_list.appendSlice(allocator, enc);
    } else {
        const sys_text = if (compacted) try session.buildCompactedSystem(allocator) else try allocator.dupe(u8, session.instructions);
        defer allocator.free(sys_text);

        var user_buf = std.ArrayList(u8).empty;
        defer user_buf.deinit(allocator);
        if (image_block) |ib| try user_buf.appendSlice(allocator, ib);
        try user_buf.appendSlice(allocator, if (user_text.len > 0) user_text else "Observe the screen and output the next action.");

        const msgs = [_]root.tokenizer.ChatMessage{
            .{ .role = "system", .content = sys_text },
            .{ .role = "user", .content = user_buf.items, .has_vision = image_block != null },
        };
        const empty_think_override: ?bool = if (skip_thinking) true else null;
        const base_prompt = try state.chat_template.applyWithOptions(&msgs, true, session.reasoning_effort, empty_think_override);
        defer allocator.free(base_prompt);
        const prompt_str = if (inkling_skip_thinking)
            try std.mem.concat(allocator, u8, &.{ base_prompt, "<|message_model|><|content_text|>" })
        else
            try allocator.dupe(u8, base_prompt);
        defer allocator.free(prompt_str);
        const enc = try state.tokenizer_strategy.encode(prompt_str, false, allocator);
        defer allocator.free(enc);
        try tokens_list.appendSlice(allocator, enc);
    }

    return .{
        .tokens = try tokens_list.toOwnedSlice(allocator),
        .vision = vision_data,
        .continue_session = want_continue,
        .compacted = compacted,
        .vision_ms = vision_ms,
        .vision_cached = vision_cached,
    };
}

fn runRealtimeResponse(
    allocator: std.mem.Allocator,
    io: std.Io,
    state: *ServerState,
    fd: std.posix.fd_t,
    ws_reader: *ws.Reader,
    session: *RealtimeSession,
    peer_closed: *bool,
) !void {
    const turn_t0 = monotonicNs();

    // Consume pending text and image for this turn.
    const user_text = try session.pending_text.toOwnedSlice(allocator);
    defer allocator.free(user_text);
    const turn_img = session.pending_image;
    session.pending_image = null;
    defer if (turn_img) |img| allocator.free(img);

    var built = buildTurnPrompt(allocator, state, session, turn_img, user_text) catch |err| {
        const msg = std.fmt.allocPrint(allocator, "Failed to prepare realtime turn: {}", .{err}) catch "prepare_failed";
        defer if (msg.ptr != "prepare_failed".ptr) allocator.free(msg);
        sendError(fd, io, allocator, "prepare_failed", msg);
        return;
    };
    errdefer built.deinit(allocator);

    const prompt_tokens_len = built.tokens.len;
    const req_id = state.next_request_id.fetchAdd(1, .monotonic);

    // Move ownership of `built.vision` into `RequestState`.
    const vis_moved = built.vision;
    built.vision = null;
    const req = try engine.RequestState.init(allocator, req_id, .{
        .prompt_tokens = built.tokens,
        .max_tokens = session.max_output_tokens,
        .temperature = session.temperature,
        .top_k = session.top_k,
        .top_p = session.top_p,
        .stop_tokens = state.stop_tokens,
        .streaming = true,
        .model_name = state.model_name,
        .vision = vis_moved,
        .continue_mtp_session = built.continue_session,
    });
    allocator.free(built.tokens);
    built.tokens = &.{};

    defer {
        // Ensure engine thread will never touch `req` before freeing it.
        if (!req.engine_done.load(.acquire)) {
            req.requestCancel();
            req.waitEngineDone(io);
        }
        req.deinit();
    }

    var queue_node = engine.QueueNode.init(req);
    state.request_queue.push(&queue_node);

    session.response_seq += 1;
    const resp_id = session.response_seq;
    const created_ev = try std.fmt.allocPrint(
        allocator,
        "{{\"type\":\"response.created\",\"response\":{{\"id\":\"resp_{d}\",\"status\":\"in_progress\",\"incremental\":{},\"compacted\":{}}}}}",
        .{ resp_id, built.continue_session, built.compacted },
    );
    defer allocator.free(created_ev);
    try ws.writeTextFrame(fd, io, created_ev);

    var generated_text = std.ArrayList(u8).empty;
    defer generated_text.deinit(allocator);
    var first_token_ns: u64 = 0;
    var cancelled = false;
    var finish_reason: engine.TokenEvent.FinishReason = .stop;

    // Full-duplex streaming loop: pump generated deltas to the WebSocket while
    // non-blockingly polling for `response.cancel` or queued next frames.
    while (true) {
        if (req.completion.tryGetToken(io)) |ev| {
            if (ev.token_text.len > 0) {
                const clean = try stripControlTokens(allocator, ev.token_text);
                defer allocator.free(clean);
                if (clean.len > 0) {
                    if (first_token_ns == 0) first_token_ns = monotonicNs();
                    try generated_text.appendSlice(allocator, clean);
                    var esc = std.ArrayList(u8).empty;
                    defer esc.deinit(allocator);
                    try utils_mod.jsonEscapeInto(&esc, allocator, clean);
                    const delta_ev = try std.fmt.allocPrint(
                        allocator,
                        "{{\"type\":\"response.text.delta\",\"response_id\":\"resp_{d}\",\"delta\":\"{s}\"}}",
                        .{ resp_id, esc.items },
                    );
                    defer allocator.free(delta_ev);
                    ws.writeTextFrame(fd, io, delta_ev) catch {
                        peer_closed.* = true;
                        req.requestCancel();
                        break;
                    };
                }
            }
            if (ev.is_final) {
                if (ev.finish_reason) |fr| finish_reason = fr;
                break;
            }
            continue;
        }
        if (req.completion.isDone(io) or req.engine_done.load(.acquire)) {
            break;
        }
        io.sleep(.fromMilliseconds(1), .awake) catch break;

        // Poll client WebSocket non-blockingly for barge-in cancel or queued next frame.
        const ws_res = ws_reader.readMessage(io, 0) catch {
            peer_closed.* = true;
            req.cancel_requested.store(true, .release);
            break;
        };
        switch (ws_res) {
            .would_block => {},
            .closed => {
                peer_closed.* = true;
                req.cancel_requested.store(true, .release);
                break;
            },
            .frame => |raw_frame| {
                var frame = raw_frame;
                defer frame.deinit(allocator);
                switch (frame.opcode) {
                    .ping => ws.writePongFrame(fd, io, frame.payload) catch |err| {
                        std.log.debug("[Realtime] pong write failed: {}", .{err});
                    },
                    .close => {
                        peer_closed.* = true;
                        req.cancel_requested.store(true, .release);
                        ws.writeCloseFrame(fd, io, 1000) catch |err| {
                            std.log.debug("[Realtime] close write failed: {}", .{err});
                        };
                        break;
                    },
                    .text => {
                        if (std.json.parseFromSlice(std.json.Value, allocator, frame.payload, .{})) |parsed| {
                            defer parsed.deinit();
                            if (parsed.value == .object) {
                                const ev_type = if (parsed.value.object.get("type")) |t| (if (t == .string) t.string else "") else "";
                                if (std.mem.eql(u8, ev_type, "response.cancel")) {
                                    cancelled = true;
                                    req.cancel_requested.store(true, .release);
                                } else if (std.mem.eql(u8, ev_type, "conversation.item.create")) {
                                    ingestConversationItem(session, parsed.value.object) catch |err| {
                                        std.log.warn("[Realtime] mid-stream item ingest failed: {}", .{err});
                                    };
                                } else if (std.mem.eql(u8, ev_type, "session.update")) {
                                    applySessionUpdate(session, parsed.value.object) catch |err| {
                                        std.log.warn("[Realtime] mid-stream session.update failed: {}", .{err});
                                    };
                                }
                            }
                        } else |err| {
                            std.log.debug("[Realtime] ignoring invalid mid-stream JSON: {}", .{err});
                        }
                    },
                    else => {},
                }
            },
        }
    }

    // Wait for engine bookkeeping (`last_emitted_token`, `token_count`) to finish.
    req.waitEngineDone(io);

    const total_ns = monotonicNs() - turn_t0;
    const total_ms = @as(f64, @floatFromInt(total_ns)) / 1e6;
    const ttft_ms = if (first_token_ns > turn_t0) @as(f64, @floatFromInt(first_token_ns - turn_t0)) / 1e6 else total_ms;
    const gen_toks = req.token_count;
    const decode_ms = @max(0.0, total_ms - ttft_ms);
    const tok_s = if (gen_toks > 1 and decode_ms > 0.0) @as(f64, @floatFromInt(gen_toks - 1)) * 1000.0 / decode_ms else 0.0;

    if (req.completion.hasError(io)) {
        const err_msg = req.completion.getError(io) orelse "generation_error";
        if (!peer_closed.*) sendError(fd, io, allocator, "generation_error", err_msg);
        session.session_active = false;
        return;
    }

    // Update live session cursor so the next turn appends seamlessly.
    session.session_active = true;
    session.session_tokens += prompt_tokens_len + gen_toks;
    session.last_emitted_token = req.last_emitted_token;
    session.last_was_stopped = (finish_reason == .stop and !cancelled);
    session.recordAction(generated_text.items);

    if (!peer_closed.*) {
        const status_str = if (cancelled) "cancelled" else "completed";
        const done_ev = try std.fmt.allocPrint(
            allocator,
            "{{\"type\":\"response.done\",\"response\":{{\"id\":\"resp_{d}\",\"status\":\"{s}\",\"incremental\":{},\"compacted\":{},\"vision_cached\":{},\"usage\":{{\"input_tokens\":{d},\"output_tokens\":{d},\"session_tokens\":{d}}},\"timing\":{{\"vision_ms\":{d:.1},\"ttft_ms\":{d:.1},\"decode_ms\":{d:.1},\"total_ms\":{d:.1},\"tok_s\":{d:.1}}}}}}}",
            .{ resp_id, status_str, built.continue_session, built.compacted, built.vision_cached, prompt_tokens_len, gen_toks, session.session_tokens, built.vision_ms, ttft_ms, decode_ms, total_ms, tok_s },
        );
        defer allocator.free(done_ev);
        try ws.writeTextFrame(fd, io, done_ev);
    }
}

/// Handle a `/v1/realtime` WebSocket connection after HTTP upgrade headers are verified.
pub fn handleRealtimeConnection(
    allocator: std.mem.Allocator,
    io: std.Io,
    state: *ServerState,
    connection: std.Io.net.Stream,
    ws_key: []const u8,
    initial_bytes: []const u8,
) !void {
    const fd = connection.socket.handle;
    try ws.sendHandshake(fd, io, ws_key);
    std.log.info("[Realtime] WebSocket session opened", .{});
    defer std.log.info("[Realtime] WebSocket session closed", .{});

    var ws_reader = ws.Reader.init(allocator, fd, max_ws_payload_bytes);
    defer ws_reader.deinit();
    try ws_reader.seed(initial_bytes);

    var session = try RealtimeSession.init(allocator);
    defer session.deinit();

    try sendSessionEvent(fd, io, allocator, state, &session, "session.created");

    var peer_closed = false;
    while (!peer_closed and state.running) {
        const res = ws_reader.readMessage(io, 100) catch |err| {
            std.log.warn("[Realtime] WebSocket read error: {}", .{err});
            break;
        };
        switch (res) {
            .would_block => continue,
            .closed => break,
            .frame => |raw_frame| {
                var frame = raw_frame;
                defer frame.deinit(allocator);
                switch (frame.opcode) {
                    .ping => try ws.writePongFrame(fd, io, frame.payload),
                    .pong => {},
                    .close => {
                        ws.writeCloseFrame(fd, io, 1000) catch |err| {
                            std.log.debug("[Realtime] close write failed: {}", .{err});
                        };
                        break;
                    },
                    .text => {
                        const parsed = std.json.parseFromSlice(std.json.Value, allocator, frame.payload, .{}) catch {
                            sendError(fd, io, allocator, "invalid_json", "WebSocket message must be valid JSON");
                            continue;
                        };
                        defer parsed.deinit();
                        if (parsed.value != .object) {
                            sendError(fd, io, allocator, "invalid_event", "Event must be a JSON object");
                            continue;
                        }
                        const ev_type = if (parsed.value.object.get("type")) |t| (if (t == .string) t.string else "") else "";
                        if (std.mem.eql(u8, ev_type, "session.update")) {
                            applySessionUpdate(&session, parsed.value.object) catch |err| {
                                std.log.warn("[Realtime] session.update error: {}", .{err});
                            };
                            try sendSessionEvent(fd, io, allocator, state, &session, "session.updated");
                        } else if (std.mem.eql(u8, ev_type, "session.reset")) {
                            session.resetLiveState();
                            try sendSessionEvent(fd, io, allocator, state, &session, "session.updated");
                        } else if (std.mem.eql(u8, ev_type, "conversation.item.create")) {
                            if (ingestConversationItem(&session, parsed.value.object)) {
                                // Stage-1 eager pre-encode while the GPU is idle between turns
                                // (sglang-omni disaggregated vision stage).
                                if (session.pending_image) |img| {
                                    if (state.vtable.vision != null) {
                                        session.vision_cache.preEncode(allocator, state, img);
                                    }
                                }
                            } else |err| {
                                const msg = std.fmt.allocPrint(allocator, "Invalid conversation item: {}", .{err}) catch "invalid_item";
                                defer if (msg.ptr != "invalid_item".ptr) allocator.free(msg);
                                sendError(fd, io, allocator, "invalid_item", msg);
                            }
                        } else if (std.mem.eql(u8, ev_type, "response.create")) {
                            try runRealtimeResponse(allocator, io, state, fd, &ws_reader, &session, &peer_closed);
                        } else if (std.mem.eql(u8, ev_type, "response.cancel")) {
                            // No active response in flight; acknowledge cleanly.
                            try ws.writeTextFrame(fd, io, "{\"type\":\"response.cancelled\"}");
                        } else {
                            sendError(fd, io, allocator, "unsupported_event", "Unsupported realtime event type");
                        }
                    },
                    else => {},
                }
            },
        }
    }
}

// ------------------------------------------------------------------
// Unit Tests
// ------------------------------------------------------------------

test "formatIncrementalTurn produces exact Inkling continuation markup" {
    const allocator = std.testing.allocator;
    const t1 = try formatIncrementalTurn(allocator, .inkling, true, "<|content_image|><|unused_200054|>", "click Save", true);
    defer allocator.free(t1);
    try std.testing.expectEqualStrings(
        "<|end_message|><|content_model_end_sampling|><|message_user|><|content_image|><|unused_200054|><|end_message|><|message_user|><|content_text|>click Save<|end_message|><|message_model|><|content_text|>",
        t1,
    );

    const t2 = try formatIncrementalTurn(allocator, .inkling, false, null, "next step", false);
    defer allocator.free(t2);
    try std.testing.expectEqualStrings(
        "<|message_user|><|content_text|>next step<|end_message|>",
        t2,
    );

    const cleaned = try stripControlTokens(allocator, "<|message_model|><|content_text|>{\"action\":\"click\"}<|end_message|>");
    defer allocator.free(cleaned);
    try std.testing.expectEqualStrings("{\"action\":\"click\"}", cleaned);
}

test "decodeBase64Image decodes data URL and raw base64" {
    const allocator = std.testing.allocator;
    const b1 = try decodeBase64Image(allocator, "data:image/png;base64,aGVsbG8=");
    defer allocator.free(b1);
    try std.testing.expectEqualStrings("hello", b1);

    const b2 = try decodeBase64Image(allocator, "d29ybGQ=");
    defer allocator.free(b2);
    try std.testing.expectEqualStrings("world", b2);
}

test "VisionFeatureCache retains arrays zero-copy and evicts LRU entries" {
    mlx.c.initErrorHandler();
    const allocator = std.testing.allocator;
    var cache = VisionFeatureCache{};
    defer cache.deinit(allocator);

    for (0..(vision_cache_capacity + 1)) |i| {
        var key_buf: [16]u8 = undefined;
        const key = std.fmt.bufPrint(&key_buf, "frame-{d}", .{i}) catch unreachable;
        const feats = try mlx.array.Array.zeros(allocator, &.{ 2, 4 }, .float32);
        const blocks = try allocator.dupe([3]i32, &.{.{ 1, 1, 2 }});
        const blocks_text = try allocator.dupe(u8, "<|image_pad|>");
        var proc = vision_prompt.ProcessedImages{
            .data = .{ .features = feats, .blocks = blocks, .identity = i + 1 },
            .blocks_text = blocks_text,
            .n_pads = 1,
        };
        defer proc.deinit(allocator);
        try cache.put(allocator, VisionFeatureCache.keyHash(key), key.len, &proc);
    }

    try std.testing.expectEqual(vision_cache_capacity, cache.entries.items.len);
    // Entry 0 was evicted; entry 1..capacity remain.
    try std.testing.expect(cache.findIndex(VisionFeatureCache.keyHash("frame-0"), "frame-0".len) == null);
    const idx = cache.findIndex(VisionFeatureCache.keyHash("frame-1"), "frame-1".len).?;
    var cloned = try VisionFeatureCache.cloneEntry(allocator, &cache.entries.items[idx]);
    defer {
        cloned.data.deinit(allocator);
        allocator.free(cloned.blocks_text);
    }
    try std.testing.expect(cloned.cached);
    try std.testing.expectEqual(@as(u64, 2), cloned.data.identity);
    try std.testing.expectEqualStrings("<|image_pad|>", cloned.blocks_text);
}
