// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

/// Server state and model loading.
const std = @import("std");
const tokenizer_mod = @import("../tokenizer.zig");
const memory_mod = @import("../memory.zig");
const native_spec_mod = @import("../models/common/native_speculative.zig");
const model_registry_mod = @import("../model_registry.zig");
const generation_mod = @import("../generation.zig");
const engine = @import("../engine/root.zig");
const runtime_config = @import("../runtime_config.zig");
const gguf_mod = @import("../native_loader/gguf.zig");
const config_mod = @import("config.zig");
const response_store_mod = @import("response_store.zig");
const detectArchitecture = model_registry_mod.detectArchitecture;

const ModelVTable = generation_mod.ModelVTable;
const ServerConfig = config_mod.ServerConfig;

// ------------------------------------------------------------------
// Model state (loaded via ModelRegistry at startup)
// ------------------------------------------------------------------

fn readPositiveJsonInt(obj: std.json.ObjectMap, key: []const u8) usize {
    const val = obj.get(key) orelse return 0;
    return switch (val) {
        .integer => |n| if (n > 0) std.math.cast(usize, n) orelse 0 else 0,
        else => 0,
    };
}

fn readContextLenFromObj(obj: std.json.ObjectMap) usize {
    const mpe = readPositiveJsonInt(obj, "max_position_embeddings");
    if (mpe > 0) return mpe;
    return readPositiveJsonInt(obj, "model_max_length");
}

/// Extract text model context length from config.json, preferring nested text
/// sub-configs (`thinker_config.text_config`, `text_config`, `llm_config`) over
/// top-level fields so earlier `vision_config`/`audio_config` blocks never shadow it.
fn parseMaxPositionEmbeddings(allocator: std.mem.Allocator, config_content: []const u8) usize {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, config_content, .{}) catch return 0;
    defer parsed.deinit();
    if (parsed.value != .object) return 0;
    const root_obj = parsed.value.object;
    if (root_obj.get("thinker_config")) |tc| {
        if (tc == .object) {
            if (tc.object.get("text_config")) |ttc| {
                if (ttc == .object) {
                    const n = readContextLenFromObj(ttc.object);
                    if (n > 0) return n;
                }
            }
            const n = readContextLenFromObj(tc.object);
            if (n > 0) return n;
        }
    }
    for ([_][]const u8{ "text_config", "llm_config" }) |sub_key| {
        if (root_obj.get(sub_key)) |sub| {
            if (sub == .object) {
                const n = readContextLenFromObj(sub.object);
                if (n > 0) return n;
            }
        }
    }
    return readContextLenFromObj(root_obj);
}

fn parseEosTokenIds(allocator: std.mem.Allocator, config_content: []const u8) ![]const u32 {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, config_content, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return &.{};
    const v = parsed.value.object.get("eos_token_id") orelse return &.{};
    var ids = std.ArrayList(u32).empty;
    errdefer ids.deinit(allocator);
    switch (v) {
        .integer => |n| try ids.append(allocator, @intCast(n)),
        .array => |a| for (a.items) |item| {
            if (item == .integer) try ids.append(allocator, @intCast(item.integer));
        },
        else => {},
    }
    return ids.toOwnedSlice(allocator);
}

test "parseEosTokenIds reads integer and array forms" {
    const allocator = std.testing.allocator;
    const one = try parseEosTokenIds(allocator, "{\"text_config\":{\"eos_token_id\":1},\"eos_token_id\":200006}");
    defer allocator.free(one);
    try std.testing.expectEqualSlices(u32, &.{200006}, one);
    const many = try parseEosTokenIds(allocator, "{\"eos_token_id\":[3,7]}");
    defer allocator.free(many);
    try std.testing.expectEqualSlices(u32, &.{ 3, 7 }, many);
}

test "parseMaxPositionEmbeddings ignores earlier vision_config and handles nested text_config" {
    const alloc = std.testing.allocator;
    const multimodal =
        \\{"vision_config":{"max_position_embeddings":4096},"text_config":{"max_position_embeddings":262144}}
    ;
    try std.testing.expectEqual(@as(usize, 262144), parseMaxPositionEmbeddings(alloc, multimodal));

    const omni =
        \\{"audio_config":{"max_position_embeddings":1500},"thinker_config":{"text_config":{"max_position_embeddings":65536}}}
    ;
    try std.testing.expectEqual(@as(usize, 65536), parseMaxPositionEmbeddings(alloc, omni));

    const model_max =
        \\{"text_config": {"model_max_length" : 131072}}
    ;
    try std.testing.expectEqual(@as(usize, 131072), parseMaxPositionEmbeddings(alloc, model_max));
}

pub const ServerState = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    vtable: ModelVTable,
    tokenizer_strategy: tokenizer_mod.TokenizerStrategy,
    tokenizer_backend: *tokenizer_mod.BpeTokenizer,
    chat_template: tokenizer_mod.ChatTemplate,
    model_name: []const u8,
    speculative_mtp: ?usize,
    speculative_active: bool = false,
    spec_max_batch: ?usize,
    /// Model EOS stop tokens (e.g. Qwen3.5 multi-EOS list). Owned.
    stop_tokens: []const u32 = &.{},
    /// Server start time (unix seconds), reported as `created` by /v1/models.
    start_time_unix: i64 = 0,
    /// Advertised context window (config.json max_position_embeddings); 0 =
    /// unknown. /v1/models reports it as max_model_len so clients can show
    /// context-usage percentages.
    max_model_len: usize = 0,
    /// In-memory Responses API object store (GET/DELETE /v1/responses/{id}).
    response_store: response_store_mod.ResponseStore,

    // Server V2: engine loop and request queue
    request_queue: engine.RequestQueue,
    /// /v1/embeddings task queue — HTTP fibers push, the engine loop thread
    /// executes (GPU forwards are thread-affine; see engine/embed_queue.zig).
    embed_queue: engine.EmbedQueue,
    engine_running: std.atomic.Value(bool),
    active_requests: std.atomic.Value(u32),
    next_request_id: std.atomic.Value(u64),
    /// System-wide memory pressure, published by the monitor fiber
    /// (memory.PressureLevel ordinal). Read by the HTTP admission gate.
    system_pressure: std.atomic.Value(u8),
    /// Short-lived credit ledger smoothing post-reclaim `host_statistics64` lag.
    release_credit: memory_mod.ReleaseCreditLedger = .{},

    /// Current system-wide memory pressure level (set by the guard fiber).
    pub fn systemPressureLevel(self: *const ServerState) memory_mod.PressureLevel {
        return @enumFromInt(self.system_pressure.load(.acquire));
    }

    /// Re-check memory pressure before rejecting a request with 503.
    /// When no active requests are in flight, reclaims idle PagedKvStore chunks and
    /// L1 host prefix caches first so post-long-context memory drops immediately.
    pub fn reclaimAndCheckPressure(self: *ServerState, warn_pct: f32) memory_mod.PressureLevel {
        if (warn_pct <= 0.0) return .ok;
        const cached = self.systemPressureLevel();
        if (cached != .critical) return cached;
        if (self.active_requests.load(.acquire) == 0) {
            if (self.vtable.lifecycle) |lc| {
                if (lc.reclaimIdleMemory) |reclaim| {
                    const freed = reclaim(self.vtable.ptr);
                    if (freed > 0) {
                        self.release_credit.record(freed);
                        std.log.info("[memory_guard] reclaimed {d} MiB idle KV/prefix memory under critical pressure", .{freed >> 20});
                    }
                }
            }
        }
        const crit_pct = @min(warn_pct + 0.03, 0.99);
        const fresh = memory_mod.samplePressureLevelWithCredit(warn_pct, crit_pct, self.release_credit.activeBytes());
        self.system_pressure.store(@intFromEnum(fresh), .release);
        if (fresh == .critical and self.active_requests.load(.acquire) == 0) {
            return .warn;
        }
        return fresh;
    }

    pub fn stopProtocol(self: *const ServerState) generation_mod.StopProtocol {
        if (self.vtable.lifecycle) |lc| return lc.protocol;
        return .{};
    }

    pub fn warmupNativeDecode(self: *const ServerState) void {
        const nd = self.vtable.native_decode orelse return;
        if (!runtime_config.startupWarmupEnabled()) return;
        native_spec_mod.setWarmupSuppress(true);
        defer native_spec_mod.setWarmupSuppress(false);

        const t0 = memory_mod.awakeNowNs();
        const dummy_toks = [_]u32{ 1, 1 };
        const first_tok_opt: ?u32 = nd.forward(self.vtable.ptr, &dummy_toks, null) catch |err| blk: {
            std.log.warn("[startup] warmup forward skipped: {}", .{err});
            break :blk null;
        };
        const t1 = memory_mod.awakeNowNs();
        // Run one dummy speculative step so DFlash2/DSpine Metal pipelines and GPU page
        // fault-in complete at startup rather than stalling Request 1's first decode round.
        if (first_tok_opt) |first_tok| {
            if (nd.stepSpeculative) |step_fn| {
                var warm_out: [generation_mod.MAX_NATIVE_SPEC_EMIT]u32 = undefined;
                _ = step_fn(self.vtable.ptr, first_tok, &warm_out) catch |err| {
                    std.log.debug("[startup] warmup speculative step skipped: {}", .{err});
                };
            }
        }
        const t2 = memory_mod.awakeNowNs();
        nd.reset(self.vtable.ptr) catch |err| {
            std.log.warn("[startup] warmup reset failed: {}", .{err});
        };
        const t3 = memory_mod.awakeNowNs();
        const fwd_ms: f64 = @as(f64, @floatFromInt(t1 -| t0)) / 1_000_000.0;
        const spec_ms: f64 = @as(f64, @floatFromInt(t2 -| t1)) / 1_000_000.0;
        const rst_ms: f64 = @as(f64, @floatFromInt(t3 -| t2)) / 1_000_000.0;
        std.log.info("[startup] warmed up native Metal pipelines in {d:.1} ms (forward={d:.1} ms, spec={d:.1} ms, reset={d:.1} ms)", .{ fwd_ms + spec_ms + rst_ms, fwd_ms, spec_ms, rst_ms });
    }

    pub fn deinit(self: *ServerState) void {
        self.engine_running.store(false, .release);
        self.response_store.deinit();
        self.vtable.deinit(self.vtable.ptr, self.allocator);
        self.tokenizer_backend.deinit();
        self.allocator.destroy(self.tokenizer_backend);
        self.allocator.free(self.model_name);
        if (self.stop_tokens.len > 0) {
            self.allocator.free(self.stop_tokens);
        }
    }
};

pub fn loadModel(allocator: std.mem.Allocator, io: std.Io, config: ServerConfig) !ServerState {
    const start_time_unix = std.Io.Timestamp.now(io, .real).toSeconds();
    const is_direct_gguf = std.mem.endsWith(u8, config.model_path, ".gguf");

    // 1. Read config.json (or synthesize minimal metadata for direct `.gguf` checkpoints)
    var gguf_eos_id: ?u32 = null;
    var gguf_max_pos: usize = 0;
    const config_content: []u8 = if (is_direct_gguf) blk_g: {
        var gs = gguf_mod.GgufStore.init(allocator);
        defer gs.deinit();
        try gs.addShard(config.model_path);
        const g_arch = gs.getString("general.architecture") orelse "llama";
        var kbuf: [128]u8 = undefined;
        if (std.fmt.bufPrint(&kbuf, "{s}.context_length", .{g_arch})) |ck| {
            if (gs.getU64(ck)) |v| gguf_max_pos = @intCast(v);
        } else |err| {
            std.log.warn("GGUF context_length key overflow for arch '{s}': {}", .{ g_arch, err });
        }
        gguf_eos_id = gs.getU32("tokenizer.ggml.eos_token_id");
        break :blk_g try allocator.dupe(u8, "{\"architectures\":[\"GenericGguf\"]}");
    } else blk_hf: {
        const config_path = try std.fs.path.join(allocator, &[_][]const u8{ config.model_path, "config.json" });
        defer allocator.free(config_path);
        break :blk_hf try std.Io.Dir.cwd().readFileAlloc(io, config_path, allocator, .limited(1024 * 1024));
    };
    defer allocator.free(config_content);

    // 2. Detect architecture
    const arch_name = if (is_direct_gguf) "GenericGguf" else detectArchitecture(config_content);
    std.log.info("Detected architecture: {s}", .{arch_name});
    try model_registry_mod.validateBeforeLoad(allocator, arch_name, config.expert_packed_dir, config.dspark_dir);
    const model_name = try allocator.dupe(u8, arch_name);
    errdefer allocator.free(model_name);

    // 3. Load tokenizer (for direct `.gguf`, look for sibling `tokenizer.json`)
    const tok_dir = if (is_direct_gguf) (std.fs.path.dirname(config.model_path) orelse ".") else config.model_path;
    const tokenizer_path = try std.fs.path.join(allocator, &[_][]const u8{ tok_dir, "tokenizer.json" });
    defer allocator.free(tokenizer_path);

    const tokenizer_backend = try allocator.create(tokenizer_mod.BpeTokenizer);
    errdefer allocator.destroy(tokenizer_backend);
    tokenizer_backend.* = tokenizer_mod.BpeTokenizer.init(allocator);
    errdefer tokenizer_backend.deinit();
    tokenizer_backend.loadFromFile(io, tokenizer_path) catch |err| {
        std.log.err("Cannot load tokenizer {s}: {}", .{ tokenizer_path, err });
        return err;
    };

    // 4. Chat template
    var chat_template = tokenizer_mod.ChatTemplate.fromModelConfig(allocator, arch_name, config_content);
    if (runtime_config.chatEmptyThinkEnabled()) {
        chat_template.empty_think = true;
    }
    if (runtime_config.chatReasoningEffort()) |eff| {
        chat_template.reasoning_effort = eff;
    }

    const loader = model_registry_mod.getLoader(arch_name) catch {
        std.log.err("Unsupported architecture: {s}", .{arch_name});
        return error.UnsupportedArchitecture;
    };

    const vtable = loader(allocator, config_content, config.model_path, io) catch |err| {
        std.log.err("Cannot load {s} weights from {s}: {}", .{ arch_name, config.model_path, err });
        return err;
    };
    errdefer vtable.deinit(vtable.ptr, allocator);

    const mc = vtable.config;
    const model_max_pos: usize = if (mc.max_position_embeddings > 0) mc.max_position_embeddings else 131_072;
    const paged_offload = if (vtable.lifecycle) |lc| lc.paged_kv_offload else false;
    const full_layers = if (mc.full_attn_layers > 0) mc.full_attn_layers else mc.num_layers;
    const full_nkv = if (mc.full_attn_kv_heads > 0) mc.full_attn_kv_heads else mc.num_kv_heads;
    const full_hd = if (mc.full_attn_head_dim > 0) mc.full_attn_head_dim else mc.head_dim;
    const effective_max_seq: usize = switch (config.max_kv_size) {
        .explicit => |n| @min(n, model_max_pos),
        .auto => memory_mod.effectiveAutoMaxSeq(
            model_max_pos,
            memory_mod.getSystemMemoryBytes(),
            memory_mod.getProcessMemoryBytes(),
            full_layers,
            full_nkv,
            full_hd,
            config.kv_quant.bits(),
            paged_offload,
        ),
    };

    var lifecycle_speculative_active = false;
    if (vtable.lifecycle) |lc| {
        if (lc.configureKvQuant) |cfg_kv| {
            cfg_kv(vtable.ptr, config.kv_quant.bits(), config.kv_quant.groupSize(), effective_max_seq);
        }
        if (lc.configureSpeculative) |cfg_spec| {
            lifecycle_speculative_active = cfg_spec(vtable.ptr, config.speculative_mtp, effective_max_seq, io);
        }
        if (lc.configurePrefixCache) |cfg_pc| {
            if (config.prefix_cache_mb != null or config.prefix_cache_entries != null) {
                cfg_pc(vtable.ptr, config.prefix_cache_mb, config.prefix_cache_entries);
            } else if (runtime_config.envUsize("DMLX_PREFIX_CACHE_MB") == null) {
                const sys_ram = memory_mod.getSystemMemoryBytes();
                const wired_cap = runtime_config.wiredLimit().bytes orelse 0;
                const base_fp = memory_mod.getProcessFootprintBytes();
                const full_mb = runtime_config.prefixCacheByteBudgetForRam(sys_ram) / (1024 * 1024);
                const auto_mb = runtime_config.autoPrefixCacheMbForHeadroom(sys_ram, wired_cap, base_fp);
                if (auto_mb < full_mb) {
                    cfg_pc(vtable.ptr, auto_mb, null);
                    std.log.info("[prefix_cache] auto L1 RAM budget={d} MiB (headroom={d} MiB under wired_cap={d} MiB)", .{
                        auto_mb,
                        (wired_cap -| base_fp) / (1024 * 1024),
                        wired_cap / (1024 * 1024),
                    });
                }
            }
        }
    }

    std.log.info("Model loaded: {s} ({d} layers, {d} kv_heads, {d} head_dim, max_seq={d})", .{
        arch_name, mc.num_layers, mc.num_kv_heads, mc.head_dim, effective_max_seq,
    });

    var stop_tokens: []const u32 = &.{};
    if (vtable.lifecycle) |lc| {
        const declared = lc.effectiveStopTokens();
        if (declared.len > 0) {
            stop_tokens = try allocator.dupe(u32, declared);
        }
    }
    if (stop_tokens.len == 0) {
        if (gguf_eos_id) |eos| {
            stop_tokens = try allocator.dupe(u32, &.{eos});
        } else {
            stop_tokens = try parseEosTokenIds(allocator, config_content);
        }
    }

    const raw_cfg_max_pos: usize = if (gguf_max_pos > 0) gguf_max_pos else parseMaxPositionEmbeddings(allocator, config_content);
    const advertised_max_len: usize = if (raw_cfg_max_pos > 0) @min(raw_cfg_max_pos, effective_max_seq) else effective_max_seq;

    var server_state = ServerState{
        .allocator = allocator,
        .io = io,
        .vtable = vtable,
        .tokenizer_strategy = undefined,
        .tokenizer_backend = tokenizer_backend,
        .model_name = model_name,
        .start_time_unix = start_time_unix,
        .max_model_len = advertised_max_len,
        .chat_template = chat_template,
        .speculative_mtp = if (lifecycle_speculative_active) config.speculative_mtp else null,
        .speculative_active = lifecycle_speculative_active,
        .spec_max_batch = config.spec_max_batch,
        .stop_tokens = stop_tokens,
        .response_store = response_store_mod.ResponseStore.init(allocator),
        .request_queue = undefined,
        .embed_queue = undefined,
        .engine_running = std.atomic.Value(bool).init(false),
        .active_requests = std.atomic.Value(u32).init(0),
        .next_request_id = std.atomic.Value(u64).init(0),
        .system_pressure = std.atomic.Value(u8).init(0),
    };
    server_state.tokenizer_strategy = server_state.tokenizer_backend.asStrategy();
    if (server_state.vtable.realtime) |rt| {
        if (rt.preloadMultimodal) |preload| {
            if (!runtime_config.omniLazyLoadEnabled()) {
                preload(server_state.vtable.ptr);
            }
        }
    }
    server_state.warmupNativeDecode();
    return server_state;
}

// ------------------------------------------------------------------
// HTTP request handling
// ------------------------------------------------------------------
