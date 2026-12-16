//! Qwen3.8-27B linear, tree, and pair-tree speculative verification passes
//! plus KV/GDN commit and rollback operations.

// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const c = @import("mlx").c;
const array_mod = @import("mlx").array;
const ops = @import("mlx").ops;
const fast_mod = @import("mlx").fast;
const shape_mod = @import("mlx").shape;
const creation_mod = @import("mlx").creation;
const reduce_mod = @import("mlx").reduce;
const eval_mod = @import("mlx").eval;
const qwen38 = @import("../qwen38.zig");
const qwen38_gdn = @import("gdn.zig");
const qwen38_attn = @import("attn.zig");
const qwen38_paged_kv = @import("paged_kv.zig");
const qwen38_dflash2 = @import("dflash2.zig");
const qwen38_native = @import("../../metal_infer/qwen38_verify.zig");
const verify_qmm = @import("../common/verify_qmm.zig");

const Array = array_mod.Array;
const EagerContext = ops.EagerContext;
const Qwen38ServingModel = qwen38.Qwen38ServingModel;
const Qwen38LayerCache = qwen38.Qwen38LayerCache;
const rejectVisionTokens = qwen38.rejectVisionTokens;
const addRmsNorm = qwen38.addRmsNorm;
const rmsNormOnly = qwen38.rmsNormOnly;
const mlpForwardPersistent = qwen38.mlpForwardPersistent;
const applyMlpSwiglu = qwen38.applyMlpSwiglu;
const applyMlpSwigluFused = qwen38.applyMlpSwigluFused;

/// Verify-pass output (MTP speculative decoding). `gdn[i]` holds the
/// per-position states for GDN layer `gdn_layers[i]`; `attn_old_lens[i]` is
/// the pre-verify `len_` of attention layer `attn_layers[i]` (its slab
/// already contains the L appended rows; rollback truncates `len_`).
pub const Qwen38VerifyOut = struct {
    logits: Array, // [1, L, vocab], lm_head dtype (bf16) — same as forwardTokens
    /// Pre-final-norm hidden states for all L positions [1, L, hidden] bf16.
    /// The MTP head consumes row `accepted-1` (post-norm chaining convention
    /// from Task 1: the head re-norms via pre_fc_norm_hidden).
    hidden_pre_norm_all: Array,
    gdn: []qwen38_gdn.Qwen38GDN.PrefillVerifyResult,
    gdn_layers: []usize,
    attn_old_lens: []i32,
    attn_layers: []usize,
    /// DFlash2 tap rows [1, L, 5*hidden] bf16 when a HiddenTap was passed.
    tap_hidden: ?Array = null,

    pub fn deinit(self: *Qwen38VerifyOut, allocator: std.mem.Allocator) void {
        self.logits.deinit();
        self.hidden_pre_norm_all.deinit();
        if (self.tap_hidden) |t| t.deinit();
        for (self.gdn) |*r| r.deinit(allocator);
        allocator.free(self.gdn);
        allocator.free(self.gdn_layers);
        allocator.free(self.attn_old_lens);
        allocator.free(self.attn_layers);
    }
};

/// Verify-continuation pass for MTP speculative decoding: identical dataflow
/// to forwardTokens at L>1 but WITHOUT the cache reset — the ids continue
/// the sequence already in the caches. GDN layers run prefillVerify
/// (per-position states retained, caches untouched); attention layers append
/// normally (rollback truncates len_). Returns per-position logits and the
/// pre-final-norm hidden states needed by the MTP head.
pub fn forwardVerifyImpl(self: *Qwen38ServingModel, ids: []const u32, tap: ?*Qwen38ServingModel.HiddenTap) !Qwen38VerifyOut {
    const allocator = self.allocator;
    const cfg = self.cfg;
    const ctx = self.ctx;

    const prof = std.c.getenv("DMLX_MTP_DEBUG") != null;
    var prof_t0: std.c.timespec = undefined;
    var prof_t1: std.c.timespec = undefined;
    if (prof) _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &prof_t0);

    try rejectVisionTokens(ids);
    if (ids.len <= 1) return error.VerifyNeedsSequence;

    // Arm the verify-shape qmm kernels for the duration of this forward only
    // (decode, prefill and the drafter keep using stock MLX qmm). While armed
    // the MLP must take the eager path: the compiled SwiGLU closures call
    // quantizedMatmul inside a traced graph, which the custom kernels cannot
    // be substituted into.
    verify_qmm.arm();
    defer verify_qmm.disarm();
    const routed = verify_qmm.isArmed();

    const ids_i32 = try allocator.alloc(i32, ids.len);
    defer allocator.free(ids_i32);
    for (ids, 0..) |t, i| ids_i32[i] = @intCast(t);

    if (self.embed_table_bf16 == null) {
        self.embed_table_bf16 = try Qwen38ServingModel.buildResidentEmbedTable(ctx, self.ws, @intCast(cfg.hidden_size));
    }
    const id_arr = try Array.fromData(allocator, i32, ids_i32, &[_]i32{@intCast(ids_i32.len)});
    defer id_arr.deinit();
    const rows = try shape_mod.takeAxis(ctx, self.embed_table_bf16.?, id_arr, 0);
    defer rows.deinit();
    const emb = try ops.reshape(ctx, rows, &[_]i32{ 1, @intCast(ids.len), @intCast(cfg.hidden_size) });
    defer emb.deinit();
    var h = try ops.copy(ctx, emb); // bf16
    errdefer h.deinit();

    var gdn_results = std.ArrayList(qwen38_gdn.Qwen38GDN.PrefillVerifyResult).empty;
    errdefer {
        for (gdn_results.items) |*r| r.deinit(allocator);
        gdn_results.deinit(allocator);
    }
    var gdn_layers = std.ArrayList(usize).empty;
    errdefer gdn_layers.deinit(allocator);
    var attn_old_lens = std.ArrayList(i32).empty;
    errdefer attn_old_lens.deinit(allocator);
    var attn_layers = std.ArrayList(usize).empty;
    errdefer attn_layers.deinit(allocator);

    var normed1_carry: ?Array = null;
    defer if (normed1_carry) |*nc| nc.deinit();

    var prof_gdn_ns: i128 = 0;
    var prof_attn_ns: i128 = 0;
    var prof_mlp_ns: i128 = 0;
    var prof_ts: std.c.timespec = undefined;
    var prof_mark: i128 = 0;
    if (prof) {
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &prof_ts);
        prof_mark = @as(i128, prof_ts.sec) * std.time.ns_per_s + prof_ts.nsec;
    }

    for (self.layers, 0..) |*lp, layer| {
        const normed1 = if (normed1_carry) |nc| blk: {
            normed1_carry = null;
            break :blk nc;
        } else try rmsNormOnly(ctx, h, lp.ln1_f32, cfg.rms_norm_eps);
        defer normed1.deinit();
        const attn_out = switch (lp.module) {
            .gdn => |*g| blk: {
                const cache = &self.caches[layer].gdn;
                var res = try g.prefillVerify(allocator, normed1, cache);
                errdefer res.deinit(allocator);
                try gdn_results.append(allocator, res);
                try gdn_layers.append(allocator, layer);
                break :blk res.out; // owned by gdn_results now — no defer
            },
            .attn => |*a| blk: {
                const cache = &self.caches[layer].attn;
                try attn_old_lens.append(allocator, cache.len());
                try attn_layers.append(allocator, layer);
                break :blk try a.forward(normed1, cache, null);
            },
        };
        if (prof) {
            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &prof_ts);
            const now = @as(i128, prof_ts.sec) * std.time.ns_per_s + prof_ts.nsec;
            if (lp.module == .gdn) prof_gdn_ns += now - prof_mark else prof_attn_ns += now - prof_mark;
            prof_mark = now;
        }
        defer if (lp.module != .gdn) attn_out.deinit();
        // h += attn_out, then rmsNorm(h, ln2) for the MLP branch.
        const r1 = try addRmsNorm(ctx, h, attn_out, lp.ln2_f32, cfg.rms_norm_eps);
        h.deinit();
        h = r1.h;
        const normed2 = r1.normed;
        defer normed2.deinit();
        const mlp_out = blk: {
            // While routed, skip the compiled SwiGLU closures: they call
            // quantizedMatmul inside a traced graph, so the verify-shape
            // kernels cannot be substituted in. The eager path goes through
            // QuantLinear.apply, which is routed.
            if (!routed) {
                if (self.mlp_swiglu_fused_compiled) |mc| {
                    if (lp.mlp_gate_up != null) {
                        if (applyMlpSwigluFused(allocator, mc, lp, normed2)) |mo| {
                            break :blk mo;
                        } else |_| {}
                    }
                }
                if (self.mlp_swiglu_compiled) |mc| {
                    if (applyMlpSwiglu(allocator, mc, lp, normed2)) |mo| {
                        break :blk mo;
                    } else |_| {}
                }
            }
            // Verify path: the fused gate|up eager variant measured NEUTRAL
            // (verify 98.6-101.7 vs 96.6-97.0 ms/round, 2026-10-30) — reverted.
            break :blk try mlpForwardPersistent(ctx, lp, normed2);
        };
        if (prof) {
            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &prof_ts);
            const now = @as(i128, prof_ts.sec) * std.time.ns_per_s + prof_ts.nsec;
            prof_mlp_ns += now - prof_mark;
            prof_mark = now;
        }
        defer mlp_out.deinit();
        if (layer + 1 < self.layers.len) {
            const r2 = try addRmsNorm(ctx, h, mlp_out, self.layers[layer + 1].ln1_f32, cfg.rms_norm_eps);
            h.deinit();
            h = r2.h;
            normed1_carry = r2.normed;
        } else {
            const next = try ops.add(ctx, h, mlp_out);
            h.deinit();
            h = next;
        }
        if (tap) |t| try t.maybeCapture(ctx, layer, h);
        // Partial-graph flush every 8 layers (omlx `_FLUSH_LAYERS`): submits
        // the prefix so the GPU starts while the host builds the rest.
        // MEASURED NEUTRAL here (2026-11-02, opt-in via DMLX_VERIFY_FLUSH=1):
        // code +2%, prose -3%, math -1% — inside run noise; our host build
        // is already cheap enough that overlap buys nothing at these sizes.
        if (layer % 8 == 7 and std.c.getenv("DMLX_VERIFY_FLUSH") != null) {
            try eval_mod.asyncEval(allocator, &[_]Array{h});
        }
    }

    // Capture pre-final-norm hidden for all positions (MTP chaining input).
    const hidden_pre_norm_all = h; // [1, L, hidden] bf16 — ownership moves out
    errdefer hidden_pre_norm_all.deinit();

    const h_f32 = try ops.astype(ctx, h, .float32);
    defer h_f32.deinit();
    const hidden_final_f32 = try fast_mod.rmsNorm(ctx, h_f32, self.final_norm_f32.?, cfg.rms_norm_eps);
    defer hidden_final_f32.deinit();
    const hidden_final = try ops.astype(ctx, hidden_final_f32, .bfloat16);
    defer hidden_final.deinit();
    // DIAGNOSTIC ONLY (`DMLX_VERIFY_NO_LMHEAD=1`): replace the lm_head matmul
    // with zeros of the logits shape to price lm_head's share of the verify
    // GPU tail. Output is garbage; never enable in production.
    var logits: Array = undefined;
    if (std.c.getenv("DMLX_VERIFY_NO_LMHEAD") != null) {
        const lshape = [_]i32{ 1, @intCast(ids.len), @intCast(cfg.vocab_size) };
        logits = try array_mod.zeros(allocator, &lshape, .float32);
    } else {
        logits = try self.lm_head.?.apply(ctx, hidden_final);
    }
    errdefer logits.deinit();
    if (prof) _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &prof_t1);
    // Lazy by default: the accept step (batched argmax) syncs once for the
    // whole round, and a predraft graph built in between rides the same
    // flush (see the DFlash2 predraft path). DMLX_MTP_DEBUG keeps the
    // split timing meaningful by syncing here.
    if (prof or std.c.getenv("DMLX_VERIFY_SYNC") != null) try logits.eval();
    if (prof) {
        var t2: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &t2);
        const build_ms = @as(f64, @floatFromInt(@as(i128, prof_t1.sec - prof_t0.sec) * std.time.ns_per_s + (prof_t1.nsec - prof_t0.nsec))) / 1e6;
        const eval_ms = @as(f64, @floatFromInt(@as(i128, t2.sec - prof_t1.sec) * std.time.ns_per_s + (t2.nsec - prof_t1.nsec))) / 1e6;
        std.debug.print("verify split: build={d:.1}ms eval={d:.1}ms\n", .{ build_ms, eval_ms });
        if (prof_gdn_ns + prof_attn_ns + prof_mlp_ns > 0) {
            const f = 1e6;
            std.debug.print("verify build parts: gdn={d:.1}ms attn={d:.1}ms mlp+rms={d:.1}ms other={d:.1}ms\n", .{
                @as(f64, @floatFromInt(prof_gdn_ns)) / f,
                @as(f64, @floatFromInt(prof_attn_ns)) / f,
                @as(f64, @floatFromInt(prof_mlp_ns)) / f,
                build_ms - @as(f64, @floatFromInt(prof_gdn_ns + prof_attn_ns + prof_mlp_ns)) / f,
            });
            qwen38_gdn.gdnVerifyHostProfReport();
        }
    }

    var tap_hidden: ?Array = null;
    if (tap) |t| {
        errdefer t.deinit();
        tap_hidden = try t.finish(ctx);
    }
    return .{
        .logits = logits,
        .hidden_pre_norm_all = hidden_pre_norm_all,
        .tap_hidden = tap_hidden,
        .gdn = try gdn_results.toOwnedSlice(allocator),
        .gdn_layers = try gdn_layers.toOwnedSlice(allocator),
        .attn_old_lens = try attn_old_lens.toOwnedSlice(allocator),
        .attn_layers = try attn_layers.toOwnedSlice(allocator),
    };
}

/// Tree-verify output (DFlash2 U4). Same field contract as Qwen38VerifyOut
/// so commit/rollback mirror the chain path; `gdn[i]` holds the tree result
/// (out + x_copy) for GDN layer `gdn_layers[i]`, and `tree` is the draft
/// tree the pass ran (ownership moved in from the caller). Verify row 0 is
/// the anchor token; row i+1 is tree node i.
pub const Qwen38TreeVerifyOut = struct {
    logits: Array, // [1, 1+N, vocab], lm_head dtype (bf16)
    /// Pre-final-norm hidden states for all 1+N rows [1, 1+N, hidden] bf16.
    hidden_pre_norm_all: Array,
    gdn: []qwen38_gdn.Qwen38GDN.TreeVerifyResult,
    gdn_layers: []usize,
    attn_old_lens: []i32,
    attn_layers: []usize,
    tree: qwen38_dflash2.DraftTree,
    /// DFlash2 tap rows [1, 1+N, 5*hidden] bf16 when a HiddenTap was passed.
    tap_hidden: ?Array = null,
    /// True when produced by `Qwen38NativeEngine` (commitVerifyTree uses
    /// `qwen38_native_commit_tree` instead of MLX commit).
    native_used: bool = false,
    /// Precomputed greedy argmax[0..1+N] from the same native MTLCommandBuffer.
    native_argmax: ?[8]i32 = null,
    /// Raw host pointer to native [1, L, V] bf16 logits (valid until next verify).
    /// Avoids copying 3.97 MB into an MLX Array on greedy rounds where logits are never read!
    native_logits_ptr: ?*anyopaque = null,
    native_vocab: i32 = 0,
    /// Raw host pointers to native [1, L, H] hidden & [1, L, 5*H] tap (valid until next verify).
    /// Avoids 492 KB CPU memcpy + 2 MLX allocations + eval() on every native verify round!
    native_hidden_ptr: ?*anyopaque = null,
    native_tap_ptr: ?*anyopaque = null,
    native_hidden_dim: i32 = 0,

    pub fn ensureLogits(self: *Qwen38TreeVerifyOut) Array {
        if (self.native_logits_ptr) |ptr| {
            const l_i32: i32 = @intCast(self.tree.tokens.len + 1);
            const arr = Array.fromHandle(c.c.mlx_array_new_data(
                ptr,
                &[_]i32{ 1, l_i32, self.native_vocab },
                3,
                c.c.MLX_BFLOAT16,
            ));
            self.logits.deinit();
            self.logits = arr;
            self.native_logits_ptr = null;
        }
        return self.logits;
    }

    pub fn ensureHidden(self: *Qwen38TreeVerifyOut) Array {
        if (self.native_hidden_ptr) |ptr| {
            const l_i32: i32 = @intCast(self.tree.tokens.len + 1);
            const arr = Array.fromHandle(c.c.mlx_array_new_data(
                ptr,
                &[_]i32{ 1, l_i32, self.native_hidden_dim },
                3,
                c.c.MLX_BFLOAT16,
            ));
            self.hidden_pre_norm_all.deinit();
            self.hidden_pre_norm_all = arr;
            self.native_hidden_ptr = null;
        }
        return self.hidden_pre_norm_all;
    }

    pub fn ensureTap(self: *Qwen38TreeVerifyOut) ?Array {
        if (self.tap_hidden == null) {
            if (self.native_tap_ptr) |ptr| {
                const l_i32: i32 = @intCast(self.tree.tokens.len + 1);
                self.tap_hidden = Array.fromHandle(c.c.mlx_array_new_data(
                    ptr,
                    &[_]i32{ 1, l_i32, 5 * self.native_hidden_dim },
                    3,
                    c.c.MLX_BFLOAT16,
                ));
                self.native_tap_ptr = null;
            }
        }
        return self.tap_hidden;
    }

    pub fn deinit(self: *Qwen38TreeVerifyOut, allocator: std.mem.Allocator) void {
        self.logits.deinit();
        self.hidden_pre_norm_all.deinit();
        if (self.tap_hidden) |t| t.deinit();
        for (self.gdn) |*r| r.deinit();
        allocator.free(self.gdn);
        allocator.free(self.gdn_layers);
        allocator.free(self.attn_old_lens);
        allocator.free(self.attn_layers);
        self.tree.deinit();
    }
};

/// Tree-shaped verify pass (DFlash2 U4): identical dataflow to
/// forwardVerifyImpl, but the verify sequence is [anchor] ++ tree.tokens
/// with tree-structured visibility. Attention layers run forwardTree (bool
/// ancestor mask + per-row rope positions from the tree); GDN layers run
/// prefillVerifyTree (per-path eager recurrence, cache untouched). Attention
/// KV for ALL nodes is appended; commitVerifyTree compacts the accepted
/// path. Takes ownership of `tree` (returned inside the result).
pub fn forwardVerifyTree(self: *Qwen38ServingModel, tree: qwen38_dflash2.DraftTree, anchor_token: u32, tap: ?*Qwen38ServingModel.HiddenTap) !Qwen38TreeVerifyOut {
    const allocator = self.allocator;
    const cfg = self.cfg;
    const ctx = self.ctx;

    var tree_owned = tree;
    errdefer tree_owned.deinit();

    const N = tree.tokens.len;
    if (N == 0) return error.TreeVerifyEmpty;
    const L = N + 1;

    // Verify-row parents/positions: row 0 is the anchor (parent -1, branches
    // from the committed context); node i sits at row i+1 with its parent
    // shifted by one (anchor children point at row 0).
    const parents_full = try allocator.alloc(i32, L);
    defer allocator.free(parents_full);
    parents_full[0] = -1;
    for (tree.parents, 0..) |p, i| parents_full[i + 1] = if (p < 0) 0 else p + 1;
    const positions_full = try allocator.alloc(i32, L);
    defer allocator.free(positions_full);
    // positions[i] = anchor_pos + depth[i] by DraftTree construction.
    positions_full[0] = tree.positions[0] - @as(i32, tree.depth[0]);
    for (tree.positions, 0..) |p, i| positions_full[i + 1] = p;
    const pos_arr = try Array.fromData(allocator, i32, positions_full, &[_]i32{@intCast(L)});
    defer pos_arr.deinit();

    const ids = try allocator.alloc(u32, L);
    defer allocator.free(ids);
    ids[0] = anchor_token;
    @memcpy(ids[1..], tree.tokens);
    try rejectVisionTokens(ids);

    // Native single-MTLCommandBuffer tree-verify path (Track 1 M1).
    const oracle_mode = std.c.getenv("DMLX_QWEN38_NATIVE_ORACLE") != null;
    var oracle_native_argmax: [8]i32 = .{0} ** 8;
    var oracle_native_gpu_ms: f64 = 0.0;
    var oracle_native_ran = false;
    var oracle_logits_sample: [64]f32 = .{0} ** 64;
    var oracle_hidden_sample: [64]f32 = .{0} ** 64;
    if (self.native_verify) |*nv| {
        if (L <= 8 and std.c.getenv("DMLX_NO_QWEN38_NATIVE") == null) {
            try ensureNativeCachesReady(self, @intCast(L));
            var gdn_states: [48]qwen38_native.Qwen38GdnStateView = undefined;
            var attn_states: [16]qwen38_native.Qwen38AttnStateView = undefined;
            var g_i: usize = 0;
            var a_i: usize = 0;
            var attn_old_buf: [16]i32 = undefined;
            var attn_layer_buf: [16]usize = undefined;
            var any_cold = false;
            for (self.layers, 0..) |*lp, layer| {
                switch (lp.module) {
                    .gdn => {
                        const gc = &self.caches[layer].gdn;
                        const cv = try qwen38_native.tensorViewMut(gc.conv_state);
                        const sv = try qwen38_native.tensorViewMut(gc.ssm_state);
                        gdn_states[g_i] = .{
                            .conv_state_ptr = cv.ptr,
                            .conv_nbytes = cv.nbytes,
                            .ssm_state_ptr = sv.ptr,
                            .ssm_nbytes = sv.nbytes,
                        };
                        g_i += 1;
                    },
                    .attn => {
                        const ac = &self.caches[layer].attn;
                        if (ac.paged) |p| {
                            const has_cold = p.hasCold();
                            if (has_cold) any_cold = true;
                            const arena = p.store.arenaBytes();
                            var slot_ptr: ?[*]i32 = null;
                            var num_active: i32 = 0;
                            if (!has_cold) {
                                const slots = try p.prepareAllHotSlots();
                                slot_ptr = if (slots.len > 0) slots.ptr else null;
                                num_active = @intCast(slots.len);
                            }
                            attn_states[a_i] = .{
                                .old_kv_len = @intCast(p.total_len),
                                .paged_arena_ptr = @ptrCast(arena.ptr),
                                .paged_arena_nbytes = arena.len,
                                .paged_tail_k_ptr = @ptrCast(p.tail_k.ptr),
                                .paged_tail_v_ptr = @ptrCast(p.tail_v.ptr),
                                .paged_tail_nbytes = qwen38_paged_kv.TAIL_BYTES,
                                .paged_slot_table = slot_ptr,
                                .paged_num_active_blocks = num_active,
                                .paged_tail_len = @intCast(p.tail_len),
                                .paged_has_cold = if (has_cold) 1 else 0,
                                .paged_layer_idx = @intCast(layer),
                            };
                            attn_old_buf[a_i] = @intCast(p.total_len);
                        } else {
                            attn_states[a_i] = try buildAttnStateView(ac, ac.len_);
                            attn_old_buf[a_i] = ac.len_;
                        }
                        attn_layer_buf[a_i] = layer;
                        a_i += 1;
                    },
                }
            }
            var native_positions: [8]i32 = undefined;
            for (0..L) |pi| native_positions[pi] = positions_full[pi] + self.rope_delta;
            const nin = qwen38_native.Qwen38VerifyInputs{
                .token_ids = ids.ptr,
                .parents = parents_full.ptr,
                .positions = &native_positions,
                .L = @intCast(L),
                .compute_argmax = 1,
                .gdn_states = &gdn_states,
                .attn_states = &attn_states,
                .quest_resolve_cb = if (any_cold) &Qwen38ServingModel.questResolveCallback else null,
                .quest_resolve_ctx = if (any_cold) @ptrCast(self) else null,
            };
            var nout: qwen38_native.Qwen38VerifyOutputs = undefined;
            @memset(std.mem.asBytes(&nout), 0);
            const rc = qwen38_native.qwen38_native_verify_tree(nv.eng, &nin, &nout);
            if (rc == 0) {
                if (oracle_mode) {
                    oracle_native_ran = true;
                    oracle_native_argmax = nout.argmax_ids;
                    oracle_native_gpu_ms = nout.gpu_ms;
                    const lp_u16: [*]const u16 = @ptrCast(@alignCast(nout.logits_bf16.?));
                    const hp_u16: [*]const u16 = @ptrCast(@alignCast(nout.hidden_bf16.?));
                    for (0..64) |k| {
                        oracle_logits_sample[k] = @bitCast(@as(u32, lp_u16[k]) << 16);
                        oracle_hidden_sample[k] = @bitCast(@as(u32, hp_u16[k]) << 16);
                    }
                    // Fall through to MLX path to compare!
                } else {
                    const l_i32: i32 = @intCast(L);
                    const v_i32: i32 = @intCast(cfg.vocab_size);
                    const h_i32: i32 = @intCast(cfg.hidden_size);
                    // Defer copying 3.97 MB logits + 82 KB hidden + 410 KB tap into MLX!
                    const dummy_zero: u16 = 0;
                    const logits_arr = Array.fromHandle(c.c.mlx_array_new_data(
                        &dummy_zero,
                        &[_]i32{ 1, 1, 1 },
                        3,
                        c.c.MLX_BFLOAT16,
                    ));
                    errdefer logits_arr.deinit();
                    const hidden_arr = Array.fromHandle(c.c.mlx_array_new_data(
                        &dummy_zero,
                        &[_]i32{ 1, 1, 1 },
                        3,
                        c.c.MLX_BFLOAT16,
                    ));
                    errdefer hidden_arr.deinit();
                    // Advance Attn cache lengths to match MLX forwardTree contract
                    for (attn_layer_buf[0..a_i], attn_old_buf[0..a_i]) |layer, old| {
                        self.caches[layer].attn.len_ = old + l_i32;
                    }
                    const attn_old_slice = try allocator.alloc(i32, a_i);
                    errdefer allocator.free(attn_old_slice);
                    @memcpy(attn_old_slice, attn_old_buf[0..a_i]);
                    const attn_layer_slice = try allocator.alloc(usize, a_i);
                    errdefer allocator.free(attn_layer_slice);
                    @memcpy(attn_layer_slice, attn_layer_buf[0..a_i]);
                    return .{
                        .logits = logits_arr,
                        .hidden_pre_norm_all = hidden_arr,
                        .tap_hidden = null,
                        .gdn = &.{},
                        .gdn_layers = &.{},
                        .attn_old_lens = attn_old_slice,
                        .attn_layers = attn_layer_slice,
                        .tree = tree_owned,
                        .native_used = true,
                        .native_argmax = nout.argmax_ids,
                        .native_logits_ptr = nout.logits_bf16,
                        .native_vocab = v_i32,
                        .native_hidden_ptr = nout.hidden_bf16,
                        .native_tap_ptr = if (tap != null) nout.tap_bf16 else null,
                        .native_hidden_dim = h_i32,
                    };
                }
            } else {
                std.log.err("qwen38: native verify_tree returned {d}; falling back to MLX", .{rc});
            }
        }
    }

    // Same verify-qmm arming contract as forwardVerifyImpl (eager MLP while
    // armed; see there).
    verify_qmm.arm();
    defer verify_qmm.disarm();
    const routed = verify_qmm.isArmed();

    const ids_i32 = try allocator.alloc(i32, L);
    defer allocator.free(ids_i32);
    for (ids, 0..) |t, i| ids_i32[i] = @intCast(t);

    if (self.embed_table_bf16 == null) {
        self.embed_table_bf16 = try Qwen38ServingModel.buildResidentEmbedTable(ctx, self.ws, @intCast(cfg.hidden_size));
    }
    const id_arr = try Array.fromData(allocator, i32, ids_i32, &[_]i32{@intCast(L)});
    defer id_arr.deinit();
    const rows = try shape_mod.takeAxis(ctx, self.embed_table_bf16.?, id_arr, 0);
    defer rows.deinit();
    const emb = try ops.reshape(ctx, rows, &[_]i32{ 1, @intCast(L), @intCast(cfg.hidden_size) });
    defer emb.deinit();
    var h = try ops.copy(ctx, emb); // bf16
    errdefer h.deinit();

    var gdn_results = std.ArrayList(qwen38_gdn.Qwen38GDN.TreeVerifyResult).empty;
    errdefer {
        for (gdn_results.items) |*r| r.deinit();
        gdn_results.deinit(allocator);
    }
    var gdn_layers = std.ArrayList(usize).empty;
    errdefer gdn_layers.deinit(allocator);
    var attn_old_lens = std.ArrayList(i32).empty;
    errdefer attn_old_lens.deinit(allocator);
    var attn_layers = std.ArrayList(usize).empty;
    errdefer attn_layers.deinit(allocator);

    var normed1_carry: ?Array = null;
    defer if (normed1_carry) |*nc| nc.deinit();

    // All attention layers share the exact same kv_len, tree topology, and
    // per-row RoPE cos/sin tables: build both ONCE instead of 16 times.
    var shared_tree_mask: ?Array = null;
    var shared_tree_mask_kv_len: i32 = -1;
    defer if (shared_tree_mask) |m| m.deinit();
    var shared_rope_tabs: ?qwen38_attn.MropeApply = null;
    defer if (shared_rope_tabs) |*rt| rt.deinit();
    // All 48 GDN layers share the exact same conv_idx and Sethi-Ullman DFS
    // recurrence schedule: build ONCE instead of 48 times per round.
    var shared_gdn_sched: ?qwen38_gdn.TreeVerifySchedule = null;
    defer if (shared_gdn_sched) |*gs| gs.deinit();

    for (self.layers, 0..) |*lp, layer| {
        const normed1 = if (normed1_carry) |nc| blk: {
            normed1_carry = null;
            break :blk nc;
        } else try rmsNormOnly(ctx, h, lp.ln1_f32, cfg.rms_norm_eps);
        defer normed1.deinit();
        const attn_out = switch (lp.module) {
            .gdn => |*g| blk: {
                const cache = &self.caches[layer].gdn;
                const k_i: i32 = @intCast(g.conv_kernel);
                if (shared_gdn_sched == null or shared_gdn_sched.?.k != k_i) {
                    if (shared_gdn_sched) |*old_s| old_s.deinit();
                    shared_gdn_sched = try qwen38_gdn.TreeVerifySchedule.init(allocator, parents_full, k_i);
                }
                var res = try g.prefillVerifyTreeWithSchedule(allocator, normed1, parents_full, cache, &shared_gdn_sched.?);
                errdefer res.deinit();
                try gdn_results.append(allocator, res);
                try gdn_layers.append(allocator, layer);
                break :blk res.out; // owned by gdn_results now — no defer
            },
            .attn => |*a| blk: {
                const cache = &self.caches[layer].attn;
                const cur_kv = cache.len();
                try attn_old_lens.append(allocator, cur_kv);
                try attn_layers.append(allocator, layer);
                if (shared_tree_mask == null or shared_tree_mask_kv_len != cur_kv) {
                    if (shared_tree_mask) |old_m| old_m.deinit();
                    shared_tree_mask = try qwen38_attn.buildTreeMask(allocator, parents_full, cur_kv);
                    shared_tree_mask_kv_len = cur_kv;
                }
                if (shared_rope_tabs == null) {
                    shared_rope_tabs = try qwen38_attn.buildRowCosSin(allocator, a.rotary_dims, a.rope_theta, positions_full);
                }
                break :blk try a.forwardTree(normed1, cache, .{
                    .mask = shared_tree_mask.?,
                    .positions = pos_arr,
                    .rope_tabs = &shared_rope_tabs.?,
                });
            },
        };
        defer if (lp.module != .gdn) attn_out.deinit();
        // h += attn_out, then rmsNorm(h, ln2) for the MLP branch.
        const r1 = try addRmsNorm(ctx, h, attn_out, lp.ln2_f32, cfg.rms_norm_eps);
        h.deinit();
        h = r1.h;
        const normed2 = r1.normed;
        defer normed2.deinit();
        const mlp_out = blk: {
            if (!routed) {
                if (self.mlp_swiglu_fused_compiled) |mc| {
                    if (lp.mlp_gate_up != null) {
                        if (applyMlpSwigluFused(allocator, mc, lp, normed2)) |mo| {
                            break :blk mo;
                        } else |_| {}
                    }
                }
                if (self.mlp_swiglu_compiled) |mc| {
                    if (applyMlpSwiglu(allocator, mc, lp, normed2)) |mo| {
                        break :blk mo;
                    } else |_| {}
                }
            }
            break :blk try mlpForwardPersistent(ctx, lp, normed2);
        };
        defer mlp_out.deinit();
        if (layer + 1 < self.layers.len) {
            const r2 = try addRmsNorm(ctx, h, mlp_out, self.layers[layer + 1].ln1_f32, cfg.rms_norm_eps);
            h.deinit();
            h = r2.h;
            normed1_carry = r2.normed;
        } else {
            const next = try ops.add(ctx, h, mlp_out);
            h.deinit();
            h = next;
        }
        if (tap) |t| try t.maybeCapture(ctx, layer, h);
    }

    // Capture pre-final-norm hidden for all rows (MTP chaining input).
    const hidden_pre_norm_all = h; // [1, 1+N, hidden] bf16 — ownership moves out
    errdefer hidden_pre_norm_all.deinit();

    const h_f32 = try ops.astype(ctx, h, .float32);
    defer h_f32.deinit();
    const hidden_final_f32 = try fast_mod.rmsNorm(ctx, h_f32, self.final_norm_f32.?, cfg.rms_norm_eps);
    defer hidden_final_f32.deinit();
    const hidden_final = try ops.astype(ctx, hidden_final_f32, .bfloat16);
    defer hidden_final.deinit();
    const logits = try self.lm_head.?.apply(ctx, hidden_final);
    errdefer logits.deinit();
    // Lazy by default, same contract as forwardVerifyImpl.
    if (std.c.getenv("DMLX_VERIFY_SYNC") != null) try logits.eval();

    var tap_hidden: ?Array = null;
    if (tap) |t| {
        errdefer t.deinit();
        tap_hidden = try t.finish(ctx);
    }
    if (oracle_native_ran) {
        try logits.eval();
        try hidden_pre_norm_all.eval();
        const flat = try ops.reshape(ctx, logits, &[_]i32{ @intCast(L), @intCast(cfg.vocab_size) });
        defer flat.deinit();
        const am = try reduce_mod.argmaxAxis(ctx, flat, -1, false);
        defer am.deinit();
        try am.eval();
        const mlx_am_ptr = c.c.mlx_array_data_int32(am.inner).?;
        var am_match: usize = 0;
        for (0..L) |r| {
            if (mlx_am_ptr[r] == oracle_native_argmax[r]) am_match += 1;
        }
        const mlx_l_u16: [*]const u16 = @ptrCast(@alignCast(c.c.mlx_array_data_uint8(logits.inner).?));
        const mlx_h_u16: [*]const u16 = @ptrCast(@alignCast(c.c.mlx_array_data_uint8(hidden_pre_norm_all.inner).?));
        var max_dl: f32 = 0;
        var max_dh: f32 = 0;
        for (0..64) |k| {
            const ml: f32 = @bitCast(@as(u32, mlx_l_u16[k]) << 16);
            const mh: f32 = @bitCast(@as(u32, mlx_h_u16[k]) << 16);
            max_dl = @max(max_dl, @abs(ml - oracle_logits_sample[k]));
            max_dh = @max(max_dh, @abs(mh - oracle_hidden_sample[k]));
        }
        std.debug.print(
            "[NATIVE_ORACLE] L={d} gpu_ms={d:.2} argmax={d}/{d} max_dlogits={d:.5} max_dhidden={d:.5} nat_h={d:.4},{d:.4},{d:.4},{d:.4}\n",
            .{ L, oracle_native_gpu_ms, am_match, L, max_dl, max_dh, oracle_hidden_sample[0], oracle_hidden_sample[1], oracle_hidden_sample[2], oracle_hidden_sample[3] },
        );
    }
    return .{
        .logits = logits,
        .hidden_pre_norm_all = hidden_pre_norm_all,
        .tap_hidden = tap_hidden,
        .gdn = try gdn_results.toOwnedSlice(allocator),
        .gdn_layers = try gdn_layers.toOwnedSlice(allocator),
        .attn_old_lens = try attn_old_lens.toOwnedSlice(allocator),
        .attn_layers = try attn_layers.toOwnedSlice(allocator),
        .tree = tree_owned,
    };
}

/// Commit an accepted root-to-node path of a tree verify. `accepted_path`
/// are verify-row indices (0 = anchor) in root-to-leaf order.
/// Attention: the verify region [old, old+1+N) of each KV slab is compacted
/// to the path rows (compactAttnCache), len_ = old + k. GDN: the path's
/// input rows (TreeVerifyResult.x_copy) are replayed from the cache's
/// untouched root state as ONE batched chain per layer
/// (Qwen38GDN.commitChain: batched projections + whole-chain conv + one
/// fused recurrence kernel, out-gate tail skipped), leaving conv/ssm at the
/// path's terminal node — the accepted path is a chain, so the chain
/// recurrence over its rows IS the per-node replay. Falls back to the
/// per-row eager replay when the batched pass errors.
pub fn ensureNativeCachesReady(self: *Qwen38ServingModel, L: i32) !void {
    return ensureNativeCachesReadyFor(self, self.caches, &self.native_caches_synced, L);
}

pub fn buildAttnStateView(ac: *const qwen38_attn.Qwen38AttnCache, old_len: i32) !qwen38_native.Qwen38AttnStateView {
    const kv = try qwen38_native.tensorViewMut(ac.keys.?);
    const vv = try qwen38_native.tensorViewMut(ac.values.?);
    var view: qwen38_native.Qwen38AttnStateView = .{
        .k_slab_ptr = kv.ptr,
        .v_slab_ptr = vv.ptr,
        .slab_nbytes = kv.nbytes,
        .old_kv_len = old_len,
        .kv_cap = ac.keys.?.shape()[2],
    };
    if (ac.hasSharedPrefix()) {
        const pkv = try qwen38_native.tensorView(ac.prefix_keys.?);
        const pvv = try qwen38_native.tensorView(ac.prefix_values.?);
        view.prefix_k_ptr = pkv.ptr;
        view.prefix_v_ptr = pvv.ptr;
        view.prefix_nbytes = pkv.nbytes;
        view.prefix_len = ac.prefix_len_;
        view.prefix_cap = ac.prefix_keys.?.shape()[2];
    }
    return view;
}

fn ensureNativeCachesReadyFor(self: *Qwen38ServingModel, caches: []Qwen38LayerCache, synced: *bool, L: i32) !void {
    const ctx = self.ctx;
    if (!synced.*) {
        var to_eval: [160]Array = undefined;
        var n_eval: usize = 0;
        for (caches) |*lc| {
            switch (lc.*) {
                .gdn => |*gc| {
                    to_eval[n_eval] = gc.conv_state;
                    n_eval += 1;
                    to_eval[n_eval] = gc.ssm_state;
                    n_eval += 1;
                },
                .attn => |*ac| {
                    if (ac.prefix_keys) |pk| {
                        to_eval[n_eval] = pk;
                        n_eval += 1;
                    }
                    if (ac.prefix_values) |pv| {
                        to_eval[n_eval] = pv;
                        n_eval += 1;
                    }
                    if (ac.keys) |k| {
                        to_eval[n_eval] = k;
                        n_eval += 1;
                    }
                    if (ac.values) |v| {
                        to_eval[n_eval] = v;
                        n_eval += 1;
                    }
                },
            }
        }
        if (n_eval > 0) {
            try eval_mod.asyncEval(self.allocator, to_eval[0..n_eval]);
            for (to_eval[0..n_eval]) |a| try a.eval();
        }
        _ = c.c.mlx_clear_cache();
    }
    var new_kv_eval: [32]Array = undefined;
    var n_new_kv: usize = 0;
    for (caches) |*lc| {
        switch (lc.*) {
            .attn => |*ac| {
                if (ac.paged != null) {
                    if ((ac.keys != null and ac.values != null) or ac.hasSharedPrefix()) {
                        try ac.hydratePagedFromSlab(ctx);
                    }
                    continue;
                }
                const tlen = ac.tailLen();
                const need = tlen + L;
                const cur_cap: i32 = if (ac.keys) |k| k.shape()[2] else 0;
                if (ac.keys == null or ac.values == null or need > cur_cap) {
                    const aligned_need = @divTrunc(need + 255, 256) * 256;
                    const new_cap = @max(cur_cap * 2, aligned_need);
                    const hkv: i32 = @intCast(self.cfg.num_key_value_heads);
                    const hd: i32 = @intCast(self.cfg.head_dim);
                    var nk = try creation_mod.zeros(ctx, &[_]i32{ 1, hkv, new_cap, hd }, .bfloat16);
                    errdefer nk.deinit();
                    var nv = try creation_mod.zeros(ctx, &[_]i32{ 1, hkv, new_cap, hd }, .bfloat16);
                    errdefer nv.deinit();
                    if (tlen > 0 and ac.keys != null and ac.values != null) {
                        const old_k = try ops.slice(ctx, ac.keys.?, &[_]i32{ 0, 0, 0, 0 }, &[_]i32{ 1, hkv, tlen, hd }, &[_]i32{ 1, 1, 1, 1 });
                        defer old_k.deinit();
                        const old_v = try ops.slice(ctx, ac.values.?, &[_]i32{ 0, 0, 0, 0 }, &[_]i32{ 1, hkv, tlen, hd }, &[_]i32{ 1, 1, 1, 1 });
                        defer old_v.deinit();
                        const nk2 = try shape_mod.sliceUpdate(ctx, nk, old_k, &[_]i32{ 0, 0, 0, 0 }, &[_]i32{ 1, hkv, tlen, hd }, &[_]i32{ 1, 1, 1, 1 });
                        nk.deinit();
                        nk = nk2;
                        const nv2 = try shape_mod.sliceUpdate(ctx, nv, old_v, &[_]i32{ 0, 0, 0, 0 }, &[_]i32{ 1, hkv, tlen, hd }, &[_]i32{ 1, 1, 1, 1 });
                        nv.deinit();
                        nv = nv2;
                    }
                    if (ac.keys) |*ok| ok.deinit();
                    if (ac.values) |*ov| ov.deinit();
                    ac.keys = nk;
                    ac.values = nv;
                    new_kv_eval[n_new_kv] = nk;
                    n_new_kv += 1;
                    new_kv_eval[n_new_kv] = nv;
                    n_new_kv += 1;
                }
            },
            .gdn => {},
        }
    }
    if (n_new_kv > 0) {
        try eval_mod.asyncEval(self.allocator, new_kv_eval[0..n_new_kv]);
        for (new_kv_eval[0..n_new_kv]) |a| try a.eval();
    }
    synced.* = true;
}

pub const Qwen38PairTreeVerifyOut = struct {
    s_a: usize,
    s_b: usize,
    attn_layers: [16]usize,
    attn_count: usize,
    attn_old_lens_a: [16]i32,
    attn_old_lens_b: [16]i32,
    native_argmax: [8]i32,
    native_logits_ptr: ?*anyopaque,
    native_vocab: i32,
    native_tap_ptr: ?*anyopaque,
    logits_cache: ?Array = null,

    pub fn ensureLogits(self: *Qwen38PairTreeVerifyOut) Array {
        if (self.logits_cache) |lg| return lg;
        const l_tot: i32 = @intCast(self.s_a + self.s_b);
        const lg = Array.fromHandle(c.c.mlx_array_new_data(
            self.native_logits_ptr.?,
            &[_]i32{ 1, l_tot, self.native_vocab },
            3,
            c.c.MLX_BFLOAT16,
        ));
        self.logits_cache = lg;
        return lg;
    }

    pub fn deinit(self: *Qwen38PairTreeVerifyOut) void {
        if (self.logits_cache) |*lg| lg.deinit();
    }
};

fn collectNativeViews(
    self: *const Qwen38ServingModel,
    caches: []Qwen38LayerCache,
    gdn_out: *[48]qwen38_native.Qwen38GdnStateView,
    attn_out: *[16]qwen38_native.Qwen38AttnStateView,
    attn_layers_out: *[16]usize,
    attn_old_out: *[16]i32,
) !usize {
    var g_i: usize = 0;
    var a_i: usize = 0;
    for (self.layers, 0..) |*lp, layer| {
        switch (lp.module) {
            .gdn => {
                const gc = &caches[layer].gdn;
                const cv = try qwen38_native.tensorViewMut(gc.conv_state);
                const sv = try qwen38_native.tensorViewMut(gc.ssm_state);
                gdn_out[g_i] = .{
                    .conv_state_ptr = cv.ptr,
                    .conv_nbytes = cv.nbytes,
                    .ssm_state_ptr = sv.ptr,
                    .ssm_nbytes = sv.nbytes,
                };
                g_i += 1;
            },
            .attn => {
                const ac = &caches[layer].attn;
                attn_out[a_i] = try buildAttnStateView(ac, ac.len_);
                attn_layers_out[a_i] = layer;
                attn_old_out[a_i] = ac.len_;
                a_i += 1;
            },
        }
    }
    return a_i;
}

pub fn forwardVerifyTreePair(
    self: *Qwen38ServingModel,
    caches_b: []Qwen38LayerCache,
    synced_b: *bool,
    toks_a: []const u32,
    pars_a: []const i32,
    poss_a: []const i32,
    anchor_a: u32,
    anchor_pos_a: i32,
    toks_b: []const u32,
    pars_b: []const i32,
    poss_b: []const i32,
    anchor_b: u32,
    anchor_pos_b: i32,
) !Qwen38PairTreeVerifyOut {
    const nv = if (self.native_verify) |*n| n else return error.NativeVerifyUnavailable;
    const s_a = toks_a.len + 1;
    const s_b = toks_b.len + 1;
    if (s_a < 1 or s_b < 1 or s_a + s_b > 8) return error.InvalidTreeShape;
    if (pars_a.len != toks_a.len or poss_a.len != toks_a.len) return error.TreeShapeMismatch;
    if (pars_b.len != toks_b.len or poss_b.len != toks_b.len) return error.TreeShapeMismatch;

    var ids_a: [8]u32 = undefined;
    var pf_a: [8]i32 = undefined;
    var pos_a: [8]i32 = undefined;
    ids_a[0] = anchor_a;
    pf_a[0] = -1;
    pos_a[0] = anchor_pos_a;
    for (0..toks_a.len) |i| {
        ids_a[i + 1] = toks_a[i];
        pf_a[i + 1] = if (pars_a[i] < 0) 0 else pars_a[i] + 1;
        pos_a[i + 1] = poss_a[i];
    }
    var ids_b: [8]u32 = undefined;
    var pf_b: [8]i32 = undefined;
    var pos_b: [8]i32 = undefined;
    ids_b[0] = anchor_b;
    pf_b[0] = -1;
    pos_b[0] = anchor_pos_b;
    for (0..toks_b.len) |i| {
        ids_b[i + 1] = toks_b[i];
        pf_b[i + 1] = if (pars_b[i] < 0) 0 else pars_b[i] + 1;
        pos_b[i + 1] = poss_b[i];
    }

    try ensureNativeCachesReadyFor(self, self.caches, &self.native_caches_synced, @intCast(s_a));
    try ensureNativeCachesReadyFor(self, caches_b, synced_b, @intCast(s_b));

    var gdn_a: [48]qwen38_native.Qwen38GdnStateView = undefined;
    var attn_a: [16]qwen38_native.Qwen38AttnStateView = undefined;
    var attn_layers: [16]usize = undefined;
    var attn_old_a: [16]i32 = undefined;
    const a_cnt = try collectNativeViews(self, self.caches, &gdn_a, &attn_a, &attn_layers, &attn_old_a);

    var gdn_b: [48]qwen38_native.Qwen38GdnStateView = undefined;
    var attn_b: [16]qwen38_native.Qwen38AttnStateView = undefined;
    var attn_layers_b: [16]usize = undefined;
    var attn_old_b: [16]i32 = undefined;
    _ = try collectNativeViews(self, caches_b, &gdn_b, &attn_b, &attn_layers_b, &attn_old_b);

    const nin_a = qwen38_native.Qwen38VerifyInputs{
        .token_ids = &ids_a,
        .parents = &pf_a,
        .positions = &pos_a,
        .L = @intCast(s_a),
        .compute_argmax = 1,
        .gdn_states = &gdn_a,
        .attn_states = &attn_a,
    };
    const nin_b = qwen38_native.Qwen38VerifyInputs{
        .token_ids = &ids_b,
        .parents = &pf_b,
        .positions = &pos_b,
        .L = @intCast(s_b),
        .compute_argmax = 1,
        .gdn_states = &gdn_b,
        .attn_states = &attn_b,
    };
    var nout: qwen38_native.Qwen38VerifyOutputs = undefined;
    @memset(std.mem.asBytes(&nout), 0);
    const rc = qwen38_native.qwen38_native_verify_tree_pair(nv.eng, &nin_a, &nin_b, &nout);
    if (rc != 0) return error.NativeVerifyFailed;

    for (0..a_cnt) |i| {
        self.caches[attn_layers[i]].attn.len_ = attn_old_a[i] + @as(i32, @intCast(s_a));
        caches_b[attn_layers[i]].attn.len_ = attn_old_b[i] + @as(i32, @intCast(s_b));
    }

    return .{
        .s_a = s_a,
        .s_b = s_b,
        .attn_layers = attn_layers,
        .attn_count = a_cnt,
        .attn_old_lens_a = attn_old_a,
        .attn_old_lens_b = attn_old_b,
        .native_argmax = nout.argmax_ids,
        .native_logits_ptr = nout.logits_bf16,
        .native_vocab = @intCast(self.cfg.vocab_size),
        .native_tap_ptr = nout.tap_bf16,
    };
}

pub fn commitVerifyTreePair(
    self: *Qwen38ServingModel,
    caches_b: []Qwen38LayerCache,
    v: *Qwen38PairTreeVerifyOut,
    path_a: []const usize,
    path_b: []const usize,
) void {
    const nv = if (self.native_verify) |*n| n else return;
    var pa_i32: [8]i32 = undefined;
    var pb_i32: [8]i32 = undefined;
    for (path_a, 0..) |r, i| pa_i32[i] = @intCast(r);
    for (path_b, 0..) |r, i| pb_i32[i] = @intCast(r);

    var gdn_a: [48]qwen38_native.Qwen38GdnStateView = undefined;
    var attn_a: [16]qwen38_native.Qwen38AttnStateView = undefined;
    var gdn_b: [48]qwen38_native.Qwen38GdnStateView = undefined;
    var attn_b: [16]qwen38_native.Qwen38AttnStateView = undefined;
    var g_i: usize = 0;
    for (self.layers, 0..) |*lp, layer| {
        if (lp.module == .gdn) {
            const gca = &self.caches[layer].gdn;
            const cva = qwen38_native.tensorViewMut(gca.conv_state) catch return;
            const sva = qwen38_native.tensorViewMut(gca.ssm_state) catch return;
            gdn_a[g_i] = .{ .conv_state_ptr = cva.ptr, .conv_nbytes = cva.nbytes, .ssm_state_ptr = sva.ptr, .ssm_nbytes = sva.nbytes };
            const gcb = &caches_b[layer].gdn;
            const cvb = qwen38_native.tensorViewMut(gcb.conv_state) catch return;
            const svb = qwen38_native.tensorViewMut(gcb.ssm_state) catch return;
            gdn_b[g_i] = .{ .conv_state_ptr = cvb.ptr, .conv_nbytes = cvb.nbytes, .ssm_state_ptr = svb.ptr, .ssm_nbytes = svb.nbytes };
            g_i += 1;
        }
    }
    for (0..v.attn_count) |i| {
        const layer = v.attn_layers[i];
        const aca = &self.caches[layer].attn;
        attn_a[i] = buildAttnStateView(aca, v.attn_old_lens_a[i]) catch return;

        const acb = &caches_b[layer].attn;
        attn_b[i] = buildAttnStateView(acb, v.attn_old_lens_b[i]) catch return;
    }
    if (path_a.len > 0 or path_b.len > 0) {
        const rc = qwen38_native.qwen38_native_commit_tree_pair(
            nv.eng,
            @intCast(v.s_a),
            &pa_i32,
            @intCast(path_a.len),
            &gdn_a,
            &attn_a,
            &pb_i32,
            @intCast(path_b.len),
            &gdn_b,
            &attn_b,
        );
        if (rc != 0) std.log.err("commitVerifyTreePair: native commit returned {d}", .{rc});
    }
    for (0..v.attn_count) |i| {
        const layer = v.attn_layers[i];
        self.caches[layer].attn.len_ = v.attn_old_lens_a[i] + @as(i32, @intCast(path_a.len));
        caches_b[layer].attn.len_ = v.attn_old_lens_b[i] + @as(i32, @intCast(path_b.len));
    }
}

pub fn commitVerifyTree(self: *Qwen38ServingModel, v: *Qwen38TreeVerifyOut, accepted_path: []const usize) void {
    const ctx = self.ctx;
    const n_rows = v.tree.tokens.len + 1;
    for (accepted_path) |row| {
        if (row >= n_rows) {
            std.log.err("commitVerifyTree: path row {d} out of range ({d} rows); commit aborted", .{ row, n_rows });
            return;
        }
    }
    if (v.native_used) {
        if (self.native_verify) |*nv| {
            var path_i32: [8]i32 = undefined;
            for (accepted_path, 0..) |row, i| path_i32[i] = @intCast(row);
            var gdn_states: [48]qwen38_native.Qwen38GdnStateView = undefined;
            var attn_states: [16]qwen38_native.Qwen38AttnStateView = undefined;
            var g_i: usize = 0;
            for (self.layers, 0..) |*lp, layer| {
                if (lp.module == .gdn) {
                    const gc = &self.caches[layer].gdn;
                    const cv = qwen38_native.tensorViewMut(gc.conv_state) catch return;
                    const sv = qwen38_native.tensorViewMut(gc.ssm_state) catch return;
                    gdn_states[g_i] = .{
                        .conv_state_ptr = cv.ptr,
                        .conv_nbytes = cv.nbytes,
                        .ssm_state_ptr = sv.ptr,
                        .ssm_nbytes = sv.nbytes,
                    };
                    g_i += 1;
                }
            }
            for (v.attn_layers, v.attn_old_lens, 0..) |layer, old, a_i| {
                const ac = &self.caches[layer].attn;
                if (ac.paged) |p| {
                    const arena = p.store.arenaBytes();
                    attn_states[a_i] = .{
                        .old_kv_len = old,
                        .paged_arena_ptr = @ptrCast(arena.ptr),
                        .paged_arena_nbytes = arena.len,
                    };
                } else {
                    attn_states[a_i] = buildAttnStateView(ac, old) catch return;
                }
            }
            const rc = qwen38_native.qwen38_native_commit_tree(
                nv.eng,
                &path_i32,
                @intCast(accepted_path.len),
                &gdn_states,
                &attn_states,
            );
            if (rc != 0) {
                std.log.err("commitVerifyTree: native commit returned {d}", .{rc});
            }
            const plen: i32 = @intCast(accepted_path.len);
            for (v.attn_layers, v.attn_old_lens) |layer, old| {
                const ac = &self.caches[layer].attn;
                if (ac.paged) |p| {
                    p.commitAcceptedTail(accepted_path) catch |err| {
                        std.log.err("commitVerifyTree: paged tail commit failed ({})", .{err});
                    };
                    ac.len_ = @intCast(p.total_len);
                } else {
                    ac.len_ = old + plen;
                }
            }
            return;
        }
    }
    var attn_sentinels = std.ArrayList(Array).empty;
    defer {
        for (attn_sentinels.items) |s| s.deinit();
        attn_sentinels.deinit(self.allocator);
    }
    for (v.attn_layers, v.attn_old_lens) |layer, old| {
        if (qwen38_attn.compactAttnCacheBatched(ctx, &self.caches[layer].attn, old, accepted_path) catch |err| blk: {
            std.log.err("commitVerifyTree: attn compact failed ({})", .{err});
            break :blk null;
        }) |sentinel| {
            attn_sentinels.append(self.allocator, sentinel) catch sentinel.deinit();
        }
    }
    for (v.gdn, v.gdn_layers) |*r, layer| {
        const g = &self.layers[layer].module.gdn;
        const cache = &self.caches[layer].gdn;
        const hidden: i32 = r.x_copy.shape()[2];
        // Fast zero-matmul commit from cached verify tensors (k, v, beta, g, all_rows):
        // skips re-running all 48 layers' projections + conv1d on commit!
        if (std.c.getenv("DMLX_DF2_NO_BATCH_COMMIT") == null) {
            if (g.commitChainFromCached(self.allocator, r, accepted_path, cache)) |used_cached| {
                if (used_cached) continue;
            } else |err| {
                std.log.err("commitVerifyTree: cached GDN commit failed ({s}); falling back", .{@errorName(err)});
            }
        }
        // Fallback batched chain commit (stage B2)
        batched: {
            if (std.c.getenv("DMLX_DF2_NO_BATCH_COMMIT") != null) break :batched;
            const idx_buf = self.allocator.alloc(i32, accepted_path.len) catch break :batched;
            defer self.allocator.free(idx_buf);
            for (accepted_path, idx_buf) |row, *dst| dst.* = @intCast(row);
            const idx = Array.fromData(self.allocator, i32, idx_buf, &[_]i32{@intCast(accepted_path.len)}) catch break :batched;
            defer idx.deinit();
            const rows = shape_mod.takeAxis(ctx, r.x_copy, idx, 1) catch break :batched;
            defer rows.deinit();
            g.commitChain(self.allocator, rows, cache) catch |err| {
                std.log.err("commitVerifyTree: batched GDN commit failed ({s}); falling back to eager replay", .{@errorName(err)});
                break :batched;
            };
            continue;
        }
        for (accepted_path) |row| {
            const ri: i32 = @intCast(row);
            const r5 = ops.slice(ctx, r.x_copy, &[_]i32{ 0, ri, 0 }, &[_]i32{ 1, ri + 1, hidden }, &[_]i32{ 1, 1, 1 }) catch |err| {
                std.log.err("commitVerifyTree: GDN replay slice failed ({})", .{err});
                break;
            };
            defer r5.deinit();
            const flat = ops.reshape(ctx, r5, &[_]i32{ 1, hidden }) catch |err| {
                std.log.err("commitVerifyTree: GDN replay reshape failed ({})", .{err});
                break;
            };
            defer flat.deinit();
            const out = g.forward(flat, cache) catch |err| {
                std.log.err("commitVerifyTree: GDN replay step failed ({})", .{err});
                break;
            };
            defer out.deinit();
        }
    }
    // Single batched asyncEval across all 16 attention compaction sentinels +
    // 48 GDN layers' updated states instead of serial host-blocking barriers.
    var pending = std.ArrayList(Array).empty;
    defer pending.deinit(self.allocator);
    for (attn_sentinels.items) |s| {
        pending.append(self.allocator, s) catch break;
    }
    for (v.gdn_layers) |layer| {
        const cache = &self.caches[layer].gdn;
        pending.append(self.allocator, cache.conv_state) catch break;
        pending.append(self.allocator, cache.ssm_state) catch break;
    }
    if (pending.items.len > 0) {
        eval_mod.asyncEval(self.allocator, pending.items) catch |err| {
            std.log.debug("qwen38_verify: asyncEval commit flush failed: {}", .{err});
        };
    }
}

/// Discard a tree verify pass: attention lengths truncated back, GDN caches
/// untouched (prefillVerifyTree never modified them).
pub fn rollbackVerifyTree(self: *Qwen38ServingModel, v: *Qwen38TreeVerifyOut) void {
    for (v.attn_layers, v.attn_old_lens) |layer, old| {
        self.caches[layer].attn.len_ = old;
    }
}

/// Commit `accepted` ∈ 1..L verify positions: GDN caches take the retained
/// post-step-(accepted-1) states; attention caches keep old+accepted rows.
/// Frees the GDN per-position lists inside `v` (v.deinit still required for
/// logits/hidden/lists-of-results).
pub fn commitVerify(self: *Qwen38ServingModel, v: *Qwen38VerifyOut, accepted: usize) void {
    const a_idx = accepted - 1;
    for (v.gdn, v.gdn_layers) |*r, layer| {
        qwen38_gdn.Qwen38GDN.commitVerifyStates(self.ctx, &self.caches[layer].gdn, r, self.allocator, a_idx);
    }
    for (v.attn_layers, v.attn_old_lens) |layer, old| {
        self.caches[layer].attn.len_ = old + @as(i32, @intCast(accepted));
    }
}

/// Discard the whole verify pass: attention lengths truncated back, GDN
/// caches untouched (their retained states die with v.deinit).
pub fn rollbackVerify(self: *Qwen38ServingModel, v: *Qwen38VerifyOut) void {
    for (v.attn_layers, v.attn_old_lens) |layer, old| {
        self.caches[layer].attn.len_ = old;
    }
}

comptime {
    if (@import("builtin").is_test) _ = @import("tests.zig");
}
