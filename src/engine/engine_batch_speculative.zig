// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const c = @import("mlx").c;
const generation_mod = @import("../generation.zig");
const sampling_mod = @import("../sampling.zig");
const engine_loop = @import("engine_loop.zig");
const engine_pair_batch = @import("engine_pair_batch.zig");
const request_state = @import("request_state.zig");
const completion_signal = @import("completion_signal.zig");
const runtime_config = @import("../runtime_config.zig");

const EngineLoop = engine_loop.EngineLoop;
const RequestState = request_state.RequestState;
const TokenFinishReason = completion_signal.TokenEvent.FinishReason;
const GenerateConfig = generation_mod.GenerateConfig;
const SamplerConfig = sampling_mod.SamplerConfig;
const StreamCallbackCtx = engine_loop.StreamCallbackCtx;
const MtpStreamer = engine_loop.MtpStreamer;
const MtpPairSlotA = engine_pair_batch.MtpPairSlotA;
const walkTreeDecision = engine_pair_batch.walkTreeDecision;
const ticksToNs = engine_loop.ticksToNs;
const maybeClearMlxPool = EngineLoop.maybeClearMlxPool;

const max_batch_slots: usize = 32;

const SecondarySlot = struct {
    req: *RequestState,
    gen_config: GenerateConfig,
    greedy: bool,
    tree_sample_seed: u64,
    stream_cb: ?StreamCallbackCtx = null,
    streamer: ?MtpStreamer = null,
    context: std.ArrayList(u32) = .empty,
    t_next: sampling_mod.SampleResult = .{ .token = 0, .logprob = 0.0 },
    total_generated: usize = 0,
    finish: TokenFinishReason = .length,
    stopped: bool = false,
    drafts_proposed: usize = 0,
    drafts_accepted: usize = 0,

    fn deinit(self: *SecondarySlot, allocator: std.mem.Allocator) void {
        self.context.deinit(allocator);
        if (self.stream_cb) |*sc| sc.deinit();
    }
};

pub fn computePerSlotNodes(max_total_rows: usize, active_count: usize, configured_nodes: usize) usize {
    if (active_count == 0) return 1;
    const row_budget = max_total_rows / active_count;
    const max_from_budget = if (row_budget > 1) row_budget - 1 else 1;
    return @max(@as(usize, 1), @min(configured_nodes, max_from_budget));
}

fn findFreeSecondarySlot(slots: []const ?SecondarySlot, max_slots: usize) ?usize {
    const limit = @min(max_slots, slots.len);
    for (1..limit) |s| {
        if (slots[s] == null) return s;
    }
    return null;
}

/// Compute the longest common prefix across `prompts` (leaving at least 1
/// suffix token on the shortest prompt so every slot still produces logits).
/// Returns 0 when fewer than 2 prompts are provided or LCP < `min_prefix`.
pub fn computeSharedPromptPrefix(prompts: []const []const u32, min_prefix: usize) usize {
    if (prompts.len < 2) return 0;
    var min_len: usize = prompts[0].len;
    for (prompts[1..]) |p| {
        if (p.len < min_len) min_len = p.len;
    }
    if (min_len <= min_prefix) return 0;
    const max_lcp = min_len - 1;
    var lcp: usize = 0;
    while (lcp < max_lcp) : (lcp += 1) {
        const tok = prompts[0][lcp];
        for (prompts[1..]) |p| {
            if (p[lcp] != tok) return if (lcp >= min_prefix) lcp else 0;
        }
    }
    return if (lcp >= min_prefix) lcp else 0;
}

fn admitBurstWithSharedPrefix(
    self: *EngineLoop,
    mtp: *const generation_mod.MtpOps,
    batch: *const generation_mod.MtpBatchOps,
    primary_id: u64,
    first_req: ?*RequestState,
    slots: *[max_batch_slots]?SecondarySlot,
    max_slots: usize,
    prof_admit_ns: *u64,
) usize {
    var pending: [max_batch_slots]*RequestState = undefined;
    var pending_slots: [max_batch_slots]usize = undefined;
    var pending_prompts: [max_batch_slots][]const u32 = undefined;
    var pending_cnt: usize = 0;

    // Collect free slot indices without mutating `slots` yet.
    var free_slots: [max_batch_slots]usize = undefined;
    var free_cnt: usize = 0;
    const limit = @min(max_slots, slots.len);
    for (1..limit) |s| {
        if (slots[s] == null) {
            free_slots[free_cnt] = s;
            free_cnt += 1;
        }
    }
    if (free_cnt == 0) return 0;

    if (first_req) |r0| {
        pending[0] = r0;
        pending_slots[0] = free_slots[0];
        pending_prompts[0] = r0.prompt_tokens;
        pending_cnt = 1;
    }
    while (pending_cnt < free_cnt) {
        if (!self.canAdmitConcurrentSlot()) {
            std.log.warn("[Engine] N-slot admission paused by unified memory guard (slot={d})", .{free_slots[pending_cnt]});
            break;
        }
        const next_req = self.tryPopPairCandidate() orelse break;
        pending[pending_cnt] = next_req;
        pending_slots[pending_cnt] = free_slots[pending_cnt];
        pending_prompts[pending_cnt] = next_req.prompt_tokens;
        pending_cnt += 1;
    }
    if (pending_cnt == 0) return 0;

    const t_adm0 = std.c.mach_absolute_time();
    if (pending_cnt >= 2) {
        if (batch.pinSharedPrefix) |pin_fn| {
            const lcp = computeSharedPromptPrefix(pending_prompts[0..pending_cnt], 64);
            if (lcp >= 64) {
                _ = pin_fn(self.model.ptr, pending_prompts[0][0..lcp]) catch |err| {
                    std.log.warn("[Engine] shared prefix pin skipped ({})", .{err});
                };
            }
        }
    }
    var admitted: usize = 0;
    for (0..pending_cnt) |i| {
        if (i > 0 and !self.canAdmitConcurrentSlotForTokens(pending[i].prompt_tokens.len)) {
            std.log.warn("[Engine] N-slot admission priced out by memory guard (slot={d}, prompt_toks={d})", .{
                pending_slots[i],
                pending[i].prompt_tokens.len,
            });
            // Re-queue un-admitted request at head of pending_serial so it is not dropped.
            self.pending_serial.insert(self.allocator, 0, pending[i]) catch {
                pending[i].completion.deliverError(self.io, "MTP batch: memory limit reached");
                pending[i].markEngineDone();
            };
            continue;
        }
        if (admitSecondarySlot(self, mtp, batch, pending_slots[i], pending[i], primary_id, slots)) {
            admitted += 1;
        }
    }
    if (admitted > 0) maybeClearMlxPool("after batch slot admission burst");
    prof_admit_ns.* += ticksToNs(std.c.mach_absolute_time() - t_adm0);
    return admitted;
}

fn admitSecondarySlot(
    self: *EngineLoop,
    mtp: *const generation_mod.MtpOps,
    batch: *const generation_mod.MtpBatchOps,
    slot_idx: usize,
    req: *RequestState,
    primary_id: u64,
    slots: *[max_batch_slots]?SecondarySlot,
) bool {
    const allocator = self.allocator;
    const engine_start = std.c.mach_absolute_time();
    req.start_time_ns = @intCast(engine_start);
    const queue_wait_ms = @as(f64, @floatFromInt(ticksToNs(engine_start - @as(u64, @intCast(req.queued_time_ns))))) / 1e6;
    std.log.info("[Engine] Request {d} admitted to N-slot batch slot={d} (primary={d}), queue_wait={d:.1}ms", .{
        req.id,
        slot_idx,
        primary_id,
        queue_wait_ms,
    });

    const gen_config = GenerateConfig{
        .max_tokens = req.max_tokens,
        .temperature = req.temperature,
        .top_k = req.top_k,
        .top_p = req.top_p,
        .seed = req.seed,
        .stop_tokens = req.stop_tokens,
        .cancel_flag = &req.cancel_requested,
    };
    req.sampler = SamplerConfig.init(gen_config.seed);
    req.sampler.temperature = gen_config.temperature;
    req.sampler.top_k = gen_config.top_k;
    req.sampler.top_p = gen_config.top_p;
    const greedy = req.sampler.temperature <= 0.0;
    const tree_sample_seed: u64 = req.sampler.prng.random().int(u64);

    slots[slot_idx] = .{
        .req = req,
        .gen_config = gen_config,
        .greedy = greedy,
        .tree_sample_seed = tree_sample_seed,
    };
    const st = &(slots[slot_idx].?);

    if (req.streaming) {
        st.stream_cb = StreamCallbackCtx.init(
            allocator,
            self.io,
            &req.completion,
            self.tokenizer,
            req.stop_strings,
            req.stop_tokens,
            req.max_tokens,
        );
        st.streamer = MtpStreamer{ .ctx = &(st.stream_cb.?) };
    }

    st.context.appendSlice(allocator, req.prompt_tokens) catch {
        st.deinit(allocator);
        slots[slot_idx] = null;
        req.completion.deliverError(self.io, "MTP batch: context allocation failed");
        req.markEngineDone();
        return false;
    };

    const pf = batch.prefillSlot(self.model.ptr, slot_idx, req.prompt_tokens) catch |err| {
        std.log.err("EngineLoop: MTP batch slot {d} prefill failed: {}", .{ slot_idx, err });
        batch.releaseSlot(self.model.ptr, slot_idx);
        st.deinit(allocator);
        slots[slot_idx] = null;
        req.completion.deliverError(self.io, "MTP batch: prefill failed");
        req.markEngineDone();
        return false;
    };
    defer pf.logits.deinit();
    defer pf.hidden.deinit();
    if (mtp.lastCachedTokens) |get_cached| {
        req.cached_prompt_tokens = get_cached(self.model.ptr);
    }
    req.first_token_ticks = std.c.mach_absolute_time();

    st.t_next = req.sampler.sample(pf.logits, allocator) catch {
        batch.releaseSlot(self.model.ptr, slot_idx);
        st.deinit(allocator);
        slots[slot_idx] = null;
        req.completion.deliverError(self.io, "MTP batch: sampling failed");
        req.markEngineDone();
        return false;
    };
    st.context.append(allocator, st.t_next.token) catch {
        batch.releaseSlot(self.model.ptr, slot_idx);
        st.deinit(allocator);
        slots[slot_idx] = null;
        req.completion.deliverError(self.io, "MTP batch: out of memory");
        req.markEngineDone();
        return false;
    };
    if (st.streamer) |*stb| {
        if (req.max_tokens > 1 and !generation_mod.isStopToken(st.t_next.token, gen_config.stop_tokens))
            stb.emitNotFinal(st.t_next.token)
        else
            stb.emit(st.t_next.token);
    }
    st.total_generated = 1;
    st.stopped = generation_mod.isStopToken(st.t_next.token, gen_config.stop_tokens);
    if (st.stopped) st.finish = .stop;
    return true;
}

fn retireSecondarySlot(
    self: *EngineLoop,
    batch: *const generation_mod.MtpBatchOps,
    slot_idx: usize,
    slots: *[max_batch_slots]?SecondarySlot,
) void {
    const st = &(slots[slot_idx] orelse return);
    st.req.token_count = st.total_generated;
    self.finalizeMtpSlot(st.req, st.context.items, st.total_generated, st.finish, st.gen_config, &st.streamer);
    st.req.markEngineDone();
    st.deinit(self.allocator);
    slots[slot_idx] = null;
    batch.releaseSlot(self.model.ptr, slot_idx);
}

fn retireSlotZero(self: *EngineLoop, a: *MtpPairSlotA, slot0_active: *bool) void {
    if (!slot0_active.*) return;
    a.req.token_count = a.total_generated.*;
    self.finalizeMtpSlot(a.req, a.context.items, a.total_generated.*, a.finish.*, a.gen_config, a.streamer);
    a.already_finalized.* = true;
    slot0_active.* = false;
}

fn finishPromotedSlotSolo(
    self: *EngineLoop,
    mtp: *const generation_mod.MtpOps,
    st: *SecondarySlot,
    single_max_nodes: usize,
    single_children: usize,
) void {
    const allocator = self.allocator;
    var path = std.ArrayList(usize).empty;
    defer path.deinit(allocator);

    while (!st.stopped and st.total_generated < st.gen_config.max_tokens and !st.req.isCancelled()) {
        if (st.streamer) |*sb| if (sb.stopped()) {
            st.stopped = true;
            st.finish = .stop;
            break;
        };
        var dt = if (!st.greedy and mtp.draftTreeSampled != null)
            mtp.draftTreeSampled.?(self.model.ptr, st.t_next.token, single_max_nodes, single_children, st.req.sampler.temperature, st.tree_sample_seed) catch break
        else
            mtp.draftTree.?(self.model.ptr, st.t_next.token, single_max_nodes, single_children) catch break;
        defer dt.deinit();
        if (dt.tokens.len == 0) break;

        const vh = mtp.verifyTree.?(self.model.ptr, dt.tokens, dt.parents, dt.positions, st.t_next.token) catch break;
        const am = if (st.greedy)
            mtp.verifyTreeArgmax.?(self.model.ptr, vh) catch {
                mtp.rollbackTree.?(self.model.ptr, vh);
                break;
            }
        else
            mtp.verifyTreeSample.?(self.model.ptr, vh, st.req.sampler.temperature, st.req.sampler.top_p, st.req.sampler.top_k, st.tree_sample_seed) catch {
                mtp.rollbackTree.?(self.model.ptr, vh);
                break;
            };
        defer am.deinit();
        const ams_opt: ?[]const i32 = blk: {
            am.eval() catch break :blk null;
            break :blk am.dataSlice(i32) catch null;
        };
        const ams = ams_opt orelse {
            mtp.rollbackTree.?(self.model.ptr, vh);
            break;
        };
        const walk = walkTreeDecision(allocator, dt.tokens, dt.parents, ams, st.gen_config.stop_tokens, &path);
        mtp.commitTree.?(self.model.ptr, vh, path.items);

        for (path.items[1..]) |row| {
            if (st.total_generated >= st.gen_config.max_tokens) break;
            const et = dt.tokens[row - 1];
            st.context.append(allocator, et) catch break;
            if (st.streamer) |*sb| sb.emit(et);
            st.total_generated += 1;
        }
        if (walk.stop_hit) {
            st.stopped = true;
            st.finish = .stop;
            continue;
        }
        if (st.total_generated >= st.gen_config.max_tokens) continue;
        st.t_next = sampling_mod.SampleResult{ .token = @intCast(ams[walk.cur]), .logprob = 0.0 };
        st.context.append(allocator, st.t_next.token) catch break;
        if (st.streamer) |*sb| sb.emit(st.t_next.token);
        st.total_generated += 1;
        if (generation_mod.isStopToken(st.t_next.token, st.gen_config.stop_tokens)) {
            st.stopped = true;
            st.finish = .stop;
        }
    }
    st.req.token_count = st.total_generated;
    self.finalizeMtpSlot(st.req, st.context.items, st.total_generated, st.finish, st.gen_config, &st.streamer);
    st.req.markEngineDone();
}

pub fn runMtpBatchSession(
    self: *EngineLoop,
    mtp: *const generation_mod.MtpOps,
    batch: *const generation_mod.MtpBatchOps,
    a: *MtpPairSlotA,
    first_new_req: *RequestState,
    single_max_nodes: usize,
    single_children: usize,
) void {
    const allocator = self.allocator;
    const resolved_limit = self.effectiveSpecMaxBatch(batch.max_slots);
    const max_slots = @min(resolved_limit.max_slots, max_batch_slots);
    if (max_slots < 2) {
        return;
    }
    var secondary: [max_batch_slots]?SecondarySlot = .{null} ** max_batch_slots;
    var slot0_active = true;

    var prof_admit_ns: u64 = 0;
    if (admitBurstWithSharedPrefix(self, mtp, batch, a.req.id, first_new_req, &secondary, max_slots, &prof_admit_ns) == 0) {
        return;
    }

    var paths: [max_batch_slots]std.ArrayList(usize) = .{std.ArrayList(usize).empty} ** max_batch_slots;
    defer for (&paths) |*p| p.deinit(allocator);

    var batch_rounds: usize = 0;
    var peak_concurrency: usize = 2;
    var prof_draft_ns: u64 = 0;
    var prof_verify_ns: u64 = 0;
    var prof_decide_ns: u64 = 0;
    var prof_commit_ns: u64 = 0;
    var prof_total_acc_toks: usize = 0;

    while (true) {
        // 1. Dynamically admit waiting eligible requests into any free slot up to max_slots,
        //    pinning any long shared prompt prefix once before prefilling suffixes.
        _ = admitBurstWithSharedPrefix(self, mtp, batch, a.req.id, null, &secondary, max_slots, &prof_admit_ns);

        // 2. Retire any slots that have already finished, stopped, or been cancelled.
        if (slot0_active) {
            if (a.streamer.*) |*sa| if (sa.stopped()) {
                a.stopped.* = true;
                a.finish.* = .stop;
            };
            if (a.stopped.* or a.total_generated.* >= a.gen_config.max_tokens or a.req.isCancelled()) {
                retireSlotZero(self, a, &slot0_active);
            }
        }
        for (1..max_slots) |s| {
            if (secondary[s]) |*st| {
                if (st.streamer) |*sb| if (sb.stopped()) {
                    st.stopped = true;
                    st.finish = .stop;
                };
                if (st.stopped or st.total_generated >= st.gen_config.max_tokens or st.req.isCancelled()) {
                    retireSecondarySlot(self, batch, s, &secondary);
                }
            }
        }

        // 3. Collect active slots for this round.
        var active_ids: [max_batch_slots]usize = undefined;
        var active_count: usize = 0;
        if (slot0_active) {
            active_ids[active_count] = 0;
            active_count += 1;
        }
        for (1..max_slots) |s| {
            if (secondary[s] != null) {
                active_ids[active_count] = s;
                active_count += 1;
            }
        }
        if (active_count < 2) break;
        if (active_count > peak_concurrency) peak_concurrency = active_count;

        const per_slot_nodes = runtime_config.specBatchNodes(active_count, batch.max_total_rows).nodes;
        const per_slot_children = @min(@as(usize, 2), @min(per_slot_nodes, single_children));

        // 4. Draft trees for all active slots (weight-shared paired DFlash2 drafting).
        var anchors: [max_batch_slots]u32 = undefined;
        var temps: [max_batch_slots]f32 = undefined;
        var seeds: [max_batch_slots]u64 = undefined;
        var trees: [max_batch_slots]generation_mod.MtpDraftTree = undefined;
        for (0..active_count) |b| {
            const s = active_ids[b];
            if (s == 0) {
                anchors[b] = a.t_next.token;
                temps[b] = if (a.greedy) 0.0 else a.req.sampler.temperature;
                seeds[b] = a.tree_sample_seed;
            } else {
                const st = &(secondary[s].?);
                anchors[b] = st.t_next.token;
                temps[b] = if (st.greedy) 0.0 else st.req.sampler.temperature;
                seeds[b] = st.tree_sample_seed;
            }
        }

        const t_draft0 = std.c.mach_absolute_time();
        batch.draftTreeBatch(
            self.model.ptr,
            active_ids[0..active_count],
            anchors[0..active_count],
            per_slot_nodes,
            per_slot_children,
            temps[0..active_count],
            seeds[0..active_count],
            trees[0..active_count],
        ) catch |err| {
            std.log.warn("EngineLoop: MTP N-slot draft failed ({})", .{err});
            break;
        };
        prof_draft_ns += ticksToNs(std.c.mach_absolute_time() - t_draft0);
        defer for (0..active_count) |b| trees[b].deinit();

        var any_empty = false;
        for (0..active_count) |b| {
            if (trees[b].tokens.len == 0) any_empty = true;
        }
        if (any_empty) break;

        // 5. Weight-shared N-slot verify in ONE Metal CB.
        var verify_inputs: [max_batch_slots]generation_mod.MtpBatchTreeInput = undefined;
        var samplers: [max_batch_slots]generation_mod.MtpBatchSlotSampler = undefined;
        for (0..active_count) |b| {
            const s = active_ids[b];
            verify_inputs[b] = .{
                .slot = s,
                .anchor = anchors[b],
                .tokens = trees[b].tokens,
                .parents = trees[b].parents,
                .positions = trees[b].positions,
            };
            if (s == 0) {
                samplers[b] = .{
                    .slot = s,
                    .temperature = temps[b],
                    .top_p = a.req.sampler.top_p,
                    .top_k = a.req.sampler.top_k,
                    .seed = seeds[b],
                };
            } else {
                const st = &(secondary[s].?);
                samplers[b] = .{
                    .slot = s,
                    .temperature = temps[b],
                    .top_p = st.req.sampler.top_p,
                    .top_k = st.req.sampler.top_k,
                    .seed = seeds[b],
                };
            }
        }

        const t_ver0 = std.c.mach_absolute_time();
        const vh = batch.verifyTreeBatch(self.model.ptr, verify_inputs[0..active_count]) catch |err| {
            std.log.warn("EngineLoop: MTP N-slot verify failed ({})", .{err});
            break;
        };
        const t_ver1 = std.c.mach_absolute_time();
        prof_verify_ns += ticksToNs(t_ver1 - t_ver0);

        const am = batch.verifyTreeDecideBatch(self.model.ptr, vh, samplers[0..active_count]) catch |err| {
            std.log.warn("EngineLoop: MTP N-slot decide failed ({})", .{err});
            batch.rollbackTreeBatch(self.model.ptr, vh);
            break;
        };
        defer am.deinit();

        const ams_opt: ?[]const i32 = blk: {
            am.eval() catch break :blk null;
            break :blk am.dataSlice(i32) catch null;
        };
        prof_decide_ns += ticksToNs(std.c.mach_absolute_time() - t_ver1);
        const ams = ams_opt orelse {
            batch.rollbackTreeBatch(self.model.ptr, vh);
            break;
        };

        // 6. Walk accepted paths for all active slots.
        var walk_cur: [max_batch_slots]usize = undefined;
        var walk_stop: [max_batch_slots]bool = undefined;
        var commits: [max_batch_slots]generation_mod.MtpBatchCommitSlot = undefined;
        var row_off: usize = 0;
        for (0..active_count) |b| {
            const s = active_ids[b];
            const sb = 1 + trees[b].tokens.len;
            const ams_slot = ams[row_off .. row_off + sb];
            const stop_toks = if (s == 0) a.gen_config.stop_tokens else secondary[s].?.gen_config.stop_tokens;
            const walk = walkTreeDecision(allocator, trees[b].tokens, trees[b].parents, ams_slot, stop_toks, &paths[b]);
            walk_cur[b] = walk.cur;
            walk_stop[b] = walk.stop_hit;
            commits[b] = .{
                .slot = s,
                .path = paths[b].items,
            };
            row_off += sb;
        }

        // 7. Commit all B slots' states in ONE async Metal CB (returns immediately).
        const t_cm0 = std.c.mach_absolute_time();
        batch.commitTreeBatch(self.model.ptr, vh, commits[0..active_count]);
        prof_commit_ns += ticksToNs(std.c.mach_absolute_time() - t_cm0);
        for (0..active_count) |b| prof_total_acc_toks += paths[b].items.len;

        // 8. Overlapped with GPU commit: emit tokens to all B streamers and update state.
        batch_rounds += 1;
        row_off = 0;
        for (0..active_count) |b| {
            const s = active_ids[b];
            const sb = 1 + trees[b].tokens.len;
            const ams_slot = ams[row_off .. row_off + sb];
            const cur = walk_cur[b];
            const stop_hit = walk_stop[b];
            const p = paths[b].items;
            if (s == 0) {
                a.tree_rounds.* += 1;
                a.tree_nodes.* += trees[b].tokens.len;
                a.tree_path_tokens.* += p.len - 1;
                a.drafts_proposed.* += trees[b].tokens.len;
                for (p[1..]) |row| {
                    if (a.total_generated.* >= a.gen_config.max_tokens) break;
                    const et = trees[b].tokens[row - 1];
                    a.context.append(allocator, et) catch break;
                    if (a.streamer.*) |*sa| sa.emit(et);
                    a.total_generated.* += 1;
                    a.drafts_accepted.* += 1;
                }
                if (stop_hit) {
                    a.stopped.* = true;
                    a.finish.* = .stop;
                } else if (a.total_generated.* < a.gen_config.max_tokens) {
                    a.t_next.* = sampling_mod.SampleResult{ .token = @intCast(ams_slot[cur]), .logprob = 0.0 };
                    a.context.append(allocator, a.t_next.token) catch |err| std.log.debug("engine_batch_speculative: append failed: {}", .{err});
                    if (a.streamer.*) |*sa| sa.emit(a.t_next.token);
                    a.total_generated.* += 1;
                    if (generation_mod.isStopToken(a.t_next.token, a.gen_config.stop_tokens)) {
                        a.stopped.* = true;
                        a.finish.* = .stop;
                    }
                }
            } else {
                const st = &(secondary[s].?);
                st.drafts_proposed += trees[b].tokens.len;
                for (p[1..]) |row| {
                    if (st.total_generated >= st.gen_config.max_tokens) break;
                    const et = trees[b].tokens[row - 1];
                    st.context.append(allocator, et) catch break;
                    if (st.streamer) |*sb_st| sb_st.emit(et);
                    st.total_generated += 1;
                    st.drafts_accepted += 1;
                }
                if (stop_hit) {
                    st.stopped = true;
                    st.finish = .stop;
                } else if (st.total_generated < st.gen_config.max_tokens) {
                    st.t_next = sampling_mod.SampleResult{ .token = @intCast(ams_slot[cur]), .logprob = 0.0 };
                    st.context.append(allocator, st.t_next.token) catch |err| std.log.debug("engine_batch_speculative: append failed: {}", .{err});
                    if (st.streamer) |*sb_st| sb_st.emit(st.t_next.token);
                    st.total_generated += 1;
                    if (generation_mod.isStopToken(st.t_next.token, st.gen_config.stop_tokens)) {
                        st.stopped = true;
                        st.finish = .stop;
                    }
                }
            }
            row_off += sb;
        }
    }

    const r_f: f64 = if (batch_rounds > 0) @floatFromInt(batch_rounds) else 1.0;
    std.log.info(
        "[Engine] MTP N-slot batch finished: rounds={d}, peak_B={d}, tot_toks={d}, admit={d:.1}ms, ms/round draft={d:.2} verify={d:.2} decide={d:.2} commit={d:.2}",
        .{
            batch_rounds,
            peak_concurrency,
            prof_total_acc_toks,
            @as(f64, @floatFromInt(prof_admit_ns)) / 1e6,
            @as(f64, @floatFromInt(prof_draft_ns)) / 1e6 / r_f,
            @as(f64, @floatFromInt(prof_verify_ns)) / 1e6 / r_f,
            @as(f64, @floatFromInt(prof_decide_ns)) / 1e6 / r_f,
            @as(f64, @floatFromInt(prof_commit_ns)) / 1e6 / r_f,
        },
    );

    // Clean up on exit: count surviving secondary slots.
    var surviving_secondary: ?usize = null;
    var surviving_count: usize = 0;
    for (1..max_slots) |s| {
        if (secondary[s] != null) {
            surviving_secondary = s;
            surviving_count += 1;
        }
    }

    // If loop broke early due to an error with multiple slots alive, finalize all secondary slots safely.
    if (slot0_active) {
        for (1..max_slots) |s| {
            if (secondary[s] != null) {
                retireSecondarySlot(self, batch, s, &secondary);
            }
        }
        return;
    }

    if (surviving_count == 1) {
        const s = surviving_secondary.?;
        batch.promoteSlotToZero(self.model.ptr, s);
        const st = &(secondary[s].?);
        defer {
            st.deinit(allocator);
            secondary[s] = null;
        }
        finishPromotedSlotSolo(self, mtp, st, single_max_nodes, single_children);
        return;
    }

    for (1..max_slots) |s| {
        if (secondary[s] != null) {
            retireSecondarySlot(self, batch, s, &secondary);
        }
    }
}

test "computePerSlotNodes respects total row budget across B=2..32" {
    try std.testing.expectEqual(@as(usize, 7), computePerSlotNodes(64, 2, 7));
    try std.testing.expectEqual(@as(usize, 7), computePerSlotNodes(64, 4, 7));
    try std.testing.expectEqual(@as(usize, 7), computePerSlotNodes(64, 8, 7));
    try std.testing.expectEqual(@as(usize, 3), computePerSlotNodes(64, 16, 7));
    try std.testing.expectEqual(@as(usize, 1), computePerSlotNodes(64, 32, 7));
    try std.testing.expectEqual(@as(usize, 3), computePerSlotNodes(64, 4, 3));
}

test "findFreeSecondarySlot allocates lowest free slot and reuses retired slots" {
    var slots: [8]?SecondarySlot = .{null} ** 8;
    try std.testing.expectEqual(@as(?usize, 1), findFreeSecondarySlot(&slots, 8));
    slots[1] = .{ .req = undefined, .gen_config = .{}, .greedy = true, .tree_sample_seed = 0 };
    slots[2] = .{ .req = undefined, .gen_config = .{}, .greedy = true, .tree_sample_seed = 0 };
    try std.testing.expectEqual(@as(?usize, 3), findFreeSecondarySlot(&slots, 8));
    slots[1] = null;
    try std.testing.expectEqual(@as(?usize, 1), findFreeSecondarySlot(&slots, 8));
    try std.testing.expectEqual(@as(?usize, null), findFreeSecondarySlot(&slots, 1));
}

test "computeSharedPromptPrefix finds LCP and preserves at least 1 suffix token" {
    var p1: [80]u32 = undefined;
    var p2: [85]u32 = undefined;
    for (0..70) |i| {
        p1[i] = @intCast(i + 1);
        p2[i] = @intCast(i + 1);
    }
    for (70..80) |i| p1[i] = 1000 + @as(u32, @intCast(i));
    for (70..85) |i| p2[i] = 2000 + @as(u32, @intCast(i));
    try std.testing.expectEqual(@as(usize, 70), computeSharedPromptPrefix(&.{ &p1, &p2 }, 64));
    // Identical prompts keep at least 1 suffix token
    try std.testing.expectEqual(@as(usize, 79), computeSharedPromptPrefix(&.{ &p1, &p1 }, 64));
    // Too short LCP returns 0
    try std.testing.expectEqual(@as(usize, 0), computeSharedPromptPrefix(&.{ p1[0..32], p2[0..32] }, 64));
}
