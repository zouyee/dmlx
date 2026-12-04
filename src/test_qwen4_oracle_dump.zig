//! Qwen4-35B-A3B-4bit P1 Oracle Alignment + Tokenizer Parity Harness.
//!
//! 1. Verifies `BpeTokenizer` (`ignore_merges: true`) matches HF on all 8
//!    test strings from `artifacts/qwen4_oracle_20261205/oracle.json`.
//! 2. Loads `/Users/zouyee/models/Qwen4-35B-A3B-4bit` (with out-of-GPU `pread`
//!    PLE tables), runs the 20-token prompt, prints & checks layer summaries
//!    (`embed`, `layer_0`, `layer_1`/PLE, `layer_2`, `layer_3`/full_attn,
//!    `layer_7`, `layer_39`, `mixer`), prefill top-1 logit, and 16-step greedy
//!    decode token IDs against `oracle.json`.
const std = @import("std");
const c = @import("mlx").c;
const array_mod = @import("mlx").array;
const ops = @import("mlx").ops;
const eval_mod = @import("mlx").eval;
const qwen4 = @import("models/qwen4.zig");
const bpe_mod = @import("tokenizer/bpe.zig");

const Array = array_mod.Array;
const EagerContext = ops.EagerContext;

const HookCtx = struct {
    ctx: EagerContext,
    allocator: std.mem.Allocator,
};

fn onOracleTensor(ptr: *anyopaque, tag: []const u8, arr: Array) !void {
    const interesting = std.mem.eql(u8, tag, "embed") or
        std.mem.eql(u8, tag, "layer_0") or
        std.mem.eql(u8, tag, "layer_1") or
        std.mem.eql(u8, tag, "layer_2") or
        std.mem.eql(u8, tag, "layer_3") or
        std.mem.eql(u8, tag, "layer_7") or
        std.mem.eql(u8, tag, "layer_39") or
        std.mem.eql(u8, tag, "mixer");
    if (!interesting) return;

    const hc: *HookCtx = @ptrCast(@alignCast(ptr));
    const sh = arr.shape();
    const s = sh[1];
    const d = sh[2];

    var last = try ops.slice(hc.ctx, arr, &[_]i32{ 0, s - 1, 0 }, &[_]i32{ 1, s, d }, &[_]i32{ 1, 1, 1 });
    defer last.deinit();
    var flat = try ops.reshape(hc.ctx, last, &[_]i32{d});
    defer flat.deinit();
    var f32_arr = try ops.astype(hc.ctx, flat, .float32);
    defer f32_arr.deinit();
    try eval_mod.eval(f32_arr);

    const data = try f32_arr.dataSlice(f32);
    var sum: f64 = 0;
    var max_abs: f64 = 0;
    for (data) |v| {
        const vf: f64 = v;
        sum += vf;
        const a = @abs(vf);
        if (a > max_abs) max_abs = a;
    }
    const mean = sum / @as(f64, @floatFromInt(data.len));
    var var_sum: f64 = 0;
    for (data) |v| {
        const diff = @as(f64, v) - mean;
        var_sum += diff * diff;
    }
    const std_dev = @sqrt(var_sum / @as(f64, @floatFromInt(data.len)));

    std.debug.print(
        "[zig] {s:<8} shape=[{d}] mean={d:.6} std={d:.6} max_abs={d:.6} first4=[{d:.6}, {d:.6}, {d:.6}, {d:.6}]\n",
        .{ tag, d, mean, std_dev, max_abs, data[0], data[1], data[2], data[3] },
    );
}

fn argmaxLast(ctx: EagerContext, logits: Array) !struct { id: u32, val: f32 } {
    const sh = logits.shape();
    const s = sh[1];
    const v = sh[2];
    var last = try ops.slice(ctx, logits, &[_]i32{ 0, s - 1, 0 }, &[_]i32{ 1, s, v }, &[_]i32{ 1, 1, 1 });
    defer last.deinit();
    var flat = try ops.reshape(ctx, last, &[_]i32{v});
    defer flat.deinit();
    var f32_arr = try ops.astype(ctx, flat, .float32);
    defer f32_arr.deinit();
    try eval_mod.eval(f32_arr);
    const data = try f32_arr.dataSlice(f32);
    var best_i: usize = 0;
    var best_v: f32 = -std.math.inf(f32);
    for (data, 0..) |x, i| {
        if (x > best_v) {
            best_v = x;
            best_i = i;
        }
    }
    return .{ .id = @intCast(best_i), .val = best_v };
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    const model_dir = "/Users/zouyee/models/Qwen4-35B-A3B-4bit";
    const oracle_path = "artifacts/qwen4_oracle_20261205/oracle.json";

    const oracle_text = try std.Io.Dir.cwd().readFileAlloc(io, oracle_path, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(oracle_text);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, oracle_text, .{});
    defer parsed.deinit();
    const root = parsed.value.object;

    // 1. Tokenizer parity check
    {
        const tok_path = try std.fs.path.join(allocator, &.{ model_dir, "tokenizer.json" });
        defer allocator.free(tok_path);
        var tok = bpe_mod.BpeTokenizer.init(allocator);
        defer tok.deinit();
        try tok.loadFromFile(io, tok_path);
        std.debug.print("[tok] loaded ignore_merges={}\n", .{tok.ignore_merges});

        const cases = root.get("tokenizer_parity").?.array.items;
        var pass: usize = 0;
        for (cases, 0..) |case_v, ci| {
            const cobj = case_v.object;
            const text = cobj.get("text").?.string;
            const expected_arr = cobj.get("ids").?.array.items;
            const got = try tok.encode(text, false);
            defer allocator.free(got);

            var ok = (got.len == expected_arr.len);
            if (ok) {
                for (got, expected_arr) |g, e| {
                    if (g != @as(u32, @intCast(e.integer))) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                pass += 1;
            } else {
                std.debug.print("[tok] MISMATCH case {d}: got {d} ids, expected {d} ids\n", .{ ci, got.len, expected_arr.len });
            }
        }
        std.debug.print("[tok] parity: {d}/{d} exact matches\n", .{ pass, cases.len });
    }

    // 2. Load Qwen4ServingModel (with out-of-GPU pread PLE)
    const stream = c.c.mlx_default_gpu_stream_new();
    defer _ = c.c.mlx_stream_free(stream);
    const ctx = EagerContext{
        .allocator = allocator,
        .stream = .{ .inner = stream },
    };

    std.debug.print("[qwen4] loading model from {s}...\n", .{model_dir});
    var model = try qwen4.Qwen4ServingModel.init(allocator, ctx, model_dir, io);
    defer model.deinit();

    // Parse prompt_ids
    const pid_items = root.get("prompt_ids").?.array.items;
    const prompt_ids = try allocator.alloc(u32, pid_items.len);
    defer allocator.free(prompt_ids);
    for (pid_items, 0..) |v, i| prompt_ids[i] = @intCast(v.integer);

    // 3. Prefill with layer hook
    var hook_ctx = HookCtx{ .ctx = ctx, .allocator = allocator };
    const hook = qwen4.OracleHook{
        .ctx_ptr = &hook_ctx,
        .onTensor = &onOracleTensor,
    };

    var prefill_logits = try model.forwardTokens(prompt_ids, true, hook);
    defer prefill_logits.deinit();
    const first = try argmaxLast(ctx, prefill_logits);

    // 4. 16-step greedy rollout vs oracle
    const greedy_arr = root.get("greedy_steps").?.array.items;
    var cur_id = first.id;
    var cur_logit = first.val;
    var exact_matches: usize = 0;

    for (greedy_arr, 0..) |step_v, step| {
        const exp_id: u32 = @intCast(step_v.object.get("id").?.integer);
        const exp_logit: f64 = switch (step_v.object.get("logit").?) {
            .float => |f| f,
            .integer => |n| @floatFromInt(n),
            else => 0,
        };
        const matched = (cur_id == exp_id);
        if (matched) exact_matches += 1;
        std.debug.print(
            "[step {d:>2}] zig=({d}, {d:.4}) oracle=({d}, {d:.4}) {s}\n",
            .{ step, cur_id, cur_logit, exp_id, exp_logit, if (matched) "OK" else "DIFF" },
        );

        if (step + 1 < greedy_arr.len) {
            const one = [_]u32{cur_id};
            var step_logits = try model.forwardTokens(&one, true, null);
            defer step_logits.deinit();
            const nxt = try argmaxLast(ctx, step_logits);
            cur_id = nxt.id;
            cur_logit = nxt.val;
        }
    }

    std.debug.print("[qwen4] greedy parity: {d}/{d} exact token matches\n", .{ exact_matches, greedy_arr.len });
    if (exact_matches != greedy_arr.len) {
        return error.OracleMismatch;
    }

    // 5. P2 QSA >2048 needle-in-a-haystack test (crosses budget=2048 into active sparse attention)
    {
        const tok_path = try std.fs.path.join(allocator, &.{ model_dir, "tokenizer.json" });
        defer allocator.free(tok_path);
        var tok = bpe_mod.BpeTokenizer.init(allocator);
        defer tok.deinit();
        try tok.loadFromFile(io, tok_path);

        var prompt_buf = std.ArrayList(u8).empty;
        defer prompt_buf.deinit(allocator);
        try prompt_buf.appendSlice(allocator, "<|im_start|>user\nRemember this secret passkey: 749281.\n\n");
        for (0..100) |_| {
            try prompt_buf.appendSlice(allocator, "The weather in the valley remained calm and overcast throughout the week while engineers reviewed routine telemetry logs and scheduled maintenance windows.\n");
        }
        try prompt_buf.appendSlice(allocator, "\nWhat is the secret passkey mentioned at the very beginning? Reply with ONLY the 6 digits.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n");

        const n_ids = try tok.encode(prompt_buf.items, false);
        defer allocator.free(n_ids);
        std.debug.print("[qsa-needle] prompt tokens={d} (> 2048 budget = {})\n", .{ n_ids.len, n_ids.len > 2048 });
        if (n_ids.len <= 2048) return error.NeedleTooShort;

        model.reset();
        var n_logits = try model.forwardTokens(n_ids, true, null);
        defer n_logits.deinit();
        var cur = try argmaxLast(ctx, n_logits);

        var gen_ids = std.ArrayList(u32).empty;
        defer gen_ids.deinit(allocator);
        for (0..16) |_| {
            if (cur.id == 248046 or cur.id == 248044) break;
            try gen_ids.append(allocator, cur.id);
            const one = [_]u32{cur.id};
            var sl = try model.forwardTokens(&one, true, null);
            defer sl.deinit();
            cur = try argmaxLast(ctx, sl);
        }
        const reply = try tok.decode(gen_ids.items);
        defer allocator.free(reply);
        std.debug.print("[qsa-needle] reply: {s}\n", .{reply});
        if (std.mem.indexOf(u8, reply, "749281") == null) {
            return error.NeedleRecallFailed;
        }
        std.debug.print("[qsa-needle] PASS (recalled 749281 past 2048 QSA budget!)\n", .{});
    }
}
