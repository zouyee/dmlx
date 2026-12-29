// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");
const root = @import("../root.zig");
const server = @import("../server.zig");
const engine = @import("../engine/root.zig");

const fc = @cImport(@cInclude("fcntl.h"));

const ScriptedReply = struct {
    chunks: []const []const u8,
    cached_prompt_tokens: usize = 0,
};

const CapturedTurn = struct {
    prompt_text: []const u8,
    prompt_token_count: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
};

fn buildByteTokenizerJson(allocator: std.mem.Allocator) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"model\":{\"type\":\"BPE\",\"byte_fallback\":true,\"vocab\":{");
    for (0..256) |b| {
        if (b > 0) try out.append(allocator, ',');
        try out.print(allocator, "\"<0x{X:0>2}>\":{d}", .{ b, b });
    }
    try out.appendSlice(allocator,
        \\,"<|im_start|>":256,"<|im_end|>":257,"<think>":258,"</think>":259,"<unk>":260},"merges":[]},
        \\"added_tokens":[
        \\{"id":256,"content":"<|im_start|>","special":true},
        \\{"id":257,"content":"<|im_end|>","special":true},
        \\{"id":258,"content":"<think>","special":true},
        \\{"id":259,"content":"</think>","special":true},
        \\{"id":260,"content":"<unk>","special":true}
        \\]}
    );
    return out.toOwnedSlice(allocator);
}

fn noopDeinit(_: *anyopaque, _: std.mem.Allocator) void {}

const LoopbackHarness = struct {
    // Use thread-safe leak-checking DebugAllocator without MachO stack unwinding:
    // shallow spawned `std.Thread` stacks unwind into macOS 27 libsystem_pthread.dylib
    // where Zig 0.16's MachO compact unwinder panics while holding SelfInfo's mutex.
    gpa: std.heap.DebugAllocator(.{ .stack_trace_frames = 0, .thread_safe = true }),
    allocator: std.mem.Allocator,
    io: std.Io,
    state: server.ServerState,
    config: server.ServerConfig,
    listener: std.Io.net.Server,
    replies: []const ScriptedReply,
    reply_idx: std.atomic.Value(usize),
    captured: std.ArrayList(CapturedTurn),
    stop: std.atomic.Value(bool),
    worker_thread: ?std.Thread,
    dummy_model: u8,

    fn init(outer_allocator: std.mem.Allocator, io: std.Io, replies: []const ScriptedReply) !*LoopbackHarness {
        const self = try outer_allocator.create(LoopbackHarness);
        errdefer outer_allocator.destroy(self);

        self.gpa = .init;
        errdefer _ = self.gpa.deinit();
        const allocator = self.gpa.allocator();

        const tok_json = try buildByteTokenizerJson(allocator);
        defer allocator.free(tok_json);

        const tok_backend = try allocator.create(root.tokenizer.BpeTokenizer);
        errdefer allocator.destroy(tok_backend);
        tok_backend.* = root.tokenizer.BpeTokenizer.init(allocator);
        errdefer tok_backend.deinit();
        try tok_backend.loadFromJson(tok_json);

        const model_name = try allocator.dupe(u8, "Qwen4MoeForConditionalGeneration");
        errdefer allocator.free(model_name);
        const stop_tokens = try allocator.dupe(u32, &.{257});
        errdefer allocator.free(stop_tokens);

        const bind_addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
        const listener = try bind_addr.listen(io, .{ .reuse_address = true });
        errdefer {
            var l = listener;
            l.deinit(io);
        }

        self.allocator = allocator;
        self.io = io;
        self.dummy_model = 0;
        self.state = .{
            .allocator = allocator,
            .io = io,
            .vtable = .{
                .deinit = noopDeinit,
                .config = .{
                    .num_layers = 40,
                    .num_kv_heads = 2,
                    .head_dim = 256,
                    .vocab_size = 261,
                    .hidden_size = 2048,
                    .max_position_embeddings = 262_144,
                },
                .ptr = undefined,
            },
            .tokenizer_strategy = undefined,
            .tokenizer_backend = tok_backend,
            .chat_template = root.tokenizer.ChatTemplate.initQwen4(allocator),
            .model_name = model_name,
            .speculative_mtp = null,
            .speculative_active = false,
            .spec_max_batch = null,
            .running = true,
            .stop_tokens = stop_tokens,
            .start_time_unix = 1_798_500_000,
            .max_model_len = 262_144,
            .response_store = server.response_store.ResponseStore.init(allocator),
            .request_queue = engine.RequestQueue.init(),
            .embed_queue = engine.EmbedQueue.init(),
            .engine_loop = null,
            .engine_running = std.atomic.Value(bool).init(true),
            .active_requests = std.atomic.Value(u32).init(0),
            .next_request_id = std.atomic.Value(u64).init(1),
            .system_pressure = std.atomic.Value(u8).init(0),
        };
        self.config = .{
            .model_path = "/models/Qwen4-35B-A3B-4bit",
            .host = "127.0.0.1",
            .port = 0,
            .system_mem_guard_pct = 0.0,
        };
        self.listener = listener;
        self.replies = replies;
        self.reply_idx = std.atomic.Value(usize).init(0);
        self.captured = .empty;
        self.stop = std.atomic.Value(bool).init(false);
        self.worker_thread = null;
        self.state.vtable.ptr = &self.dummy_model;
        self.state.tokenizer_strategy = self.state.tokenizer_backend.asStrategy();
        self.worker_thread = try std.Thread.spawn(.{}, workerMain, .{self});
        return self;
    }

    fn deinit(self: *LoopbackHarness, outer_allocator: std.mem.Allocator) void {
        self.stop.store(true, .release);
        self.state.request_queue.wake();
        if (self.worker_thread) |t| t.join();
        self.listener.deinit(self.io);
        for (self.captured.items) |cap| self.allocator.free(cap.prompt_text);
        self.captured.deinit(self.allocator);
        self.state.deinit();
        const leak_status = self.gpa.deinit();
        std.debug.assert(leak_status == .ok);
        outer_allocator.destroy(self);
    }

    fn workerMain(self: *LoopbackHarness) void {
        while (!self.stop.load(.acquire)) {
            const wake = self.state.request_queue.loadWakeCounter();
            const pending = self.state.request_queue.drainAll(self.allocator) catch return;
            defer self.allocator.free(pending);
            if (pending.len == 0) {
                if (self.stop.load(.acquire)) break;
                self.state.request_queue.waitWithCounter(wake, 20_000);
                continue;
            }
            for (pending) |req| {
                const idx = self.reply_idx.fetchAdd(1, .acq_rel);
                const decoded = self.state.tokenizer_backend.decode(req.prompt_tokens) catch
                    (self.allocator.dupe(u8, "") catch unreachable);
                self.captured.append(self.allocator, .{
                    .prompt_text = decoded,
                    .prompt_token_count = req.prompt_tokens.len,
                    .temperature = req.temperature,
                    .top_p = req.top_p,
                    .top_k = req.top_k,
                }) catch self.allocator.free(decoded);

                if (idx >= self.replies.len) {
                    req.completion.deliverError(self.io, "unexpected extra request");
                    req.markEngineDone();
                    continue;
                }
                const reply = self.replies[idx];
                req.cached_prompt_tokens = @min(reply.cached_prompt_tokens, req.prompt_tokens.len);
                req.token_count = reply.chunks.len;
                for (reply.chunks, 0..) |chunk, ci| {
                    const is_last = (ci + 1 == reply.chunks.len);
                    req.completion.deliverToken(
                        self.io,
                        @intCast(ci + 1),
                        chunk,
                        is_last,
                        if (is_last) .stop else null,
                    );
                }
                req.markEngineDone();
            }
        }
    }

    const HttpResponse = struct {
        status: u16,
        headers: []u8,
        body: []u8,

        fn deinit(self: HttpResponse, allocator: std.mem.Allocator) void {
            allocator.free(self.headers);
            allocator.free(self.body);
        }
    };

    fn sendHttp(self: *LoopbackHarness, method: []const u8, path: []const u8, body: ?[]const u8) !HttpResponse {
        var client = try self.listener.socket.address.connect(self.io, .{ .mode = .stream });
        defer client.close(self.io);

        const server_conn = try self.listener.accept(self.io);
        const flags = fc.fcntl(server_conn.socket.handle, fc.F_GETFL, @as(c_int, 0));
        _ = fc.fcntl(server_conn.socket.handle, fc.F_SETFL, @as(c_int, flags | fc.O_NONBLOCK));

        var handler_fut = try self.io.concurrent(server.http.handleConnection, .{
            self.allocator,
            self.io,
            &self.state,
            server_conn,
            self.config,
        });
        defer handler_fut.await(self.io);

        const req_bytes = if (body) |b|
            try std.fmt.allocPrint(
                self.allocator,
                "{s} {s} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
                .{ method, path, b.len, b },
            )
        else
            try std.fmt.allocPrint(
                self.allocator,
                "{s} {s} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
                .{ method, path },
            );
        defer self.allocator.free(req_bytes);
        try server.http.writeAllFd(client.socket.handle, req_bytes);

        var raw = std.ArrayList(u8).empty;
        defer raw.deinit(self.allocator);
        var buf: [4096]u8 = undefined;
        while (true) {
            const n = std.posix.read(client.socket.handle, &buf) catch |err| switch (err) {
                error.ConnectionResetByPeer => break,
                else => return err,
            };
            if (n == 0) break;
            try raw.appendSlice(self.allocator, buf[0..n]);
        }

        const sep = std.mem.indexOf(u8, raw.items, "\r\n\r\n") orelse return error.MalformedHttpResponse;
        const status_line_end = std.mem.indexOf(u8, raw.items[0..sep], "\r\n") orelse sep;
        var toks = std.mem.splitScalar(u8, raw.items[0..status_line_end], ' ');
        _ = toks.next();
        const status_str = toks.next() orelse return error.MalformedHttpResponse;
        const status = try std.fmt.parseInt(u16, status_str, 10);

        return .{
            .status = status,
            .headers = try self.allocator.dupe(u8, raw.items[0..sep]),
            .body = try self.allocator.dupe(u8, raw.items[sep + 4 ..]),
        };
    }
};

test "pi HTTP loopback: streaming tool_call turn, empty_think override, cached_tokens, and tool-result follow-up" {
    const allocator = std.testing.allocator;
    const replies = [_]ScriptedReply{
        .{
            // Split Qwen4 tool markup across chunk boundaries to exercise ToolMarkerFilter holdback.
            .chunks = &.{
                "Inspecting ",
                "workspace.",
                "<tool_",
                "call>\n<function=bash>\n<parameter=command>\npython3 -m unittest -v\n</parameter>\n</function>\n</tool_call>",
            },
            .cached_prompt_tokens = 12,
        },
        .{
            .chunks = &.{ "All ", "tests ", "pass." },
            .cached_prompt_tokens = 48,
        },
    };
    var h = try LoopbackHarness.init(allocator, std.testing.io, &replies);
    defer h.deinit(allocator);

    const turn1_req =
        \\{
        \\  "model": "qwen4-35b-a3b-4bit",
        \\  "stream": true,
        \\  "stream_options": {"include_usage": true},
        \\  "temperature": 0.2,
        \\  "top_p": 0.9,
        \\  "top_k": 20,
        \\  "chat_template_kwargs": {"enable_thinking": false},
        \\  "tools": [
        \\    {
        \\      "type": "function",
        \\      "function": {
        \\        "name": "bash",
        \\        "description": "Execute bash command",
        \\        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}
        \\      }
        \\    }
        \\  ],
        \\  "messages": [
        \\    {"role": "system", "content": "You are a coding assistant running inside pi."},
        \\    {"role": "user", "content": "Run python3 -m unittest -v and fix cache.py."}
        \\  ]
        \\}
    ;

    const r1 = try h.sendHttp("POST", "/v1/chat/completions", turn1_req);
    defer r1.deinit(h.allocator);
    try std.testing.expectEqual(@as(u16, 200), r1.status);
    try std.testing.expect(std.mem.indexOf(u8, r1.headers, "text/event-stream") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "<tool_call>") == null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "Inspecting ") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "\"tool_calls\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "\"name\":\"bash\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "python3 -m unittest -v") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "\"finish_reason\":\"tool_calls\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "\"cached_tokens\":12") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "data: [DONE]") != null);

    try std.testing.expectEqual(@as(usize, 1), h.captured.items.len);
    const cap1 = h.captured.items[0];
    try std.testing.expect(std.mem.indexOf(u8, cap1.prompt_text, "<think></think>") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap1.prompt_text, "bash") != null);
    try std.testing.expectApproxEqAbs(@as(f32, 0.2), cap1.temperature, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.9), cap1.top_p, 1e-6);
    try std.testing.expectEqual(@as(usize, 20), cap1.top_k);

    const turn2_req =
        \\{
        \\  "model": "qwen4-35b-a3b-4bit",
        \\  "stream": false,
        \\  "chat_template_kwargs": {"enable_thinking": false},
        \\  "tools": [
        \\    {"type": "function", "function": {"name": "bash", "description": "Execute bash command", "parameters": {"type": "object"}}}
        \\  ],
        \\  "messages": [
        \\    {"role": "system", "content": "You are a coding assistant running inside pi."},
        \\    {"role": "user", "content": "Run python3 -m unittest -v and fix cache.py."},
        \\    {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"python3 -m unittest -v\"}"}}]},
        \\    {"role": "tool", "tool_call_id": "call_1", "content": "Ran 4 tests in 0.001s OK"}
        \\  ]
        \\}
    ;
    const r2 = try h.sendHttp("POST", "/v1/chat/completions", turn2_req);
    defer r2.deinit(h.allocator);
    try std.testing.expectEqual(@as(u16, 200), r2.status);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, r2.body, .{});
    defer parsed.deinit();
    const choice = parsed.value.object.get("choices").?.array.items[0].object;
    try std.testing.expectEqualStrings("stop", choice.get("finish_reason").?.string);
    try std.testing.expectEqualStrings("All tests pass.", choice.get("message").?.object.get("content").?.string);
    const cached = parsed.value.object.get("usage").?.object.get("prompt_tokens_details").?.object.get("cached_tokens").?.integer;
    try std.testing.expectEqual(@as(i64, 48), cached);
}

test "codex HTTP loopback: /v1/responses streaming tool call, think stripping, ResponseStore CRUD, and multi-turn continuation" {
    const allocator = std.testing.allocator;
    const replies = [_]ScriptedReply{
        .{
            // Exercise split <think> stripping + split <tool_call> parsing under /v1/responses.
            .chunks = &.{
                "<thi",
                "nk>Plan: run tests first.</thi",
                "nk>\n\n",
                "<tool_",
                "call>\n<function=exec_command>\n<parameter=cmd>\npython3 -m unittest -v\n</parameter>\n</function>\n</tool_call>",
            },
            .cached_prompt_tokens = 24,
        },
        .{
            // Qwen4 default prompt opens `<think>`, so final-answer text follows `</think>`.
            .chunks = &.{ "</think>\n", "Fixed ", "all 3 bugs." },
            .cached_prompt_tokens = 64,
        },
    };
    var h = try LoopbackHarness.init(allocator, std.testing.io, &replies);
    defer h.deinit(allocator);

    const codex_turn1 =
        \\{
        \\  "model": "qwen4-35b-a3b-4bit",
        \\  "stream": true,
        \\  "store": true,
        \\  "instructions": "You are Codex running locally against dmlx.",
        \\  "tools": [
        \\    {
        \\      "type": "function",
        \\      "name": "exec_command",
        \\      "description": "Run a shell command",
        \\      "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}
        \\    },
        \\    {
        \\      "type": "custom",
        \\      "name": "apply_patch",
        \\      "description": "Apply a patch"
        \\    }
        \\  ],
        \\  "input": [
        \\    {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Fix cache.py"}]}
        \\  ]
        \\}
    ;

    const r1 = try h.sendHttp("POST", "/v1/responses", codex_turn1);
    defer r1.deinit(h.allocator);
    try std.testing.expectEqual(@as(u16, 200), r1.status);
    try std.testing.expect(std.mem.indexOf(u8, r1.headers, "text/event-stream") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "event: response.created\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "event: response.output_item.added\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "event: response.function_call_arguments.done\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "event: response.output_item.done\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "event: response.completed\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "Plan: run tests first.") == null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "<tool_call>") == null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "\"type\":\"function_call\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "\"name\":\"exec_command\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, r1.body, "\"cached_tokens\":24") != null);

    // Extract response id from the stored response.completed payload and round-trip GET + DELETE.
    const completed_marker = "event: response.completed\ndata: ";
    const comp_pos = std.mem.indexOf(u8, r1.body, completed_marker) orelse return error.TestExpectedEqual;
    const comp_start = comp_pos + completed_marker.len;
    const comp_end = std.mem.indexOfPos(u8, r1.body, comp_start, "\n\n") orelse r1.body.len;
    const comp_parsed = try std.json.parseFromSlice(std.json.Value, allocator, r1.body[comp_start..comp_end], .{});
    defer comp_parsed.deinit();
    const resp_obj = comp_parsed.value.object.get("response").?.object;
    const resp_id = resp_obj.get("id").?.string;
    const call_item = resp_obj.get("output").?.array.items[0].object;
    const call_id = call_item.get("call_id").?.string;
    try std.testing.expectEqualStrings("exec_command", call_item.get("name").?.string);

    const get_path = try std.fmt.allocPrint(allocator, "/v1/responses/{s}", .{resp_id});
    defer allocator.free(get_path);
    const rg = try h.sendHttp("GET", get_path, null);
    defer rg.deinit(h.allocator);
    try std.testing.expectEqual(@as(u16, 200), rg.status);
    try std.testing.expect(std.mem.indexOf(u8, rg.body, resp_id) != null);
    try std.testing.expect(std.mem.indexOf(u8, rg.body, "\"name\":\"exec_command\"") != null);

    const rd = try h.sendHttp("DELETE", get_path, null);
    defer rd.deinit(h.allocator);
    try std.testing.expectEqual(@as(u16, 200), rd.status);
    const rg2 = try h.sendHttp("GET", get_path, null);
    defer rg2.deinit(h.allocator);
    try std.testing.expectEqual(@as(u16, 404), rg2.status);

    // Multi-turn continuation passing function_call + function_call_output back to /v1/responses.
    const codex_turn2 = try std.fmt.allocPrint(allocator,
        \\{{
        \\  "model": "qwen4-35b-a3b-4bit",
        \\  "stream": false,
        \\  "store": false,
        \\  "input": [
        \\    {{"type": "message", "role": "user", "content": "Fix cache.py"}},
        \\    {{"type": "function_call", "call_id": "{s}", "name": "exec_command", "arguments": "{{\"cmd\":\"python3 -m unittest -v\"}}"}},
        \\    {{"type": "function_call_output", "call_id": "{s}", "output": "OK (4 tests)"}}
        \\  ]
        \\}}
    , .{ call_id, call_id });
    defer allocator.free(codex_turn2);

    const r2 = try h.sendHttp("POST", "/v1/responses", codex_turn2);
    defer r2.deinit(h.allocator);
    try std.testing.expectEqual(@as(u16, 200), r2.status);
    const p2 = try std.json.parseFromSlice(std.json.Value, allocator, r2.body, .{});
    defer p2.deinit();
    try std.testing.expectEqualStrings("completed", p2.value.object.get("status").?.string);
    const out0 = p2.value.object.get("output").?.array.items[0].object;
    try std.testing.expectEqualStrings("message", out0.get("type").?.string);
    const text0 = out0.get("content").?.array.items[0].object.get("text").?.string;
    try std.testing.expectEqualStrings("Fixed all 3 bugs.", text0);
}

test "agent HTTP loopback: health, models max_model_len, metrics, and invalid request 400 boundaries" {
    const allocator = std.testing.allocator;
    var h = try LoopbackHarness.init(allocator, std.testing.io, &.{});
    defer h.deinit(allocator);

    const rh = try h.sendHttp("GET", "/health", null);
    defer rh.deinit(h.allocator);
    try std.testing.expectEqual(@as(u16, 200), rh.status);
    try std.testing.expect(std.mem.indexOf(u8, rh.body, "Qwen4MoeForConditionalGeneration") != null);

    const rm = try h.sendHttp("GET", "/v1/models", null);
    defer rm.deinit(h.allocator);
    try std.testing.expectEqual(@as(u16, 200), rm.status);
    try std.testing.expect(std.mem.indexOf(u8, rm.body, "\"max_model_len\":262144") != null);

    const bad_chat = try h.sendHttp("POST", "/v1/chat/completions", "{\"model\":\"qwen4\",\"temperature\":-1,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    defer bad_chat.deinit(h.allocator);
    try std.testing.expectEqual(@as(u16, 400), bad_chat.status);

    const bad_resp = try h.sendHttp("POST", "/v1/responses", "{\"model\":\"qwen4\",\"top_p\":0,\"input\":\"hi\"}");
    defer bad_resp.deinit(h.allocator);
    try std.testing.expectEqual(@as(u16, 400), bad_resp.status);

    const rmet = try h.sendHttp("GET", "/metrics", null);
    defer rmet.deinit(h.allocator);
    try std.testing.expectEqual(@as(u16, 200), rmet.status);
    try std.testing.expect(std.mem.indexOf(u8, rmet.body, "dmlx_requests_total") != null);
}
