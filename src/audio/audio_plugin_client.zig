// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

//! Zero-MLX persistent subprocess client for the `dmlx-audio` sidecar plugin.
//!
//! Isolates MLX-backed Whisper STT and Kokoro TTS inside a separate `dmlx-audio`
//! process communicating over newline-delimited JSON on stdin/stdout pipes.
//! This removes `libmlx`/`libmlxc` from the main inference process and eliminates
//! GPU command-queue contention between audio models and the main LLM.

const std = @import("std");
const posix = std.c;

extern "c" fn _NSGetExecutablePath(buf: [*]u8, bufsize: *u32) c_int;
extern "c" fn execv(path: [*:0]const u8, argv: [*:null]const ?[*:0]const u8) c_int;
extern "c" fn clock_gettime_nsec_np(clock_id: c_int) u64;

const CLOCK_UPTIME_RAW: c_int = 8;
const F_SETNOSIGPIPE: c_int = 73; // macOS <sys/fcntl.h>

const plugin_timeout_ms: i32 = 120_000;

fn setCloexecAndNoSigpipe(fd: posix.fd_t, disable_sigpipe: bool) void {
    _ = posix.fcntl(fd, posix.F.SETFD, @as(c_int, posix.FD_CLOEXEC));
    if (disable_sigpipe) {
        _ = posix.fcntl(fd, F_SETNOSIGPIPE, @as(c_int, 1));
    }
}

var g_mu: posix.pthread_mutex_t = posix.PTHREAD_MUTEX_INITIALIZER;
var g_worker: PluginWorker = .{};

pub const PluginWorker = struct {
    pid: posix.pid_t = -1,
    stdin_fd: posix.fd_t = -1,
    stdout_fd: posix.fd_t = -1,
    bin_buf: [512]u8 = undefined,
    bin_len: usize = 0,

    pub fn isAliveFor(self: *const PluginWorker, bin_path: []const u8) bool {
        return self.pid > 0 and self.stdin_fd >= 0 and self.stdout_fd >= 0 and
            std.mem.eql(u8, self.bin_buf[0..self.bin_len], bin_path);
    }

    pub fn shutdown(self: *PluginWorker) void {
        if (self.stdin_fd >= 0) {
            _ = posix.close(self.stdin_fd);
            self.stdin_fd = -1;
        }
        if (self.stdout_fd >= 0) {
            _ = posix.close(self.stdout_fd);
            self.stdout_fd = -1;
        }
        if (self.pid > 0) {
            _ = posix.kill(self.pid, posix.SIG.TERM);
            var status: c_int = 0;
            while (true) {
                const rc = posix.waitpid(self.pid, &status, 0);
                if (rc < 0 and posix._errno().* == @intFromEnum(posix.E.INTR)) continue;
                break;
            }
            self.pid = -1;
        }
        self.bin_len = 0;
    }

    pub fn start(self: *PluginWorker, bin_path: []const u8) !void {
        self.shutdown();
        if (bin_path.len == 0 or bin_path.len >= self.bin_buf.len) return error.PathTooLong;

        var in_pipe: [2]posix.fd_t = undefined;
        var out_pipe: [2]posix.fd_t = undefined;
        if (posix.pipe(&in_pipe) != 0) return error.PipeFailed;
        errdefer {
            _ = posix.close(in_pipe[0]);
            _ = posix.close(in_pipe[1]);
        }
        if (posix.pipe(&out_pipe) != 0) return error.PipeFailed;
        errdefer {
            _ = posix.close(out_pipe[0]);
            _ = posix.close(out_pipe[1]);
        }

        var path_z: [512:0]u8 = undefined;
        @memcpy(path_z[0..bin_path.len], bin_path);
        path_z[bin_path.len] = 0;

        const pid = posix.fork();
        if (pid < 0) return error.ForkFailed;
        if (pid == 0) {
            _ = posix.dup2(in_pipe[0], 0);
            _ = posix.dup2(out_pipe[1], 1);
            _ = posix.close(in_pipe[0]);
            _ = posix.close(in_pipe[1]);
            _ = posix.close(out_pipe[0]);
            _ = posix.close(out_pipe[1]);

            const argv = [_:null]?[*:0]const u8{
                @ptrCast(&path_z),
                null,
            };
            _ = execv(@ptrCast(&path_z), &argv);
            posix._exit(127);
        }

        _ = posix.close(in_pipe[0]);
        _ = posix.close(out_pipe[1]);
        setCloexecAndNoSigpipe(in_pipe[1], true);
        setCloexecAndNoSigpipe(out_pipe[0], false);
        self.pid = pid;
        self.stdin_fd = in_pipe[1];
        self.stdout_fd = out_pipe[0];
        @memcpy(self.bin_buf[0..bin_path.len], bin_path);
        self.bin_len = bin_path.len;
    }

    pub fn requestLine(self: *PluginWorker, allocator: std.mem.Allocator, req_json_line: []const u8) ![]u8 {
        if (self.stdin_fd < 0 or self.stdout_fd < 0) return error.WorkerNotRunning;
        try writeAllFd(self.stdin_fd, req_json_line);
        return readLineTimeout(allocator, self.stdout_fd, plugin_timeout_ms);
    }
};

fn writeAllFd(fd: posix.fd_t, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const n = posix.write(fd, data[off..].ptr, data.len - off);
        if (n < 0) {
            if (posix._errno().* == @intFromEnum(posix.E.INTR)) continue;
            return error.BrokenPipe;
        }
        if (n == 0) return error.BrokenPipe;
        off += @intCast(n);
    }
}

fn readLineTimeout(allocator: std.mem.Allocator, fd: posix.fd_t, timeout_ms: i32) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    const deadline_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) +
        @as(u64, @intCast(@max(timeout_ms, 1))) * 1_000_000;
    var pfd = [_]posix.pollfd{.{ .fd = fd, .events = posix.POLL.IN, .revents = 0 }};
    var ch: [1]u8 = undefined;
    while (true) {
        const now_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (now_ns >= deadline_ns) return error.PluginTimeout;
        const rem_ms: i32 = @intCast(@min((deadline_ns - now_ns + 999_999) / 1_000_000, @as(u64, std.math.maxInt(i32))));
        const rc = posix.poll(&pfd, 1, rem_ms);
        if (rc == 0) return error.PluginTimeout;
        if (rc < 0) {
            if (posix._errno().* == @intFromEnum(posix.E.INTR)) continue;
            return error.PollFailed;
        }
        const n = posix.read(fd, &ch, 1);
        if (n < 0) {
            if (posix._errno().* == @intFromEnum(posix.E.INTR)) continue;
            return error.PluginEof;
        }
        if (n == 0) return error.PluginEof;
        if (ch[0] == '\n') break;
        if (out.items.len >= 4 * 1024 * 1024) return error.ResponseTooLarge;
        try out.append(allocator, ch[0]);
    }
    return out.toOwnedSlice(allocator);
}

fn fileExecutable(path_z: [*:0]const u8) bool {
    return posix.access(path_z, posix.X_OK) == 0;
}

/// Resolve the `dmlx-audio` plugin binary path:
///   1. `DMLX_AUDIO_PLUGIN` environment variable (if set and executable),
///   2. sibling `dmlx-audio` next to the running `dmlx` executable.
pub fn resolvePluginBinary(allocator: std.mem.Allocator) ?[]u8 {
    if (posix.getenv("DMLX_AUDIO_PLUGIN")) |env_z| {
        const env_s = std.mem.span(env_z);
        if (env_s.len > 0) {
            if (std.mem.eql(u8, env_s, "0") or std.mem.eql(u8, env_s, "off")) return null;
            if (fileExecutable(env_z)) {
                return allocator.dupe(u8, env_s) catch null;
            }
        }
    }

    var exe_buf: [1024]u8 = undefined;
    var sz: u32 = exe_buf.len;
    if (_NSGetExecutablePath(&exe_buf, &sz) != 0) return null;
    const exe_slice = std.mem.sliceTo(&exe_buf, 0);
    const dir = std.fs.path.dirname(exe_slice) orelse return null;
    const cand = std.fmt.allocPrint(allocator, "{s}/dmlx-audio\x00", .{dir}) catch return null;
    defer allocator.free(cand);
    const cand_z: [*:0]const u8 = @ptrCast(cand.ptr);
    if (fileExecutable(cand_z)) {
        return allocator.dupe(u8, cand[0 .. cand.len - 1]) catch null;
    }
    return null;
}

fn appendJsonStr(out: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            else => {
                if (ch < 0x20) {
                    var esc: [6]u8 = undefined;
                    const txt = std.fmt.bufPrint(&esc, "\\u{x:0>4}", .{ch}) catch unreachable;
                    try out.appendSlice(allocator, txt);
                } else {
                    try out.append(allocator, ch);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

pub fn shutdownGlobal() void {
    _ = posix.pthread_mutex_lock(&g_mu);
    defer _ = posix.pthread_mutex_unlock(&g_mu);
    g_worker.shutdown();
}

/// Run STT via the `dmlx-audio` sidecar plugin. Returns `null` if no plugin binary is available.
pub fn transcribeFile(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    audio_path: []const u8,
    language: ?[]const u8,
    translate: bool,
) !?[]u8 {
    const bin_path = resolvePluginBinary(allocator) orelse return null;
    defer allocator.free(bin_path);

    var req: std.ArrayList(u8) = .empty;
    defer req.deinit(allocator);
    try req.appendSlice(allocator, "{\"op\":\"stt\",\"model_dir\":");
    try appendJsonStr(&req, allocator, model_dir);
    try req.appendSlice(allocator, ",\"audio\":");
    try appendJsonStr(&req, allocator, audio_path);
    if (language) |lang| {
        try req.appendSlice(allocator, ",\"language\":");
        try appendJsonStr(&req, allocator, lang);
    }
    try req.appendSlice(allocator, if (translate) ",\"translate\":true}\n" else ",\"translate\":false}\n");

    const resp_line = blk: {
        _ = posix.pthread_mutex_lock(&g_mu);
        defer _ = posix.pthread_mutex_unlock(&g_mu);
        if (!g_worker.isAliveFor(bin_path)) {
            g_worker.start(bin_path) catch return error.PluginStartFailed;
        }
        break :blk g_worker.requestLine(allocator, req.items) catch |err| {
            g_worker.shutdown();
            return err;
        };
    };
    defer allocator.free(resp_line);

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, resp_line, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidPluginResponse;
    const obj = parsed.value.object;
    const ok_val = obj.get("ok") orelse return error.InvalidPluginResponse;
    if (ok_val != .bool or !ok_val.bool) return error.PluginRequestFailed;
    const text_val = obj.get("text") orelse return error.InvalidPluginResponse;
    if (text_val != .string) return error.InvalidPluginResponse;
    return try allocator.dupe(u8, text_val.string);
}

/// Run TTS via the `dmlx-audio` sidecar plugin, writing 24 kHz mono PCM16-LE to `out_pcm_path`.
/// Returns `false` if no plugin binary is available.
pub fn synthesizeToPcm24kFile(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    text: []const u8,
    voice: []const u8,
    speed: f32,
    out_pcm_path: []const u8,
) !bool {
    const bin_path = resolvePluginBinary(allocator) orelse return false;
    defer allocator.free(bin_path);

    var req: std.ArrayList(u8) = .empty;
    defer req.deinit(allocator);
    try req.appendSlice(allocator, "{\"op\":\"tts\",\"model_dir\":");
    try appendJsonStr(&req, allocator, model_dir);
    try req.appendSlice(allocator, ",\"text\":");
    try appendJsonStr(&req, allocator, text);
    try req.appendSlice(allocator, ",\"voice\":");
    try appendJsonStr(&req, allocator, voice);
    var spd_buf: [32]u8 = undefined;
    const spd_s = try std.fmt.bufPrint(&spd_buf, ",\"speed\":{d:.3},\"out_pcm\":", .{speed});
    try req.appendSlice(allocator, spd_s);
    try appendJsonStr(&req, allocator, out_pcm_path);
    try req.appendSlice(allocator, "}\n");

    const resp_line = blk: {
        _ = posix.pthread_mutex_lock(&g_mu);
        defer _ = posix.pthread_mutex_unlock(&g_mu);
        if (!g_worker.isAliveFor(bin_path)) {
            g_worker.start(bin_path) catch return error.PluginStartFailed;
        }
        break :blk g_worker.requestLine(allocator, req.items) catch |err| {
            g_worker.shutdown();
            return err;
        };
    };
    defer allocator.free(resp_line);

    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, resp_line, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const obj = parsed.value.object;
    const ok_val = obj.get("ok") orelse return false;
    return ok_val == .bool and ok_val.bool;
}

test "PluginWorker JSON-line round-trip and clean shutdown with real subprocess" {
    const allocator = std.testing.allocator;
    const script_path = "/tmp/dmlx_test_audio_plugin.sh";
    {
        const path_z = try allocator.dupeZ(u8, script_path);
        defer allocator.free(path_z);
        const fd = posix.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(c_uint, 0o755));
        try std.testing.expect(fd >= 0);
        defer _ = posix.close(fd);
        const body =
            "#!/bin/sh\n" ++
            "while IFS= read -r line; do\n" ++
            "  printf '{\"ok\":true,\"text\":\"echo_ok\"}\\n'\n" ++
            "done\n";
        try writeAllFd(fd, body);
    }
    defer {
        const path_z = allocator.dupeZ(u8, script_path) catch unreachable;
        defer allocator.free(path_z);
        _ = posix.unlink(path_z.ptr);
    }

    var worker: PluginWorker = .{};
    defer worker.shutdown();
    try worker.start(script_path);
    try std.testing.expect(worker.isAliveFor(script_path));

    const resp = try worker.requestLine(allocator, "{\"op\":\"ping\"}\n");
    defer allocator.free(resp);
    try std.testing.expectEqualStrings("{\"ok\":true,\"text\":\"echo_ok\"}", resp);

    worker.shutdown();
    try std.testing.expect(!worker.isAliveFor(script_path));
}
