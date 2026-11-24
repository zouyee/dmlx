const std = @import("std");
const c = @import("mlx").c;
const ops = @import("mlx").ops;
const accept_gpu = @import("engine/accept_gpu.zig");

pub fn main(init: std.process.Init) !void {
    const allocator = std.heap.c_allocator;
    c.initErrorHandler();
    const stream = c.c.mlx_default_gpu_stream_new();
    defer _ = c.c.mlx_stream_free(stream);
    const ctx = ops.EagerContext.initWithStream(allocator, .{ .inner = stream });

    var stdout_buffer: [4096]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writer(init.io, &stdout_buffer);
    try accept_gpu.runBenchmark(allocator, ctx, &stdout_writer.interface);
}
