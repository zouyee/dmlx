# Zig Style Guide (dmlx)

## Project & License

- **Project**: `dmlx` — Zero-MLX native Apple Silicon LLM inference engine and server in Zig (0.16+) + Metal / ANE / CPU SME (0 `.c` files; 4 thin Objective-C Apple-framework leaf shims).
- **License**: Apache-2.0 — preserve the canonical repository provenance notice (`https://github.com/zouyee/dmlx`) in all source headers and contributions.

## Build Requirements

Before ANY commit:
```bash
zig fmt --check build.zig src/
zig build check-invariants
zig build check-shaders
zig build -Doptimize=ReleaseFast
zig build test
```

If any `.metal`, `.m`, `.h`, or `src/metal_infer/*.zig` / `src/models/deepseek_v4/*.zig` file changed, also run:
```bash
bash scripts/run_kernel_tests.sh
bash scripts/run_mla_attention_test.sh
```

Never pass `-Dtest-filter` to `zig build test` (filtering strips exported C-ABI symbols referenced by link units); use `zig build test-core` for fast inner-loop verification.

## Code Style (Zig Stdlib Conventions)

### Naming Conventions

| Element | Convention | Example |
|---------|------------|---------|
| Types/Structs | `PascalCase` | `HttpClient`, `ApiError`, `ServerConfig` |
| Functions/Methods | `camelCase` | `init()`, `deinit()`, `fromJson()` |
| Enum variants | `snake_case` | `.openai`, `.anthropic`, `.waiting` |
| Constants | `snake_case` | `default_timeout`, `max_decode_dim` |
| Type aliases | `PascalCase` | `FinishReason`, `RequestPhase` |

### Module Structure (Zig Stdlib Style)

```zig
const std = @import("std");

pub const Foo = struct { ... };

pub const Bar = enum { ... };

pub fn init(...) !Foo { ... }
```

**Rules**:
- NO decorative section separators (`// ================`) in new or modified code.
- Keep module doc comments concise and purposeful; `///` doc comments on public APIs explain *why* and constraints, not *what*.
- Keep modules minimal and clean like Zig stdlib.

### Error Handling

```zig
// Use try for error propagation
const result = try someFunction();

// Handle specific errors explicitly
something() catch |err| switch (err) {
    error.FileNotFound => ...,
    else => return err,
};
```

**Hard Rules**:
- NO empty catch blocks (`catch {}` or `else |_| {}` on operational paths) — handle the error, log a warning, or document why a fallback is intentional.
- NO silent error suppression (`_ = try ...` or swallowing failures that leave state inconsistent).
- Validate untrusted or signed sizes/indices before `@intCast`, `@alignCast`, or `@memcpy`, and compute byte offsets in `usize` (never `u32` multiplication for `pos * dim * elem_size`).

### Memory, Metal/ANE Handles & Concurrency

```zig
pub fn create(allocator: std.mem.Allocator, original: []const u8) !Result {
    var list: std.ArrayList(u8) = .empty;
    defer list.deinit(allocator);

    const duplicated = try allocator.dupe(u8, original);
    errdefer allocator.free(duplicated);

    return .{ .data = duplicated };
}
```

- Pair every allocation with `defer` or `errdefer` immediately on the next line.
- **Metal/ANE shim `+1` handles**: Every retained handle returned by `metal_shim` (`dmlx_mtl_*`) or `ane_shim` (`dmlx_ane_shim_*`) must be released via `defer shim.release(&h)` (or freed in `deinit`) across both normal and error paths. Unregister buffers from `DmlxMetalRuntime` / `MTLResidencySet` BEFORE releasing them.
- **Zero-init rollback arrays**: Any struct field or slice iterated by `deinit`/`errdefer` must be zero-initialized (`null` / `.{}`), never `undefined`.
- **Avoid stack buffer aliasing**: Never reuse a single stack formatting buffer across loop iterations when an earlier slice reference stays live (e.g., generated MIL/JSON); use growable buffers or explicit index formatting.
- **Darwin pthread init**: Struct/static `pthread_mutex_t` and `pthread_cond_t` must initialize with `std.c.PTHREAD_MUTEX_INITIALIZER` / `std.c.PTHREAD_COND_INITIALIZER` (never `.{}` on macOS, which returns `EINVAL`).
- **Pure-ASCII `.metal` shaders**: Every `src/metal_infer/shaders/*.metal` file must be 100% ASCII (no UTF-8 dashes or symbols in comments) and registered in `src/metal_infer/shaders.zig` (`all_shaders`).

### Testing Patterns

```zig
test "describe expected behavior" {
    const result = try functionUnderTest();
    try std.testing.expectEqual(@as(i32, 42), result);
}

test "error case" {
    try std.testing.expectError(error.NotFound, functionThatFails());
}
```

- **macOS 27 + Zig 0.16.0 multi-threaded test rule**: Any test that allocates/frees inside spawned worker threads must use `std.heap.DebugAllocator(.{ .stack_trace_frames = 0 })` (and verify `dba.deinit() == .ok`) to keep leak detection without hitting Zig 0.16's MachO unwinder deadlock.
- Prefer real integration tests (toy safetensors/GGUF tensors, temporary directories, socketpairs) over mocks.

## Checklist Before Commit

- [ ] `zig fmt --check build.zig src/` passes
- [ ] `zig build check-shaders` passes
- [ ] `zig build -Doptimize=ReleaseFast` passes
- [ ] `zig build test` passes (0 failed)
- [ ] No empty `catch {}` blocks
- [ ] No new `// ===...` section separators
- [ ] Every allocation and `+1` Metal/ANE handle paired with `defer` / `errdefer` / `deinit`
- [ ] `src/` keeps 0 `.c` files and only the 4 thin leaf `.m` shims
- [ ] Apache-2.0 license and provenance header maintained
