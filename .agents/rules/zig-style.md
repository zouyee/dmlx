# Zig Style Guide (dmlx)

## Project & License

- **Project**: `dmlx` — native Apple Silicon LLM inference engine and server in Zig (0.16+) + Metal / MLX / ANE.
- **License**: Apache-2.0 — maintain Apache-2.0 license and repository provenance notice compatibility on all contributions.

## Build Requirements

Before ANY commit:
```bash
zig fmt build.zig src/
MLX_C_PREFIX="$(brew --prefix mlx-c)" zig build -Doptimize=ReleaseFast
MLX_C_PREFIX="$(brew --prefix mlx-c)" zig build test
```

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
- NO empty catch blocks (`catch {}`) — handle the error, log a warning, or explain why ignoring is intentional.
- NO silent error suppression (`_ = try ...` or swallowing failures that leave state inconsistent).
- Validate untrusted sizes/indices before `@intCast`, `@alignCast`, or `@memcpy`.

### Memory Management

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
- Avoid fixed-size stack buffers for unbounded formatted strings (e.g., generated Metal/JSON); use `allocPrint` or growable buffers.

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

## Checklist Before Commit

- [ ] `zig fmt --check build.zig src/` passes
- [ ] `zig build -Doptimize=ReleaseFast` passes
- [ ] `zig build test` passes (0 failed)
- [ ] No empty `catch {}` blocks
- [ ] No new `// ===...` section separators
- [ ] Every allocation paired with `defer` / `errdefer`
- [ ] Apache-2.0 license maintained
