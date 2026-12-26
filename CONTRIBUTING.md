# Contributing to dmlx

Thank you for contributing to `dmlx` — a Zero-MLX native Apple Silicon LLM
inference engine and server written in Zig (0.16+) with pure-Zig Metal/ANE
orchestration, standalone `.metal` shaders, and 4 thin Objective-C
Apple-framework leaf shims.

## Development Setup

Requirements:
- macOS on Apple Silicon (arm64)
- Xcode Command Line Tools (`xcrun metal`, Metal / CoreML / Accelerate frameworks)
- Zig 0.16.0+

```bash
# Clone
git clone https://github.com/zouyee/dmlx.git
cd dmlx

# Build (ReleaseFast)
zig build -Doptimize=ReleaseFast

# Fast native unit test loop
zig build test-native-only

# Full test suite & shader checks
zig fmt --check build.zig src/
zig build check-shaders
zig build test
bash scripts/run_kernel_tests.sh
bash scripts/run_mla_attention_test.sh
```

Never pass `-Dtest-filter` to `zig build test` (it strips exported C-ABI symbols
referenced by link units).

## Architecture & Code Style

Read these before opening a PR:
- [`.agents/rules/design-philosophy.md`](.agents/rules/design-philosophy.md) — deep modules, information hiding, multi-model coverage, and the pure-Zig language boundary (`0` `.c` files, 4 thin leaf `.m` shims).
- [`.agents/rules/zig-style.md`](.agents/rules/zig-style.md) — Zig stdlib naming (`PascalCase` types, `camelCase` functions, `snake_case` constants/enums), zero empty `catch {}`, `defer`/`errdefer` pairing for memory and `+1` Metal/ANE handles, Darwin `PTHREAD_*_INITIALIZER`, and macOS 27 multi-threaded test allocator discipline.
- [`docs/MODEL_ADAPTATION_GUIDE.md`](docs/MODEL_ADAPTATION_GUIDE.md) — blueprint for bringing up new models, drafters, and multimodal towers.

## Adding a New Model or Kernel

1. **Standard GQA models (Safetensors or GGUF)**: Prefer the zero-kernel declarative path in `src/models/generic/adapter.zig` (`GenericNativeRunner` + `DmlxGraphEngine` + `TensorStore`).
2. **Custom architectures**: Add a pure-Zig single-CB engine (`src/metal_infer/<arch>_verify.zig`) and standalone pure-ASCII shader (`src/metal_infer/shaders/<arch>_verify.metal`), register the shader in `src/metal_infer/shaders.zig` (`all_shaders`) and C-ABI exports in `src/metal_infer/shared_ops_exports.zig`, and register adapter invariants in `src/tests/p0_invariants_tests.zig`.
3. **Tests**: Add deterministic unit tests using tiny synthetic safetensors/GGUF tensors, temporary directories, or socketpairs (never download weights in unit tests) and register them in `src/tests.zig` / `src/native_tests.zig`.

## Pull Requests

1. Keep changes scoped and commit-clean.
2. Add deterministic tests for every new behavior or bug fix.
3. Ensure `zig fmt --check build.zig src/`, `zig build check-shaders`, `zig build -Doptimize=ReleaseFast`, `zig build native-only -Doptimize=ReleaseFast`, and `zig build test` all pass.
4. For performance claims, attach raw benchmark JSON artifacts and run same-session A/B comparisons.

## License & Attribution

By contributing to `dmlx`, you agree that your contributions will be licensed
under the Apache License, Version 2.0 in the root directory of this source tree
(see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
