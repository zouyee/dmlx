# Software Design Philosophy

Based on John Ousterhout's *A Philosophy of Software Design*.

## Core Thesis

**The core challenge of software design is managing complexity.**

## Key Principles

### 1. Deep Modules > Shallow Modules

- **Deep module**: simple interface, rich implementation (good)
- **Shallow module**: complex interface, does very little (bad)

Unix file I/O is deep: 5 syscalls expose a powerful filesystem.
Java I/O is shallow: requires composing multiple stream classes.

### 2. Define Errors Out of Existence

- Reduce exception handling by redesigning semantics
- `unset(key)` succeeds even if key doesn't exist
- `substring(start, end)` auto-clips out-of-bounds
- Prefer masking/aggregation over propagating exceptions

### 3. Pull Complexity Downward

- When complexity is unavoidable, absorb it in the module
- Don't push hard decisions to callers
- Developers > Users (suffer so users don't)

### 4. Information Hiding

- Each module encapsulates design decisions
- Don't leak the same decision across multiple modules
- Split by information hiding, not by execution order

### 5. Comments Capture WHY, Not WHAT

- Comments describe constraints, side effects, design decisions
- Don't repeat what the code already shows
- Write interface comments BEFORE implementation

### 6. Architecture-First Multi-Model Coverage

- Before implementing any memory, KV-cache, attention, I/O, or speculative-decoding optimization, map its applicability across **all flagship model families** (`Qwen4`, `Qwen3.8`, `Inkling-2-Mini`, `Muse-Glimmer-1.5`, `Gemma 4`, `Qwen3-Omni`, `DeepSeek V4`, and the declarative `Generic` / GGUF adapter) first.
- Push shared mechanics downward into **model-agnostic core modules** (e.g. `src/kvcache/`, `src/engine/`, `src/models/common/`, `src/metal_infer/`) and keep per-model integration as thin adapters.
- Avoid one-off single-model hacks that create misaligned optimizations, incomplete model coverage, or duplicated engineering work; explicitly state which models are covered now vs. queued next and why.
- **Never sacrifice single-model peak performance for artificial abstraction**: keep model-specific Metal kernels, layout tricks, and hardware fast-paths (e.g., QSA, GDN, MLA, ANE, DSpine, DFlash2) in thin per-model adapters while sharing the underlying infrastructure.

### 7. Pure-Zig Orchestration & Thin Apple-Framework Boundary

- Maintain `0` `.c` files under `src/` and strictly limit Objective-C to the 4 thin Apple-framework leaf shims (`metal_shim.m`, `ane_shim.m`, `imageio_decode.m`, `macos_tts.m`).
- Implement all new model engines, runtime orchestration, KV management, and ANE MIL generation in pure Zig backed by standalone pure-ASCII `.metal` shaders in `src/metal_infer/shaders/` (embedded via `shaders.zig`).
- Prefer the zero-kernel declarative path (`GenericNativeRunner` + `DmlxGraphEngine` + `TensorStore`) for standard GQA architectures before creating a dedicated `*_verify.zig` engine.

## Red Flags

| Signal | Meaning |
|--------|---------|
| Shallow Module | Interface as complex as implementation |
| Information Leakage | Same decision in multiple modules |
| Pass-Through Method | Method just forwards to another |
| Vague Name | Name too generic (`data`, `result`, `tmp`) |
| Comment Repeats Code | Waste of space |
| Single-Model Silo | Optimization duplicated or locked to one model when it belongs in shared infrastructure |

## Design It Twice

For any important decision, conceive at least two approaches before choosing.

## Checklist

- [ ] Is this module deep (simple interface, rich impl)?
- [ ] Can errors be defined out of existence?
- [ ] Is complexity pushed to callers?
- [ ] Does this comment explain WHY, not WHAT?
- [ ] Are names precise and consistent?
- [ ] Did we audit multi-model coverage (`Qwen4` / `Qwen3.8` / `Inkling` / `Muse` / `Gemma 4` / `Qwen3-Omni` / `DeepSeek V4` / `Generic`) and put shared logic in model-agnostic pure-Zig modules?
- [ ] Did we preserve the language boundary (`0` `.c` files, 4 thin leaf `.m` shims, pure-ASCII `.metal` shaders)?
