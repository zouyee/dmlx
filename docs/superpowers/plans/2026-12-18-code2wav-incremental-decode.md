# Code2Wav Incremental Decode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Decode only new Qwen3-Omni codec frames while preserving whole-sequence waveform semantics, first-audio behavior, async overlap, tail flushing, and per-turn resource isolation.

**Architecture:** Keep `Code2WavModel.decodeFrames` as the whole-sequence reference and add a stateful internal decode path used by `SpeechStream` and `AsyncSpeechStream`. Each stream owns transformer K/V, causal-convolution histories, and transposed-convolution overlaps; the first version uses existing MLX concatenate/slice/array operations rather than a state pool or new Metal kernels.

**Tech Stack:** Zig 0.16, mlx-zig / mlx-c, Metal through MLX, Zig unit tests.

Design reference: `docs/superpowers/specs/2026-12-18-code2wav-incremental-decode-design.md`.

---

## File Structure

- Modify `src/models/qwen3_omni/code2wav.zig`: network primitives, per-stream codec state, whole/incremental model execution, synchronous/asynchronous stream scheduling, and focused unit tests.
- Modify `src/tests.zig` only if test registration needs adjustment; `qwen3_omni_code2wav_tests` is already registered.
- Modify `src/models/qwen3_omni/session.zig` only if `AsyncSpeechStream.flushTail` cannot enforce in-flight draining without changing its caller; prefer keeping the session unchanged.
- Reference `docs/superpowers/specs/2026-12-18-code2wav-incremental-decode-design.md` for acceptance criteria; update comments that describe left-context recomputation.

### Task 1: Transformer Window State

**Files:**
- Modify: `src/models/qwen3_omni/code2wav.zig:449-599`

- [x] **Step 1: Add failing mask and retention tests**

Add tests that construct positions around the window boundary and assert exact boolean rows:

```zig
test "code2wav attention window retains causal sliding positions" {
    const allocator = std.testing.allocator;
    const mask = try makeAttentionMask(allocator, 4, 4, 3);
    defer allocator.free(mask);
    try std.testing.expectEqualSlices(bool, &.{
        true,  true,  true,  false, false, false,
        false, true,  true,  true,  false, false,
        false, false, true,  true,  true,  false,
        false, false, false, true,  true,  true,
    }, mask);
}

test "code2wav history length is bounded by sliding window" {
    try std.testing.expectEqual(@as(usize, 0), retainedHistoryLength(0, 72));
    try std.testing.expectEqual(@as(usize, 71), retainedHistoryLength(96, 72));
    try std.testing.expectEqual(@as(usize, 71), retainedHistoryLength(1000, 72));
}
```

Define `makeAttentionMask(allocator, start_position, new_frames, sliding_window) ![]bool` to produce `new_frames * (min(start_position, sliding_window - 1) + new_frames)` entries in row-major query/key order. `retainedHistoryLength(total_frames, sliding_window)` returns `min(total_frames, sliding_window - 1)`.

- [x] **Step 2: Compile the focused test and observe the missing helpers**

Run:

```bash
MLX_C_PREFIX="$(brew --prefix mlx-c)" zig build test 2>&1 | tee /tmp/dmlx-code2wav-task1-red.log
```

Expected: compilation fails because `makeAttentionMask` and `retainedHistoryLength` are not defined.

- [x] **Step 3: Implement the helpers and a per-layer K/V owner**

Add:

```zig
const PreTransformerState = struct {
    keys: ?Array = null,
    values: ?Array = null,

    fn deinit(self: *PreTransformerState) void {
        if (self.keys) |*keys| keys.deinit();
        if (self.values) |*values| values.deinit();
        self.* = .{};
    }
};
```

Implement the two helpers exactly as specified above. Add a `PreTransformerLayer.forwardIncremental` variant whose additional inputs are `state: *PreTransformerState`, `start_position: usize`, and `sliding_window: usize`. It computes Q/K/V only for new frames, applies RoPE at `start_position`, attends against retained history plus new frames with `makeAttentionMask`, and replaces state K/V with the newest `sliding_window - 1` frames. For a one-frame cold call, use V as the attention result while still storing RoPE-transformed K and V.

- [x] **Step 4: Run transformer helper tests**

Run:

```bash
MLX_C_PREFIX="$(brew --prefix mlx-c)" zig build test
```

Expected: the two new tests and existing suite pass.

### Task 2: Stateful Convolution Primitives

**Files:**
- Modify: `src/models/qwen3_omni/code2wav.zig:180-447`

- [x] **Step 1: Add failing small-tensor causal-convolution parity tests**

Create test weights with known values, run the existing whole-window `CausalConv1d.forward`, then run the new stateful method with splits `(1, 2, 3)` and `(4, 2)`. Compare every output f32 element with a small tolerance and assert the retained history shape.

The state owner is:

```zig
const ConvHistory = struct {
    value: ?Array = null,

    fn deinit(self: *ConvHistory) void {
        if (self.value) |*value| value.deinit();
        self.value = null;
    }
};
```

Add `CausalConv1d.forwardIncremental(ctx, x_nlc, history: *ConvHistory) !Array`. Its padded input contains old history (zeros when cold), the new samples, and `(-new_length) % dilation` zero tail samples. It returns only `new_length` outputs and stores the last `(kernel_sz - 1) * dilation + 1 - stride` samples of old history plus new input.

- [x] **Step 2: Run the causal-convolution tests and observe failure**

Run:

```bash
MLX_C_PREFIX="$(brew --prefix mlx-c)" zig build test
```

Expected: compilation fails because `ConvHistory` and `forwardIncremental` are absent.

- [x] **Step 3: Implement causal-convolution history exchange**

Reuse the existing MLX convolution call and bias addition. Build cold zero history with `Array.zeros`, join history/new input using `shape_mod.concatenateAxis`, update history using `shape_mod.slice`, and ensure all temporary arrays have immediate `defer` or `errdefer`. Keep the existing `forward` behavior as a cold, single-call wrapper where practical.

- [x] **Step 4: Add failing transposed-convolution overlap tests**

Use a small non-symmetric weight and nonzero bias. Compare whole output against chunks `(1, 2, 3)` and `(4, 2)`, explicitly checking samples in the first overlap region of the second chunk. Define:

```zig
const TransConvOverlap = struct {
    value: ?Array = null,

    fn deinit(self: *TransConvOverlap) void {
        if (self.value) |*value| value.deinit();
        self.value = null;
    }
};
```

Add `CausalTransConv1d.forwardIncremental(ctx, x_nlc, overlap: *TransConvOverlap) !Array`.

- [x] **Step 5: Run the transposed-convolution tests and observe failure**

Run:

```bash
MLX_C_PREFIX="$(brew --prefix mlx-c)" zig build test
```

Expected: compilation fails because `TransConvOverlap` and its method are absent.

- [x] **Step 6: Implement overlap-add and rerun both convolution test groups**

For new length `L`, stride `S`, and overlap length `R = kernel_sz - S`, call `mlx_conv_transpose1d` without adding bias. Add previous overlap to raw output positions `[0, R)` when non-cold, save raw positions `[L*S, L*S+R)`, return raw positions `[0, L*S)` plus bias exactly once. Cold calls add no previous overlap.

Run:

```bash
MLX_C_PREFIX="$(brew --prefix mlx-c)" zig build test
```

Expected: whole and split convolution outputs agree within the test tolerance and all existing tests pass.

### Task 3: Whole and Incremental Model Execution

**Files:**
- Modify: `src/models/qwen3_omni/code2wav.zig:449-828`

- [x] **Step 1: Add a failing stream-state lifecycle test**

Instantiate `Code2WavStreamState` with eight transformer states, sixteen causal histories, and six transposed-convolution overlaps. Verify default position is zero and `deinit` is safe on an empty and a populated state under `std.testing.allocator` and MLX resource accounting.

The state layout is:

```zig
const Code2WavStreamState = struct {
    transformer: []PreTransformerState,
    conv_histories: [16]ConvHistory,
    transconv_overlaps: [6]TransConvOverlap,
    position: usize = 0,

    fn init(allocator: std.mem.Allocator, layers: usize) !Code2WavStreamState {
        const transformer = try allocator.alloc(PreTransformerState, layers);
        errdefer allocator.free(transformer);
        @memset(transformer, .{});
        return .{
            .transformer = transformer,
            .conv_histories = [_]ConvHistory{.{}} ** 16,
            .transconv_overlaps = [_]TransConvOverlap{.{}} ** 6,
        };
    }

    fn deinit(self: *Code2WavStreamState, allocator: std.mem.Allocator) void {
        for (self.transformer) |*state| state.deinit();
        allocator.free(self.transformer);
        for (&self.conv_histories) |*history| history.deinit();
        for (&self.transconv_overlaps) |*overlap| overlap.deinit();
        self.position = 0;
    }
};
```

Use an indexed traversal matching model execution order: upsample transconv/dwconv pairs, decoder input, then each decoder transconv and three residual conv1 histories, then final decoder conv. Kernel-size-one residual conv2 calls do not consume a state slot.

- [x] **Step 2: Run the lifecycle test and observe failure**

Run:

```bash
MLX_C_PREFIX="$(brew --prefix mlx-c)" zig build test
```

Expected: compilation fails because `Code2WavStreamState` is absent.

- [x] **Step 3: Factor shared embedding and PCM conversion, then implement incremental model forward**

Extract the existing frame-to-embedding code into `embedFrames(frames) !Array` and final waveform-to-owned-PCM code into `copyPcm(wav, expected_samples) ![]f32`. Both whole and incremental entry points call these helpers.

Implement `decodeIncremental(self, frames, state) ![]f32` by passing the new embeddings through `forwardIncremental`, final norm, stateful upsample blocks, stateful decoder input/blocks/output, then `copyPcm`. Increment `state.position` only after the complete output has evaluated successfully. Preserve `decodeFrames` for whole-sequence execution and add its explicit sliding-window mask when input length exceeds `cfg.sliding_window`.

- [x] **Step 4: Run model unit tests**

Run:

```bash
MLX_C_PREFIX="$(brew --prefix mlx-c)" zig build test
```

Expected: state lifecycle, primitive parity, and existing tests pass.

- [x] **Step 5: Run real-checkpoint whole/incremental parity diagnostic**

Use the locally installed Qwen3-Omni checkpoint and the existing dmlx model-loading path to compare whole output with `[1,25,...,tail]`, one-frame chunks, and irregular chunks. Record PCM lengths, bitwise match count, maximum absolute error, and allclose result at `rtol=2e-2, atol=2e-3`.

Expected: exact output lengths, finite clamped samples, bitwise parity for every cold one-shot split, and no greater whole-sequence deviation than the legacy 25-frame-left-context stream for multi-chunk splits. Record bitwise counts, maximum absolute error, and the number outside `rtol=2e-2, atol=2e-3`. If no checkpoint is locally available, record this as unverified and keep the unit-level real-MLX parity checks mandatory.

### Task 4: Synchronous and Asynchronous Stream Integration

**Files:**
- Modify: `src/models/qwen3_omni/code2wav.zig:831-1067`
- Modify if required: `src/models/qwen3_omni/session.zig:711-720`

- [x] **Step 1: Add failing scheduler tests for new-frame-only inputs**

Add a test-only `decode_hook: ?*const fn (*anyopaque, usize) void` plus `decode_hook_context: ?*anyopaque` to `SpeechStream`; production leaves both null. The hook receives each input frame count immediately before model decode. In the test, a small context struct appends counts to `std.ArrayList(usize)`. Drive a stream with 52 frames, call `flush`, and assert `expectEqualSlices(usize, &.{ 1, 25, 25, 1 }, counts.items)`. Assert emitted PCM chunk lengths equal `{1920, 48000, 48000, 1920}` and run a second fresh stream to verify its first count is again 1.

- [x] **Step 2: Run scheduler tests and observe the old `[1,26,50,26]` behavior**

Run:

```bash
MLX_C_PREFIX="$(brew --prefix mlx-c)" zig build test
```

Expected: the new frame-count assertion fails against the existing left-context implementation.

- [x] **Step 3: Integrate state into `SpeechStream`**

Add `codec_state: Code2WavStreamState` and initialize it in `SpeechStream.init`; make initialization fallible if necessary and update the two known callers. Replace `decodeUpTo` context slicing with `model.decodeIncremental(self.frames.items[self.emitted_frames..end_frame], &self.codec_state)`. Advance `emitted_frames` only after success. Remove `left_context_frames` and its stale comments. Deinitialize codec state in `SpeechStream.deinit`.

- [x] **Step 4: Move async jobs to new frames and exclusive stream state**

Replace worker `job_skip_samples` with `job_state: ?*Code2WavStreamState`. Dispatch only `frames[start..end_frame]`; the worker calls `local_model.decodeIncremental(frames, state)`. The synchronous thread-spawn fallback calls the same method. `flushTail` first calls `waitIdle`; if that returns previous PCM and the stream also has a tail, decode the tail and return one allocator-owned concatenation in previous/tail order, freeing both temporary buffers. If there is no tail, return the previous PCM directly. The existing session's separate `waitIdle` followed by `flushTail` remains valid and needs no change.

- [x] **Step 5: Run stream tests and the complete suite**

Run:

```bash
zig fmt build.zig src/models/qwen3_omni/code2wav.zig src/models/qwen3_omni/session.zig
MLX_C_PREFIX="$(brew --prefix mlx-c)" zig build test
```

Expected: frame counts are `[1,25,25,1]`, chunk sample counts match new-frame counts, sequential streams remain isolated, and the suite passes.

### Task 5: Final Verification and Delivery

**Files:**
- Verify all modified files.
- Update stale comments in `src/models/qwen3_omni/code2wav.zig` and any project documentation that describes 25-frame left-context recomputation.

- [x] **Step 1: Run formatting and standard checks**

```bash
zig fmt --check build.zig src/
MLX_C_PREFIX="$(brew --prefix mlx-c)" zig build test
MLX_C_PREFIX="$(brew --prefix mlx-c)" zig build -Doptimize=ReleaseFast
```

Expected: all commands exit 0.

- [x] **Step 2: Run real Metal end-to-end A/B**

With the same local Qwen3-Omni checkpoint and input, compare the previous binary and the new binary in interleaved runs. Capture first-audio latency, steady Code2Wav batch time, total PCM samples, playback underruns, and resident memory. Preserve raw output artifacts under the repository's existing benchmark artifact conventions.

Expected: complete audio and no lifecycle errors; report measured timings without claiming an unmeasured speedup.

- [x] **Step 3: Check the final workspace**

```bash
git diff --check
git status --short
```

Remove only temporary logs or outputs created by this implementation that are not deliverables. Summarize code changes, test results, numerical parity, measured performance, and any unavailable hardware/checkpoint verification.
