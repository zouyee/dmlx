# Inkling 2 Mini Vision Input Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Serve Inkling 2 Mini image inputs through CLI and OpenAI-compatible requests, for both plain generation and single-draft DFlash2, without changing text decode behavior.

**Architecture:** Add model-specific image inspection and placeholder formatting to the existing VisionOps interface. Implement Inkling's official 40-pixel processor and 23-layer BF16 ViT with MLX arrays, splice projector rows after normalized token embedding, and reuse the existing text/DFlash2 state machines.

**Tech Stack:** Zig 0.16, mlx-c/MLX, stb_image, macOS ImageIO, Python only for an independent official-MLX oracle.

**Constraints:** Work only in `/Users/zouyee/work/code/dmlx/.worktrees/inkling-2-mini-dflash2`. Do not commit, push, upload models, or modify TensorFold. Preserve the single-draft DFlash2 cap.

---

## File map

- Create `src/vision/inkling2_preprocess.zig`: official RGB/alpha/padding/patch preprocessing and table unit tests.
- Create `src/vision/inkling2_vit.zig`: borrowed-weight Inkling vision tower and toy/real-weight tests.
- Modify `src/vision/imageio_decode.m`: add RGBA decode while retaining RGB behavior.
- Modify `src/generation.zig`: `VisionImageInfo`, `VisionBlockFormat`, and `VisionOps.inspectImage`.
- Modify `src/vision_prompt.zig`: model-specific block formatting.
- Modify `src/server/openai.zig`: inspection-based counting and format-aware inserts.
- Modify `src/tokenizer/chat_template.zig`: Inkling image-part rendering.
- Modify `src/models/inkling2_loader.zig`: root `image_token_id` and vision geometry parsing.
- Modify `src/models/inkling2.zig`: post-embedding feature splice and shared prefill implementation.
- Modify `src/models/inkling2_adapter.zig`: lazy tower, VisionOps, and DFlash2 vision prefill.
- Modify `src/model_registry.zig`: Qwen `inspectImage` adapter.
- Modify `src/tests.zig`: register the new test modules.
- Create `scripts/inkling2_vision_oracle_dump.py`: independent official-MLX expected-feature generator.
- Create `src/test_inkling2_vision_oracle.zig` and modify `build.zig`: isolated real-checkpoint oracle runner.

### Task 1: Model-specific prompt formatting and image inspection

**Files:** `src/generation.zig`, `src/vision_prompt.zig`, `src/server/openai.zig`, `src/model_registry.zig`, `src/tokenizer/chat_template.zig`.

- [x] **Step 1: Add failing format and rendering tests**

Add tests that construct `.qwen38` and `.inkling2` `VisionOps` values and assert these exact blocks:

```zig
var qwen_block = std.ArrayList(u8).empty;
defer qwen_block.deinit(allocator);
try vision_prompt.appendImageBlock(&qwen_block, allocator, .qwen38, 2);
try std.testing.expectEqualStrings(
    "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>",
    qwen_block.items,
);
var inkling_block = std.ArrayList(u8).empty;
defer inkling_block.deinit(allocator);
try vision_prompt.appendImageBlock(&inkling_block, allocator, .inkling2, 2);
try std.testing.expectEqualStrings(
    "<|content_image|><|unused_200054|><|unused_200054|>",
    inkling_block.items,
);
```

Add an Inkling chat-template test with image block plus `Describe it` and require:

```text
<|message_user|><|content_image|><|unused_200054|><|unused_200054|><|end_message|><|message_user|><|content_text|>Describe it<|end_message|>
```

Assert the same image block in an assistant message returns `error.InklingImageRoleNotSupported`, and existing text-only Inkling/Qwen tests remain unchanged.

- [x] **Step 2: Run the focused tests and confirm compilation fails on the new API**

Run: `MLX_C_PREFIX=/opt/homebrew zig build test`

Expected: FAIL because `VisionBlockFormat`, `inspectImage`, and Inkling image-part rendering do not exist.

- [x] **Step 3: Implement the small shared API**

Use these types and defaults so existing adapters remain source-compatible except for the required inspector:

```zig
pub const VisionBlockFormat = enum { qwen38, inkling2 };
pub const VisionImageInfo = struct { block: [3]i32, n_pads: usize };

pub const VisionOps = struct {
    image_token_id: u32,
    block_format: VisionBlockFormat = .qwen38,
    inspectImage: *const fn (*anyopaque, VisionImage) anyerror!VisionImageInfo,
    processImage: *const fn (*anyopaque, VisionImage) anyerror!VisionImageOut,
    prefill: *const fn (*anyopaque, []const u32, VisionData) anyerror!Array,
};
```

Export one shared formatter from `vision_prompt.zig`:

```zig
pub fn appendImageBlock(
    buf: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    format: generation.VisionBlockFormat,
    n_pads: usize,
) !void {
    switch (format) {
        .qwen38 => {
            try buf.appendSlice(allocator, "<|vision_start|>");
            for (0..n_pads) |_| try buf.appendSlice(allocator, "<|image_pad|>");
            try buf.appendSlice(allocator, "<|vision_end|>");
        },
        .inkling2 => {
            try buf.appendSlice(allocator, "<|content_image|>");
            for (0..n_pads) |_| try buf.appendSlice(allocator, "<|unused_200054|>");
        },
    }
}
```

Pass `vops.block_format` through `processImages` and `buildVisionInserts`. Qwen `inspectImage` returns its preprocessed merge-divided grid and `n_image_pad`. `countPromptTokens` calls the vtable inspector and never imports an Inkling preprocessor.

Add `has_vision: bool = false` to `ChatMessage`; the CLI/server image-assembly paths set it only for messages containing generated image inserts. In `applyInkling`, scan for `<|content_image|>` only when `msg.has_vision` is true. Reject non-user roles with that flag, emit role + image block + `<|end_message|>` for each block, and emit the remaining text through the existing `<|content_text|>` branch. Marker-like literal text with `has_vision=false` stays unchanged.

- [x] **Step 4: Run prompt/tokenizer tests**

Run: `MLX_C_PREFIX=/opt/homebrew zig build test`

Run: `MLX_C_PREFIX=/opt/homebrew zig build test`

Expected: PASS, including Qwen's original block strings and text-only Inkling output.

### Task 2: Official Inkling image preprocessing

**Files:** `src/vision/inkling2_preprocess.zig`, `src/vision/imageio_decode.m`, `src/tests.zig`.

- [x] **Step 1: Write failing processor tests**

Cover a 41×1 RGB image whose x=40 pixel is white. Require two image tokens, eight native patch rows of width 1200, first pixel normalized to `-1`, second token's first patch normalized to `1`, and padded pixel value `(-1 - 127.5) / 127.5`.

Test merge order using a unique value at each 20-pixel quadrant: output native rows 0,1,2,3 must select top-left, top-right, bottom-left, bottom-right patches. Test alpha with `(color=100, alpha=128, bg=153)` and require `(100*128 + 153*127 + 127) / 255`. Test 1025 tokens returns `error.ImageTooLarge`.

Register:

```zig
pub const vision_inkling2_preprocess_tests = @import("vision/inkling2_preprocess.zig");
```

and reference it from the aggregate test block.

- [x] **Step 2: Run the tests and verify the missing module failure**

Run: `MLX_C_PREFIX=/opt/homebrew zig build test`

Expected: FAIL because `inkling2_preprocess.zig` does not exist.

- [x] **Step 3: Implement decoding and patch generation**

Expose:

```zig
pub const max_image_tokens: usize = 1024;
pub const PreprocessOut = struct {
    pixels: Array, // BF16 [rows * cols * 4, 1200]
    grid_thw: [3]i32, // {1, rows, cols}
    n_image_pad: usize,
    pub fn deinit(self: *PreprocessOut) void { self.pixels.deinit(); }
};
pub fn preprocessImageBytes(allocator: std.mem.Allocator, ctx: EagerContext, bytes: []const u8) !PreprocessOut;
pub fn preprocessImageFile(allocator: std.mem.Allocator, ctx: EagerContext, path: []const u8) !PreprocessOut;
```

Decode RGBA with stb_image first and ImageIO as fallback. Composite alpha with the official integer formula. Compute `rows=ceil(h/40)`, `cols=ceil(w/40)`, reject zero dimensions and `rows*cols>1024`, then emit merge-block patches. Normalize FP32 before the final BF16 cast. Preserve the existing 64 MiB encoded-file cap and 16384-pixel decoder dimension cap.

Refactor `imageio_decode.m` into an internal RGBA decoder, expose `dmlx_imageio_decode_rgba`, and retain `dmlx_imageio_decode_rgb` as a compacting wrapper so Qwen is unchanged.

- [x] **Step 4: Run preprocessing tests**

Run: `MLX_C_PREFIX=/opt/homebrew zig build test`

Expected: PASS, including byte-versus-file equality and oversized-image refusal.

### Task 3: Inkling vision tower

**Files:** `src/vision/inkling2_vit.zig`, `src/tests.zig`.

- [x] **Step 1: Add a failing toy-tower test**

Build a tiny config (`hidden=8`, `heads=2`, `depth=2`, `patch=2`, `merge=2`, `grid=4`, `projection_hidden=16`, `text_hidden=6`) and named BF16 tensors with deterministic nonconstant values. Run a 2×2-token input and assert output shape `[4,6]`, finite values, and bitwise equality across two forwards. Include nonuniform `lambda_1`, `lambda_2`, class embedding, and position table so omitted terms change the result.

Register `vision_inkling2_vit_tests` in `src/tests.zig`.

- [x] **Step 2: Run the toy test and confirm the missing tower failure**

Run: `MLX_C_PREFIX=/opt/homebrew zig build test`

Expected: FAIL because `inkling2_vit.zig` does not exist.

- [x] **Step 3: Implement the MLX tower**

Use the existing loader `VisionConfig` and these public interfaces:

```zig
pub const Inkling2Vit = struct {
    pub fn init(
        allocator: std.mem.Allocator,
        ctx: EagerContext,
        cfg: loader.VisionConfig,
        weights: *const std.StringHashMap(Array),
    ) !Inkling2Vit;
    pub fn deinit(self: *Inkling2Vit) void;
    pub fn forward(self: *Inkling2Vit, pixels: Array, grid_h: i32, grid_w: i32) !Array;
};
```

Load actual converted-checkpoint names: `model.vision_tower.embeddings.*`, `model.vision_tower.layers.N.{layernorm_before,layernorm_after,lambda_1,lambda_2,self_attn,mlp}`, `model.vision_tower.pre_layernorm.*`, and `model.vision_tower.merger.linear_{1,2}.weight`. Borrow arrays; `deinit` frees only the layer slice.

Implement the official formulas from `vision.py`: merge-order grid positions, FP32 bilinear position interpolation, class row, pre-LN, separate Q/K/V, interleaved-pair rotate `(-odd, even)`, noncausal SDPA, layer-scale residuals, FP32 precise GELU, and merger. Reject invalid head divisibility, unsupported projector bias tensors, wrong patch width, and mismatched pixel/grid rows before graph evaluation.

- [x] **Step 4: Run tower tests**

Run: `MLX_C_PREFIX=/opt/homebrew zig build test`

Expected: PASS with deterministic finite `[4,6]` output and no test-allocator leaks.

### Task 4: Language-model splice and adapter/DFlash2 integration

**Files:** `src/models/inkling2_loader.zig`, `src/models/inkling2.zig`, `src/models/inkling2_adapter.zig`.

- [x] **Step 1: Add failing splice and API tests**

Test a 5-row normalized embedding with two contiguous placeholder rows and three feature rows. Assert exact row replacement, preservation of other rows, `ImageBlockMismatch` on wrong feature count, and no mutation of the input. Add config test for default and explicit `image_token_id`.

Add adapter type references:

```zig
_ = Inkling2VTableAdapter.visionInspectImage;
_ = Inkling2VTableAdapter.visionProcessImage;
_ = Inkling2VTableAdapter.visionPrefill;
_ = Inkling2VTableAdapter.mtpPrefillVision;
```

- [x] **Step 2: Run focused tests and confirm missing symbols**

Run: `MLX_C_PREFIX=/opt/homebrew zig build test`

Expected: FAIL on the new vision methods and config field.

- [x] **Step 3: Implement shared prefill and lazy tower ownership**

Add `image_token_id: u32 = 200054` to `Inkling2Config`, parsing the root value when present. Refactor `forwardTokens` into a private implementation with optional vision features; existing callers pass null. The vision entry point counts placeholders, checks `[n_pads, hidden]` feature shape, replaces rows after `embedNormalized`, and calls the unchanged 48-visit forward.

Extend the adapter with owned `model_path`, optional `vit`/`vit_weights`, and `vision_ops`. `ensureVit` loads only `model.vision_tower.*` under `mu`. `visionProcessImage` calls the Inkling preprocessor and tower; `visionInspectImage` calls only the preprocessor. `visionPrefill` updates `start_pos=ids.len`.

Factor DFlash2 prefill tail shared by text and vision. `mtpPrefillVision` resets the drafter context, runs tapped vision prefill with `.last` logits/hidden, observes tap rows, sets `start_pos`, and returns the same `MtpStepOut` layout as text. Set `.prefillVision = &mtpPrefillVision`; leave `default_num_drafts = 1` untouched. Free vision resources before the text model in `deinitFn`.

- [x] **Step 4: Build and run focused tests**

Run: `MLX_C_PREFIX=/opt/homebrew zig build test`

Run: `MLX_C_PREFIX=/opt/homebrew zig build -Doptimize=ReleaseFast`

Expected: PASS and a successful `zig-out/bin/dmlx` build.

### Task 5: Independent real-checkpoint numerical oracle

**Files:** `scripts/inkling2_vision_oracle_dump.py`, `src/test_inkling2_vision_oracle.zig`, `build.zig`.

- [x] **Step 1: Write the oracle generator and isolated runner before integration claims**

The Python generator uses official PR commit `e2b5bbd3bd9d186dea895e60802aa765e70b9d93`, loads only `model.vision_tower.*`, and saves FP32 expected projector rows plus grid metadata for square 40×40 and padded rectangular 79×34 fixtures under `artifacts/inkling2_vision_20261126/`.

Run the generator with an ephemeral environment (no project dependency changes):

```bash
uv run --with 'mlx-lm @ git+https://github.com/ml-explore/mlx-lm.git@e2b5bbd3bd9d186dea895e60802aa765e70b9d93' --with pillow \
  python scripts/inkling2_vision_oracle_dump.py \
  --model /Users/zouyee/models/Inkling-2-Mini-4bit \
  --output artifacts/inkling2_vision_20261126
```

The Zig runner loads the same checkpoint and fixture through production preprocessing/tower code and reports relative RMS and maximum absolute error per row.

- [x] **Step 2: Run the oracle and diagnose any mismatch at embedding, rotary, block, then merger seams**

Run: `MLX_C_PREFIX=/opt/homebrew zig build test-inkling2-vision-oracle -Doptimize=ReleaseFast`

Expected: every row relative RMS below `0.02`, with no NaN/Inf. If it fails, dump intermediate official tensors and compare at the first divergent seam; do not relax the gate to hide wiring errors.

### Task 6: End-to-end and regression verification

**Files:** artifacts only under `artifacts/inkling2_vision_20261126/`.

- [x] **Step 1: Run all unit/build checks**

Run: `MLX_C_PREFIX=/opt/homebrew zig build test`

Run: `MLX_C_PREFIX=/opt/homebrew make test`

Run: `MLX_C_PREFIX=/opt/homebrew zig build -Doptimize=ReleaseFast`

Run: `git diff --check`

Expected: ReleaseFast, direct tests, and diff check pass. Record `make test` exactly; the four known Qwen3.8/GDN failures are unrelated and must not be presented as a green suite or fixed in this branch.

- [x] **Step 2: Exercise real CLI and HTTP image requests**

Run CLI with `--image tests/fixtures/vision/photo.png` and an image-grounded prompt. Start plain and DFlash2 servers on separate ports and POST non-streaming greedy requests with a base64 PNG `image_url`. Save responses and logs. Require HTTP 200, nonempty content that references visible image content, no placeholder mismatch, and successful decode after vision prefill.

Also call `/v1/tokenize` or `/v1/detokenize` token counting for the same image messages and require its prompt-token count to equal the generation request's `usage.prompt_tokens`.

- [x] **Step 3: Re-run text-only greedy parity and inspect the final diff**

Use the existing 64-token binary-search request against plain and DFlash2 servers. Require byte-identical outputs to the saved final baseline and unchanged single-draft acceptance behavior. Run `git status --short`; retain only intentional source/docs/artifact changes and delete transient logs not needed as verification artifacts.

### Task 7: Report TensorFold comparison and verified limits

- [x] **Step 1: Produce the final evidence-based summary**

Compare TensorFold's fused relative-bias attention, grouped experts, cached inverse RMS/split loop gates, pre-M5 prompt matrices, tree verification, and tiled vision attention with the current MLX implementation. Distinguish measured dmlx results from TensorFold changelog numbers on other hardware. Report vision oracle tolerances, HTTP results, build/test status, and the remaining 1024-token/image limit. Do not claim M5 Max 200+ tok/s, multi-draft Inkling, fused-MoE default enablement, or full-suite green without evidence.
