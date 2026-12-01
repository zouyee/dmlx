# Inkling 2 Mini vision input design

## Context

The Inkling text path and single-draft DFlash2 path are working in the `inkling-2-mini-dflash2` worktree. The local `Inkling-2-Mini-4bit` checkpoint also contains a 23-layer BF16 vision tower under `model.vision_tower.*`, but dmlx currently exposes no Inkling `VisionOps` and cannot splice image features into a prefill.

TensorFold now has a complete native Metal implementation. Its useful references for this change are the processor semantics, position/rotary tables, layer-scale residual math, projector, and image-placeholder bookkeeping. Its custom Metal dispatch is not a drop-in fit for dmlx's MLX graph implementation and is outside this change.

## Approaches

1. **Extend the existing VisionOps with model-specific preprocessing and prompt formatting (recommended).** Add an Inkling preprocessor and MLX ViT, keep the shared CLI/server payload, and add the small Inkling prefill and DFlash2 hooks. This preserves both entry points and minimizes engine changes.
2. Add an Inkling-only server path. This would duplicate image decoding, prompt assembly, CLI behavior, and request ownership, and would leave `dmlx chat --image` inconsistent.
3. Port TensorFold's Metal vision kernels. This could improve large-image latency later, but introduces a second GPU runtime path and substantially more numerical and lifecycle risk before a correct MLX baseline exists.

The first approach is the implementation scope. TensorFold decode-kernel ideas remain optimization candidates, not part of the vision patch.

## Architecture and data flow

### Vision capability and prompt assembly

`generation.VisionOps` gains:

- an image-block format (`qwen38` or `inkling2`);
- an `inspectImage` operation returning the image grid and placeholder count without running the tower.

Qwen keeps its current behavior and implements `inspectImage` with its existing preprocessor. Inkling uses image token id `200054` and the literal placeholder `<|unused_200054|>`.

The shared vision prompt code formats Qwen blocks as before. Inkling blocks contain only `<|content_image|>` followed by the computed number of `<|unused_200054|>` placeholders. `ChatMessage` carries a `has_vision` flag set only by the image-assembly path. `applyInkling` uses that flag to distinguish generated blocks from literal user text, renders each block as its own role/content message with `<|end_message|>`, then renders the remaining text in `<|content_text|>`. This matches the checkpoint's Jinja template instead of wrapping image markup in a text part.

Server token counting calls `inspectImage`, so it uses the correct model preprocessor and does not run either vision tower.

### Inkling preprocessing

`src/vision/inkling2_preprocess.zig` decodes image bytes or files through the existing stb_image/ImageIO path. Transparent pixels are composited over the official 8-pixel gray checkerboard with integer rounding. ImageIO gains an RGBA variant while the existing RGB entry point remains unchanged for Qwen.

The processor follows the official MLX PR:

- preserve the input resolution; do not apply Qwen smart resize;
- pad height and width to multiples of 40 pixels;
- pad with `-1` on the 0–255 scale before normalization;
- normalize with `(x / 255 - 0.5) / 0.5` in FP32;
- emit native 20×20 patches in merge-block raster order, each row in HWC order, as BF16 `[tokens * 4, 1200]` arrays;
- return grid `{1, rows, columns}` and `rows * columns` placeholders.

A limit of 1024 image tokens per picture (4,096 native patches plus the class row) rejects larger images instead of silently resizing or overflowing allocation sizes. Dimensions are checked from image metadata before pixel allocation. A request is also limited to 4 images and 4,096 total image tokens; all images are inspected before any tower forward. Existing encoded-file and decoder dimension limits also apply. Audio, video, and assistant-supplied images remain unsupported.

### Vision tower

`src/vision/inkling2_vit.zig` borrows resident `model.vision_tower.*` tensors loaded lazily by the Inkling adapter. It implements:

1. patch linear projection;
2. bilinear interpolation of the 32×32 learned position table in FP32, plus the class embedding and class position;
3. pre-LayerNorm;
4. 23 non-causal attention blocks with separate Q/K/V projections, interleaved-pair axial rotary embeddings, FP32 precise GELU, and per-channel `lambda_1`/`lambda_2` residual scaling;
5. 2×2 patch merging followed by `linear_1 -> precise GELU -> linear_2` to text hidden size 2304.

Rotary and interpolation indices/weights are built per image from its grid. MLX SDPA supplies the initial attention implementation; TensorFold-style tiled FP32 attention is a later performance option, not required for correctness.

### Language-model prefill and DFlash2

`Inkling2ServingModel.forwardTokensWithVision` validates that placeholder count and feature rows match, computes normalized token embeddings, replaces each contiguous placeholder run with the corresponding projector rows, and then uses the same 48-visit text forward and token offsets as a text prefill. There is no Qwen MRoPE or rope delta.

The Inkling adapter:

- lazily loads the vision tower on the first image, under its existing mutex;
- implements `VisionOps.prefill` and updates `start_pos`;
- implements `MtpOps.prefillVision` by running the same tapped vision prefill, priming the DFlash2 context, and returning the last hidden/logits;
- releases the tower and its weight map during adapter teardown.

Text-only prefill, decode, rollback, and the single-draft cap remain unchanged.

## Error handling and ownership

- Missing or malformed image data, missing vision tensors, unsupported geometry, oversized images, and placeholder/feature-count mismatches return errors; no partial engine prefill is committed.
- Tower output arrays belong to the request's `VisionData` and use the existing request teardown.
- Borrowed tower weights stay alive until after the tower is destroyed.
- A failed lazy tower initialization does not leave a partially published tower or weight map.
- If DFlash2 is enabled but its vision prefill fails, the request reports the error rather than silently continuing with an unprimed drafter.

## Verification

Tests are added before the corresponding implementation:

- processor padding, merge order, normalization, alpha compositing, position taps, and interleaved rotary values;
- prompt rendering for Qwen compatibility and Inkling image/text message boundaries;
- toy ViT shape/determinism and feature-splice count/order/error tests;
- adapter API checks for plain and DFlash2 vision prefill;
- a real-checkpoint oracle generated by the official MLX PR, comparing projector features on square and padded rectangular images with a stated numerical tolerance;
- ReleaseFast build and `zig build test`, plus `make test` with any unrelated existing failures reported separately;
- real `dmlx chat --image` and OpenAI `image_url` requests, both plain and with DFlash2 enabled, verifying nonempty image-grounded answers and successful subsequent decode;
- the fixed 64-token text greedy/DFlash2 regression to confirm outputs and performance behavior were not changed by vision support.

Raw oracle and HTTP artifacts are retained under `artifacts/inkling2_vision_20261126/`. No commit, push, model upload, or TensorFold source modification is included.
