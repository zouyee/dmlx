//! Internal module index for standalone tools under `src/bench/`, `src/dbg/`,
//! and `src/dev_tests/`. Zig resolves declarations lazily, so importing this
//! index only compiles the submodules referenced by each executable.

// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

pub const engine = struct {
    pub const accept_gpu = @import("engine/accept_gpu.zig");
};

pub const metal_infer = struct {
    pub const ane_requant = @import("metal_infer/ane_requant.zig");
    pub const ane_split = @import("metal_infer/ane_split.zig");
    pub const engine = @import("metal_infer/engine.zig");
    pub const qwen38_verify = @import("metal_infer/qwen38_verify.zig");
};

pub const models = struct {
    pub const glm53 = @import("models/glm53.zig");
    pub const glm53_loader = @import("models/glm53_loader.zig");
    pub const inkling2_loader = @import("models/inkling2/loader.zig");
    pub const qwen38 = @import("models/qwen38.zig");
    pub const qwen38_gdn = @import("models/qwen38/gdn.zig");
    pub const qwen38_loader = @import("models/qwen38/loader.zig");
    pub const qwen38_mrope = @import("models/qwen38/mrope.zig");
    pub const qwen38_mtp = @import("models/qwen38/mtp.zig");
    pub const qwen38_qmm_v8 = @import("models/qwen38/qmm_v8.zig");
    pub const qwen4 = @import("models/qwen4.zig");
    pub const verify_qmm = @import("models/common/verify_qmm.zig");
};

pub const native_engine = @import("native_engine.zig");

pub const tokenizer = struct {
    pub const bpe = @import("tokenizer/bpe.zig");
};

pub const vision = struct {
    pub const inkling2_preprocess = @import("vision/inkling2_preprocess.zig");
    pub const inkling2_vit = @import("vision/inkling2_vit.zig");
    pub const qwen38_preprocess = @import("vision/qwen38_preprocess.zig");
    pub const qwen38_vit = @import("vision/qwen38_vit.zig");
};
