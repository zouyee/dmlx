// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

//! Unified Drafter facade under `models/common/` exposing the generalized
//! Zero-MLX DFlash2 + DSpine native drafter engine, draft-tree builder, and
//! drafter path resolver without forcing models to cross-import `qwen4/`.

pub const Engine = @import("../qwen4/native_dflash2.zig").Qwen4NativeDFlash2;
pub const draft_tree = @import("draft_tree.zig");
pub const spec_common = @import("speculative_common.zig");
pub const planner = @import("native_speculative.zig");
pub const calibration = @import("native_calibration.zig");
