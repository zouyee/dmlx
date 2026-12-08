// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

/// MiniMax model tests.
///
/// Inline tests in `models/minimax.zig` and `models/minimax_loader.zig`
/// are compiled and run via these imports.
const minimax = @import("../models/minimax.zig");
const minimax_loader = @import("../models/minimax_loader.zig");

// Force compilation of model modules (inline tests run automatically).
test {
    _ = minimax;
    _ = minimax_loader;
}
