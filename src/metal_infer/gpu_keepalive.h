// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

#ifndef DMLX_GPU_KEEPALIVE_H
#define DMLX_GPU_KEEPALIVE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DmlxGpuKeepalive DmlxGpuKeepalive;

/// Create a lightweight independent-queue GPU keepalive (512 B buffer + 32-thread FMA)
/// to prevent Apple Silicon GPU frequency drop across short SSD pread I/O gaps.
/// `min_interval_us`: minimum microseconds between pulses (0 => default 1500 us).
DmlxGpuKeepalive *dmlx_gpu_keepalive_create(uint64_t min_interval_us);

/// Non-blocking throttled pulse: submits one tiny 32-thread FMA compute CB if at least
/// `min_interval_us` has elapsed since the previous pulse. Returns 1 if dispatched, 0 if throttled.
int dmlx_gpu_keepalive_pulse(DmlxGpuKeepalive *ka);

/// Drain any in-flight keepalive CB and release all Metal resources.
void dmlx_gpu_keepalive_destroy(DmlxGpuKeepalive *ka);

#ifdef __cplusplus
}
#endif

#endif // DMLX_GPU_KEEPALIVE_H
