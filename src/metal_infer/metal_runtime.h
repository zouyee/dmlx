// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

#ifndef DMLX_METAL_RUNTIME_H
#define DMLX_METAL_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

// Single source of truth for native Metal prefill scratch capacity across engines.
#define DMLX_PREFILL_MAX_CHUNK 256
#define DMLX_MOE_PREFILL_MAX_CHUNK 2432

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DmlxMetalRuntime DmlxMetalRuntime;

typedef struct {
    void *mtl_buf;      // retained id<MTLBuffer> (released by dmlx_rt_free_buf)
    void *host_ptr;     // [mtl_buf contents] (MTLResourceStorageModeShared)
    size_t nbytes;      // logical requested size
    size_t alloc_bytes; // 16 KiB page-aligned allocation size
    uint64_t gpu_addr;  // cached [mtl_buf gpuAddress]
    int32_t resident;   // 1 if added to runtime residency set
} DmlxBuf;

DmlxMetalRuntime *dmlx_rt_create(double ram_budget_fraction);
void dmlx_rt_destroy(DmlxMetalRuntime *rt);

// Borrowed Metal objects for single-CB engines (qwen4_verify, dflash2_native, qwen4_ane, prefill_gemm).
void *dmlx_rt_device(const DmlxMetalRuntime *rt);
void *dmlx_rt_queue(const DmlxMetalRuntime *rt);

// Allocates a 16 KiB aligned shared+untracked MTLBuffer.
// When `register_residency != 0` and within budget, registers it into the runtime residency set.
// Returns 0 on success, non-zero on failure.
int dmlx_rt_alloc_buf(
    DmlxMetalRuntime *rt,
    size_t nbytes,
    int32_t register_residency,
    DmlxBuf *out
);

// Wraps an existing 16 KiB page-aligned host mapping (e.g. mmap/IOSurface) with zero copy.
// Caller retains ownership of the underlying host memory until after dmlx_rt_free_buf.
int dmlx_rt_wrap_nocopy(
    DmlxMetalRuntime *rt,
    void *aligned_ptr,
    size_t aligned_nbytes,
    int32_t register_residency,
    DmlxBuf *out
);

void dmlx_rt_free_buf(DmlxMetalRuntime *rt, DmlxBuf *buf);

// Registers an externally allocated id<MTLBuffer> into the runtime's single residency set.
int dmlx_rt_register_external_buf(DmlxMetalRuntime *rt, void *mtl_buf, size_t nbytes);
void dmlx_rt_unregister_external_buf(DmlxMetalRuntime *rt, void *mtl_buf, size_t nbytes);

// Commits pending additions/removals to the runtime MTLResidencySet (macOS 15+)
// and ensures the background 500ms keepalive heartbeat is active.
void dmlx_rt_residency_commit(DmlxMetalRuntime *rt);
void dmlx_rt_residency_pause(DmlxMetalRuntime *rt);

// Enqueues a single MTLBlitCommandEncoder fillBuffer(0) across `count` buffers without waiting.
// Host reads/writes to cleared buffers must call dmlx_rt_wait_pending_clears(rt) first.
int dmlx_rt_clear_async(DmlxMetalRuntime *rt, const DmlxBuf *bufs, int32_t count);
void dmlx_rt_wait_pending_clears(DmlxMetalRuntime *rt);

// Dual-track synchronization:
// - Same-device GPU->GPU uses MTLEvent (avoids ~100 us MTLSharedEvent GPU wait overhead).
// - GPU->CPU / GPU<->ANE uses MTLSharedEvent.
uint64_t dmlx_rt_signal_events(DmlxMetalRuntime *rt, void *mtl_cmd_buf);
void dmlx_rt_wait_gpu_event(DmlxMetalRuntime *rt, void *mtl_cmd_buf, uint64_t value);
int dmlx_rt_wait_host_event(DmlxMetalRuntime *rt, uint64_t value, uint64_t timeout_ms);
void *dmlx_rt_shared_event(const DmlxMetalRuntime *rt);

// Submit an empty sync command buffer and wait for completion (useful for testing/draining).
void dmlx_rt_sync_queue(DmlxMetalRuntime *rt);

size_t dmlx_rt_allocated_bytes(const DmlxMetalRuntime *rt);
size_t dmlx_rt_budget_bytes(const DmlxMetalRuntime *rt);
int32_t dmlx_rt_gpu_generation(const DmlxMetalRuntime *rt);

// Shared prefill GEMM64 policy (default 1; disable via DMLX_PREFILL_GEMM64=0
// or legacy DMLX_QWEN4_PREFILL_GEMM64=0).
int32_t dmlx_rt_prefill_gemm64_enabled(void);

#ifdef __cplusplus
}
#endif

#endif // DMLX_METAL_RUNTIME_H
