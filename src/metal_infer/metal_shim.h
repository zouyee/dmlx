// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

// Thin ARC C-ABI shim over Apple Metal (~50 selectors) for pure-Zig graph and
// operator orchestration. All factory functions return +1 retained opaque handles
// released via `dmlx_mtl_release`; borrowed handles passed to encode helpers use
// zero-overhead `__bridge` casts.

#ifndef DMLX_METAL_SHIM_H
#define DMLX_METAL_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DMLX_MTL_MAX_BIND_BUFS 16

typedef struct {
    void *pso;
    void *bufs[DMLX_MTL_MAX_BIND_BUFS];
    size_t offs[DMLX_MTL_MAX_BIND_BUFS];
    uint32_t buf_mask;
    uint32_t bytes_idx;
    const void *bytes_ptr;
    size_t bytes_len;
    uint32_t bytes2_idx;
    const void *bytes2_ptr;
    size_t bytes2_len;
    uint32_t grid[3];
    uint32_t tg[3];
    uint8_t use_threads;    // 0 = dispatchThreadgroups, 1 = dispatchThreads
    uint8_t barrier_after;  // 1 = memoryBarrierWithScope:MTLBarrierScopeBuffers after dispatch
    uint8_t _pad[2];
} DmlxMtlDispatch;

// Reference counting for opaque Objective-C Metal handles.
void *dmlx_mtl_retain(void *obj);
void dmlx_mtl_release(void *obj);

// Device & Command Queue.
void *dmlx_mtl_create_default_device(void);
void *dmlx_mtl_create_queue(void *dev);
size_t dmlx_mtl_device_max_buffer_length(void *dev);
size_t dmlx_mtl_device_recommended_max_working_set(void *dev);
int32_t dmlx_mtl_device_gpu_gen(void *dev);
int32_t dmlx_mtl_device_gpu_cores(void *dev);
int32_t dmlx_mtl_supports_metal4(void);
int32_t dmlx_mtl_supports_metal4_dev(void *dev);
int32_t dmlx_mtl_supports_nax(void *dev);

// Shader Library & Compute Pipeline State (backed by MTLBinaryArchive disk cache).
// `lang_major == 0` uses default MSL version; (3, 1) -> MSL 3.1; (4, 0) -> Metal 4.0 (macOS 26+).
void *dmlx_mtl_compile_library(
    void *dev,
    const char *src,
    int32_t include_common,
    int32_t fast_math,
    uint32_t lang_major,
    uint32_t lang_minor,
    const char *tag
);
void *dmlx_mtl_compile_library_multi(
    void *dev,
    const char *const *srcs,
    uint32_t count,
    int32_t fast_math,
    uint32_t lang_major,
    uint32_t lang_minor,
    const char *tag
);
void *dmlx_mtl_make_pso(void *dev, void *lib, const char *fn_name, const char *tag);
void dmlx_mtl_make_psos_batch(
    void *dev,
    void *lib,
    const char *const *fn_names,
    void **out_psos,
    uint32_t count,
    const char *tag
);
void *dmlx_mtl_make_pso_icb(void *dev, void *lib, const char *fn_name, const char *tag);
void *dmlx_mtl_make_pso_bool_const(
    void *dev,
    void *lib,
    const char *fn_name,
    uint32_t const_index,
    int32_t bool_val,
    const char *tag
);

// Buffers.
void *dmlx_mtl_alloc_buf(void *dev, size_t nbytes, int32_t is_private);
void *dmlx_mtl_alloc_buf_bytes(void *dev, const void *data, size_t nbytes);
void *dmlx_mtl_wrap_nocopy(void *dev, const void *ptr, size_t nbytes, size_t *out_offset);
void *dmlx_mtl_wrap_nocopy_exact(void *dev, void *aligned_ptr, size_t aligned_nbytes);
void *dmlx_mtl_buf_contents(void *buf);
size_t dmlx_mtl_buf_length(void *buf);
uint64_t dmlx_mtl_buf_gpu_address(void *buf);

// Command Buffers & Compute/Blit Encoders.
void *dmlx_mtl_cmdbuf_create(void *queue, int32_t unretained);
void dmlx_mtl_cmdbuf_commit(void *cb);
void dmlx_mtl_cmdbuf_wait(void *cb);
int dmlx_mtl_cmdbuf_commit_and_wait(void *cb, const char *tag);
int dmlx_mtl_cmdbuf_has_error(void *cb);
double dmlx_mtl_cmdbuf_gpu_duration_ms(void *cb);
void dmlx_mtl_cmdbuf_keep_alive(void *cb, void *obj);

// Blit Encoder.
void *dmlx_mtl_blit_begin(void *cb);
void dmlx_mtl_blit_fill(void *blit, void *buf, size_t offset, size_t len, uint8_t value);
void dmlx_mtl_blit_copy(void *blit, void *src, size_t src_off, void *dst, size_t dst_off, size_t len);
void dmlx_mtl_blit_end(void *blit);

// Events & Shared Events (GPU <-> GPU and GPU <-> ANE/Host ordering).
void *dmlx_mtl_event_create(void *dev);
void *dmlx_mtl_shared_event_create(void *dev);
void *dmlx_mtl_shared_event_listener_create(const char *label);
uint64_t dmlx_mtl_shared_event_signaled_value(void *event);
void dmlx_mtl_shared_event_set_signaled_value(void *event, uint64_t value);
int dmlx_mtl_shared_event_wait_host(void *event, void *listener, uint64_t value, uint64_t timeout_ms);
void dmlx_mtl_cmdbuf_signal_event(void *cb, void *event, uint64_t value);
void dmlx_mtl_cmdbuf_wait_event(void *cb, void *event, uint64_t value);

void *dmlx_mtl_enc_compute(void *cb, int32_t concurrent);
void dmlx_mtl_enc_end(void *enc);
void dmlx_mtl_enc_barrier(void *enc);
void dmlx_mtl_enc_set_pso(void *enc, void *pso);
void dmlx_mtl_enc_set_buf(void *enc, void *buf, size_t offset, uint32_t index);
void dmlx_mtl_enc_set_bytes(void *enc, const void *data, size_t len, uint32_t index);
void dmlx_mtl_enc_set_tg_mem(void *enc, size_t len, uint32_t index);
void dmlx_mtl_enc_dispatch_tg(
    void *enc,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz
);
void dmlx_mtl_enc_dispatch_threads(
    void *enc,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz
);
void dmlx_mtl_enc_dispatch_indirect(
    void *enc,
    void *indirect_buf, size_t indirect_off,
    uint32_t tx, uint32_t ty, uint32_t tz
);

// Single-FFI-call compute dispatch & batch dispatch submission.
void dmlx_mtl_enc_dispatch(void *enc, const DmlxMtlDispatch *d);
void dmlx_mtl_enc_dispatch_batch(void *enc, const DmlxMtlDispatch *descs, uint32_t count);

// Residency Set (macOS 15+, returns NULL if disabled on <=32 GB Macs or unsupported OS).
void *dmlx_mtl_residency_create(void *dev, void *queue, void *const *bufs, uint32_t count, const char *tag);
void *dmlx_mtl_residency_create_empty(void *dev, void *queue, uint32_t initial_cap, const char *label);
void dmlx_mtl_residency_add(void *rset, void *buf);
void dmlx_mtl_residency_remove(void *rset, void *buf);
void dmlx_mtl_residency_commit(void *rset);
void dmlx_mtl_residency_request(void *rset);
void dmlx_mtl_residency_end(void *rset);
void dmlx_mtl_residency_detach(void *queue, void *rset);
void dmlx_mtl_residency_destroy(void *queue, void *rset);

// Static-shape Indirect Command Buffer (ICB) for steady-state compute replay.
// Note: ICB commands bind all inputs and uniform structs via buffers (no setBytes).
void *dmlx_mtl_icb_create(void *dev, uint32_t max_commands, uint32_t max_buf_binds);
void dmlx_mtl_icb_reset(void *icb, uint32_t start, uint32_t count);
int dmlx_mtl_icb_set_compute(void *icb, uint32_t cmd_index, const DmlxMtlDispatch *d);
void dmlx_mtl_enc_execute_icb(
    void *enc,
    void *icb,
    uint32_t start,
    uint32_t count,
    void *const *read_bufs, uint32_t read_count,
    void *const *rw_bufs, uint32_t rw_count
);

#ifdef __cplusplus
}
#endif

#endif // DMLX_METAL_SHIM_H
