// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

// Shared resident ANE W8A8 SwiGLU FFN engine over int8 IOSurfaces, filled by
// GPU requant/pack kernels. Parameterized over arbitrary hidden_size % 512 == 0
// (<= 10240) and intermediate_size % 512 == 0 (<= 20480), with runtime MIL
// generation when no static MIL is provided.
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ane_common.h"
#include "ane_split.h"

#define ANE_FFN_SEG 2560u
#define ANE_FFN_ROT 512u
#define ANE_FFN_MAX_H_SEGS 4u
#define ANE_FFN_MAX_I_SEGS 8u
#define ANE_FFN_MAX_FUNCS 16u
#define ANE_FFN_MAX_NAMES (3u * ANE_FFN_MAX_H_SEGS + ANE_FFN_MAX_I_SEGS + 4u)

typedef DmlxAneSurf Surf;

typedef struct {
    uint32_t wq_stride, sb_stride, row_off, col_off, cols, rotate, seg, scale_stride;
    uint32_t out_stride[8];
} RqParams;

typedef struct {
    uint32_t wq_stride, sb_stride, row_off, col_off, out_stride0, out_stride_last, scale_stride, rot;
    uint32_t n_segs;
} StageParams;

typedef struct {
    uint32_t rows, valid, hidden, h_segs;
    uint32_t x_stride[4];
    uint32_t in_is_f16;
} PackParams;

struct AneSplit {
    id<MTLDevice> dev;
    id<MTLComputePipelineState> requant_rows, requant_down, stage_plain, stage_rot, pack, pack_scale, pack_tile;
    id<MTLBuffer> row_scales; // [layer][gate inter | up inter | down hidden] fp16
    id<MTLBuffer> pack_inv[2]; // [max_rows] fp32 inverse row scale for tiled coalesced pack
    id client, model;
    NSArray *symbols;
    NSNumber *procedure[ANE_FFN_MAX_FUNCS];
    NSArray *input_indices[ANE_FFN_MAX_FUNCS];
    NSNumber *output_index[ANE_FFN_MAX_FUNCS];
    NSArray *input_objects[ANE_FFN_MAX_FUNCS][2][2];
    NSArray *output_objects[2];
    uint32_t function_rows[ANE_FFN_MAX_FUNCS];

    int layers;
    uint32_t hidden;
    uint32_t inter;
    uint32_t full_inter;
    uint32_t h_segs;
    uint32_t down_segs;
    uint32_t h_seg_w[ANE_FFN_MAX_H_SEGS];
    uint32_t i_seg_w[ANE_FFN_MAX_I_SEGS];
    uint32_t min_rows;
    uint32_t row_step;
    uint32_t num_funcs;
    uint32_t max_rows;
    uint32_t scales_per_layer;
    uint32_t names_count;
    int32_t act_kind;

    NSMutableArray<id<MTLBuffer>> *weights; // [layer * 9 + k]: gate w/s/b, up w/s/b, down w/s/b
    NSUInteger *offsets;
    Surf wg[2][ANE_FFN_MAX_H_SEGS], wu[2][ANE_FFN_MAX_H_SEGS], sg[2], su[2];
    Surf wd[2][ANE_FFN_MAX_I_SEGS], sd[2];
    Surf x[2][ANE_FFN_MAX_H_SEGS], tx[2], y[2];
    id<MTLSharedEvent> event[2];
    uint64_t value[2];
    dispatch_semaphore_t inflight;
    id<MTLSharedEvent> order;
    uint64_t order_value;
    _Atomic int failed;
};

static const char *kernels =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct RqParams { uint wq_stride, sb_stride, row_off, col_off, cols, rotate, seg, scale_stride; uint out_stride[8]; };\n"
    "struct StageParams { uint wq_stride, sb_stride, row_off, col_off, out_stride0, out_stride_last, scale_stride, rot; uint n_segs; };\n"
    "struct PackParams { uint rows, valid, hidden, h_segs; uint x_stride[4]; uint in_is_f16; };\n"
    "static inline float bf(ushort v) { return as_type<float>(uint(v) << 16); }\n"
    "static inline float rd16(ushort v, uint f16) { return f16 ? float(as_type<half>(v)) : bf(v); }\n"
    "constant bool RQ_ROT [[function_constant(0)]];\n"
    "kernel void requant(device const uint *wq [[buffer(0)]], device const ushort *sc [[buffer(1)]],\n"
    "    device const ushort *bi [[buffer(2)]], constant RqParams &p [[buffer(3)]], device half *sout [[buffer(4)]],\n"
    "    device char *o0 [[buffer(5)]], device char *o1 [[buffer(6)]], device char *o2 [[buffer(7)]],\n"
    "    device char *o3 [[buffer(8)]], device char *o4 [[buffer(9)]], device char *o5 [[buffer(10)]],\n"
    "    device char *o6 [[buffer(11)]], device char *o7 [[buffer(12)]],\n"
    "    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup float blk[512];\n"
    "    threadgroup float red[256];\n"
    "    const uint src = row + p.row_off;\n"
    "    device const uint *wr = wq + (size_t)src * p.wq_stride;\n"
    "    const size_t sb = (size_t)src * p.sb_stride;\n"
    "    float vals[80];\n"
    "    float peak = 0.0f;\n"
    "    if (!RQ_ROT) {\n"
    "        const uint nb256 = p.cols / 256u;\n"
    "        for (uint b = 0; b < nb256; ++b) {\n"
    "            uint col = p.col_off + b * 256u + tid;\n"
    "            uint nib = (wr[col >> 3] >> ((col & 7u) * 4u)) & 0xFu;\n"
    "            float w = bf(sc[sb + (col >> 6)]) * float(nib) + bf(bi[sb + (col >> 6)]);\n"
    "            vals[b] = w;\n"
    "            peak = max(peak, fabs(w));\n"
    "        }\n"
    "    } else {\n"
    "        const uint nb = p.cols / 512u;\n"
    "        for (uint b = 0; b < nb; ++b) {\n"
    "            for (uint j = 0; j < 2; ++j) {\n"
    "                uint k = tid + 256u * j;\n"
    "                uint col = p.col_off + b * 512u + k;\n"
    "                uint nib = (wr[col >> 3] >> ((col & 7u) * 4u)) & 0xFu;\n"
    "                blk[k] = bf(sc[sb + (col >> 6)]) * float(nib) + bf(bi[sb + (col >> 6)]);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            for (uint h = 1; h < 512; h <<= 1) {\n"
    "                uint lo = (tid / h) * 2u * h + (tid % h);\n"
    "                float a = blk[lo], d = blk[lo + h];\n"
    "                blk[lo] = a + d; blk[lo + h] = a - d;\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "            for (uint j = 0; j < 2; ++j) {\n"
    "                uint k = tid + 256u * j;\n"
    "                vals[2 * b + j] = blk[k] * ((((k * 17u + 3u) & 1u) != 0u) ? -1.0f : 1.0f) * 0.044194173824159216f;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            peak = max(peak, max(fabs(vals[2 * b]), fabs(vals[2 * b + 1])));\n"
    "        }\n"
    "    }\n"
    "    red[tid] = peak;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) red[tid] = max(red[tid], red[tid + s]); threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
    "    peak = max(red[0], 1e-30f);\n"
    "    const float inv = 127.0f / peak;\n"
    "    if (!RQ_ROT) {\n"
    "        const uint nb256 = p.cols / 256u;\n"
    "        for (uint b = 0; b < nb256; ++b) {\n"
    "            const uint seg = b / 10u;\n"
    "            device char *o = seg == 0 ? o0 : seg == 1 ? o1 : seg == 2 ? o2 : seg == 3 ? o3 : seg == 4 ? o4 : seg == 5 ? o5 : seg == 6 ? o6 : o7;\n"
    "            const uint stride = p.out_stride[seg];\n"
    "            uint off = (b % 10u) * 256u + tid;\n"
    "            o[(size_t)row * stride + off] = (char)clamp(rint(vals[b] * inv), -127.0f, 127.0f);\n"
    "        }\n"
    "    } else {\n"
    "        const uint nb = p.cols / 512u;\n"
    "        for (uint b = 0; b < nb; ++b) {\n"
    "            const uint seg = b / 5u;\n"
    "            device char *o = seg == 0 ? o0 : seg == 1 ? o1 : seg == 2 ? o2 : seg == 3 ? o3 : seg == 4 ? o4 : seg == 5 ? o5 : seg == 6 ? o6 : o7;\n"
    "            const uint stride = p.out_stride[seg];\n"
    "            for (uint j = 0; j < 2; ++j) {\n"
    "                uint off = (b % 5u) * 512u + tid + 256u * j;\n"
    "                o[(size_t)row * stride + off] = (char)clamp(rint(vals[2 * b + j] * inv), -127.0f, 127.0f);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (tid == 0) sout[(size_t)row * p.scale_stride] = half(peak * (128.0f / 127.0f));\n"
    "}\n"
    "static inline float4 wht4(float4 x) {\n"
    "    float4 a = float4(x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w);\n"
    "    return float4(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);\n"
    "}\n"
    "constant bool STAGE_ROT [[function_constant(1)]];\n"
    "// One simdgroup per row and 256-col block (plain) or 512-col block (WHT rotated).\n"
    "kernel void stage(device const uint *wq [[buffer(0)]], device const ushort *sc [[buffer(1)]],\n"
    "    device const ushort *bi [[buffer(2)]], constant StageParams &p [[buffer(3)]], device const half *row_scale [[buffer(4)]],\n"
    "    device half *sout [[buffer(5)]], device char *o0 [[buffer(6)]], device char *o1 [[buffer(7)]], device char *o2 [[buffer(8)]],\n"
    "    device char *o3 [[buffer(9)]], device char *o4 [[buffer(10)]], device char *o5 [[buffer(11)]], device char *o6 [[buffer(12)]],\n"
    "    device char *o7 [[buffer(13)]],\n"
    "    uint2 tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\n"
    "    const uint row = tile.x * 8u + sg, block = tile.y;\n"
    "    const uint src = row + p.row_off;\n"
    "    const half rs = row_scale[row];\n"
    "    const float inv = 128.0f / float(rs);\n"
    "    if (!STAGE_ROT) {\n"
    "        const uint col0 = p.col_off + block * 256u + lane * 8u;\n"
    "        device const uint *wr = wq + (size_t)src * p.wq_stride + (col0 >> 3);\n"
    "        const size_t g = (size_t)src * p.sb_stride + (col0 >> 6);\n"
    "        const float s = bf(sc[g]), m = bf(bi[g]);\n"
    "        const uint seg = block / 10u;\n"
    "        device char *o = seg == 0 ? o0 : seg == 1 ? o1 : seg == 2 ? o2 : seg == 3 ? o3 : seg == 4 ? o4 : seg == 5 ? o5 : seg == 6 ? o6 : o7;\n"
    "        const uint stride = seg + 1u < p.n_segs ? p.out_stride0 : p.out_stride_last;\n"
    "        device char4 *dst = (device char4 *)(o + (size_t)row * stride + (block % 10u) * 256u + lane * 8u);\n"
    "        const uint ww = *wr;\n"
    "        const half2 h0a = as_type<half2>((ww & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);\n"
    "        const half2 h0b = as_type<half2>(((ww >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);\n"
    "        const half2 h0c = as_type<half2>(((ww >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);\n"
    "        const half2 h0d = as_type<half2>(((ww >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);\n"
    "        const float4 q0 = float4(h0a.x, h0b.x, h0c.x, h0d.x);\n"
    "        const float4 q1 = float4(h0a.y, h0b.y, h0c.y, h0d.y);\n"
    "        const float si = s * inv, mi = m * inv;\n"
    "        dst[0] = char4(clamp(rint(fma(q0, si, mi)), -127.0f, 127.0f));\n"
    "        dst[1] = char4(clamp(rint(fma(q1, si, mi)), -127.0f, 127.0f));\n"
    "    } else {\n"
    "        const uint col0 = p.col_off + block * 512u + lane * 16u;\n"
    "        device const uint *wr = wq + (size_t)src * p.wq_stride + (col0 >> 3);\n"
    "        const size_t g = (size_t)src * p.sb_stride + (col0 >> 6);\n"
    "        const float s = bf(sc[g]), m = bf(bi[g]);\n"
    "        const uint seg = block / 5u;\n"
    "        device char *o = seg == 0 ? o0 : seg == 1 ? o1 : seg == 2 ? o2 : seg == 3 ? o3 : seg == 4 ? o4 : seg == 5 ? o5 : seg == 6 ? o6 : o7;\n"
    "        const uint stride = seg + 1u < p.n_segs ? p.out_stride0 : p.out_stride_last;\n"
    "        device char4 *dst = (device char4 *)(o + (size_t)row * stride + (block % 5u) * 512u + lane * 16u);\n"
    "        const uint2 ww = *((device const uint2 *)wr);\n"
    "        const half2 h0a = as_type<half2>((ww.x & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);\n"
    "        const half2 h0b = as_type<half2>(((ww.x >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);\n"
    "        const half2 h0c = as_type<half2>(((ww.x >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);\n"
    "        const half2 h0d = as_type<half2>(((ww.x >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);\n"
    "        const half2 h1a = as_type<half2>((ww.y & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);\n"
    "        const half2 h1b = as_type<half2>(((ww.y >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);\n"
    "        const half2 h1c = as_type<half2>(((ww.y >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);\n"
    "        const half2 h1d = as_type<half2>(((ww.y >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);\n"
    "        const float4 q0 = float4(h0a.x, h0b.x, h0c.x, h0d.x);\n"
    "        const float4 q1 = float4(h0a.y, h0b.y, h0c.y, h0d.y);\n"
    "        const float4 q2 = float4(h1a.x, h1b.x, h1c.x, h1d.x);\n"
    "        const float4 q3 = float4(h1a.y, h1b.y, h1c.y, h1d.y);\n"
    "        float4 v0 = fma(q0, s, m), v1 = fma(q1, s, m), v2 = fma(q2, s, m), v3 = fma(q3, s, m);\n"
    "        v0 = wht4(v0); v1 = wht4(v1); v2 = wht4(v2); v3 = wht4(v3);\n"
    "        float4 t0 = v0 + v1, t1 = v0 - v1, t2 = v2 + v3, t3 = v2 - v3;\n"
    "        v0 = t0 + t2; v1 = t1 + t3; v2 = t0 - t2; v3 = t1 - t3;\n"
    "        for (uint h = 1; h < 32; h <<= 1) {\n"
    "            const bool hi = (lane & h) != 0;\n"
    "            float4 o0 = simd_shuffle_xor(v0, (ushort)h); v0 = hi ? (o0 - v0) : (v0 + o0);\n"
    "            float4 o1 = simd_shuffle_xor(v1, (ushort)h); v1 = hi ? (o1 - v1) : (v1 + o1);\n"
    "            float4 o2 = simd_shuffle_xor(v2, (ushort)h); v2 = hi ? (o2 - v2) : (v2 + o2);\n"
    "            float4 o3 = simd_shuffle_xor(v3, (ushort)h); v3 = hi ? (o3 - v3) : (v3 + o3);\n"
    "        }\n"
    "        const float c = 0.044194173824159216f * inv;\n"
    "        const float4 sv = float4(-c, c, -c, c);\n"
    "        dst[0] = char4(clamp(rint(v0 * sv), -127.0f, 127.0f));\n"
    "        dst[1] = char4(clamp(rint(v1 * sv), -127.0f, 127.0f));\n"
    "        dst[2] = char4(clamp(rint(v2 * sv), -127.0f, 127.0f));\n"
    "        dst[3] = char4(clamp(rint(v3 * sv), -127.0f, 127.0f));\n"
    "    }\n"
    "    if (block == 0 && lane == 0) sout[(size_t)row * p.scale_stride] = rs;\n"
    "}\n"
    "kernel void pack(device const ushort *x [[buffer(0)]], constant PackParams &p [[buffer(1)]],\n"
    "    device char *x0 [[buffer(2)]], device char *x1 [[buffer(3)]], device char *x2 [[buffer(4)]], device char *x3 [[buffer(5)]],\n"
    "    device half *tx [[buffer(6)]],\n"
    "    uint t [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup float red[256];\n"
    "    float v[40];\n"
    "    float peak = 0.0f;\n"
    "    const bool live = t < p.valid;\n"
    "    const uint j_count = p.hidden / 256u;\n"
    "    for (uint j = 0; j < j_count; ++j) {\n"
    "        v[j] = live ? rd16(x[(size_t)t * p.hidden + tid + 256u * j], p.in_is_f16) : 0.0f;\n"
    "        peak = max(peak, fabs(v[j]));\n"
    "    }\n"
    "    red[tid] = peak;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) red[tid] = max(red[tid], red[tid + s]); threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
    "    peak = red[0];\n"
    "    const float inv = peak > 0.0f ? 127.0f / peak : 0.0f;\n"
    "    for (uint j = 0; j < j_count; ++j) {\n"
    "        uint c = tid + 256u * j;\n"
    "        uint seg = c / 2560u;\n"
    "        uint lc = c - seg * 2560u;\n"
    "        device char *o = seg == 0 ? x0 : seg == 1 ? x1 : seg == 2 ? x2 : x3;\n"
    "        o[(size_t)lc * p.x_stride[seg] + t] = (char)clamp(rint(v[j] * inv), -127.0f, 127.0f);\n"
    "    }\n"
    "    if (tid == 0) tx[t] = half(peak * (128.0f / 127.0f));\n"
    "}\n"
    "kernel void pack_scale(device const ushort *x [[buffer(0)]], constant PackParams &p [[buffer(1)]],\n"
    "    device half *tx [[buffer(2)]], device float *inv_out [[buffer(3)]],\n"
    "    uint t [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup float red[256];\n"
    "    float peak = 0.0f;\n"
    "    if (t < p.valid) {\n"
    "        const uint j_count = p.hidden / 256u;\n"
    "        device const ushort *xr = x + (size_t)t * p.hidden;\n"
    "        for (uint j = 0; j < j_count; ++j) peak = max(peak, fabs(rd16(xr[tid + 256u * j], p.in_is_f16)));\n"
    "    }\n"
    "    red[tid] = peak;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint s = 128; s > 0; s >>= 1) { if (tid < s) red[tid] = max(red[tid], red[tid + s]); threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
    "    if (tid == 0) {\n"
    "        const float pk = red[0];\n"
    "        tx[t] = half(pk * (128.0f / 127.0f));\n"
    "        inv_out[t] = pk > 0.0f ? 127.0f / pk : 0.0f;\n"
    "    }\n"
    "}\n"
    "// 32x32 coalesced shared-memory transpose+quantize into ANE int8 IOSurface segments.\n"
    "kernel void pack_tile(device const ushort *x [[buffer(0)]], constant PackParams &p [[buffer(1)]],\n"
    "    device const float *inv_in [[buffer(2)]],\n"
    "    device char *x0 [[buffer(3)]], device char *x1 [[buffer(4)]], device char *x2 [[buffer(5)]], device char *x3 [[buffer(6)]],\n"
    "    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]]) {\n"
    "    threadgroup char tile[32][33];\n"
    "    const uint t0 = tgid.x * 32u;\n"
    "    const uint c0 = tgid.y * 32u;\n"
    "    const uint c_in = c0 + tid.x;\n"
    "    for (uint r = tid.y; r < 32u; r += 8u) {\n"
    "        const uint tr = t0 + r;\n"
    "        char q = 0;\n"
    "        if (tr < p.valid) {\n"
    "            const float v = rd16(x[(size_t)tr * p.hidden + c_in], p.in_is_f16);\n"
    "            q = (char)clamp(rint(v * inv_in[tr]), -127.0f, 127.0f);\n"
    "        }\n"
    "        tile[r][tid.x] = q;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    const uint seg = c0 / 2560u;\n"
    "    const uint lc0 = c0 - seg * 2560u;\n"
    "    device char *o = seg == 0 ? x0 : seg == 1 ? x1 : seg == 2 ? x2 : x3;\n"
    "    const uint stride = p.x_stride[seg];\n"
    "    const uint t_out = t0 + tid.x;\n"
    "    for (uint r = tid.y; r < 32u; r += 8u) {\n"
    "        o[(size_t)(lc0 + r) * stride + t_out] = tile[tid.x][r];\n"
    "    }\n"
    "}\n";

static inline Surf make_surf(id<MTLDevice> dev, uint32_t rows, uint32_t width, BOOL int8) {
    return dmlx_ane_make_surf(dev, rows, width, int8);
}

static inline void free_surf(Surf *s) { dmlx_ane_free_surf(s); }

static inline BOOL check_api(void) { return dmlx_ane_check_api(); }

static uint16_t f32_to_fp16(float v) {
    __fp16 h = (__fp16)v;
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return bits;
}

static NSData *rotation_blob(uint32_t inter) {
    const size_t values = (size_t)inter * ANE_FFN_ROT;
    NSMutableData *blob = [NSMutableData dataWithLength:128 + values * 2];
    uint8_t *b = blob.mutableBytes;
    uint32_t count = 1, version = 2, sentinel = 0xdeadbeef, type = 1;
    uint64_t size = values * 2, offset = 128;
    memcpy(b, &count, 4);
    memcpy(b + 4, &version, 4);
    memcpy(b + 64, &sentinel, 4);
    memcpy(b + 68, &type, 4);
    memcpy(b + 72, &size, 8);
    memcpy(b + 80, &offset, 8);
    uint16_t *dst = (uint16_t *)(b + 128);
    for (uint32_t c = 0; c < inter; ++c) {
        const uint32_t o = c % ANE_FFN_ROT;
        const float sign = ((o * 17u + 3u) & 1u) ? -1.0f : 1.0f;
        for (uint32_t j = 0; j < ANE_FFN_ROT; ++j)
            dst[(size_t)c * ANE_FFN_ROT + j] = f32_to_fp16(sign * (__builtin_parity(o & j) ? -1.0f : 1.0f) / sqrtf((float)ANE_FFN_ROT));
    }
    return blob;
}

static Surf surf_for(AneSplit *s, int half, int set, uint32_t i) {
    const uint32_t hs = s->h_segs;
    const uint32_t ds = s->down_segs;
    if (i < hs) return s->x[half][i];
    if (i == hs) return s->tx[half];
    uint32_t off = hs + 1;
    if (i < off + hs) return s->wg[set][i - off];
    off += hs;
    if (i < off + hs) return s->wu[set][i - off];
    off += hs;
    if (i == off) return s->sg[set];
    if (i == off + 1) return s->su[set];
    off += 2;
    if (i < off + ds) return s->wd[set][i - off];
    return s->sd[set];
}

static NSString *name_at(AneSplit *s, uint32_t i) {
    const uint32_t hs = s->h_segs;
    const uint32_t ds = s->down_segs;
    if (i < hs) return [NSString stringWithFormat:@"x%u", i];
    if (i == hs) return @"tx";
    uint32_t off = hs + 1;
    if (i < off + hs) return [NSString stringWithFormat:@"wg%u", i - off];
    off += hs;
    if (i < off + hs) return [NSString stringWithFormat:@"wu%u", i - off];
    off += hs;
    if (i == off) return @"sg";
    if (i == off + 1) return @"su";
    off += 2;
    if (i < off + ds) return [NSString stringWithFormat:@"wd%u", i - off];
    return @"sd";
}

// Runtime MIL generator for arbitrary (hidden, inter, h_segs, down_segs, row_buckets).
// Uses exact IOSurface element strides so ANE tensor_buffer bindings never drift.
static NSString *generate_ffn_mil(AneSplit *s) {
    NSMutableString *m = [NSMutableString stringWithCapacity:65536];
    [m appendString:@"program(1.3)\n{\n"];
    const uint32_t H = s->hidden;
    const uint32_t I = s->inter;
    const uint32_t hs = s->h_segs;
    const uint32_t ds = s->down_segs;
    const uint64_t tx_es = s->tx[0].stride / 2;
    const uint64_t sg_es = s->sg[0].stride / 2;
    const uint64_t su_es = s->su[0].stride / 2;
    const uint64_t sd_es = s->sd[0].stride / 2;
    const uint64_t y_es = s->y[0].stride / 2;
    const uint64_t y_plane = (uint64_t)(H + 1) * y_es;

    for (uint32_t f = 0; f < s->num_funcs; ++f) {
        const uint32_t rows = s->min_rows + f * s->row_step;
        [m appendFormat:@"    func ffn%u_%u<ios18>(", I, rows];
        for (uint32_t i = 0; i < hs; ++i) {
            const uint64_t xs = s->x[0][i].stride;
            const uint64_t xp = (uint64_t)s->h_seg_w[i] * xs;
            [m appendFormat:@"tensor_buffer<int8, shape=[1, 1, %u, %u], strides=[%llu, %llu, %llu, 1], interleave_factors=[1, 1, 1, 1]> x%u, ",
                s->h_seg_w[i], rows, xp, xp, xs, i];
        }
        [m appendFormat:@"tensor_buffer<fp16, shape=[1, 1, 1, %u], strides=[%llu, %llu, %llu, 1], interleave_factors=[1, 1, 1, 1]> tx, ",
            rows, tx_es, tx_es, tx_es];
        for (uint32_t i = 0; i < hs; ++i) {
            const uint64_t wgs = s->wg[0][i].stride;
            const uint64_t wgp = (uint64_t)I * wgs;
            const uint64_t wus = s->wu[0][i].stride;
            const uint64_t wup = (uint64_t)I * wus;
            [m appendFormat:@"tensor_buffer<int8, shape=[1, 1, %u, %u], strides=[%llu, %llu, %llu, 1], interleave_factors=[1, 1, 1, 1]> wg%u, ",
                I, s->h_seg_w[i], wgp, wgp, wgs, i];
            [m appendFormat:@"tensor_buffer<int8, shape=[1, 1, %u, %u], strides=[%llu, %llu, %llu, 1], interleave_factors=[1, 1, 1, 1]> wu%u, ",
                I, s->h_seg_w[i], wup, wup, wus, i];
        }
        const uint64_t sgp = (uint64_t)I * sg_es;
        const uint64_t sup = (uint64_t)I * su_es;
        [m appendFormat:@"tensor_buffer<fp16, shape=[1, 1, %u, 1], strides=[%llu, %llu, %llu, 1], interleave_factors=[1, 1, 1, 1]> sg, ",
            I, sgp, sgp, sg_es];
        [m appendFormat:@"tensor_buffer<fp16, shape=[1, 1, %u, 1], strides=[%llu, %llu, %llu, 1], interleave_factors=[1, 1, 1, 1]> su, ",
            I, sup, sup, su_es];
        for (uint32_t i = 0; i < ds; ++i) {
            const uint64_t wds = s->wd[0][i].stride;
            const uint64_t wdp = (uint64_t)H * wds;
            [m appendFormat:@"tensor_buffer<int8, shape=[1, 1, %u, %u], strides=[%llu, %llu, %llu, 1], interleave_factors=[1, 1, 1, 1]> wd%u, ",
                H, s->i_seg_w[i], wdp, wdp, wds, i];
        }
        const uint64_t sdp = (uint64_t)H * sd_es;
        [m appendFormat:@"tensor_buffer<fp16, shape=[1, 1, %u, 1], strides=[%llu, %llu, %llu, 1], interleave_factors=[1, 1, 1, 1]> sd) {\n",
            H, sdp, sdp, sd_es];

        for (uint32_t i = 0; i < hs; ++i) {
            [m appendFormat:@"        tensor<int8, [1, 1, %u, %u]> x%u_t = tensor_buffer_to_tensor<ios17>(input = x%u);\n", s->h_seg_w[i], rows, i, i];
        }
        [m appendFormat:@"        tensor<fp16, [1, 1, 1, %u]> tx_t = tensor_buffer_to_tensor<ios17>(input = tx);\n", rows];
        for (uint32_t i = 0; i < hs; ++i) {
            [m appendFormat:@"        tensor<int8, [1, 1, %u, %u]> wg%u_t = tensor_buffer_to_tensor<ios17>(input = wg%u);\n", I, s->h_seg_w[i], i, i];
            [m appendFormat:@"        tensor<int8, [1, 1, %u, %u]> wu%u_t = tensor_buffer_to_tensor<ios17>(input = wu%u);\n", I, s->h_seg_w[i], i, i];
        }
        [m appendFormat:@"        tensor<fp16, [1, 1, %u, 1]> sg_t = tensor_buffer_to_tensor<ios17>(input = sg);\n", I];
        [m appendFormat:@"        tensor<fp16, [1, 1, %u, 1]> su_t = tensor_buffer_to_tensor<ios17>(input = su);\n", I];
        for (uint32_t i = 0; i < ds; ++i) {
            [m appendFormat:@"        tensor<int8, [1, 1, %u, %u]> wd%u_t = tensor_buffer_to_tensor<ios17>(input = wd%u);\n", H, s->i_seg_w[i], i, i];
        }
        [m appendFormat:@"        tensor<fp16, [1, 1, %u, 1]> sd_t = tensor_buffer_to_tensor<ios17>(input = sd);\n", H];

        for (uint32_t i = 0; i < hs; ++i) {
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> x%u_d = dequantize(input = x%u_t, scale = fp16(0x1p-7));\n", s->h_seg_w[i], rows, i, i];
        }
        for (uint32_t i = 0; i < hs; ++i) {
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> wg%u_d = dequantize(input = wg%u_t, scale = fp16(0x1p-7));\n", I, s->h_seg_w[i], i, i];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> gm%u = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wg%u_d, y = x%u_d);\n", I, rows, i, i, i];
        }
        NSString *gm_final = @"gm0";
        for (uint32_t i = 1; i < hs; ++i) {
            NSString *next_sum = [NSString stringWithFormat:@"gm_sum%u", i];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> %@ = add(x = %@, y = gm%u);\n", I, rows, next_sum, gm_final, i];
            gm_final = next_sum;
        }
        [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> gs = mul(x = %@, y = sg_t);\n", I, rows, gm_final];

        for (uint32_t i = 0; i < hs; ++i) {
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> wu%u_d = dequantize(input = wu%u_t, scale = fp16(0x1p-7));\n", I, s->h_seg_w[i], i, i];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> um%u = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wu%u_d, y = x%u_d);\n", I, rows, i, i, i];
        }
        NSString *um_final = @"um0";
        for (uint32_t i = 1; i < hs; ++i) {
            NSString *next_sum = [NSString stringWithFormat:@"um_sum%u", i];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> %@ = add(x = %@, y = um%u);\n", I, rows, next_sum, um_final, i];
            um_final = next_sum;
        }
        [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> us = mul(x = %@, y = su_t);\n", I, rows, um_final];

        [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> gt = mul(x = gs, y = tx_t);\n", I, rows];
        if (s->act_kind == ANE_FFN_ACT_GEGLU) {
            // Clamp gate before cubic polynomial to prevent FP16 overflow while preserving exact gelu_tanh(gt) for |gt| >= 10.
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> g_hi = minimum(x = gt, y = fp16(0x1.4p+3));\n", I, rows];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> g_cl = maximum(x = g_hi, y = fp16(-0x1.4p+3));\n", I, rows];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> g2 = mul(x = g_cl, y = g_cl);\n", I, rows];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> g2c = mul(x = g2, y = fp16(0x1.6e4p-5));\n", I, rows];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> gpoly = add(x = g2c, y = fp16(0x1p+0));\n", I, rows];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> gku = mul(x = g_cl, y = fp16(0x1.988p-1));\n", I, rows];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> garg = mul(x = gku, y = gpoly);\n", I, rows];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> th = tanh(x = garg);\n", I, rows];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> tp = add(x = th, y = fp16(0x1p+0));\n", I, rows];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> gh = mul(x = gt, y = fp16(0x1p-1));\n", I, rows];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> gelu = mul(x = gh, y = tp);\n", I, rows];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> h = mul(x = gelu, y = us);\n", I, rows];
        } else {
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> gh = mul(x = gt, y = fp16(0x1p-1));\n", I, rows];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> th = tanh(x = gh);\n", I, rows];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> tp = add(x = th, y = fp16(0x1p+0));\n", I, rows];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> silu = mul(x = gh, y = tp);\n", I, rows];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> h = mul(x = silu, y = us);\n", I, rows];
        }
        [m appendFormat:@"        tensor<fp16, [1, %u, 1, %u]> h4 = reshape(x = h, shape = tensor<int32, [4]>([1, %u, 1, %u]));\n", I, rows, I, rows];
        [m appendFormat:@"        tensor<fp16, [%u, 512, 1, 1]> rotation = const()[name = string(\"rotation\"), val = tensor<fp16, [%u, 512, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(64)))];\n", I, I];
        [m appendFormat:@"        tensor<fp16, [1, %u, 1, %u]> hr4 = conv(dilations = tensor<int32, [2]>([1, 1]), groups = int32(%u), pad = tensor<int32, [4]>([0, 0, 0, 0]), pad_type = string(\"valid\"), strides = tensor<int32, [2]>([1, 1]), weight = rotation, x = h4);\n", I, rows, I / ANE_FFN_ROT];
        [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> hr = reshape(x = hr4, shape = tensor<int32, [4]>([1, 1, %u, %u]));\n", I, rows, I, rows];
        [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> habs = abs(x = hr);\n", I, rows];
        [m appendFormat:@"        tensor<fp16, [1, 1, 1, %u]> peak = reduce_max(x = habs, axes = tensor<int32, [1]>([2]), keep_dims = bool(true));\n", rows];
        [m appendFormat:@"        tensor<fp16, [1, 1, 1, %u]> floor = maximum(x = peak, y = fp16(0x1p-9));\n", rows];
        [m appendFormat:@"        tensor<fp16, [1, 1, 1, %u]> inverse = real_div(x = fp16(0x1.fcp+6), y = floor);\n", rows];
        [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> hs = mul(x = hr, y = inverse);\n", I, rows];
        [m appendFormat:@"        tensor<int8, [1, 1, %u, %u]> hq = quantize(input = hs, scale = fp16(1), output_dtype = string(\"int8\"));\n", I, rows];
        [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> hd = dequantize(input = hq, scale = fp16(0x1p-7));\n", I, rows];
        [m appendFormat:@"        tensor<fp16, [1, 1, 1, %u]> hscale = mul(x = floor, y = fp16(0x1.0204081020408p+0));\n", rows];

        for (uint32_t i = 0; i < ds; ++i) {
            const uint32_t sw = s->i_seg_w[i];
            if (ds == 1) {
                [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> wd0_d = dequantize(input = wd0_t, scale = fp16(0x1p-7));\n", H, sw];
                [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> dm0 = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wd0_d, y = hd);\n", H, rows];
            } else {
                [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> hd%u = slice_by_size(x = hd, begin = tensor<int32, [4]>([0, 0, %u, 0]), size = tensor<int32, [4]>([1, 1, %u, %u]));\n",
                    sw, rows, i, i * ANE_FFN_SEG, sw, rows];
                [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> wd%u_d = dequantize(input = wd%u_t, scale = fp16(0x1p-7));\n", H, sw, i, i];
                [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> dm%u = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wd%u_d, y = hd%u);\n", H, rows, i, i, i];
            }
        }
        NSString *dm_final = @"dm0";
        for (uint32_t i = 1; i < ds; ++i) {
            NSString *next_sum = [NSString stringWithFormat:@"dm_sum%u", i];
            [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> %@ = add(x = %@, y = dm%u);\n", H, rows, next_sum, dm_final, i];
            dm_final = next_sum;
        }
        [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> ds = mul(x = %@, y = sd_t);\n", H, rows, dm_final];
        [m appendFormat:@"        tensor<fp16, [1, 1, %u, %u]> yt = concat(axis = int32(2), interleave = bool(false), values = (ds, hscale));\n", H + 1, rows];
        [m appendFormat:@"        tensor_buffer<fp16, shape=[1, 1, %u, %u], strides=[%llu, %llu, %llu, 1], interleave_factors=[1, 1, 1, 1]> y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([%llu, %llu, %llu, 1]));\n",
            H + 1, rows, y_plane, y_plane, y_es, y_plane, y_plane, y_es];
        [m appendString:@"    } -> (y);\n"];
    }
    [m appendString:@"}\n"];
    return m;
}

static BOOL load_program(AneSplit *s, const char *mil, size_t mil_len) {
    NSString *gen_mil = nil;
    if (!mil || mil_len == 0) {
        gen_mil = generate_ffn_mil(s);
        mil = [gen_mil UTF8String];
        mil_len = strlen(mil);
    }
    NSString *cache_tag = [NSString stringWithFormat:@"dmlx-ane-ffn-%u-%u-%u-%u-%u%s",
        s->hidden, s->inter, s->min_rows, s->row_step, s->num_funcs,
        s->act_kind == ANE_FFN_ACT_GEGLU ? "-geglu" : ""];
    if (!dmlx_ane_compile_and_load(cache_tag, "ane_split", mil, mil_len, rotation_blob(s->inter),
                                   QOS_CLASS_USER_INTERACTIVE, &s->client, &s->model)) {
        return NO;
    }
    NSDictionary *desc = [s->model modelAttributes][@"ANEFModelDescription"];
    NSArray *procedures = desc[@"ANEFModelProcedures"];
    s->symbols = desc[@"kANEFModelInputSymbolsArrayKey"];
    if (!s->symbols || procedures.count != s->num_funcs) {
        fprintf(stderr, "[ane_split] program has %lu functions, want %u\n",
                (unsigned long)procedures.count, s->num_funcs);
        return NO;
    }
    // Procedure IDs follow the sorted function names, not the program order.
    NSDictionary *ids = desc[@"kANEFModelProcedureNameToIDMapKey"];
    for (uint32_t f = 0; f < s->num_funcs; ++f) {
        const uint32_t rows = s->min_rows + f * s->row_step;
        NSNumber *id_value = ids[[NSString stringWithFormat:@"ffn%u_%u", s->inter, rows]];
        if (!id_value || id_value.unsignedIntegerValue >= procedures.count) return NO;
        NSDictionary *entry = procedures[id_value.unsignedIntegerValue];
        if (![entry[@"ANEFModelProcedureID"] isEqual:id_value]) return NO;
        s->procedure[f] = entry[@"ANEFModelProcedureID"];
        s->input_indices[f] = entry[@"ANEFModelInputSymbolIndexArray"];
        s->output_index[f] = [entry[@"ANEFModelOutputSymbolIndexArray"] firstObject];
        s->function_rows[f] = rows;
        if (!s->procedure[f] || s->input_indices[f].count != s->names_count || !s->output_index[f]) return NO;
        for (int half = 0; half < 2; ++half) {
            for (int set = 0; set < 2; ++set) {
                NSMutableArray *objs = [NSMutableArray arrayWithCapacity:s->names_count];
                for (NSNumber *index in s->input_indices[f]) {
                    NSString *name = s->symbols[index.unsignedIntValue];
                    uint32_t found = s->names_count;
                    for (uint32_t i = 0; i < s->names_count; ++i) {
                        if ([name isEqualToString:name_at(s, i)]) { found = i; break; }
                    }
                    if (found == s->names_count) return NO;
                    [objs addObject:[NSClassFromString(@"_ANEIOSurfaceObject") objectWithIOSurface:surf_for(s, half, set, found).ref]];
                }
                s->input_objects[f][half][set] = [objs copy];
            }
        }
    }
    for (int half = 0; half < 2; ++half) {
        s->output_objects[half] = @[[NSClassFromString(@"_ANEIOSurfaceObject") objectWithIOSurface:s->y[half].ref]];
    }
    return YES;
}

static BOOL compute_row_scales(AneSplit *s);

AneSplit *ane_split_create_dims_strided_act(
    const DmlxAneQ4View *gate,
    const DmlxAneQ4View *up,
    const DmlxAneQ4View *down,
    int layers,
    uint32_t hidden,
    uint32_t inter,
    uint32_t full_inter,
    uint32_t min_rows,
    uint32_t row_step,
    uint32_t num_funcs,
    int32_t act_kind,
    const char *mil,
    size_t mil_len
) {
    @autoreleasepool {
        if (!gate || !up || !down || layers <= 0) return NULL;
        if (hidden < 256u || hidden > ANE_FFN_SEG * ANE_FFN_MAX_H_SEGS || (hidden % 256u) != 0) return NULL;
        if (inter < ANE_FFN_ROT || inter > ANE_FFN_SEG * ANE_FFN_MAX_I_SEGS || (inter % ANE_FFN_ROT) != 0) return NULL;
        if (full_inter == 0) full_inter = inter;
        if (full_inter < inter || (full_inter & 63u) != 0) return NULL;
        if (min_rows == 0) min_rows = ANE_SPLIT_MIN_ROWS;
        if (row_step == 0) row_step = ANE_SPLIT_ROW_STEP;
        if (num_funcs == 0) num_funcs = ANE_SPLIT_FUNCTIONS;
        if (num_funcs > ANE_FFN_MAX_FUNCS) return NULL;
        if (act_kind != ANE_FFN_ACT_SILU && act_kind != ANE_FFN_ACT_GEGLU) return NULL;

        if (!check_api()) {
            fprintf(stderr, "[ane_split] AppleNeuralEngine interface check failed\n");
            return NULL;
        }
        AneSplit *s = (AneSplit *)calloc(1, sizeof(AneSplit));
        if (!s) return NULL;
        s->hidden = hidden;
        s->inter = inter;
        s->full_inter = full_inter;
        s->act_kind = act_kind;
        s->h_segs = (hidden + ANE_FFN_SEG - 1u) / ANE_FFN_SEG;
        s->down_segs = (inter + ANE_FFN_SEG - 1u) / ANE_FFN_SEG;
        for (uint32_t i = 0; i < s->h_segs; ++i) {
            s->h_seg_w[i] = (i + 1u < s->h_segs) ? ANE_FFN_SEG : (hidden - ANE_FFN_SEG * (s->h_segs - 1u));
        }
        for (uint32_t i = 0; i < s->down_segs; ++i) {
            s->i_seg_w[i] = (i + 1u < s->down_segs) ? ANE_FFN_SEG : (inter - ANE_FFN_SEG * (s->down_segs - 1u));
        }
        s->min_rows = min_rows;
        s->row_step = row_step;
        s->num_funcs = num_funcs;
        s->max_rows = min_rows + (num_funcs - 1u) * row_step;
        s->scales_per_layer = 2u * inter + hidden;
        s->names_count = 3u * s->h_segs + s->down_segs + 4u;

        s->dev = MTLCreateSystemDefaultDevice();
        if (!s->dev) {
            ane_split_destroy(s);
            return NULL;
        }
        NSError *err = nil;
        id<MTLLibrary> lib = [s->dev newLibraryWithSource:@(kernels) options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "[ane_split] kernel compile failed: %s\n", err.description.UTF8String);
            ane_split_destroy(s);
            return NULL;
        }
        for (int v = 0; v < 2; ++v) {
            MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
            bool rot = v != 0;
            [fc setConstantValue:&rot type:MTLDataTypeBool atIndex:0];
            id<MTLFunction> fn = [lib newFunctionWithName:@"requant" constantValues:fc error:&err];
            id<MTLComputePipelineState> pso = fn ? [s->dev newComputePipelineStateWithFunction:fn error:&err] : nil;
            if (v) s->requant_down = pso; else s->requant_rows = pso;
        }
        s->pack = [s->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"pack"] error:&err];
        s->pack_scale = [s->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"pack_scale"] error:&err];
        s->pack_tile = [s->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"pack_tile"] error:&err];
        for (int h = 0; h < 2; ++h) {
            s->pack_inv[h] = [s->dev newBufferWithLength:(NSUInteger)s->max_rows * sizeof(float) options:MTLResourceStorageModePrivate];
        }
        for (int v = 0; v < 2; ++v) {
            MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
            bool srot = v != 0;
            [fc setConstantValue:&srot type:MTLDataTypeBool atIndex:1];
            id<MTLFunction> fn = [lib newFunctionWithName:@"stage" constantValues:fc error:&err];
            id<MTLComputePipelineState> pso = fn ? [s->dev newComputePipelineStateWithFunction:fn error:&err] : nil;
            if (v) s->stage_rot = pso; else s->stage_plain = pso;
        }
        if (!s->requant_rows || !s->requant_down || !s->stage_plain || !s->stage_rot || !s->pack ||
            !s->pack_scale || !s->pack_tile || !s->pack_inv[0] || !s->pack_inv[1]) {
            ane_split_destroy(s);
            return NULL;
        }
        s->layers = layers;
        s->weights = [NSMutableArray arrayWithCapacity:(NSUInteger)layers * 9];
        s->offsets = calloc((size_t)layers * 9, sizeof(NSUInteger));
        if (!s->offsets) {
            ane_split_destroy(s);
            return NULL;
        }
        for (int l = 0; l < layers; ++l) {
            const void *ptrs[9] = {
                gate[l].w_ptr, gate[l].scales_ptr, gate[l].biases_ptr,
                up[l].w_ptr, up[l].scales_ptr, up[l].biases_ptr,
                down[l].w_ptr, down[l].scales_ptr, down[l].biases_ptr,
            };
            const size_t lens[9] = {
                gate[l].w_nbytes, gate[l].scales_nbytes, gate[l].biases_nbytes,
                up[l].w_nbytes, up[l].scales_nbytes, up[l].biases_nbytes,
                down[l].w_nbytes, down[l].scales_nbytes, down[l].biases_nbytes,
            };
            for (int k = 0; k < 9; ++k) {
                id<MTLBuffer> b = ptrs[k] ? dmlx_ane_wrap_ptr(s->dev, ptrs[k], lens[k], &s->offsets[l * 9 + k]) : nil;
                if (!b) {
                    ane_split_destroy(s);
                    return NULL;
                }
                [s->weights addObject:b];
            }
        }
        BOOL ok = YES;
        for (int set = 0; set < 2; ++set) {
            for (uint32_t k = 0; k < s->h_segs; ++k) {
                s->wg[set][k] = make_surf(s->dev, s->inter, s->h_seg_w[k], YES);
                s->wu[set][k] = make_surf(s->dev, s->inter, s->h_seg_w[k], YES);
                ok = ok && s->wg[set][k].buf && s->wu[set][k].buf;
            }
            s->sg[set] = make_surf(s->dev, s->inter, 1, NO);
            s->su[set] = make_surf(s->dev, s->inter, 1, NO);
            s->sd[set] = make_surf(s->dev, s->hidden, 1, NO);
            for (uint32_t i = 0; i < s->down_segs; ++i) {
                s->wd[set][i] = make_surf(s->dev, s->hidden, s->i_seg_w[i], YES);
                ok = ok && s->wd[set][i].buf;
            }
            ok = ok && s->sg[set].buf && s->su[set].buf && s->sd[set].buf;
        }
        for (int h = 0; h < 2; ++h) {
            for (uint32_t k = 0; k < s->h_segs; ++k) {
                s->x[h][k] = make_surf(s->dev, s->h_seg_w[k], s->max_rows, YES);
                ok = ok && s->x[h][k].buf;
            }
            s->tx[h] = make_surf(s->dev, 1, s->max_rows, NO);
            s->y[h] = make_surf(s->dev, s->hidden + 1, s->max_rows, NO);
            s->event[h] = [s->dev newSharedEvent];
            ok = ok && s->tx[h].buf && s->y[h].buf;
        }
        s->inflight = dispatch_semaphore_create(ANE_SPLIT_INFLIGHT);
        s->order = [s->dev newSharedEvent];
        if (!ok || !compute_row_scales(s) || !load_program(s, mil, mil_len)) {
            ane_split_destroy(s);
            return NULL;
        }
        return s;
    }
}

AneSplit *ane_split_create_dims_strided(
    const DmlxAneQ4View *gate,
    const DmlxAneQ4View *up,
    const DmlxAneQ4View *down,
    int layers,
    uint32_t hidden,
    uint32_t inter,
    uint32_t full_inter,
    uint32_t min_rows,
    uint32_t row_step,
    uint32_t num_funcs,
    const char *mil,
    size_t mil_len
) {
    return ane_split_create_dims_strided_act(
        gate, up, down, layers, hidden, inter, full_inter,
        min_rows, row_step, num_funcs, ANE_FFN_ACT_SILU, mil, mil_len);
}

AneSplit *ane_split_create_dims(
    const DmlxAneQ4View *gate,
    const DmlxAneQ4View *up,
    const DmlxAneQ4View *down,
    int layers,
    uint32_t hidden,
    uint32_t inter,
    uint32_t min_rows,
    uint32_t row_step,
    uint32_t num_funcs,
    const char *mil,
    size_t mil_len
) {
    return ane_split_create_dims_strided(
        gate, up, down, layers, hidden, inter, inter,
        min_rows, row_step, num_funcs, mil, mil_len);
}

AneSplit *ane_split_create(const Qwen38Q4View *gate, const Qwen38Q4View *up, const Qwen38Q4View *down,
                           int layers, const char *mil, size_t mil_len) {
    if (!gate || !up || !down || layers <= 0) return NULL;
    DmlxAneQ4View *gv = (DmlxAneQ4View *)calloc((size_t)layers, sizeof(DmlxAneQ4View));
    DmlxAneQ4View *uv = (DmlxAneQ4View *)calloc((size_t)layers, sizeof(DmlxAneQ4View));
    DmlxAneQ4View *dv = (DmlxAneQ4View *)calloc((size_t)layers, sizeof(DmlxAneQ4View));
    if (!gv || !uv || !dv) {
        free(gv); free(uv); free(dv);
        return NULL;
    }
    for (int l = 0; l < layers; ++l) {
        gv[l] = (DmlxAneQ4View){ gate[l].w.ptr, gate[l].w.nbytes, gate[l].scales.ptr, gate[l].scales.nbytes, gate[l].biases.ptr, gate[l].biases.nbytes };
        uv[l] = (DmlxAneQ4View){ up[l].w.ptr, up[l].w.nbytes, up[l].scales.ptr, up[l].scales.nbytes, up[l].biases.ptr, up[l].biases.nbytes };
        dv[l] = (DmlxAneQ4View){ down[l].w.ptr, down[l].w.nbytes, down[l].scales.ptr, down[l].scales.nbytes, down[l].biases.ptr, down[l].biases.nbytes };
    }
    AneSplit *res = ane_split_create_dims(
        gv, uv, dv, layers, 5120u, 17408u,
        ANE_SPLIT_MIN_ROWS, ANE_SPLIT_ROW_STEP, ANE_SPLIT_FUNCTIONS,
        mil, mil_len);
    free(gv); free(uv); free(dv);
    return res;
}

void ane_split_destroy(AneSplit *s) {
    if (!s) return;
    @autoreleasepool {
        if (s->inflight) {
            for (int i = 0; i < ANE_SPLIT_INFLIGHT; ++i) dispatch_semaphore_wait(s->inflight, DISPATCH_TIME_FOREVER);
            for (int i = 0; i < ANE_SPLIT_INFLIGHT; ++i) dispatch_semaphore_signal(s->inflight);
        }
        s->inflight = nil;
        if (s->client && s->model) {
            NSError *err = nil;
            [s->client unloadModel:s->model options:@{} qos:QOS_CLASS_USER_INTERACTIVE error:&err];
        }
        s->client = nil;
        s->model = nil;
        s->symbols = nil;
        for (uint32_t f = 0; f < ANE_FFN_MAX_FUNCS; ++f) {
            s->procedure[f] = nil;
            s->input_indices[f] = nil;
            s->output_index[f] = nil;
            for (int h = 0; h < 2; ++h)
                for (int set = 0; set < 2; ++set)
                    s->input_objects[f][h][set] = nil;
        }
        for (int h = 0; h < 2; ++h) s->output_objects[h] = nil;
        for (int set = 0; set < 2; ++set) {
            for (uint32_t k = 0; k < ANE_FFN_MAX_H_SEGS; ++k) {
                free_surf(&s->wg[set][k]);
                free_surf(&s->wu[set][k]);
            }
            free_surf(&s->sg[set]);
            free_surf(&s->su[set]);
            free_surf(&s->sd[set]);
            for (uint32_t i = 0; i < ANE_FFN_MAX_I_SEGS; ++i) free_surf(&s->wd[set][i]);
        }
        for (int h = 0; h < 2; ++h) {
            for (uint32_t k = 0; k < ANE_FFN_MAX_H_SEGS; ++k) free_surf(&s->x[h][k]);
            free_surf(&s->tx[h]);
            free_surf(&s->y[h]);
            s->event[h] = nil;
        }
        s->order = nil;
        s->weights = nil;
        free(s->offsets);
        s->requant_rows = nil;
        s->stage_plain = nil;
        s->stage_rot = nil;
        s->row_scales = nil;
        s->requant_down = nil;
        s->pack = nil;
        s->pack_scale = nil;
        s->pack_tile = nil;
        s->pack_inv[0] = nil;
        s->pack_inv[1] = nil;
        s->dev = nil;
        free(s);
    }
}

static void encode_requant(AneSplit *s, id<MTLComputeCommandEncoder> enc, int first, RqParams p, Surf scale, Surf *outs,
                           uint32_t nout, uint32_t rows) {
    [enc setComputePipelineState:p.rotate ? s->requant_down : s->requant_rows];
    for (int i = 0; i < 3; ++i) [enc setBuffer:s->weights[first + i] offset:s->offsets[first + i] atIndex:i];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc setBuffer:scale.buf offset:0 atIndex:4];
    for (uint32_t i = 0; i < 8; ++i) [enc setBuffer:outs[i < nout ? i : nout - 1].buf offset:0 atIndex:5 + i];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void barrier(AneSplit *s, id<MTLCommandBuffer> cb) {
    ++s->order_value;
    [cb encodeSignalEvent:s->order value:s->order_value];
    [cb encodeWaitForEvent:s->order value:s->order_value];
}

static int requant_layer(AneSplit *s, int layer, int set, void *command_buffer) {
    if (!s || layer < 0 || layer >= s->layers || set < 0 || set > 1 || !command_buffer) return -1;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        barrier(s, cb);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        RqParams p = {0};
        p.wq_stride = s->hidden / 8u;
        p.sb_stride = s->hidden / 64u;
        p.row_off = 0;
        p.cols = s->hidden;
        p.seg = ANE_FFN_SEG;
        p.scale_stride = s->sg[set].stride / 2u;
        for (uint32_t i = 0; i < s->h_segs; ++i) p.out_stride[i] = s->wg[set][i].stride;
        encode_requant(s, enc, layer * 9, p, s->sg[set], s->wg[set], s->h_segs, s->inter);
        p.scale_stride = s->su[set].stride / 2u;
        for (uint32_t i = 0; i < s->h_segs; ++i) p.out_stride[i] = s->wu[set][i].stride;
        encode_requant(s, enc, layer * 9 + 3, p, s->su[set], s->wu[set], s->h_segs, s->inter);

        RqParams d = {0};
        d.wq_stride = s->full_inter / 8u;
        d.sb_stride = s->full_inter / 64u;
        d.col_off = 0;
        d.cols = s->inter;
        d.rotate = 1;
        d.seg = ANE_FFN_SEG;
        d.scale_stride = s->sd[set].stride / 2u;
        for (uint32_t i = 0; i < s->down_segs; ++i) d.out_stride[i] = s->wd[set][i].stride;
        encode_requant(s, enc, layer * 9 + 6, d, s->sd[set], s->wd[set], s->down_segs, s->hidden);
        [enc endEncoding];
        barrier(s, cb);
        return 0;
    }
}

static void encode_stage(AneSplit *s, id<MTLComputeCommandEncoder> enc, int first, StageParams p, NSUInteger scale_off,
                         Surf scale, Surf *outs, uint32_t nout, uint32_t rows, uint32_t blocks) {
    [enc setComputePipelineState:p.rot ? s->stage_rot : s->stage_plain];
    for (int i = 0; i < 3; ++i) [enc setBuffer:s->weights[first + i] offset:s->offsets[first + i] atIndex:i];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc setBuffer:s->row_scales offset:scale_off atIndex:4];
    [enc setBuffer:scale.buf offset:0 atIndex:5];
    for (uint32_t i = 0; i < 8; ++i) [enc setBuffer:outs[i < nout ? i : nout - 1].buf offset:0 atIndex:6 + i];
    [enc dispatchThreadgroups:MTLSizeMake(rows / 8u, blocks, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

int ane_split_prepare(AneSplit *s, int layer, int set, void *command_buffer) {
    if (!s || layer < 0 || layer >= s->layers || set < 0 || set > 1 || !command_buffer) return -1;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        // Gate, up, and down write disjoint IOSurfaces so concurrent dispatch overlaps all three.
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        const NSUInteger base = (NSUInteger)layer * (NSUInteger)s->scales_per_layer * 2u;
        StageParams p = {
            s->hidden / 8u, s->hidden / 64u, 0, 0,
            s->wg[set][0].stride, s->wg[set][s->h_segs - 1u].stride,
            s->sg[set].stride / 2u, 0, s->h_segs
        };
        encode_stage(s, enc, layer * 9, p, base, s->sg[set], s->wg[set], s->h_segs, s->inter, s->hidden / 256u);
        p.out_stride0 = s->wu[set][0].stride;
        p.out_stride_last = s->wu[set][s->h_segs - 1u].stride;
        p.scale_stride = s->su[set].stride / 2u;
        encode_stage(s, enc, layer * 9 + 3, p, base + (NSUInteger)s->inter * 2u, s->su[set], s->wu[set], s->h_segs, s->inter, s->hidden / 256u);
        StageParams d = {
            s->full_inter / 8u, s->full_inter / 64u, 0, 0,
            s->wd[set][0].stride, s->wd[set][s->down_segs - 1u].stride,
            s->sd[set].stride / 2u, 1, s->down_segs
        };
        encode_stage(s, enc, layer * 9 + 6, d, base + (NSUInteger)s->inter * 4u, s->sd[set], s->wd[set], s->down_segs, s->hidden, s->inter / ANE_FFN_ROT);
        [enc endEncoding];
        return 0;
    }
}

static BOOL compute_row_scales(AneSplit *s) {
    s->row_scales = [s->dev newBufferWithLength:(NSUInteger)s->layers * (NSUInteger)s->scales_per_layer * 2u
                                       options:MTLResourceStorageModeShared];
    if (!s->row_scales) return NO;
    id<MTLCommandQueue> q = [s->dev newCommandQueue];
    uint16_t *dst = (uint16_t *)s->row_scales.contents;
    for (int l = 0; l < s->layers; ++l) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            if (requant_layer(s, l, 0, (__bridge void *)cb) != 0) return NO;
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return NO;
        }
        const Surf parts[3] = {s->sg[0], s->su[0], s->sd[0]};
        const uint32_t counts[3] = {s->inter, s->inter, s->hidden};
        uint16_t *out = dst + (size_t)l * (size_t)s->scales_per_layer;
        for (int k = 0; k < 3; ++k) {
            const uint8_t *src = IOSurfaceGetBaseAddress(parts[k].ref);
            for (uint32_t r = 0; r < counts[k]; ++r) memcpy(out + r, src + (size_t)r * parts[k].stride, 2);
            out += counts[k];
        }
    }
    return YES;
}

static int pack_mtl_buf(AneSplit *s, int half, id<MTLBuffer> xb, NSUInteger xo, int rows, id<MTLCommandBuffer> cb, BOOL retain_xb, uint32_t in_is_f16) {
    if (!s || half < 0 || half > 1 || rows <= 0 || (uint32_t)rows > s->max_rows || !xb || !cb) return -1;
    uint32_t f = 0;
    while (f < s->num_funcs && s->function_rows[f] < (uint32_t)rows) ++f;
    if (f >= s->num_funcs) return -1;
    const uint32_t pack_rows = s->function_rows[f];
    PackParams p = {0};
    p.rows = pack_rows;
    p.valid = (uint32_t)rows;
    p.hidden = s->hidden;
    p.h_segs = s->h_segs;
    for (uint32_t k = 0; k < s->h_segs; ++k) p.x_stride[k] = s->x[half][k].stride;
    p.in_is_f16 = in_is_f16;
    if ((pack_rows & 31u) == 0u && (s->hidden & 31u) == 0u && s->pack_scale != nil && s->pack_tile != nil) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:s->pack_scale];
        [enc setBuffer:xb offset:xo atIndex:0];
        [enc setBytes:&p length:sizeof(p) atIndex:1];
        [enc setBuffer:s->tx[half].buf offset:0 atIndex:2];
        [enc setBuffer:s->pack_inv[half] offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(pack_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:s->pack_tile];
        [enc setBuffer:xb offset:xo atIndex:0];
        [enc setBytes:&p length:sizeof(p) atIndex:1];
        [enc setBuffer:s->pack_inv[half] offset:0 atIndex:2];
        for (uint32_t k = 0; k < 4; ++k) {
            [enc setBuffer:s->x[half][k < s->h_segs ? k : s->h_segs - 1u].buf offset:0 atIndex:3 + k];
        }
        [enc dispatchThreadgroups:MTLSizeMake(pack_rows / 32u, s->hidden / 32u, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc endEncoding];
    } else {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:s->pack];
        [enc setBuffer:xb offset:xo atIndex:0];
        [enc setBytes:&p length:sizeof(p) atIndex:1];
        for (uint32_t k = 0; k < 4; ++k) {
            [enc setBuffer:s->x[half][k < s->h_segs ? k : s->h_segs - 1u].buf offset:0 atIndex:2 + k];
        }
        [enc setBuffer:s->tx[half].buf offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(pack_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    }
    if (retain_xb) {
        [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            (void)done;
            (void)xb;
        }];
    }
    [cb encodeSignalEvent:s->event[half] value:s->value[half] + 1];
    return 0;
}

int ane_split_pack(AneSplit *s, int half, const void *x, size_t x_bytes, int rows, void *command_buffer) {
    if (!s || half < 0 || half > 1 || rows <= 0 || (uint32_t)rows > s->max_rows || !command_buffer) return -1;
    if (x_bytes < (size_t)rows * (size_t)s->hidden * 2u) return -1;
    @autoreleasepool {
        NSUInteger xo = 0;
        id<MTLBuffer> xb = dmlx_ane_wrap_ptr(s->dev, x, x_bytes, &xo);
        if (!xb) return -1;
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        barrier(s, cb);
        return pack_mtl_buf(s, half, xb, xo, rows, cb, YES, 0u);
    }
}

int ane_split_pack_buf(AneSplit *s, int half, void *x_mtl_buf, size_t x_off, int rows, void *command_buffer) {
    if (!s || !x_mtl_buf || !command_buffer) return -1;
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_mtl_buf;
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        return pack_mtl_buf(s, half, xb, (NSUInteger)x_off, rows, cb, NO, 0u);
    }
}

int ane_split_pack_buf_f16(AneSplit *s, int half, void *x_mtl_buf, size_t x_off, int rows, void *command_buffer) {
    if (!s || !x_mtl_buf || !command_buffer) return -1;
    @autoreleasepool {
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_mtl_buf;
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        return pack_mtl_buf(s, half, xb, (NSUInteger)x_off, rows, cb, NO, 1u);
    }
}

int ane_split_queue(AneSplit *s, int half, int set, int rows) {
    if (!s || half < 0 || half > 1 || set < 0 || set > 1 || rows <= 0 || (uint32_t)rows > s->max_rows || atomic_load(&s->failed)) return -1;
    uint32_t f = 0;
    while (f < s->num_funcs && s->function_rows[f] < (uint32_t)rows) ++f;
    if (f >= s->num_funcs) return -1;
    @autoreleasepool {
        const uint64_t base = s->value[half];
        id<MTLSharedEvent> event = s->event[half];
        Class sig = NSClassFromString(@"_ANESharedSignalEvent"), wt = NSClassFromString(@"_ANESharedWaitEvent");
        id signal = [sig signalEventWithValue:base + 2 symbolIndex:0 eventType:0 sharedEvent:event];
        id wait = [wt waitEventWithValue:base + 1 sharedEvent:event eventType:0];
        id events = [NSClassFromString(@"_ANESharedEvents") sharedEventsWithSignalEvents:@[signal] waitEvents:@[wait]];
        id request = [NSClassFromString(@"_ANERequest") requestWithInputs:s->input_objects[f][half][set] inputIndices:s->input_indices[f]
            outputs:s->output_objects[half] outputIndices:@[s->output_index[f]] weightsBuffer:nil perfStats:nil
            procedureIndex:s->procedure[f] sharedEvents:events transactionHandle:nil];
        if (!request) return -1;
        s->value[half] = base + 2;
        dispatch_semaphore_wait(s->inflight, DISPATCH_TIME_FOREVER);
        dispatch_semaphore_t inflight = s->inflight;
        _Atomic int *failed = &s->failed;
        __block _Atomic int finished = 0;
        void (^finish)(BOOL) = ^(BOOL success) {
            if (atomic_exchange(&finished, 1)) return;
            if (!success) {
                atomic_store(failed, 1);
                if (event.signaledValue < base + 2) event.signaledValue = base + 2;
            }
            dispatch_semaphore_signal(inflight);
        };
        [request setCompletionHandler:^(BOOL success, NSError *error) {
            (void)error;
            finish(success);
        }];
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 20ull * NSEC_PER_SEC), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
            if (event.signaledValue < base + 2) finish(NO);
        });
        NSError *err = nil;
        if (![s->client evaluateWithModel:s->model options:@{} request:request qos:QOS_CLASS_USER_INTERACTIVE error:&err]) {
            fprintf(stderr, "[ane_split] evaluate failed: %s\n", err.description.UTF8String);
            finish(NO);
            return -1;
        }
        return 0;
    }
}

int ane_split_encode_wait(AneSplit *s, int half, void *command_buffer) {
    if (!s || half < 0 || half > 1 || !command_buffer) return -1;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    [cb encodeWaitForEvent:s->event[half] value:s->value[half]];
    return 0;
}

int ane_split_failed(AneSplit *s) { return s ? atomic_load(&s->failed) : 1; }

void *ane_split_output(AneSplit *s, int half, size_t *bytes) {
    if (!s || half < 0 || half > 1) return NULL;
    if (bytes) *bytes = s->y[half].buf.length;
    return IOSurfaceGetBaseAddress(s->y[half].ref);
}

void *ane_split_tx(AneSplit *s, int half, size_t *bytes) {
    if (!s || half < 0 || half > 1) return NULL;
    if (bytes) *bytes = s->tx[half].buf.length;
    return IOSurfaceGetBaseAddress(s->tx[half].ref);
}

void *ane_split_output_buf(AneSplit *s, int half) {
    if (!s || half < 0 || half > 1) return NULL;
    return (__bridge void *)s->y[half].buf;
}

uint32_t ane_split_output_stride(AneSplit *s, int half) {
    if (!s || half < 0 || half > 1) return 0;
    return s->y[half].stride / 2u;
}

void *ane_split_tx_buf(AneSplit *s, int half) {
    if (!s || half < 0 || half > 1) return NULL;
    return (__bridge void *)s->tx[half].buf;
}

uint32_t ane_split_inter(const AneSplit *s) {
    return s ? s->inter : 0u;
}

int ane_split_run_sync(AneSplit *s, int layer, void *x_mtl_buf, size_t x_off, int rows) {
    if (!s || !x_mtl_buf) return -1;
    @autoreleasepool {
        id<MTLCommandQueue> q = [s->dev newCommandQueue];
        if (!q) return -1;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (!cb) return -1;
        if (ane_split_prepare(s, layer, 0, (__bridge void *)cb) != 0) return -1;
        if (ane_split_pack_buf(s, 0, x_mtl_buf, x_off, rows, (__bridge void *)cb) != 0) return -1;
        [cb commit];
        if (ane_split_queue(s, 0, 0, rows) != 0) {
            [cb waitUntilCompleted];
            return -1;
        }
        id<MTLCommandBuffer> cb_wait = [q commandBuffer];
        if (!cb_wait) {
            [cb waitUntilCompleted];
            return -1;
        }
        if (ane_split_encode_wait(s, 0, (__bridge void *)cb_wait) != 0) {
            [cb waitUntilCompleted];
            return -1;
        }
        [cb_wait commit];
        [cb_wait waitUntilCompleted];
        if (cb_wait.status != MTLCommandBufferStatusCompleted || ane_split_failed(s) != 0) return -1;
        return 0;
    }
}
