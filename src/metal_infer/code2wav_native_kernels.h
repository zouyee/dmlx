// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0

#ifndef DMLX_CODE2WAV_NATIVE_KERNELS_H
#define DMLX_CODE2WAV_NATIVE_KERNELS_H

static const char *const kCode2WavNativeMetalSource = R"METAL(
kernel void c2w_embed_q4(
    const device uint* codes [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint* params [[buffer(5)]], // [frames, hidden, codebook_size]
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint frame = tgid.y;
    const uint channel = tgid.x * 256u + tid;
    const uint frames = params[0];
    const uint hidden = params[1];
    const uint codebook_size = params[2];
    if (frame >= frames || channel >= hidden) return;
    const uint groups = hidden >> 6u;
    const uint row_u32 = hidden >> 3u;
    float sum = 0.0f;
    for (uint q = 0u; q < 16u; ++q) {
        const uint token = codes[frame * 16u + q] + q * codebook_size;
        const uint group = channel >> 6u;
        const uint in_group = channel & 63u;
        const uint packed = w[token * row_u32 + (group << 3u) + (in_group >> 3u)];
        const uint nibble = (packed >> ((in_group & 7u) * 4u)) & 0xFu;
        sum += float(nibble) * float(scales[token * groups + group]) + float(biases[token * groups + group]);
    }
    out[frame * hidden + channel] = bfloat(sum / 16.0f);
}

kernel void c2w_rmsnorm(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint row = tgid.x;
    const device bfloat4* x4 = (const device bfloat4*)(x + row * 1024u);
    const device bfloat4* w4 = (const device bfloat4*)w;
    device bfloat4* o4 = (device bfloat4*)(out + row * 1024u);
    const float4 value = float4(x4[tid]);
    float sum_sq = simd_sum(dot(value, value));
    threadgroup float shared[8];
    if ((tid & 31u) == 0u) shared[tid >> 5u] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float v = (tid < 8u) ? shared[tid] : 0.0f;
        v = simd_sum(v);
        if (tid == 0u) shared[0] = rsqrt(v / 1024.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o4[tid] = bfloat4(float4(bfloat4(value * shared[0])) * float4(w4[tid]));
}

kernel void c2w_rope_write(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_ring [[buffer(4)]],
    device bfloat* v_ring [[buffer(5)]],
    constant uint* params [[buffer(6)]], // [frames, position, window]
    constant float& rope_theta [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint frame = tgid.y;
    const uint head = tgid.x;
    const uint frames = params[0];
    const uint position = params[1] + frame;
    const uint window = params[2];
    if (frame >= frames) return;
    const uint slot = position % window;
    const uint offset = frame * 1024u + head * 64u;
    for (uint i = 0u; i < 64u; ++i) {
        const uint pair = i & 31u;
        const uint inv_freq_i = pair;
        const float inv_freq = metal::precise::pow(rope_theta, -2.0f * float(inv_freq_i) / 64.0f);
        const float angle = float(position) * inv_freq;
        const float c = metal::precise::cos(angle);
        const float s = metal::precise::sin(angle);
        const float x0 = float(q[offset + pair]);
        const float x1 = float(q[offset + pair + 32u]);
        const float rot = (i < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        q_out[offset + i] = bfloat(rot);
        const float k0 = float(k[offset + pair]);
        const float k1 = float(k[offset + pair + 32u]);
        const float krot = (i < 32u) ? (k0 * c - k1 * s) : (k1 * c + k0 * s);
        const size_t ring_offset = ((size_t)head * window + slot) * 64u + i;
        k_ring[ring_offset] = bfloat(krot);
        v_ring[ring_offset] = v[offset + i];
    }
}

kernel void c2w_ring_attention(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* k_ring [[buffer(1)]],
    const device bfloat* v_ring [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint* params [[buffer(4)]], // [frames, position, window]
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint frame = tgid.y;
    const uint head = tgid.x;
    const uint lane = tid;
    const uint frames = params[0];
    const uint position = params[1] + frame;
    const uint window = params[2];
    if (frame >= frames) return;
    const uint kv_len = min(position + 1u, window);
    const uint q_offset = frame * 1024u + head * 64u + lane;
    const float query = float(q[q_offset]);
    float max_score = -1e38f;
    float norm = 0.0f;
    float acc = 0.0f;
    for (uint t = 0u; t < kv_len; ++t) {
        const uint absolute = position + 1u - kv_len + t;
        const uint slot = absolute % window;
        const size_t offset = ((size_t)head * window + slot) * 64u + lane;
        const float score = simd_sum(query * float(k_ring[offset])) * 0.125f;
        const float next_max = max(max_score, score);
        const float alpha = metal::precise::exp(max_score - next_max);
        const float p = metal::precise::exp(score - next_max);
        norm = norm * alpha + p;
        acc = acc * alpha + p * float(v_ring[offset]);
        max_score = next_max;
    }
    out[q_offset] = bfloat(acc / norm);
}

// Group-64 Q4 linear over [frames,K] and [N,K]. K is a multiple of 1024.
kernel void c2w_q4_linear(
    const device bfloat* x [[buffer(0)]],
    const device uint* w [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    const device bfloat* bias [[buffer(4)]],
    const device bfloat* scale [[buffer(5)]],
    const device bfloat* residual [[buffer(6)]],
    device bfloat* out [[buffer(7)]],
    constant uint* params [[buffer(8)]], // [K,N,add_residual,has_bias,scale_mode]
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint K = params[0];
    const uint N = params[1];
    const uint add_residual = params[2];
    const uint has_bias = params[3];
    const uint scale_mode = params[4];
    const uint row0 = tgid.x * 8u + sg * 2u;
    const uint frame = tgid.y;
    if (row0 >= N) return;
    const uint num_groups = K >> 6u;
    const uint row_u32 = K >> 3u;
    const uint n_iters = K >> 10u;
    const device bfloat* xrow = x + (size_t)frame * K;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint it = 0u; it < n_iters; ++it) {
        const uint hg = it * 32u + lane;
        const uint g = hg >> 1u;
        const uint k0 = hg * 32u;
        const size_t woff = (size_t)hg * 4u;
        const device bfloat4* x4 = (const device bfloat4*)(xrow + k0);
        const float4 a0 = float4(x4[0]); const float4 a1 = float4(x4[1]);
        const float4 a2 = float4(x4[2]); const float4 a3 = float4(x4[3]);
        const float4 a4 = float4(x4[4]); const float4 a5 = float4(x4[5]);
        const float4 a6 = float4(x4[6]); const float4 a7 = float4(x4[7]);
        const float4 s4 = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
        const float xs = (s4[0] + s4[1]) + (s4[2] + s4[3]);
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const size_t row = (size_t)(row0 + r);
            const uint4 wd = *((const device uint4*)(w + row * row_u32 + woff));
            const float sc = float(scales[row * num_groups + g]);
            const float bi = float(biases[row * num_groups + g]);
            const float d =
                  float((wd.x >> 0) & 0xFu) * a0[0] + float((wd.x >> 4) & 0xFu) * a0[1]
                + float((wd.x >> 8) & 0xFu) * a0[2] + float((wd.x >> 12) & 0xFu) * a0[3]
                + float((wd.x >> 16) & 0xFu) * a1[0] + float((wd.x >> 20) & 0xFu) * a1[1]
                + float((wd.x >> 24) & 0xFu) * a1[2] + float((wd.x >> 28) & 0xFu) * a1[3]
                + float((wd.y >> 0) & 0xFu) * a2[0] + float((wd.y >> 4) & 0xFu) * a2[1]
                + float((wd.y >> 8) & 0xFu) * a2[2] + float((wd.y >> 12) & 0xFu) * a2[3]
                + float((wd.y >> 16) & 0xFu) * a3[0] + float((wd.y >> 20) & 0xFu) * a3[1]
                + float((wd.y >> 24) & 0xFu) * a3[2] + float((wd.y >> 28) & 0xFu) * a3[3]
                + float((wd.z >> 0) & 0xFu) * a4[0] + float((wd.z >> 4) & 0xFu) * a4[1]
                + float((wd.z >> 8) & 0xFu) * a4[2] + float((wd.z >> 12) & 0xFu) * a4[3]
                + float((wd.z >> 16) & 0xFu) * a4[2] + float((wd.z >> 20) & 0xFu) * a4[3]
                + float((wd.z >> 24) & 0xFu) * a4[2] + float((wd.z >> 28) & 0xFu) * a4[3]
                + float((wd.w >> 0) & 0xFu) * a6[0] + float((wd.w >> 4) & 0xFu) * a6[1]
                + float((wd.w >> 8) & 0xFu) * a6[2] + float((wd.w >> 12) & 0xFu) * a6[3]
                + float((wd.w >> 16) & 0xFu) * a7[0] + float((wd.w >> 20) & 0xFu) * a7[1]
                + float((wd.w >> 24) & 0xFu) * a7[2] + float((wd.w >> 28) & 0xFu) * a7[3];
            if (r == 0u) acc0 += d * sc + xs * bi;
            else acc1 += d * sc + xs * bi;
        }
    }
    const float s0 = simd_sum(acc0);
    const float s1 = simd_sum(acc1);
    if (lane != 0u) return;
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint row = row0 + r;
        float value = (r == 0u) ? s0 : s1;
        if (has_bias != 0u) value += float(bias[row]);
        if (scale_mode == 1u) value *= float(scale[0]);
        else if (scale_mode == 2u) value *= float(scale[row]);
        const size_t offset = (size_t)frame * N + row;
        if (add_residual != 0u) value += float(residual[offset]);
        out[offset] = bfloat(value);
    }
}

kernel void c2w_conv1d(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* history [[buffer(1)]],
    const device bfloat* w [[buffer(2)]],
    const device bfloat* bias [[buffer(3)]],
    const device bfloat* residual [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant uint* params [[buffer(6)]], // [in_channels,kernel,dilation,left_pad,add_residual,out_channels]
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint in_c = params[0];
    const uint taps = params[1];
    const uint dilation = params[2];
    const uint left_pad = params[3];
    const uint add_residual = params[4];
    const uint K = in_c * taps;
    const uint row0 = tgid.x * 8u + sg * 2u;
    const uint frame = tgid.y;
    const uint out_c = params[5];
    if (row0 >= out_c) return;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const uint vec_count = K >> 2u;
    const uint in_vec = in_c >> 2u;
    for (uint i = lane; i < vec_count; i += 32u) {
        const uint tap = i / in_vec;
        const uint channel = i - tap * in_vec;
        const uint padded_pos = frame + tap * dilation;
        const device bfloat4* source;
        if (padded_pos < left_pad) source = (const device bfloat4*)(history + (padded_pos * in_c));
        else source = (const device bfloat4*)(x + ((padded_pos - left_pad) * in_c));
        const float4 value = float4(source[channel]);
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            const uint row = row0 + r;
            if (row >= out_c) continue;
            const float4 weight = float4(((const device bfloat4*)(w + (size_t)row * K))[i]);
            if (r == 0u) acc0 += dot(value, weight);
            else acc1 += dot(value, weight);
        }
    }
    const float s0 = simd_sum(acc0);
    const float s1 = simd_sum(acc1);
    if (lane != 0u) return;
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint row = row0 + r;
        if (row >= out_c) continue;
        float value = ((r == 0u) ? s0 : s1) + float(bias[row]);
        const size_t actual = (size_t)frame * params[5] + row;
        if (add_residual != 0u) value += float(residual[actual]);
        out[actual] = bfloat(value);
    }
}

kernel void c2w_depthwise_conv1d(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* history [[buffer(1)]],
    const device bfloat* w [[buffer(2)]],
    const device bfloat* bias [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant uint* params [[buffer(5)]], // [channels,kernel,dilation,left_pad]
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint channels = params[0];
    const uint taps = params[1];
    const uint dilation = params[2];
    const uint left_pad = params[3];
    const uint channel = tgid.x * 256u + tid;
    const uint frame = tgid.y;
    if (channel >= channels) return;
    float acc = 0.0f;
    for (uint tap = 0u; tap < taps; ++tap) {
        const uint padded_pos = frame + tap * dilation;
        const device bfloat* source = (padded_pos < left_pad) ? history + padded_pos * channels : x + (padded_pos - left_pad) * channels;
        acc += float(source[channel]) * float(w[channel * taps + tap]);
    }
    out[frame * channels + channel] = bfloat(acc + float(bias[channel]));
}

kernel void c2w_history_update(
    const device bfloat* old_history [[buffer(0)]],
    const device bfloat* x [[buffer(1)]],
    device bfloat* history [[buffer(2)]],
    constant uint* params [[buffer(3)]], // [history_samples,new_samples,channels]
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint history_samples = params[0];
    const uint new_samples = params[1];
    const uint channels = params[2];
    const uint sample = tgid.x;
    const uint channel = tgid.y * 256u + tid;
    if (sample >= history_samples || channel >= channels) return;
    const uint source_sample = new_samples + sample;
    const device bfloat* source = source_sample < history_samples
        ? old_history + (source_sample * channels)
        : x + ((source_sample - history_samples) * channels);
    history[sample * channels + channel] = source[channel];
}

kernel void c2w_transconv1d(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* previous_overlap [[buffer(1)]],
    const device bfloat* w [[buffer(2)]],
    const device bfloat* bias [[buffer(3)]],
    device bfloat* overlap [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant uint* params [[buffer(6)]], // [in_c,out_c,kernel,stride,new_frames]
    uint3 tid3 [[thread_position_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint tid = tid3.x;
    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint in_c = params[0];
    const uint out_c = params[1];
    const uint taps = params[2];
    const uint stride = params[3];
    const uint new_frames = params[4];
    const uint row0 = tgid.x * 8u + sg * 2u;
    const uint output_pos = tgid.y;
    const uint emitted = new_frames * stride;
    const uint overlap_samples = taps - stride;
    if (row0 >= out_c || output_pos >= emitted + overlap_samples) return;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint tap = 0u; tap < taps; ++tap) {
        if (output_pos < tap) continue;
        const uint delta = output_pos - tap;
        if (delta % stride != 0u) continue;
        const uint input_pos = delta / stride;
        if (input_pos >= new_frames) continue;
        for (uint i = lane; i < (in_c >> 2u); i += 32u) {
            const float4 value = float4(((const device bfloat4*)(x + (size_t)input_pos * in_c))[i]);
            #pragma unroll
            for (uint r = 0u; r < 2u; ++r) {
                const uint row = row0 + r;
                const float4 weight = float4(((const device bfloat4*)(w + (size_t)row * taps * in_c + tap * in_c))[i]);
                if (r == 0u) acc0 += dot(value, weight);
                else acc1 += dot(value, weight);
            }
        }
    }
    const float s0 = simd_sum(acc0);
    const float s1 = simd_sum(acc1);
    if (lane != 0u) return;
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        const uint row = row0 + r;
        float value = (r == 0u) ? s0 : s1;
        if (output_pos < overlap_samples) value += float(previous_overlap[output_pos * out_c + row]);
        if (output_pos < emitted) out[output_pos * out_c + row] = bfloat(value + float(bias[row]));
        else overlap[(output_pos - emitted) * out_c + row] = bfloat(value);
    }
}

kernel void c2w_layernorm(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    const device bfloat* b [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint row = tgid.x;
    const device bfloat4* x4 = (const device bfloat4*)(x + row * 1024u);
    float4 value = float4(x4[tid]);
    float sum = simd_sum(value[0] + value[1] + value[2] + value[3]);
    float sum2 = simd_sum(dot(value, value));
    threadgroup float shared_sum[8];
    threadgroup float shared_sq[8];
    if ((tid & 31u) == 0u) { shared_sum[tid >> 5u] = sum; shared_sq[tid >> 5u] = sum2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const float s = (tid < 8u) ? shared_sum[tid] : 0.0f;
        const float sq = (tid < 8u) ? shared_sq[tid] : 0.0f;
        if (tid == 0u) {
            shared_sum[0] = simd_sum(s) / 1024.0f;
            shared_sq[0] = simd_sum(sq) / 1024.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = shared_sum[0];
    const float inv = rsqrt(shared_sq[0] - mean * mean + 1e-6f);
    const device bfloat4* w4 = (const device bfloat4*)w;
    const device bfloat4* b4 = (const device bfloat4*)b;
    device bfloat4* o4 = (device bfloat4*)(out + row * 1024u);
    o4[tid] = bfloat4((value - mean) * inv * float4(w4[tid]) + float4(b4[tid]));
}

kernel void c2w_gelu(
    device bfloat* x [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint index = tgid.x * 256u + tid;
    const float value = float(x[index]);
    const float result = 0.5f * value * (1.0f + metal::precise::tanh(0.7978845608028654f * (value + 0.044715f * value * value * value)));
    x[index] = bfloat(result);
}

kernel void c2w_snake(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* exp_alpha [[buffer(1)]],
    const device bfloat* inv_exp_beta [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint* params [[buffer(4)]], // [samples,channels]
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint sample = tgid.y;
    const uint channel = tgid.x * 256u + tid;
    const uint channels = params[1];
    if (sample >= params[0] || channel >= channels) return;
    const uint index = sample * channels + channel;
    const float value = float(x[index]);
    const float s = metal::sin(value * float(exp_alpha[channel]));
    out[index] = bfloat(value + s * s * float(inv_exp_beta[channel]));
}

kernel void c2w_swiglu(
    const device bfloat* gate [[buffer(0)]],
    const device bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint index = tgid.x * 256u + tid;
    const float g = float(gate[index]);
    const bfloat activated = bfloat(g / (1.0f + metal::precise::exp(-g)));
    out[index] = bfloat(float(activated) * float(up[index]));
}

kernel void c2w_clamp_pcm(
    const device bfloat* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint index = tgid.x * 256u + tid;
    out[index] = clamp(float(x[index]), -1.0f, 1.0f);
}
)METAL";

#endif
