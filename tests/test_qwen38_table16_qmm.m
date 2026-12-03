#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#import "src/metal_infer/qwen38_verify_kernels.h"

enum { M = 8, K = 17408, N = 5120, GS = 64, CYCLES = 24, REPS = 96 };

static const char kTable16MSL[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline uint t16_table_offset(uint g, uint fm, uint row, uint i) {
    return ((g * 8 + fm) * 4 + (row >> 1)) * 8 + 2 * i + (row & 1);
}
inline void t16_mma(thread float2 &c, float2 a, bfloat2 b) {
    simdgroup_matrix<float, 8, 8> A, B;
    simdgroup_matrix<float, 8, 8> C;
    A.thread_elements()[0] = a.x; A.thread_elements()[1] = a.y;
    B.thread_elements()[0] = float(b.x); B.thread_elements()[1] = float(b.y);
    C.thread_elements()[0] = c.x; C.thread_elements()[1] = c.y;
    simdgroup_multiply_accumulate(C, A, B, C);
    c.x = C.thread_elements()[0]; c.y = C.thread_elements()[1];
}

kernel void t16_prepare(
    const device bfloat* x [[buffer(0)]],
    device bfloat* table [[buffer(1)]],
    uint tgx [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint K = 17408, BLOCKS = K / 128;
    const uint unit = tgx * 4 + sg, block = unit / 8, row = unit % 8;
    if (block >= BLOCKS) return;
    for (uint chunk = 0; chunk < 2; ++chunk) {
        const uint p = chunk * 64 + 2 * lane;
        for (uint v = 0; v < 2; ++v) {
            const uint pk = p + v, fm = pk >> 4, r = pk & 15, g = r >> 2, i = r & 3;
            const bfloat value = x[row * K + block * 128 + pk];
            table[block * 1024 + t16_table_offset(g, fm, row, i)] = value;
        }
    }
}

#define T16_STEP(CI) do { \
    float2 dot = float2(0); \
    _Pragma("unroll") for (int g = 0; g < 4; ++g) { \
        const int lo = g >> 1, hi = 2 + (g >> 1); \
        const uint qv = ((g & 1) == 0) \
            ? ((wq##CI[lo] & 0xFFFFu) | (wq##CI[hi] << 16)) \
            : ((wq##CI[lo] >> 16) | (wq##CI[hi] & 0xFFFF0000u)); \
        _Pragma("unroll") for (int i = 0; i < 4; ++i) { \
            const uint pr = ((qv >> (4 * i)) & 0x000F000Fu) | 0x64006400u; \
            const half2 hv = as_type<half2>(pr) - half2(1024.0h); \
            const float2 a = fma(float2(float(hv.x), float(hv.y)), float2(sc##CI), float2(bs##CI)); \
            const bfloat2 b = ((thread const bfloat2*)&bq[g])[i]; \
            t16_mma(dot, a, b); \
        } \
    } \
    out[CI] += dot; \
} while (0)

kernel void t16_qmm(
    const device bfloat* table [[buffer(0)]],
    const device uint* w_q [[buffer(1)]],
    const device bfloat* scales [[buffer(2)]],
    const device bfloat* biases [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant int* dims [[buffer(5)]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgx [[threadgroup_position_in_grid]]) {
    constexpr int K = 17408, WK = 16, BK = 128, GS = 64, BN = 32;
    constexpr long ROW_BYTES = K / 2;
    constexpr int GROUPS = K / GS;
    const int M = dims[0], N = dims[2];
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) << 1) | ((lane & 1) << 1);
    const long col = long(tgx) * BN;
    const bool r0 = int(fn) < M, r1 = int(fn) + 1 < M;
    const device uchar* wl = (const device uchar*)w_q + (col + long(fm)) * ROW_BYTES + 8 * fn;
    const long sb = (col + long(fm)) * GROUPS + (fn >> 2);
    float2 out[4] = {float2(0), float2(0), float2(0), float2(0)};
    threadgroup float2 part[15 * 4 * 32];
    for (int k = int(sgid) * BK; k < K; k += WK * BK) {
        vec<bfloat, 8> bq[4];
        _Pragma("unroll") for (int g = 0; g < 4; ++g) {
            bq[g] = *((const device vec<bfloat, 8>*)(table + (k / 128) * 1024 + t16_table_offset(g, fm, fn, 0)));
        }
        const uint4 wq0 = *((const device uint4*)(wl + 0 * ROW_BYTES + k / 2));
        const uint4 wq1 = *((const device uint4*)(wl + 8 * ROW_BYTES + k / 2));
        const uint4 wq2 = *((const device uint4*)(wl + 16 * ROW_BYTES + k / 2));
        const uint4 wq3 = *((const device uint4*)(wl + 24 * ROW_BYTES + k / 2));
        const float sc0 = float(scales[sb + 0 * GROUPS + k / GS]);
        const float sc1 = float(scales[sb + 8 * GROUPS + k / GS]);
        const float sc2 = float(scales[sb + 16 * GROUPS + k / GS]);
        const float sc3 = float(scales[sb + 24 * GROUPS + k / GS]);
        const float bs0 = float(biases[sb + 0 * GROUPS + k / GS]);
        const float bs1 = float(biases[sb + 8 * GROUPS + k / GS]);
        const float bs2 = float(biases[sb + 16 * GROUPS + k / GS]);
        const float bs3 = float(biases[sb + 24 * GROUPS + k / GS]);
        T16_STEP(0); T16_STEP(1); T16_STEP(2); T16_STEP(3);
    }
    if (sgid > 0) {
        for (int ci = 0; ci < 4; ++ci)
            part[((int(sgid) - 1) * 4 + ci) * 32 + int(lane)] = out[ci];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        float2 total[4] = {out[0], out[1], out[2], out[3]};
        for (int wk = 0; wk < WK - 1; ++wk)
            for (int ci = 0; ci < 4; ++ci) total[ci] += part[(wk * 4 + ci) * 32 + int(lane)];
        for (int ci = 0; ci < 4; ++ci) {
            if (r0) y[long(fn) * N + col + ci * 8 + long(fm)] = bfloat(total[ci].x);
            if (r1) y[(long(fn) + 1) * N + col + ci * 8 + long(fm)] = bfloat(total[ci].y);
        }
    }
}
)MSL";

typedef struct {
    id<MTLBuffer> codes;
    id<MTLBuffer> scales;
    id<MTLBuffer> biases;
} WeightSet;

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> plain;
    id<MTLComputePipelineState> prepare;
    id<MTLComputePipelineState> table;
    id<MTLBuffer> x;
    id<MTLBuffer> activation;
    id<MTLBuffer> y_plain;
    id<MTLBuffer> y_table;
    WeightSet weights[CYCLES];
} Harness;

typedef struct {
    double max;
    double rms;
} ErrorStats;

static void fail(NSString *message) {
    fprintf(stderr, "FAIL: %s\n", message.UTF8String);
    exit(1);
}

static void fail_api(NSString *step, NSError *error) {
    fail([NSString stringWithFormat:@"%@: %@", step, error.description ?: @"unknown error"]);
}

static double now_ms(void) {
    return (double)clock_gettime_nsec_np(CLOCK_MONOTONIC) / 1e6;
}

static uint16_t bf16_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    return (uint16_t)u;
}

static float bf16_value(uint16_t x) {
    uint32_t u = (uint32_t)x << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static float frand(float scale) {
    return scale * ((float)rand() / (float)RAND_MAX * 2.0f - 1.0f);
}

static uint32_t host_table_offset(uint32_t block, uint32_t g, uint32_t fm, uint32_t row, uint32_t i) {
    return block * 1024 + ((g * 8 + fm) * 4 + (row >> 1)) * 8 + 2 * i + (row & 1);
}

static id<MTLComputePipelineState> make_pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString *name) {
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (!function) fail([NSString stringWithFormat:@"missing Metal function %@", name]);
    NSError *error = nil;
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    if (!pipeline) fail_api([NSString stringWithFormat:@"pipeline %@", name], error);
    return pipeline;
}

static id<MTLBuffer> make_buffer(id<MTLDevice> device, size_t length) {
    id<MTLBuffer> buffer = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
    if (!buffer) fail([NSString stringWithFormat:@"buffer allocation of %zu bytes", length]);
    return buffer;
}

static void init_harness(Harness *h) {
    h->device = MTLCreateSystemDefaultDevice();
    if (!h->device) fail(@"Metal device");
    h->queue = [h->device newCommandQueue];
    if (!h->queue) fail(@"Metal command queue");
    NSError *error = nil;
    NSString *plain_source = [NSString stringWithUTF8String:kQwen38VerifyMSL];
    id<MTLLibrary> plain_library = [h->device newLibraryWithSource:plain_source options:nil error:&error];
    if (!plain_library) fail_api(@"plain Metal library", error);
    h->plain = make_pipeline(h->device, plain_library, @"q38_qmm_sg8_ct2_k17408");
    if (strlen(kTable16MSL) == 0) fail(@"candidate source missing");
    NSString *table_source = [NSString stringWithUTF8String:kTable16MSL];
    id<MTLLibrary> table_library = [h->device newLibraryWithSource:table_source options:nil error:&error];
    if (!table_library) fail_api(@"Table16 Metal library", error);
    h->prepare = make_pipeline(h->device, table_library, @"t16_prepare");
    h->table = make_pipeline(h->device, table_library, @"t16_qmm");

    h->x = make_buffer(h->device, (size_t)M * K * sizeof(uint16_t));
    h->activation = make_buffer(h->device, (size_t)M * K * sizeof(uint16_t));
    h->y_plain = make_buffer(h->device, (size_t)M * N * sizeof(uint16_t));
    h->y_table = make_buffer(h->device, (size_t)M * N * sizeof(uint16_t));
    uint16_t *x = (uint16_t *)h->x.contents;
    for (size_t i = 0; i < (size_t)M * K; ++i) x[i] = bf16_bits(frand(0.02f));

    for (uint32_t set = 0; set < CYCLES; ++set) {
        WeightSet *w = &h->weights[set];
        w->codes = make_buffer(h->device, (size_t)N * (K / 8) * sizeof(uint32_t));
        w->scales = make_buffer(h->device, (size_t)N * (K / GS) * sizeof(uint16_t));
        w->biases = make_buffer(h->device, (size_t)N * (K / GS) * sizeof(uint16_t));
        uint32_t *codes = (uint32_t *)w->codes.contents;
        uint16_t *scales = (uint16_t *)w->scales.contents;
        uint16_t *biases = (uint16_t *)w->biases.contents;
        for (size_t i = 0; i < (size_t)N * (K / 8); ++i) {
            codes[i] = ((uint32_t)(uint16_t)rand() << 16) | (uint16_t)rand();
        }
        for (size_t i = 0; i < (size_t)N * (K / GS); ++i) {
            scales[i] = bf16_bits(0.005f + fabsf(frand(0.01f)));
            biases[i] = bf16_bits(frand(0.02f));
        }
    }
}

static void finish_command(id<MTLCommandBuffer> command) {
    [command commit];
    [command waitUntilCompleted];
    if (command.status == MTLCommandBufferStatusError) {
        fail_api(@"Metal command", command.error);
    }
    if (command.status != MTLCommandBufferStatusCompleted) fail(@"Metal command did not complete");
}

static void run_plain(Harness *h, uint32_t set) {
    int dims[3] = {M, K, N};
    id<MTLCommandBuffer> command = [h->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    WeightSet *w = &h->weights[set];
    [encoder setComputePipelineState:h->plain];
    [encoder setBuffer:h->x offset:0 atIndex:0];
    [encoder setBuffer:w->codes offset:0 atIndex:1];
    [encoder setBuffer:w->scales offset:0 atIndex:2];
    [encoder setBuffer:w->biases offset:0 atIndex:3];
    [encoder setBuffer:h->y_plain offset:0 atIndex:4];
    [encoder setBytes:dims length:sizeof(dims) atIndex:5];
    [encoder dispatchThreadgroups:MTLSizeMake(N / 32, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    [encoder endEncoding];
    finish_command(command);
}

static void encode_prepare(Harness *h, id<MTLComputeCommandEncoder> encoder) {
    [encoder setComputePipelineState:h->prepare];
    [encoder setBuffer:h->x offset:0 atIndex:0];
    [encoder setBuffer:h->activation offset:0 atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(272, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void run_table(Harness *h, uint32_t set, BOOL include_prepare) {
    int dims[3] = {M, K, N};
    id<MTLCommandBuffer> command = [h->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    WeightSet *w = &h->weights[set];
    if (include_prepare) {
        encode_prepare(h, encoder);
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [encoder setComputePipelineState:h->table];
    [encoder setBuffer:h->activation offset:0 atIndex:0];
    [encoder setBuffer:w->codes offset:0 atIndex:1];
    [encoder setBuffer:w->scales offset:0 atIndex:2];
    [encoder setBuffer:w->biases offset:0 atIndex:3];
    [encoder setBuffer:h->y_table offset:0 atIndex:4];
    [encoder setBytes:dims length:sizeof(dims) atIndex:5];
    [encoder dispatchThreadgroups:MTLSizeMake(N / 32, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    [encoder endEncoding];
    finish_command(command);
}

static double cpu_qmm(const uint16_t *x, const uint32_t *w,
                      const uint16_t *scales, const uint16_t *biases,
                      uint32_t row, uint32_t col) {
    double sum = 0.0;
    for (uint32_t k = 0; k < K; ++k) {
        const uint32_t code = (w[(size_t)col * (K / 8) + k / 8] >> (4 * (k % 8))) & 15u;
        const uint32_t g = k / GS;
        const float s = bf16_value(scales[(size_t)col * (K / GS) + g]);
        const float b = bf16_value(biases[(size_t)col * (K / GS) + g]);
        sum += (double)bf16_value(x[(size_t)row * K + k]) * ((double)s * code + b);
    }
    return sum;
}

static ErrorStats error_stats(const uint16_t *actual, const uint16_t *x,
                              const WeightSet *w, const uint32_t rows[3], const uint32_t cols[7]) {
    double max_error = 0.0, sum_sq = 0.0;
    uint32_t count = 0;
    for (uint32_t ri = 0; ri < 3; ++ri) {
        for (uint32_t ci = 0; ci < 7; ++ci) {
            const uint32_t row = rows[ri], col = cols[ci];
            const double expected = cpu_qmm(x, (const uint32_t *)w->codes.contents,
                                            (const uint16_t *)w->scales.contents,
                                            (const uint16_t *)w->biases.contents, row, col);
            const double error = fabs((double)bf16_value(actual[(size_t)row * N + col]) - expected);
            max_error = fmax(max_error, error);
            sum_sq += error * error;
            ++count;
        }
    }
    return (ErrorStats){max_error, sqrt(sum_sq / count)};
}

static uint32_t check_prepare(Harness *h) {
    const uint16_t *x = (const uint16_t *)h->x.contents;
    const uint16_t *table = (const uint16_t *)h->activation.contents;
    uint32_t table_bad = 0;
    for (uint32_t block = 0; block < K / 128; ++block) {
        for (uint32_t row = 0; row < M; ++row) {
            for (uint32_t p = 0; p < 128; ++p) {
                const uint32_t fm = p >> 4, r = p & 15, g = r >> 2, i = r & 3;
                const uint16_t expected = x[(size_t)row * K + block * 128 + p];
                table_bad += table[host_table_offset(block, g, fm, row, i)] != expected;
            }
        }
    }
    return table_bad;
}

static int check_correctness(Harness *h, ErrorStats *plain_error, ErrorStats *table_error) {
    run_plain(h, 0);
    run_table(h, 0, YES);
    const uint32_t prepare_bad = check_prepare(h);
    const uint16_t *a = (const uint16_t *)h->y_plain.contents;
    const uint16_t *b = (const uint16_t *)h->y_table.contents;
    double max_diff = 0.0, sum_sq = 0.0;
    uint32_t nonfinite = 0;
    for (size_t i = 0; i < (size_t)M * N; ++i) {
        const float av = bf16_value(a[i]), bv = bf16_value(b[i]);
        if (!isfinite(av) || !isfinite(bv)) ++nonfinite;
        const double d = fabs((double)av - bv);
        max_diff = fmax(max_diff, d);
        sum_sq += d * d;
    }
    const uint32_t rows[3] = {0, 3, 7};
    const uint32_t cols[7] = {0, 1, 17, 255, 1024, 4095, 5119};
    const uint16_t *x = (const uint16_t *)h->x.contents;
    *plain_error = error_stats(a, x, &h->weights[0], rows, cols);
    *table_error = error_stats(b, x, &h->weights[0], rows, cols);
    const double rms_gate = fmax(1.25 * plain_error->rms, 1e-6);
    const double max_gate = fmax(1.25 * plain_error->max, 1e-4);
    const BOOL pass = prepare_bad == 0 && nonfinite == 0 && table_error->rms <= rms_gate && table_error->max <= max_gate;
    printf("CORRECTNESS %s prepare_bad=%u nonfinite=%u full_max=%.9g full_rms=%.9g plain_max=%.9g plain_rms=%.9g table_max=%.9g table_rms=%.9g max_gate=%.9g rms_gate=%.9g\n",
           pass ? "PASS" : "FAIL", prepare_bad, nonfinite, max_diff, sqrt(sum_sq / ((size_t)M * N)),
           plain_error->max, plain_error->rms, table_error->max, table_error->rms, max_gate, rms_gate);
    return pass ? 0 : 2;
}

static double time_plain(Harness *h) {
    run_plain(h, 0);
    const double start = now_ms();
    for (uint32_t rep = 0; rep < REPS; ++rep) run_plain(h, rep % CYCLES);
    return (now_ms() - start) / REPS;
}

static double time_table(Harness *h, BOOL include_prepare) {
    run_table(h, 0, YES);
    const double start = now_ms();
    for (uint32_t rep = 0; rep < REPS; ++rep) run_table(h, rep % CYCLES, include_prepare);
    return (now_ms() - start) / REPS;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *arm = argc == 3 && strcmp(argv[1], "--arm") == 0 ? argv[2] : "correctness";
        if (strcmp(arm, "correctness") && strcmp(arm, "plain-qmm") && strcmp(arm, "table16-qmm") &&
            strcmp(arm, "plain-total") && strcmp(arm, "table16-total")) {
            fail(@"usage: test_qwen38_table16_qmm --arm correctness|plain-qmm|table16-qmm|plain-total|table16-total");
        }
        srand(12345);
        Harness h = {};
        init_harness(&h);
        ErrorStats plain_error, table_error;
        const int correctness = check_correctness(&h, &plain_error, &table_error);
        if (correctness != 0) return correctness;
        if (strcmp(arm, "correctness") == 0) return 0;
        const BOOL plain = strncmp(arm, "plain", 5) == 0;
        const BOOL total = strstr(arm, "-total") != NULL;
        const double ms = plain ? time_plain(&h) : time_table(&h, total);
        printf("{\"arm\":\"%s\",\"ms\":%.9f,\"baseline_cpu_max\":%.9g,\"baseline_cpu_rms\":%.9g,\"candidate_cpu_max\":%.9g,\"candidate_cpu_rms\":%.9g}\n",
               arm, ms, plain_error.max, plain_error.rms, table_error.max, table_error.rms);
        return 0;
    }
}
