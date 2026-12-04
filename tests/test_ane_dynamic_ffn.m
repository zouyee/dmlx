#include <sys/time.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <math.h>
#include <objc/runtime.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/qos.h>
#include <time.h>
#include <unistd.h>

@protocol ProbeAneModel
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
- (NSDictionary *)modelAttributes;
@end
@protocol ProbeAneClient
+ (id)sharedConnection;
- (BOOL)compileModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)compiledModelExistsFor:(id)model;
- (void)purgeCompiledModel:(id)model;
- (BOOL)loadModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)unloadModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)evaluateWithModel:(id)model options:(NSDictionary *)options request:(id)request qos:(unsigned)qos error:(NSError **)error;
@end
@protocol ProbeAneSurface
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
@end
@protocol ProbeAneRequest
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)inputIndices outputs:(NSArray *)outputs
          outputIndices:(NSArray *)outputIndices weightsBuffer:(id)weights perfStats:(id)stats
         procedureIndex:(NSNumber *)procedure sharedEvents:(id)events transactionHandle:(NSNumber *)transaction;
- (void)setCompletionHandler:(void (^)(BOOL success, NSError *error))handler;
@end
@protocol ProbeSharedEvents
+ (id)sharedEventsWithSignalEvents:(NSArray *)signals waitEvents:(NSArray *)waits;
@end
@protocol ProbeSignalEvent
+ (id)signalEventWithValue:(uint64_t)value symbolIndex:(unsigned)symbol eventType:(int64_t)type sharedEvent:(id)event;
@end
@protocol ProbeWaitEvent
+ (id)waitEventWithValue:(uint64_t)value sharedEvent:(id)event eventType:(uint64_t)type;
@end

#ifndef M_ROWS
#define M_ROWS 2048
#endif
#define HIDDEN 5120
#ifndef INTERMEDIATE
#define INTERMEDIATE 12800
#endif
#define ROTATE_BLOCK 512
#define INPUT_SEGMENTS 2
#define DOWN_SEGMENTS ((INTERMEDIATE + 2559) / 2560)
#define INPUT_NAMES (10 + DOWN_SEGMENTS)
#define UNIT 128.0
#define PEAK 127.0

static const uint32_t input_widths[INPUT_SEGMENTS] = {2560, 2560};
static uint32_t down_width(uint32_t i) {
    return i + 1 < DOWN_SEGMENTS ? 2560 : INTERMEDIATE - 2560 * (DOWN_SEGMENTS - 1);
}
static const char *const name_table[] = {
    "x0", "x1", "tx", "wg0", "wg1", "wu0", "wu1", "sg", "su",
    "wd0", "wd1", "wd2", "wd3", "wd4", "wd5", "wd6", "wd7"
};
_Static_assert(DOWN_SEGMENTS <= 8, "at most 8 down segments");
static const char *input_name(uint32_t i) { return i == 9 + DOWN_SEGMENTS ? "sd" : name_table[i]; }

typedef struct {
    IOSurfaceRef ref;
    uint32_t rows;
    uint32_t width;
    uint32_t stride;
    BOOL int8;
} ProbeSurface;

typedef struct {
    ProbeSurface x[INPUT_SEGMENTS];
    ProbeSurface tx;
    ProbeSurface wg[2][INPUT_SEGMENTS];
    ProbeSurface wu[2][INPUT_SEGMENTS];
    ProbeSurface sg[2];
    ProbeSurface su[2];
    ProbeSurface wd[2][DOWN_SEGMENTS];
    ProbeSurface sd[2];
    ProbeSurface y;
} ProbeMemory;

static double now_ms(void) {
    return (double)clock_gettime_nsec_np(CLOCK_MONOTONIC) / 1e6;
}

static void fail(NSString *message) {
    fprintf(stderr, "FAIL: %s\n", message.UTF8String);
    exit(1);
}

static void fail_api(NSString *step, NSError *error) {
    fprintf(stderr, "FAIL: %s: %s\n", step.UTF8String, error ? error.description.UTF8String : "unknown error");
    exit(1);
}

static uint16_t f32_to_fp16(float value) {
    __fp16 h = (__fp16)value;
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static float fp16_to_f32(uint16_t bits) {
    __fp16 h;
    memcpy(&h, &bits, sizeof(h));
    return (float)h;
}

static uint32_t row_bytes(uint32_t width, BOOL int8) {
    const uint32_t element = int8 ? 1 : 2;
    return (width * element + 63) / 64 * 64;
}

static ProbeSurface make_surface(uint32_t rows, uint32_t width, BOOL int8) {
    const uint32_t stride = row_bytes(width, int8);
    const size_t size = (size_t)stride * rows;
    NSDictionary *properties = @{
        (id)kIOSurfaceWidth: @(width),
        (id)kIOSurfaceHeight: @(rows),
        (id)kIOSurfaceBytesPerElement: @(int8 ? 1 : 2),
        (id)kIOSurfaceBytesPerRow: @(stride),
        (id)kIOSurfaceAllocSize: @(size),
        (id)kIOSurfacePixelFormat: @(int8 ? 0x4c303038 : 0x4c303068),
    };
    IOSurfaceRef ref = IOSurfaceCreate((__bridge CFDictionaryRef)properties);
    if (!ref) fail(@"IOSurface creation failed");
    if (IOSurfaceGetBytesPerRow(ref) != stride || IOSurfaceGetAllocSize(ref) != size) {
        CFRelease(ref);
        fail(@"IOSurface layout mismatch");
    }
    return (ProbeSurface){ref, rows, width, stride, int8};
}

static void *surface_ptr(ProbeSurface surface) {
    return IOSurfaceGetBaseAddress(surface.ref);
}

static void release_surface(ProbeSurface surface) {
    if (surface.ref) CFRelease(surface.ref);
}

static void release_memory(ProbeMemory *memory) {
    for (uint32_t k = 0; k < INPUT_SEGMENTS; ++k) {
        release_surface(memory->x[k]);
        for (uint32_t set = 0; set < 2; ++set) {
            release_surface(memory->wg[set][k]);
            release_surface(memory->wu[set][k]);
        }
    }
    release_surface(memory->tx);
    for (uint32_t i = 0; i < DOWN_SEGMENTS; ++i) {
        for (uint32_t set = 0; set < 2; ++set) release_surface(memory->wd[set][i]);
    }
    for (uint32_t set = 0; set < 2; ++set) {
        release_surface(memory->sg[set]);
        release_surface(memory->su[set]);
        release_surface(memory->sd[set]);
    }
    release_surface(memory->y);
}

static NSString *clean_encoding(const char *encoding) {
    NSMutableString *result = [NSMutableString string];
    for (const char *p = encoding; p && *p; ++p) {
        if (*p < '0' || *p > '9') [result appendFormat:@"%c", *p];
    }
    return result;
}

static void check_method(Class cls, BOOL class_method, SEL selector, const char *expected) {
    Method method = class_method ? class_getClassMethod(cls, selector) : class_getInstanceMethod(cls, selector);
    if (!method) fail([NSString stringWithFormat:@"missing %s", sel_getName(selector)]);
    const char *actual = method_getTypeEncoding(method);
    if (!actual || ![clean_encoding(actual) isEqualToString:@(expected)]) {
        fail([NSString stringWithFormat:@"signature changed %s: got %s, want %s", sel_getName(selector), actual, expected]);
    }
}

static void check_api(void) {
    if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW)) {
        fail([NSString stringWithUTF8String:dlerror()]);
    }
    Class model = NSClassFromString(@"_ANEModel");
    Class client = NSClassFromString(@"_ANEClient");
    Class surface = NSClassFromString(@"_ANEIOSurfaceObject");
    Class request = NSClassFromString(@"_ANERequest");
    if (!model || !client || !surface || !request) fail(@"missing AppleNeuralEngine class");
    check_method(model, YES, @selector(modelAtURL:key:), "@@:@@");
    check_method(model, NO, @selector(modelAttributes), "@@:");
    check_method(client, YES, @selector(sharedConnection), "@@:");
    check_method(client, NO, @selector(compileModel:options:qos:error:), "B@:@@I^@");
    check_method(client, NO, @selector(compiledModelExistsFor:), "B@:@");
    check_method(client, NO, @selector(purgeCompiledModel:), "v@:@");
    check_method(client, NO, @selector(loadModel:options:qos:error:), "B@:@@I^@");
    check_method(client, NO, @selector(unloadModel:options:qos:error:), "B@:@@I^@");
    check_method(client, NO, @selector(evaluateWithModel:options:request:qos:error:), "B@:@@@I^@");
    check_method(surface, YES, @selector(objectWithIOSurface:), "@@:^{__IOSurface=}");
    check_method(request, YES, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:transactionHandle:), "@@:@@@@@@@@@");
    check_method(request, NO, @selector(setCompletionHandler:), "v@:@?");
    Class events = NSClassFromString(@"_ANESharedEvents");
    Class signal = NSClassFromString(@"_ANESharedSignalEvent");
    Class wait = NSClassFromString(@"_ANESharedWaitEvent");
    if (!events || !signal || !wait) fail(@"missing ANE shared event class");
    check_method(events, YES, @selector(sharedEventsWithSignalEvents:waitEvents:), "@@:@@");
    check_method(signal, YES, @selector(signalEventWithValue:symbolIndex:eventType:sharedEvent:), "@@:QIq@");
    check_method(wait, YES, @selector(waitEventWithValue:sharedEvent:eventType:), "@@:Q@Q");
}

static void append_line(NSMutableString *text, NSString *format, ...) {
    va_list args;
    va_start(args, format);
    NSString *line = [[NSString alloc] initWithFormat:format arguments:args];
    va_end(args);
    [text appendString:line];
    [text appendString:@";\n"];
}

static NSString *buffer_type(uint32_t rows, uint32_t width, uint32_t stride, BOOL int8) {
    const uint32_t element = int8 ? 1 : 2;
    const uint64_t plane = (uint64_t)rows * stride / element;
    return [NSString stringWithFormat:
        @"tensor_buffer<%s, shape=[1, 1, %u, %u], strides=[%llu, %llu, %u, 1], interleave_factors=[1, 1, 1, 1]>",
        int8 ? "int8" : "fp16", rows, width, plane, plane, stride / element];
}

static void append_tensor(NSMutableString *text, const char *type, uint32_t rows, uint32_t width,
                          const char *name, NSString *expression) {
    append_line(text, @"    tensor<%s, [1, 1, %u, %u]> %s = %@",
                type, rows, width, name, expression);
}

__attribute__((unused)) static NSString *make_mil(void) {
    NSMutableArray *parameters = [NSMutableArray array];
    NSMutableString *body = [NSMutableString string];
    for (uint32_t i = 0; i < INPUT_NAMES; ++i) {
        uint32_t rows = M_ROWS, width = 1;
        BOOL int8 = YES;
        if (i < 2) {
            rows = input_widths[i];
            width = M_ROWS;
        } else if (i == 2) {
            int8 = NO;
        } else if (i < 7) {
            rows = INTERMEDIATE;
            width = input_widths[(i - 3) % 2];
        } else if (i < 9) {
            rows = INTERMEDIATE;
            int8 = NO;
        } else if (i < 16) {
            rows = HIDDEN;
            width = down_width(i - 9);
        } else {
            rows = HIDDEN;
            int8 = NO;
        }
        const uint32_t stride = row_bytes(width, int8);
        [parameters addObject:[NSString stringWithFormat:@"%@ %s", buffer_type(rows, width, stride, int8), input_name(i)]];
        char tensor_name[32];
        snprintf(tensor_name, sizeof tensor_name, "%s_t", input_name(i));
        append_tensor(body, int8 ? "int8" : "fp16", rows, width, tensor_name,
                      [NSString stringWithFormat:@"tensor_buffer_to_tensor<ios17>(input = %s)", input_name(i)]);
    }
    printf("stage=mil_projections\n");
    for (uint32_t k = 0; k < INPUT_SEGMENTS; ++k) {
        append_tensor(body, "fp16", input_widths[k], M_ROWS, k == 0 ? "x0_d" : "x1_d",
                      [NSString stringWithFormat:@"dequantize(input = x%u_t, scale = fp16(%a))", k, 1.0 / UNIT]);
        for (uint32_t p = 0; p < 2; ++p) {
            const char *prefix = p == 0 ? "g" : "u";
            append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> w%s%u_d = dequantize(input = w%s%u_t, scale = fp16(%a))", INTERMEDIATE, input_widths[k], prefix, k, prefix, k, 1.0 / UNIT);
            append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> %sm%u = matmul(transpose_x = bool(false), transpose_y = bool(false), x = w%s%u_d, y = x%u_d)", INTERMEDIATE, M_ROWS, prefix, k, prefix, k, k);
        }
    }
    append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> gm = add(x = gm0, y = gm1)", INTERMEDIATE, M_ROWS);
    append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> um = add(x = um0, y = um1)", INTERMEDIATE, M_ROWS);
    append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> gs = mul(x = gm, y = sg_t)", INTERMEDIATE, M_ROWS);
    append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> us = mul(x = um, y = su_t)", INTERMEDIATE, M_ROWS);
    append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> gt = mul(x = gs, y = tx_t)", INTERMEDIATE, M_ROWS);
    append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> gh = mul(x = gt, y = fp16(0.5))", INTERMEDIATE, M_ROWS);
    append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> th = tanh(x = gh)", INTERMEDIATE, M_ROWS);
    append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> tp = add(x = th, y = fp16(1.0))", INTERMEDIATE, M_ROWS);
    append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> silu = mul(x = gh, y = tp)", INTERMEDIATE, M_ROWS);
    append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> h = mul(x = silu, y = us)", INTERMEDIATE, M_ROWS);
    append_line(body, @"    tensor<fp16, [1, %u, 1, %u]> h4 = reshape(x = h, shape = tensor<int32, [4]>([1, %u, 1, %u]))", INTERMEDIATE, M_ROWS, INTERMEDIATE, M_ROWS);
    append_line(body, @"    tensor<fp16, [%u, %u, 1, 1]> rotation = const()[name = string(\"rotation\"), val = tensor<fp16, [%u, %u, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(64)))]", INTERMEDIATE, ROTATE_BLOCK, INTERMEDIATE, ROTATE_BLOCK);
    append_line(body, @"    tensor<fp16, [1, %u, 1, %u]> hr4 = conv(dilations = tensor<int32, [2]>([1, 1]), groups = int32(%u), pad = tensor<int32, [4]>([0, 0, 0, 0]), pad_type = string(\"valid\"), strides = tensor<int32, [2]>([1, 1]), weight = rotation, x = h4)", INTERMEDIATE, M_ROWS, INTERMEDIATE / ROTATE_BLOCK);
    append_tensor(body, "fp16", INTERMEDIATE, M_ROWS, "hr",
                  [NSString stringWithFormat:@"reshape(x = hr4, shape = tensor<int32, [4]>([1, 1, %u, %u]))", INTERMEDIATE, M_ROWS]);
    append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> habs = abs(x = hr)", INTERMEDIATE, M_ROWS);
    append_line(body, @"    tensor<fp16, [1, 1, 1, %u]> peak = reduce_max(x = habs, axes = tensor<int32, [1]>([2]), keep_dims = bool(true))", M_ROWS);
    append_line(body, @"    tensor<fp16, [1, 1, 1, %u]> floor = maximum(x = peak, y = fp16(%a))", M_ROWS, 0x1p-9);
    append_line(body, @"    tensor<fp16, [1, 1, 1, %u]> inverse = real_div(x = fp16(%a), y = floor)", M_ROWS, PEAK);
    append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> hs = mul(x = hr, y = inverse)", INTERMEDIATE, M_ROWS);
    append_line(body, @"    tensor<int8, [1, 1, %u, %u]> hq = quantize(input = hs, scale = fp16(1), output_dtype = string(\"int8\"))", INTERMEDIATE, M_ROWS);
    append_tensor(body, "fp16", INTERMEDIATE, M_ROWS, "hd",
                  [NSString stringWithFormat:@"dequantize(input = hq, scale = fp16(%a))", 1.0 / UNIT]);
    append_line(body, @"    tensor<fp16, [1, 1, 1, %u]> hscale = mul(x = floor, y = fp16(%a))", M_ROWS, UNIT / PEAK);
    printf("stage=mil_down\n");
    uint32_t begin = 0;
    for (uint32_t i = 0; i < DOWN_SEGMENTS; ++i) {
        append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> hd%u = slice_by_size(x = hd, begin = tensor<int32, [4]>([0, 0, %u, 0]), size = tensor<int32, [4]>([1, 1, %u, %u]))", down_width(i), M_ROWS, i, begin, down_width(i), M_ROWS);
        append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> wd%u_d = dequantize(input = wd%u_t, scale = fp16(%a))", HIDDEN, down_width(i), i, i, 1.0 / UNIT);
        append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> dm%u = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wd%u_d, y = hd%u)", HIDDEN, M_ROWS, i, i, i);
        if (i == 1) {
            append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> dsum1 = add(x = dm0, y = dm1)", HIDDEN, M_ROWS);
        } else if (i > 1) {
            append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> dsum%u = add(x = dsum%u, y = dm%u)", HIDDEN, M_ROWS, i, i - 1, i);
        }
        begin += down_width(i);
    }
    append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> ds = mul(x = dsum%u, y = sd_t)", HIDDEN, M_ROWS, DOWN_SEGMENTS - 1);
    append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> yt = concat(axis = int32(2), interleave = bool(false), values = (ds, hscale))", HIDDEN + 1, M_ROWS);
    const uint32_t out_stride = row_bytes(HIDDEN + 1, NO);
    append_line(body, @"    %@ y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([%llu, %llu, %u, 1]))",
                buffer_type(HIDDEN + 1, M_ROWS, out_stride, NO),
                (uint64_t)M_ROWS * out_stride / 2, (uint64_t)M_ROWS * out_stride / 2, out_stride / 2);
    printf("stage=mil_return\n");
    return [NSString stringWithFormat:@"program(1.3)\n{\n  func ffn17408_1024<ios18>(%@) {\n%@    } -> (y);\n}\n",
            [parameters componentsJoinedByString:@", "], body];
}

static NSString *make_mil_fixture(void) {
    NSError *error = nil;
    NSString *source = [NSString stringWithContentsOfFile:(getenv("ANE_FFN_MIL") ? @(getenv("ANE_FFN_MIL")) : @"tests/fixtures/dynamic_ffn.mil") encoding:NSUTF8StringEncoding error:&error];
    if (!source) fail_api(@"read FFN fixture", error);
    return source;
}

static NSString *make_mil_simple(void) {
    const uint32_t x_stride = row_bytes(M_ROWS, YES);
    const uint32_t w_stride = row_bytes(2560, YES);
    NSMutableString *body = [NSMutableString string];
    append_tensor(body, "int8", 2560, M_ROWS, "x0_t", @"tensor_buffer_to_tensor<ios17>(input = x0)");
    append_tensor(body, "int8", INTERMEDIATE, 2560, "wg0_t", @"tensor_buffer_to_tensor<ios17>(input = wg0)");
    append_tensor(body, "fp16", 2560, M_ROWS, "x0_d", @"dequantize(input = x0_t, scale = fp16(0x1p-7))");
    append_tensor(body, "fp16", INTERMEDIATE, 2560, "wg0_d", @"dequantize(input = wg0_t, scale = fp16(0x1p-7))");
    append_tensor(body, "fp16", INTERMEDIATE, M_ROWS, "y_t", @"matmul(transpose_x = bool(false), transpose_y = bool(false), x = wg0_d, y = x0_d)");
    const uint32_t out_stride = row_bytes(M_ROWS, NO);
    append_line(body, @"    %@ y = tensor_to_tensor_buffer<ios17>(input = y_t, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([%llu, %llu, %u, 1]))",
                buffer_type(INTERMEDIATE, M_ROWS, out_stride, NO),
                (uint64_t)INTERMEDIATE * out_stride / 2, (uint64_t)INTERMEDIATE * out_stride / 2, out_stride / 2);
    return [NSString stringWithFormat:
        @"program(1.3)\n{\n  func ffn17408_1024<ios18>(%@ x0, %@ wg0) {\n%@    } -> (y);\n}\n",
        buffer_type(2560, M_ROWS, x_stride, YES), buffer_type(INTERMEDIATE, 2560, w_stride, YES), body];
}

__attribute__((unused)) static int rotation_sign(uint32_t value) {
    return ((value * 17u + 3u) & 1u) ? -1 : 1;
}

static NSData *make_rotation_blob(void) {
    const size_t values = (size_t)INTERMEDIATE * ROTATE_BLOCK;
    NSMutableData *blob = [NSMutableData dataWithLength:128 + values * sizeof(uint16_t)];
    uint8_t *bytes = blob.mutableBytes;
    uint32_t count = 1, version = 2, sentinel = 0xdeadbeef, type = 1;
    uint64_t size = values * sizeof(uint16_t), offset = 128;
    memcpy(bytes, &count, 4);
    memcpy(bytes + 4, &version, 4);
    memcpy(bytes + 64, &sentinel, 4);
    memcpy(bytes + 68, &type, 4);
    memcpy(bytes + 72, &size, 8);
    memcpy(bytes + 80, &offset, 8);
    uint16_t *dst = (uint16_t *)(bytes + 128);
    for (uint32_t c = 0; c < INTERMEDIATE; ++c) {
        const uint32_t output = c % ROTATE_BLOCK;
        for (uint32_t j = 0; j < ROTATE_BLOCK; ++j) {
            const int hadamard = (__builtin_parity(output & j) ? -1 : 1);
            dst[(size_t)c * ROTATE_BLOCK + j] = f32_to_fp16((float)(rotation_sign(output) * hadamard) / sqrtf(ROTATE_BLOCK));
        }
    }
    return blob;
}

static ProbeMemory make_memory(void) {
    ProbeMemory m = {0};
    for (uint32_t k = 0; k < INPUT_SEGMENTS; ++k) {
        m.x[k] = make_surface(input_widths[k], M_ROWS, YES);
        for (uint32_t set = 0; set < 2; ++set) {
            m.wg[set][k] = make_surface(INTERMEDIATE, input_widths[k], YES);
            m.wu[set][k] = make_surface(INTERMEDIATE, input_widths[k], YES);
        }
    }
    m.tx = make_surface(1, M_ROWS, NO);
    for (uint32_t i = 0; i < DOWN_SEGMENTS; ++i) {
        for (uint32_t set = 0; set < 2; ++set) m.wd[set][i] = make_surface(HIDDEN, down_width(i), YES);
    }
    for (uint32_t set = 0; set < 2; ++set) {
        m.sg[set] = make_surface(INTERMEDIATE, 1, NO);
        m.su[set] = make_surface(INTERMEDIATE, 1, NO);
        m.sd[set] = make_surface(HIDDEN, 1, NO);
    }
    m.y = make_surface(HIDDEN + 1, M_ROWS, NO);
    return m;
}

static void check_surface_layout(ProbeSurface surface, uint32_t rows, uint32_t width, const char *name) {
    const uint32_t stride = row_bytes(width, surface.int8);
    if (surface.rows != rows || surface.width != width || surface.stride != stride ||
        IOSurfaceGetHeight(surface.ref) != rows || IOSurfaceGetWidth(surface.ref) != width ||
        IOSurfaceGetBytesPerRow(surface.ref) != stride) {
        fail([NSString stringWithFormat:
            @"%s layout: got rows=%u width=%u stride=%u, want rows=%u width=%u stride=%u",
            name, surface.rows, surface.width, surface.stride, rows, width, stride]);
    }
}

static void check_memory_layout(ProbeMemory *m) {
    for (uint32_t k = 0; k < INPUT_SEGMENTS; ++k) {
        check_surface_layout(m->x[k], input_widths[k], M_ROWS, k == 0 ? "x0" : "x1");
        for (uint32_t set = 0; set < 2; ++set) {
            check_surface_layout(m->wg[set][k], INTERMEDIATE, input_widths[k], "wg");
            check_surface_layout(m->wu[set][k], INTERMEDIATE, input_widths[k], "wu");
        }
    }
    check_surface_layout(m->tx, 1, M_ROWS, "tx");
    for (uint32_t i = 0; i < DOWN_SEGMENTS; ++i) {
        for (uint32_t set = 0; set < 2; ++set) {
            check_surface_layout(m->wd[set][i], HIDDEN, down_width(i), "wd");
        }
    }
    for (uint32_t set = 0; set < 2; ++set) {
        check_surface_layout(m->sg[set], INTERMEDIATE, 1, "sg");
        check_surface_layout(m->su[set], INTERMEDIATE, 1, "su");
        check_surface_layout(m->sd[set], HIDDEN, 1, "sd");
    }
    check_surface_layout(m->y, HIDDEN + 1, M_ROWS, "y");
}

static uint32_t mix(uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352d;
    value ^= value >> 15;
    value *= 0x846ca68b;
    return value ^ (value >> 16);
}

static int8_t code_at(uint32_t seed, uint32_t index, int range) {
    return (int8_t)((int)(mix(seed + index * 97u) % (uint32_t)(2 * range + 1)) - range);
}

static void fill_weight_set(ProbeMemory *m, uint32_t set, uint32_t layer) {
    for (uint32_t k = 0; k < INPUT_SEGMENTS; ++k) {
        int8_t *wg = surface_ptr(m->wg[set][k]);
        int8_t *wu = surface_ptr(m->wu[set][k]);
        for (uint32_t c = 0; c < INTERMEDIATE; ++c) {
            for (uint32_t j = 0; j < input_widths[k]; ++j) {
                const uint32_t index = c * input_widths[k] + j;
                wg[(size_t)c * m->wg[set][k].stride + j] = code_at(1000 + layer * 16 + k, index, 3);
                wu[(size_t)c * m->wu[set][k].stride + j] = code_at(2000 + layer * 16 + k, index, 3);
            }
        }
    }
    for (uint32_t i = 0; i < DOWN_SEGMENTS; ++i) {
        int8_t *wd = surface_ptr(m->wd[set][i]);
        for (uint32_t c = 0; c < HIDDEN; ++c) {
            for (uint32_t j = 0; j < down_width(i); ++j) {
                wd[(size_t)c * m->wd[set][i].stride + j] = code_at(3000 + layer * 16 + i, c * down_width(i) + j, 3);
            }
        }
    }
    uint16_t *sg = surface_ptr(m->sg[set]);
    uint16_t *su = surface_ptr(m->su[set]);
    uint16_t *sd = surface_ptr(m->sd[set]);
    for (uint32_t c = 0; c < INTERMEDIATE; ++c) {
        sg[(size_t)c * (m->sg[set].stride / 2)] = f32_to_fp16(8.0f);
        su[(size_t)c * (m->su[set].stride / 2)] = f32_to_fp16(8.0f);
    }
    for (uint32_t c = 0; c < HIDDEN; ++c) sd[(size_t)c * (m->sd[set].stride / 2)] = f32_to_fp16(0.25f);
}

static void fill_memory(ProbeMemory *m) {
    for (uint32_t k = 0; k < INPUT_SEGMENTS; ++k) {
        int8_t *x = surface_ptr(m->x[k]);
        for (uint32_t c = 0; c < input_widths[k]; ++c) {
            for (uint32_t t = 0; t < M_ROWS; ++t) x[(size_t)c * m->x[k].stride + t] = code_at(100 + k, c * M_ROWS + t, 2);
        }
    }
    uint16_t *tx = surface_ptr(m->tx);
    for (uint32_t t = 0; t < M_ROWS; ++t) tx[t] = f32_to_fp16(1.0);
    uint16_t *y = surface_ptr(m->y);
    for (uint32_t i = 0; i < m->y.rows * m->y.stride / 2; ++i) y[i] = f32_to_fp16(1.0);
    for (uint32_t set = 0; set < 2; ++set) fill_weight_set(m, set, set);
}

static float input_code(ProbeMemory *m, uint32_t segment, uint32_t channel, uint32_t token) {
    const int8_t *x = surface_ptr(m->x[segment]);
    return (float)x[(size_t)channel * m->x[segment].stride + token] / UNIT;
}

static float weight_code(ProbeMemory *m, uint32_t set, uint32_t kind, uint32_t segment,
                         uint32_t channel, uint32_t input) {
    const int8_t *w;
    uint32_t stride;
    if (kind == 0) {
        w = surface_ptr(m->wg[set][segment]);
        stride = m->wg[set][segment].stride;
    } else if (kind == 1) {
        w = surface_ptr(m->wu[set][segment]);
        stride = m->wu[set][segment].stride;
    } else {
        w = surface_ptr(m->wd[set][segment]);
        stride = m->wd[set][segment].stride;
    }
    return (float)w[(size_t)channel * stride + input] / UNIT;
}

static float scale_value(ProbeMemory *m, uint32_t set, uint32_t kind, uint32_t channel) {
    if (kind == 2) {
        const uint16_t *sd = surface_ptr(m->sd[set]);
        return fp16_to_f32(sd[(size_t)channel * (m->sd[set].stride / 2)]);
    }
    const ProbeSurface surface = kind == 0 ? m->sg[set] : m->su[set];
    const uint16_t *s = surface_ptr(surface);
    return fp16_to_f32(s[(size_t)channel * (surface.stride / 2)]);
}

static double reference_hidden(ProbeMemory *m, uint32_t set) {
    const uint16_t *actual = surface_ptr(m->y);
    const uint32_t stride = m->y.stride / 2;
    double error = 0, energy = 0;
    for (uint32_t t = 0; t < 8; ++t) {
        for (uint32_t c = 0; c < ROTATE_BLOCK; ++c) {
            double gate = 0, up = 0;
            for (uint32_t k = 0; k < INPUT_SEGMENTS; ++k) {
                for (uint32_t j = 0; j < input_widths[k]; ++j) {
                    const float x = input_code(m, k, j, t);
                    gate += weight_code(m, set, 0, k, c, j) * x;
                    up += weight_code(m, set, 1, k, c, j) * x;
                }
            }
            gate *= scale_value(m, set, 0, c);
            up *= scale_value(m, set, 1, c);
            const double gh = gate * 0.5;
            const double expected = gh * (1.0 + tanh(gh)) * up;
            const double got = fp16_to_f32(actual[c * stride + t]);
            error += (got - expected) * (got - expected);
            energy += expected * expected;
            if (t == 0 && c == 0) printf("hidden_debug got=%.9g expected=%.9g\n", got, expected);
        }
    }
    return sqrt(error / energy);
}

static double reference_rotated(ProbeMemory *m, uint32_t set) {
    NSData *blob = [NSData dataWithContentsOfFile:@"artifacts/ane_dynamic_ffn_probe_20261203/model/weights.bin"];
    if (!blob) fail(@"rotation blob missing");
    const uint16_t *rotation = (const uint16_t *)(blob.bytes + 128);
    const uint16_t *actual = surface_ptr(m->y);
    const uint32_t stride = m->y.stride / 2;
    double *hidden = malloc(ROTATE_BLOCK * sizeof(double));
    if (!hidden) fail(@"rotation reference allocation failed");
    double error = 0, error_half = 0, energy = 0;
    for (uint32_t t = 0; t < 8; ++t) {
        for (uint32_t c = 0; c < ROTATE_BLOCK; ++c) {
            double gate = 0, up = 0;
            for (uint32_t k = 0; k < INPUT_SEGMENTS; ++k) {
                for (uint32_t j = 0; j < input_widths[k]; ++j) {
                    const float x = input_code(m, k, j, t);
                    gate += weight_code(m, set, 0, k, c, j) * x;
                    up += weight_code(m, set, 1, k, c, j) * x;
                }
            }
            gate *= scale_value(m, set, 0, c);
            up *= scale_value(m, set, 1, c);
            const double gh = gate * 0.5;
            hidden[c] = gh * (1.0 + tanh(gh)) * up;
        }
        for (uint32_t c = 0; c < 8; ++c) {
            double expected = 0;
            __fp16 expected_half = 0;
            for (uint32_t j = 0; j < ROTATE_BLOCK; ++j) {
                const __fp16 value = (__fp16)hidden[j];
                const __fp16 weight = (__fp16)fp16_to_f32(rotation[(size_t)c * ROTATE_BLOCK + j]);
                expected += hidden[j] * fp16_to_f32(rotation[(size_t)c * ROTATE_BLOCK + j]);
                expected_half = (__fp16)(expected_half + (__fp16)(value * weight));
            }
            const double got = fp16_to_f32(actual[c * stride + t]);
            error += (got - expected) * (got - expected);
            error_half += (got - (float)expected_half) * (got - (float)expected_half);
            energy += expected * expected;
            if (t == 0 && c == 0) printf("rotated_debug got=%.9g expected=%.9g\n", got, expected);
        }
    }
    free(hidden);
    printf("rotated_debug half_accumulator_rms=%.8f\n", sqrt(error_half / energy));
    return sqrt(error / energy);
}

static uint64_t output_hash(ProbeMemory *m) {
    if (IOSurfaceLock(m->y.ref, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess) fail(@"IOSurface read lock failed");
    const uint16_t *actual = surface_ptr(m->y);
    const uint32_t stride = m->y.stride / 2;
    uint64_t hash = 14695981039346656037ULL;
    for (uint32_t t = 0; t < 8; ++t) {
        for (uint32_t c = 0; c <= HIDDEN; ++c) {
            const uint16_t value = actual[c * stride + t];
            for (uint32_t byte = 0; byte < 2; ++byte) {
                hash ^= (value >> (byte * 8)) & 0xff;
                hash *= 1099511628211ULL;
            }
        }
    }
    if (IOSurfaceUnlock(m->y.ref, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess) fail(@"IOSurface read unlock failed");
    return hash;
}

static double reference_layer(ProbeMemory *m, uint32_t set, double *rms_out, BOOL quantized) {
    static NSData *rotation_blob = nil;
    if (!rotation_blob) rotation_blob = [NSData dataWithContentsOfFile:@"artifacts/ane_dynamic_ffn_probe_20261203/model/weights.bin"];
    if (!rotation_blob || rotation_blob.length != 128 + (size_t)INTERMEDIATE * ROTATE_BLOCK * sizeof(uint16_t)) {
        fail(@"rotation blob mismatch");
    }
    const uint16_t *rotation = (const uint16_t *)(rotation_blob.bytes + 128);
    const uint32_t tokens = 8;
    double *joined = calloc((size_t)tokens * HIDDEN, sizeof(double));
    double *rotated = malloc(INTERMEDIATE * sizeof(double));
    double *hidden = malloc(INTERMEDIATE * sizeof(double));
    if (!joined || !rotated || !hidden) fail(@"CPU reference allocation failed");
    if (IOSurfaceLock(m->y.ref, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess) {
        fail(@"IOSurface read lock failed");
    }
    const uint16_t *actual = surface_ptr(m->y);
    const uint32_t stride = m->y.stride / 2;
    double error = 0, energy = 0;
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t c = 0; c < INTERMEDIATE; ++c) {
            double gate = 0, up = 0;
            for (uint32_t k = 0; k < INPUT_SEGMENTS; ++k) {
                for (uint32_t j = 0; j < input_widths[k]; ++j) {
                    const float x = input_code(m, k, j, t);
                    gate += weight_code(m, set, 0, k, c, j) * x;
                    up += weight_code(m, set, 1, k, c, j) * x;
                }
            }
            gate *= scale_value(m, set, 0, c);
            up *= scale_value(m, set, 1, c);
            const double gh = gate * 0.5;
            hidden[c] = gh * (1.0 + tanh(gh)) * up;
        }
        double peak = 0;
        for (uint32_t c = 0; c < INTERMEDIATE; ++c) {
            const uint32_t output = c % ROTATE_BLOCK;
            (void)output;
            double value = 0;
            for (uint32_t j = 0; j < ROTATE_BLOCK; ++j) {
                value += hidden[c - output + j] * fp16_to_f32(rotation[(size_t)c * ROTATE_BLOCK + j]);
            }
            rotated[c] = value;
            peak = fmax(peak, fabs(value));
        }
        const double floor = fmax(peak, 0x1p-9);
        if (quantized) {
            const double inv = PEAK / floor;
            for (uint32_t c = 0; c < HIDDEN; ++c) {
                const int q = (int)lrint(rotated[c] * inv);
                const int clamped = q > 127 ? 127 : q < -127 ? -127 : q;
                const double expected = (double)clamped / UNIT;
                const double got = fp16_to_f32(actual[c * stride + t]);
                error += (got - expected) * (got - expected);
                energy += expected * expected;
                if (t == 0 && c == 0) printf("quantized_debug got=%.9g expected=%.9g floor=%.9g\n", got, expected, floor);
            }
            continue;
        }
        for (uint32_t c = 0; c < HIDDEN; ++c) {
            double sum = 0;
            uint32_t begin = 0;
            for (uint32_t i = 0; i < DOWN_SEGMENTS; ++i) {
                for (uint32_t j = 0; j < down_width(i); ++j) {
                    const double hr = rotated[begin + j];
                    const double inv = PEAK / floor;
                    const int q = (int)lrint(hr * inv);
                    const int clamped = q > 127 ? 127 : q < -127 ? -127 : q;
                    sum += weight_code(m, set, 2, i, c, j) * ((double)clamped / UNIT);
                }
                begin += down_width(i);
            }
            joined[t * HIDDEN + c] = sum * scale_value(m, set, 2, c) * floor * (UNIT / PEAK);
        }
    }
    if (quantized) {
        if (energy > 0) *rms_out = sqrt(error / energy);
        free(joined);
        free(rotated);
        free(hidden);
        if (IOSurfaceUnlock(m->y.ref, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess) {
            fail(@"IOSurface read unlock failed");
        }
        return energy;
    }
    uint64_t nonzero = 0;
    float minimum = INFINITY, maximum = -INFINITY;
    for (uint32_t i = 0; i < m->y.rows * stride; ++i) {
        const float value = fp16_to_f32(actual[i]);
        if (value != 0) ++nonzero;
        minimum = fminf(minimum, value);
        maximum = fmaxf(maximum, value);
    }
    printf("reference_debug actual00=%.9g channel_major_hscale0=%.9g old_hscale0=%.9g expected00=%.9g nonzero=%llu min=%.9g max=%.9g\n",
           fp16_to_f32(actual[0]), fp16_to_f32(actual[HIDDEN * stride]),
           fp16_to_f32(actual[HIDDEN]), joined[0], (unsigned long long)nonzero, minimum, maximum);
    for (uint32_t t = 0; t < tokens; ++t) {
        const double hscale = fp16_to_f32(actual[HIDDEN * stride + t]);
        for (uint32_t c = 0; c < HIDDEN; ++c) {
            const double got = fp16_to_f32(actual[c * stride + t]) * hscale;
            const double diff = got - joined[t * HIDDEN + c];
            error += diff * diff;
            energy += joined[t * HIDDEN + c] * joined[t * HIDDEN + c];
        }
    }
    if (energy > 0) *rms_out = sqrt(error / energy);
    free(joined);
    free(rotated);
    free(hidden);
    if (IOSurfaceUnlock(m->y.ref, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess) {
        fail(@"IOSurface read unlock failed");
    }
    return energy;
}

static id surface_object(ProbeSurface surface) {
    Class cls = NSClassFromString(@"_ANEIOSurfaceObject");
    id object = [cls objectWithIOSurface:surface.ref];
    if (!object) fail(@"surface object creation failed");
    return object;
}

static uint64_t late_signal_count = 0;

static uint64_t aned_rss_kib(void) {
    FILE *pipe = popen("ps -A -o rss=,comm=", "r");
    if (!pipe) return 0;
    char line[512];
    uint64_t total = 0;
    while (fgets(line, sizeof line, pipe)) {
        if (strstr(line, "aned")) total += strtoull(line, NULL, 10);
    }
    pclose(pipe);
    return total;
}

static void evaluate_bound(id client, id model, NSNumber *procedure, NSArray *objects, NSArray *input_indices,
                           ProbeSurface output, NSNumber *output_index, uint64_t *evaluate_count) {
    @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLSharedEvent> event = [device newSharedEvent];
    event.signaledValue = 0;
    id signal = [NSClassFromString(@"_ANESharedSignalEvent") signalEventWithValue:2 symbolIndex:0 eventType:0 sharedEvent:event];
    id wait = [NSClassFromString(@"_ANESharedWaitEvent") waitEventWithValue:1 sharedEvent:event eventType:0];
    id events = [NSClassFromString(@"_ANESharedEvents") sharedEventsWithSignalEvents:@[signal] waitEvents:@[wait]];
    if (!signal || !wait || !events) fail(@"ANE shared event creation failed");
    id request = [NSClassFromString(@"_ANERequest") requestWithInputs:objects
        inputIndices:input_indices
        outputs:@[surface_object(output)]
        outputIndices:@[output_index]
        weightsBuffer:nil
        perfStats:nil
        procedureIndex:procedure
        sharedEvents:events
        transactionHandle:nil];
    if (!request) fail(@"request creation failed");
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block BOOL completed = NO;
    [request setCompletionHandler:^(BOOL success, NSError *error) {
        completed = success;
        if (!success) fail_api(@"ANE evaluation", error);
        dispatch_semaphore_signal(done);
    }];
    NSError *error = nil;
    if (![client evaluateWithModel:model options:@{} request:request qos:QOS_CLASS_USER_INITIATED error:&error]) {
        fail_api(@"ANE evaluateWithModel", error);
    }
    event.signaledValue = 1;
    if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10ull * NSEC_PER_SEC)) != 0 || !completed) {
        fail(@"ANE evaluation timeout or failure");
    }
    // The signal event can land after the completion handler; wait for it as Splash does.
    if (event.signaledValue != 2) {
        ++late_signal_count;
        if (![event waitUntilSignaledValue:2 timeoutMS:2000])
            fail([NSString stringWithFormat:@"ANE event did not complete: %llu", (unsigned long long)event.signaledValue]);
    }
    ++*evaluate_count;
    }
}

static void evaluate_layer(ProbeMemory *m, uint32_t set, id client, id model, NSNumber *procedure,
                           NSArray *symbols, NSArray *input_indices, NSNumber *output_index,
                           uint64_t *evaluate_count) {
    @autoreleasepool {
    ProbeSurface surfaces[INPUT_NAMES];
    for (uint32_t k = 0; k < INPUT_SEGMENTS; ++k) {
        surfaces[k] = m->x[k];
        surfaces[3 + k] = m->wg[set][k];
        surfaces[5 + k] = m->wu[set][k];
    }
    surfaces[2] = m->tx;
    surfaces[7] = m->sg[set];
    surfaces[8] = m->su[set];
    for (uint32_t i = 0; i < DOWN_SEGMENTS; ++i) surfaces[9 + i] = m->wd[set][i];
    surfaces[9 + DOWN_SEGMENTS] = m->sd[set];
    NSMutableArray *objects = [NSMutableArray arrayWithCapacity:INPUT_NAMES];
    for (NSNumber *index in input_indices) {
        NSString *name = symbols[index.unsignedIntValue];
        uint32_t found = INPUT_NAMES;
        for (uint32_t i = 0; i < INPUT_NAMES; ++i) {
            if ([name isEqualToString:@(input_name(i))]) {
                found = i;
                break;
            }
        }
        if (found == INPUT_NAMES) fail([NSString stringWithFormat:@"unknown input symbol %@", name]);
        [objects addObject:surface_object(surfaces[found])];
    }
    evaluate_bound(client, model, procedure, objects, input_indices, m->y, output_index, evaluate_count);
    }
}

static NSString *make_mil_down(ProbeMemory *m, ProbeSurface hd) {
    NSMutableArray *parameters = [NSMutableArray array];
    [parameters addObject:[NSString stringWithFormat:@"%@ hd", buffer_type(INTERMEDIATE, M_ROWS, hd.stride, NO)]];
    for (uint32_t i = 0; i < DOWN_SEGMENTS; ++i) {
        [parameters addObject:[NSString stringWithFormat:@"%@ wd%u", buffer_type(HIDDEN, down_width(i), m->wd[0][i].stride, YES), i]];
    }
    [parameters addObject:[NSString stringWithFormat:@"%@ sd", buffer_type(HIDDEN, 1, m->sd[0].stride, NO)]];
    [parameters addObject:[NSString stringWithFormat:@"%@ tx", buffer_type(1, M_ROWS, m->tx.stride, NO)]];
    NSMutableString *body = [NSMutableString string];
    append_tensor(body, "fp16", INTERMEDIATE, M_ROWS, "hd_t", @"tensor_buffer_to_tensor<ios17>(input = hd)");
    append_tensor(body, "fp16", HIDDEN, 1, "sd_t", @"tensor_buffer_to_tensor<ios17>(input = sd)");
    append_tensor(body, "fp16", 1, M_ROWS, "tx_t", @"tensor_buffer_to_tensor<ios17>(input = tx)");
    uint32_t begin = 0;
    for (uint32_t i = 0; i < DOWN_SEGMENTS; ++i) {
        append_line(body, @"    tensor<int8, [1, 1, %u, %u]> wd%u_t = tensor_buffer_to_tensor<ios17>(input = wd%u)", HIDDEN, down_width(i), i, i);
        append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> hd%u = slice_by_size(x = hd_t, begin = tensor<int32, [4]>([0, 0, %u, 0]), size = tensor<int32, [4]>([1, 1, %u, %u]))", down_width(i), M_ROWS, i, begin, down_width(i), M_ROWS);
        append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> wd%u_d = dequantize(input = wd%u_t, scale = fp16(0x1p-7))", HIDDEN, down_width(i), i, i);
        append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> dm%u = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wd%u_d, y = hd%u)", HIDDEN, M_ROWS, i, i, i);
        if (i == 1) append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> dsum1 = add(x = dm0, y = dm1)", HIDDEN, M_ROWS);
        else if (i > 1) append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> dsum%u = add(x = dsum%u, y = dm%u)", HIDDEN, M_ROWS, i, i - 1, i);
        begin += down_width(i);    }
    append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> ds = mul(x = dsum%u, y = sd_t)", HIDDEN, M_ROWS, DOWN_SEGMENTS - 1);
    append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> yt = concat(axis = int32(2), interleave = bool(false), values = (ds, tx_t))", HIDDEN + 1, M_ROWS);
    const uint32_t out_stride = m->y.stride;
    const uint64_t plane = (uint64_t)(HIDDEN + 1) * out_stride / 2;
    append_line(body, @"    %@ y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([%llu, %llu, %u, 1]))",
                buffer_type(HIDDEN + 1, M_ROWS, out_stride, NO), plane, plane, out_stride / 2);
    return [NSString stringWithFormat:@"program(1.3)\n{\n  func down<ios18>(%@) {\n%@    } -> (y);\n}\n",
            [parameters componentsJoinedByString:@", "], body];
}

static void run_down_probe(NSString *root) {
    ProbeMemory memory = make_memory();
    fill_memory(&memory);
    ProbeSurface hd = make_surface(INTERMEDIATE, M_ROWS, NO);
    uint16_t *values = surface_ptr(hd);
    for (uint32_t c = 0; c < INTERMEDIATE; ++c)
        for (uint32_t t = 0; t < M_ROWS; ++t)
            values[(size_t)c * (hd.stride / 2) + t] = f32_to_fp16(code_at(4000, c * M_ROWS + t, 127) / UNIT);
    NSString *mil = make_mil_down(&memory, hd);
    NSString *model_dir = [root stringByAppendingPathComponent:@"down_model"];
    NSError *error = nil;
    if (![[NSFileManager defaultManager] createDirectoryAtPath:model_dir withIntermediateDirectories:YES attributes:nil error:&error] ||
        ![mil writeToFile:[model_dir stringByAppendingPathComponent:@"model.mil"] atomically:YES encoding:NSUTF8StringEncoding error:&error] ||
        ![[NSData data] writeToFile:[model_dir stringByAppendingPathComponent:@"weights.bin"] atomically:YES]) {
        fail_api(@"write down model", error);
    }
    id model = [NSClassFromString(@"_ANEModel") modelAtURL:[NSURL fileURLWithPath:model_dir isDirectory:YES] key:@"dmlx-ane-down-v1"];
    id client = [NSClassFromString(@"_ANEClient") sharedConnection];
    [client purgeCompiledModel:model];
    if (![client compileModel:model options:@{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"}
                          qos:QOS_CLASS_USER_INITIATED error:&error] ||
        ![client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&error]) {
        fail_api(@"compile or load down model", error);
    }
    NSDictionary *description = [model modelAttributes][@"ANEFModelDescription"];
    NSArray *symbols = description[@"kANEFModelInputSymbolsArrayKey"];
    NSDictionary *entry = description[@"ANEFModelProcedures"][0];
    NSArray *indices = entry[@"ANEFModelInputSymbolIndexArray"];
    NSMutableArray *objects = [NSMutableArray array];
    for (NSNumber *index in indices) {
        NSString *name = symbols[index.unsignedIntValue];
        ProbeSurface surface;
        if ([name isEqualToString:@"hd"]) surface = hd;
        else if ([name isEqualToString:@"sd"]) surface = memory.sd[0];
        else if ([name isEqualToString:@"tx"]) surface = memory.tx;
        else surface = memory.wd[0][(uint32_t)(name.UTF8String[2] - '0')];
        [objects addObject:surface_object(surface)];
    }
    uint64_t evaluations = 0;
    evaluate_bound(client, model, entry[@"ANEFModelProcedureID"], objects, indices, memory.y,
                   entry[@"ANEFModelOutputSymbolIndexArray"][0], &evaluations);
    const uint16_t *actual = surface_ptr(memory.y);
    const uint32_t stride = memory.y.stride / 2;
    double error2 = 0, energy = 0;
    for (uint32_t t = 0; t < 8; ++t) {
        for (uint32_t c = 0; c < 512; ++c) {
            double expected = 0;
            uint32_t begin = 0;
            for (uint32_t i = 0; i < DOWN_SEGMENTS; ++i) {
                for (uint32_t j = 0; j < down_width(i); ++j) {
                    const float input = fp16_to_f32(values[(size_t)(begin + j) * (hd.stride / 2) + t]);
                    expected += weight_code(&memory, 0, 2, i, c, j) * input;
                }
                begin += down_width(i);
            }
            expected *= scale_value(&memory, 0, 2, c);
            const double got = fp16_to_f32(actual[c * stride + t]);
            error2 += (got - expected) * (got - expected);
            energy += expected * expected;
            if (t == 0 && c == 0) printf("down_debug got=%.9g expected=%.9g\n", got, expected);
        }
    }
    const double rms = sqrt(error2 / energy);
    printf("down_debug rms=%.8f\n", rms);
    if (!(rms < 0.10)) fail(@"down matmul mismatch");
    if (![client unloadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&error]) fail_api(@"unload down model", error);
    release_surface(hd);
    release_memory(&memory);
    printf("DOWN_OK evaluations=%llu\n", (unsigned long long)evaluations);
}

static void run_simple_probe(NSString *root) {
    ProbeSurface x = make_surface(2560, M_ROWS, YES);
    ProbeSurface w = make_surface(INTERMEDIATE, 2560, YES);
    ProbeSurface y = make_surface(INTERMEDIATE, M_ROWS, NO);
    NSString *mil = make_mil_simple();
    NSString *model_dir = [root stringByAppendingPathComponent:@"simple_model"];
    NSFileManager *files = [NSFileManager defaultManager];
    NSError *error = nil;
    if (![files createDirectoryAtPath:model_dir withIntermediateDirectories:YES attributes:nil error:&error]) {
        fail_api(@"create simple model directory", error);
    }
    if (![mil writeToFile:[model_dir stringByAppendingPathComponent:@"model.mil"]
               atomically:YES encoding:NSUTF8StringEncoding error:&error] ||
        ![[NSData data] writeToFile:[model_dir stringByAppendingPathComponent:@"weights.bin"] atomically:YES]) {
        fail_api(@"write simple model", error);
    }
    id model = [NSClassFromString(@"_ANEModel") modelAtURL:[NSURL fileURLWithPath:model_dir isDirectory:YES]
                                                       key:@"dmlx-ane-simple-v1"];
    id client = [NSClassFromString(@"_ANEClient") sharedConnection];
    [client purgeCompiledModel:model];
    if (![client compileModel:model options:@{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"}
                          qos:QOS_CLASS_USER_INITIATED error:&error] ||
        ![client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&error]) {
        fail_api(@"compile or load simple model", error);
    }
    NSDictionary *description = [model modelAttributes][@"ANEFModelDescription"];
    NSArray *symbols = description[@"kANEFModelInputSymbolsArrayKey"];
    NSDictionary *entry = description[@"ANEFModelProcedures"][0];
    NSArray *input_indices = entry[@"ANEFModelInputSymbolIndexArray"];
    NSMutableArray *objects = [NSMutableArray array];
    for (NSNumber *index in input_indices) {
        [objects addObject:surface_object([symbols[index.unsignedIntValue] isEqualToString:@"x0"] ? x : w)];
    }
    int8_t *xv = surface_ptr(x), *wv = surface_ptr(w);
    for (uint32_t c = 0; c < 2560; ++c)
        for (uint32_t t = 0; t < M_ROWS; ++t) xv[(size_t)c * x.stride + t] = code_at(100, c * M_ROWS + t, 2);
    for (uint32_t c = 0; c < INTERMEDIATE; ++c)
        for (uint32_t j = 0; j < 2560; ++j) wv[(size_t)c * w.stride + j] = code_at(1000, c * 2560 + j, 3);
    uint16_t *yv = surface_ptr(y);
    for (uint32_t i = 0; i < y.rows * y.stride / 2; ++i) yv[i] = f32_to_fp16(1.0f);
    uint64_t evaluations = 0;
    evaluate_bound(client, model, entry[@"ANEFModelProcedureID"], objects, input_indices, y,
                   entry[@"ANEFModelOutputSymbolIndexArray"][0], &evaluations);
    double error2 = 0, energy = 0;
    for (uint32_t c = 0; c < 8; ++c) {
        for (uint32_t t = 0; t < 8; ++t) {
            double expected = 0;
            for (uint32_t j = 0; j < 2560; ++j) {
                expected += (double)xv[(size_t)j * x.stride + t] * wv[(size_t)c * w.stride + j] / (UNIT * UNIT);
            }
            const double got = fp16_to_f32(yv[(size_t)c * (y.stride / 2) + t]);
            error2 += (got - expected) * (got - expected);
            energy += expected * expected;
        }
    }
    const double rms = sqrt(error2 / energy);
    double expected00 = 0;
    for (uint32_t j = 0; j < 2560; ++j) {
        expected00 += (double)xv[(size_t)j * x.stride] * wv[(size_t)j] / (UNIT * UNIT);
    }
    printf("simple_debug got00=%.9g expected00=%.9g rms=%.8f\n", fp16_to_f32(yv[0]), expected00, rms);
    if (!(rms < 0.10)) fail(@"simple INT8 matmul mismatch");
    if (![client unloadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&error]) {
        fail_api(@"unload simple model", error);
    }
    release_surface(x);
    release_surface(w);
    release_surface(y);
    printf("SIMPLE_OK evaluations=%llu\n", (unsigned long long)evaluations);
}

static void run_sum_probe(NSString *root) {
    const uint32_t rows = 64, width = 64;
    ProbeSurface a = make_surface(rows, width, NO);
    ProbeSurface b = make_surface(rows, width, NO);
    ProbeSurface y = make_surface(rows, width, NO);
    NSMutableString *body = [NSMutableString string];
    append_tensor(body, "fp16", rows, width, "at", @"tensor_buffer_to_tensor<ios17>(input = a)");
    append_tensor(body, "fp16", rows, width, "bt", @"tensor_buffer_to_tensor<ios17>(input = b)");
    append_tensor(body, "fp16", rows, width, "sum", @"add(x = at, y = bt)");
    append_line(body, @"    %@ y = tensor_to_tensor_buffer<ios17>(input = sum, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([4096, 4096, 64, 1]))",
                buffer_type(rows, width, y.stride, NO));
    NSString *mil = [NSString stringWithFormat:@"program(1.3)\n{\n  func sum<ios18>(%@ a, %@ b) {\n%@    } -> (y);\n}\n",
                     buffer_type(rows, width, a.stride, NO), buffer_type(rows, width, b.stride, NO), body];
    NSString *model_dir = [root stringByAppendingPathComponent:@"sum_model"];
    NSFileManager *files = [NSFileManager defaultManager];
    NSError *error = nil;
    if (![files createDirectoryAtPath:model_dir withIntermediateDirectories:YES attributes:nil error:&error]) {
        fail_api(@"create sum model directory", error);
    }
    if (![mil writeToFile:[model_dir stringByAppendingPathComponent:@"model.mil"]
               atomically:YES encoding:NSUTF8StringEncoding error:&error] ||
        ![[NSData data] writeToFile:[model_dir stringByAppendingPathComponent:@"weights.bin"] atomically:YES]) {
        fail_api(@"write sum model", error);
    }
    id model = [NSClassFromString(@"_ANEModel") modelAtURL:[NSURL fileURLWithPath:model_dir isDirectory:YES]
                                                       key:@"dmlx-ane-sum-v1"];
    id client = [NSClassFromString(@"_ANEClient") sharedConnection];
    [client purgeCompiledModel:model];
    if (![client compileModel:model options:@{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"}
                          qos:QOS_CLASS_USER_INITIATED error:&error] ||
        ![client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&error]) {
        fail_api(@"compile or load sum model", error);
    }
    NSDictionary *description = [model modelAttributes][@"ANEFModelDescription"];
    NSArray *symbols = description[@"kANEFModelInputSymbolsArrayKey"];
    NSDictionary *entry = description[@"ANEFModelProcedures"][0];
    NSArray *input_indices = entry[@"ANEFModelInputSymbolIndexArray"];
    NSMutableArray *objects = [NSMutableArray array];
    for (NSNumber *index in input_indices) {
        [objects addObject:surface_object([symbols[index.unsignedIntValue] isEqualToString:@"a"] ? a : b)];
    }
    uint16_t *av = surface_ptr(a), *bv = surface_ptr(b), *yv = surface_ptr(y);
    for (uint32_t i = 0; i < rows * width; ++i) {
        av[i] = f32_to_fp16((float)(i % 17) - 8.0f);
        bv[i] = f32_to_fp16((float)(i % 13) - 6.0f);
        yv[i] = f32_to_fp16(1000.0f);
    }
    uint64_t evaluations = 0;
    evaluate_bound(client, model, entry[@"ANEFModelProcedureID"], objects, input_indices, y,
                   entry[@"ANEFModelOutputSymbolIndexArray"][0], &evaluations);
    for (uint32_t i = 0; i < rows * width; ++i) {
        const float expected = fp16_to_f32(av[i]) + fp16_to_f32(bv[i]);
        if (fabsf(fp16_to_f32(yv[i]) - expected) > 0.001f) {
            fail([NSString stringWithFormat:@"sum output[%u]=%.9g, want %.9g", i, fp16_to_f32(yv[i]), expected]);
        }
    }
    if (![client unloadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&error]) {
        fail_api(@"unload sum model", error);
    }
    release_surface(a);
    release_surface(b);
    release_surface(y);
    printf("SUM_OK evaluations=%llu\n", (unsigned long long)evaluations);
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        setbuf(stdout, NULL);
        printf("stage=api\n");
        check_api();
        ProbeSurface smoke = make_surface(8, 64, YES);
        if (smoke.stride != 64 || !surface_ptr(smoke)) return 1;
        release_surface(smoke);
        printf("API_OK\nSURFACE_OK\n");
        if (argc == 2 && strcmp(argv[1], "--smoke") == 0) return 0;
        if (argc == 2 && strcmp(argv[1], "--layout") == 0) {
            ProbeMemory memory = make_memory();
            check_memory_layout(&memory);
            release_memory(&memory);
            printf("LAYOUT_OK\n");
            return 0;
        }

        NSFileManager *files = [NSFileManager defaultManager];
        NSString *root = [[NSString stringWithUTF8String:"artifacts/ane_dynamic_ffn_probe_20261203"] stringByStandardizingPath];
        if (argc == 2 && strcmp(argv[1], "--sum") == 0) {
            run_sum_probe(root);
            return 0;
        }
        if (argc == 2 && strcmp(argv[1], "--simple") == 0) {
            run_simple_probe(root);
            return 0;
        }
        if (argc == 2 && strcmp(argv[1], "--down") == 0) {
            run_down_probe(root);
            return 0;
        }
        NSString *model_dir = [root stringByAppendingPathComponent:@"model"];
        NSError *error = nil;
        if (![files createDirectoryAtPath:model_dir withIntermediateDirectories:YES attributes:nil error:&error]) {
            fail_api(@"create model directory", error);
        }
        const BOOL simple = argc == 2 && strcmp(argv[1], "--simple") == 0;
        const BOOL known = argc == 2 && strcmp(argv[1], "--known") == 0;
        const BOOL hidden = argc == 2 && strcmp(argv[1], "--hidden") == 0;
        const BOOL rotated = argc == 2 && strcmp(argv[1], "--rotated") == 0;
        const BOOL quantized = argc == 2 && strcmp(argv[1], "--quantized") == 0;
        const BOOL purge_mode = argc == 2 && strcmp(argv[1], "--memory-purge") == 0;
        const BOOL recreate_mode = argc == 2 && strcmp(argv[1], "--memory-recreate") == 0;
        const BOOL control_mode = argc == 2 && strcmp(argv[1], "--memory-control") == 0;
        const BOOL memory_mode = (argc == 2 && strcmp(argv[1], "--memory") == 0) || purge_mode || recreate_mode || control_mode;
        const uint32_t trials = (recreate_mode || control_mode) ? 12 : memory_mode ? 6 : 2;
        const uint32_t layers_per_trial = (purge_mode || recreate_mode || control_mode) ? 1 : 64;
        const BOOL reuse_compilation = memory_mode && !purge_mode;
        const BOOL front = hidden || rotated || quantized;
        if (known) model_dir = @"/var/folders/w2/t790g90s0bn2rk3symm2ykj40000gn/C/splash-ane/468de59d95a62ab6";
        printf("stage=mil\n");
        NSString *mil = simple ? make_mil_simple() : make_mil_fixture();
        if (front) {
            NSString *marker = quantized ? @"        tensor<fp16, [1, 1, 1, 2048]> hscale" : rotated ? @"        tensor<fp16, [1, 1, 12800, 2048]> habs" : @"        tensor<fp16, [1, 12800, 1, 2048]> h4";
            NSString *source = quantized ? @"hd" : rotated ? @"hr" : @"h";
            NSRange end = [mil rangeOfString:marker];
            if (end.location == NSNotFound) fail(@"front probe cannot find output");
            const uint32_t out_stride = row_bytes(M_ROWS, NO);
            const uint64_t plane = (uint64_t)HIDDEN * out_stride / 2;
            mil = [NSString stringWithFormat:
                @"%@        tensor<fp16, [1, 1, 5120, 2048]> front = slice_by_size(x = %@, begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>([1, 1, 5120, 2048]));\n"
                 "        %@ y = tensor_to_tensor_buffer<ios17>(input = front, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([%llu, %llu, 2048, 1]));\n"
                 "    } -> (y);\n}\n",
                [mil substringToIndex:end.location], source, buffer_type(HIDDEN, M_ROWS, out_stride, NO), plane, plane];
        }
        printf("stage=write_model\n");
        if (!known) {
            if (![mil writeToFile:[model_dir stringByAppendingPathComponent:@"model.mil"]
                       atomically:YES encoding:NSUTF8StringEncoding error:&error]) {
                fail_api(@"write model.mil", error);
            }
            if (!known && ![make_rotation_blob() writeToFile:[model_dir stringByAppendingPathComponent:@"weights.bin"] atomically:YES]) {
                fail(@"write weights.bin failed");
            }
        }
        printf("stage=model_create\n");
        Class model_class = NSClassFromString(@"_ANEModel");
        id model = [model_class modelAtURL:[NSURL fileURLWithPath:model_dir isDirectory:YES] key:@"0123456789abcdef"];
        if (!model) fail(@"model creation failed");
        id client = [NSClassFromString(@"_ANEClient") sharedConnection];
        if (!client) fail(@"ANE client unavailable");
        [client purgeCompiledModel:model];

        if (argc == 3 && strcmp(argv[1], "--resident") == 0) {
            const uint32_t evals = (uint32_t)strtoul(argv[2], NULL, 10);
            printf("resident start_aned_rss_kib=%llu\n", (unsigned long long)aned_rss_kib());
            if (![client compileModel:model options:@{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"}
                                  qos:QOS_CLASS_USER_INITIATED error:&error]) fail_api(@"compile model", error);
            if (![client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&error]) fail_api(@"load model", error);
            printf("resident loaded_aned_rss_kib=%llu\n", (unsigned long long)aned_rss_kib());
            NSDictionary *description = [model modelAttributes][@"ANEFModelDescription"];
            NSArray *symbols = description[@"kANEFModelInputSymbolsArrayKey"];
            NSDictionary *entry = description[@"ANEFModelProcedures"][0];
            ProbeMemory memory = make_memory();
            fill_memory(&memory);
            uint64_t evaluate_count = 0, previous_output = 0;
            BOOL dynamic_changed = NO;
            for (uint32_t i = 0; i < evals; ++i) {
                @autoreleasepool {
                    fill_weight_set(&memory, i & 1, i % 64);
                    const double t0 = now_ms();
                    evaluate_layer(&memory, i & 1, client, model, entry[@"ANEFModelProcedureID"], symbols,
                                   entry[@"ANEFModelInputSymbolIndexArray"], entry[@"ANEFModelOutputSymbolIndexArray"][0], &evaluate_count);
                    if (i >= 5) { struct timeval tv; gettimeofday(&tv, NULL); printf("resident t=%ld.%03d eval_ms=%.3f\n", (long)tv.tv_sec, (int)(tv.tv_usec / 1000), now_ms() - t0); }
                }
                const uint64_t out = output_hash(&memory);
                if (previous_output && out != previous_output) dynamic_changed = YES;
                previous_output = out;
                if (i % 100 == 99) printf("resident evals=%u aned_rss_kib=%llu\n", i + 1, (unsigned long long)aned_rss_kib());
            }
            if (![client unloadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&error]) fail_api(@"unload model", error);
            release_memory(&memory);
            printf("resident unloaded_aned_rss_kib=%llu evaluate_count=%llu dynamic_changed=%s late_signals=%llu\n",
                   (unsigned long long)aned_rss_kib(), (unsigned long long)evaluate_count, dynamic_changed ? "true" : "false",
                   (unsigned long long)late_signal_count);
            return evaluate_count == evals && dynamic_changed ? 0 : 2;
        }

        uint32_t compile_count = 0, load_count = 0, unload_count = 0;
        uint64_t evaluate_count = 0;
        double max_rms = 0, max_growth = 0, max_residual = 0, max_residual_1s = 0, max_recovery_residual = 0;
        BOOL monotonic_growth = NO;
        BOOL dynamic_changed = NO;
        for (uint32_t trial = 0; trial < trials; ++trial) {
            const uint64_t baseline = aned_rss_kib();
            printf("trial=%u baseline_aned_rss_kib=%llu\n", trial, (unsigned long long)baseline);
            uint64_t peak = baseline;
            @autoreleasepool {
            if (recreate_mode && !model) {
                model = [model_class modelAtURL:[NSURL fileURLWithPath:model_dir isDirectory:YES] key:@"0123456789abcdef"];
                if (!model) fail(@"model recreation failed");
                if (![client compiledModelExistsFor:model]) fail(@"compiled model missing after recreation");
            }
            double start = now_ms();
            if (!reuse_compilation || trial == 0) {
                if (![client compileModel:model options:@{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"}
                                      qos:QOS_CLASS_USER_INITIATED error:&error]) {
                    fail_api(@"compile model", error);
                }
                ++compile_count;
                printf("trial=%u compile_ms=%.3f\n", trial, now_ms() - start);
            }
            start = now_ms();
            if (![client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&error]) {
                fail_api(@"load model", error);
            }
            ++load_count;
            printf("trial=%u load_ms=%.3f\n", trial, now_ms() - start);
            printf("trial=%u loaded_aned_rss_kib=%llu\n", trial, (unsigned long long)aned_rss_kib());
            if (simple || known) {
                printf("SIMPLE_COMPILE_OK\n");
                return 0;
            }

            NSDictionary *attributes = [model modelAttributes];
            NSDictionary *description = attributes[@"ANEFModelDescription"];
            NSArray *symbols = description[@"kANEFModelInputSymbolsArrayKey"];
            NSArray *procedures = description[@"ANEFModelProcedures"];
            if (![symbols isKindOfClass:NSArray.class] || ![procedures isKindOfClass:NSArray.class] || procedures.count != 1) {
                fail(@"unexpected model description");
            }
            NSDictionary *entry = procedures[0];
            NSArray *input_indices = entry[@"ANEFModelInputSymbolIndexArray"];
            NSArray *outputs = entry[@"ANEFModelOutputSymbolIndexArray"];
            if ((!front && input_indices.count != INPUT_NAMES) || outputs.count != 1) fail(@"procedure symbol count mismatch");
            for (NSNumber *index in input_indices) {
                NSString *name = symbols[index.unsignedIntValue];
                BOOL known = NO;
                for (uint32_t i = 0; i < INPUT_NAMES; ++i) {
                    if ([name isEqualToString:@(input_name(i))]) known = YES;
                }
                if (!known) fail([NSString stringWithFormat:@"unknown input symbol %@", name]);
            }
            NSNumber *procedure = entry[@"ANEFModelProcedureID"];
            NSNumber *output_index = outputs[0];
            printf("procedure=%u output_symbol=%u input_symbols=%s\n",
                   procedure.unsignedIntValue, output_index.unsignedIntValue,
                   [[input_indices componentsJoinedByString:@","] UTF8String]);
            if (argc == 2 && strcmp(argv[1], "--one") == 0) {
                printf("description=%s\n", description.description.UTF8String);
            }

            ProbeMemory memory = make_memory();
            fill_memory(&memory);
            uint64_t last = baseline;
            uint64_t previous_output = 0;
            BOOL trial_monotonic = YES;
            for (uint32_t layer = 0; layer < layers_per_trial; ++layer) {
                fill_weight_set(&memory, layer & 1, layer);
                const double eval_start = now_ms();
                evaluate_layer(&memory, layer & 1, client, model, procedure, symbols, input_indices, output_index, &evaluate_count);
                const uint64_t current_output = output_hash(&memory);
                if (previous_output && current_output != previous_output) dynamic_changed = YES;
                previous_output = current_output;
                printf("trial=%u layer=%u eval_ms=%.3f\n", trial, layer, now_ms() - eval_start);
                if ((argc == 2 && strcmp(argv[1], "--one") == 0 && layer == 0) || (front && layer == 0)) {
                    double rms = 1.0, energy = 0;
                    if (quantized) energy = reference_layer(&memory, layer & 1, &rms, YES);
                    else if (rotated) rms = reference_rotated(&memory, layer & 1);
                    else if (hidden) rms = reference_hidden(&memory, layer & 1);
                    else energy = reference_layer(&memory, layer & 1, &rms, NO);
                    printf("trial=%u layer=%u rms=%.8f energy=%.8f\n", trial, layer, rms, energy);
                    return rms < 0.10 ? 0 : 2;
                }
                if (!memory_mode && (layer == 0 || layer == 31 || layer == 63)) {
                    double rms = 1.0;
                    const double energy = reference_layer(&memory, layer & 1, &rms, NO);
                    if (rms > max_rms) max_rms = rms;
                    printf("trial=%u layer=%u rms=%.8f energy=%.8f\n", trial, layer, rms, energy);
                }
                if (layer == 0 || layer == 16 || layer == 32 || layer == 48 || layer == 63) {
                    const uint64_t rss = aned_rss_kib();
                    if (rss > peak) peak = rss;
                    if (layer > 32 && rss < last) trial_monotonic = NO;
                    last = rss;
                    printf("trial=%u layer=%u aned_rss_kib=%llu\n", trial, layer, (unsigned long long)rss);
                }
            }
            const uint64_t before_unload = aned_rss_kib();
            if (before_unload > peak) peak = before_unload;
            if (layers_per_trial == 64 && trial_monotonic) monotonic_growth = YES;
            start = now_ms();
            if (![client unloadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&error]) {
                fail_api(@"unload model", error);
            }
            ++unload_count;
            const uint64_t after_unload = aned_rss_kib();
            const double growth = (double)(peak - baseline) / (1024.0 * 1024.0);
            const double residual = peak > baseline ?
                ((double)(int64_t)after_unload - (int64_t)baseline) / (double)(peak - baseline) : 0;
            if (growth > max_growth) max_growth = growth;
            if (residual > max_residual) max_residual = residual;
            printf("trial=%u before_unload_aned_rss_kib=%llu after_unload_aned_rss_kib=%llu\n",
                   trial, (unsigned long long)before_unload, (unsigned long long)after_unload);
            printf("trial=%u unload_ms=%.3f growth_gib=%.6f residual_fraction=%.6f\n",
                   trial, now_ms() - start, growth, residual);
            usleep(100000);
            printf("trial=%u unload_100ms_aned_rss_kib=%llu\n", trial, (unsigned long long)aned_rss_kib());
            usleep(400000);
            printf("trial=%u unload_500ms_aned_rss_kib=%llu\n", trial, (unsigned long long)aned_rss_kib());
            usleep(500000);
            const uint64_t after_1s = aned_rss_kib();
            const double residual_1s = peak > baseline ?
                ((double)(int64_t)after_1s - (int64_t)baseline) / (double)(peak - baseline) : 0;
            if (residual_1s > max_residual_1s) max_residual_1s = residual_1s;
            printf("trial=%u unload_1000ms_aned_rss_kib=%llu residual_1s_fraction=%.6f\n",
                   trial, (unsigned long long)after_1s, residual_1s);
            release_memory(&memory);
            printf("trial=%u released_aned_rss_kib=%llu\n", trial, (unsigned long long)aned_rss_kib());
            if (purge_mode) {
                [client purgeCompiledModel:model];
                printf("trial=%u purged_aned_rss_kib=%llu\n", trial, (unsigned long long)aned_rss_kib());
            }
            if (recreate_mode) {
                model = nil;
                printf("trial=%u model_released_aned_rss_kib=%llu\n", trial, (unsigned long long)aned_rss_kib());
            }
            }
            if (purge_mode || recreate_mode || control_mode) {
                if (recreate_mode || control_mode) usleep(100000);
                const uint64_t recovered = aned_rss_kib();
                const double recovery_residual = peak > baseline ?
                    ((double)(int64_t)recovered - (int64_t)baseline) / (double)(peak - baseline) : 0;
                if (recovery_residual > max_recovery_residual) max_recovery_residual = recovery_residual;
                printf("trial=%u recovered_aned_rss_kib=%llu recovery_residual_fraction=%.6f\n",
                       trial, (unsigned long long)recovered, recovery_residual);
            }
        }
        const uint32_t expected_compiles = reuse_compilation ? 1 : trials;
        const double applicable_residual = (purge_mode || recreate_mode || control_mode) ? max_recovery_residual : max_residual;
        const BOOL go = compile_count == expected_compiles && load_count == trials && evaluate_count == layers_per_trial * trials && unload_count == trials &&
            (layers_per_trial == 1 || dynamic_changed) && !monotonic_growth && max_growth <= 2.0 && applicable_residual <= 0.25 && (memory_mode || max_rms < 0.10);
        NSString *verdict = [NSString stringWithFormat:
            @"{\n  \"mode\": \"%s\",\n  \"compile_count\": %u,\n  \"load_count\": %u,\n  \"evaluate_count\": %llu,\n  \"unload_count\": %u,\n  \"dynamic_changed\": %s,\n  \"numeric_checked\": %s,\n  \"monotonic_rss_growth\": %s,\n  \"max_aned_rss_growth_gib\": %.8f,\n  \"max_unload_residual_fraction\": %.8f,\n  \"max_unload_residual_1s_fraction\": %.8f,\n  \"max_recovery_residual_fraction\": %.8f,\n  \"max_rms_error\": %.8f,\n  \"decision\": \"%s\"\n}\n",
            purge_mode ? "purge" : recreate_mode ? "recreate" : control_mode ? "control" : memory_mode ? "memory" : "full", compile_count, load_count, (unsigned long long)evaluate_count, unload_count,
            dynamic_changed ? "true" : "false", memory_mode ? "false" : "true", monotonic_growth ? "true" : "false",
            max_growth, max_residual, max_residual_1s, max_recovery_residual, max_rms, go ? "GO" : "NO_GO"];
        NSString *verdict_name = purge_mode ? @"purge_verdict.json" : recreate_mode ? @"recreate_verdict.json" : control_mode ? @"control_verdict.json" : memory_mode ? @"memory_verdict.json" : @"verdict.json";
        if (![verdict writeToFile:[root stringByAppendingPathComponent:verdict_name] atomically:YES encoding:NSUTF8StringEncoding error:&error]) {
            fail_api(@"write verdict", error);
        }
        printf("%s", verdict.UTF8String);
        return go ? 0 : 2;
    }
}
