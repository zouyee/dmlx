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

#define M_ROWS 2048
#define HIDDEN 5120
#define INTERMEDIATE 12800
#define ROTATE_BLOCK 512
#define INPUT_SEGMENTS 2
#define DOWN_SEGMENTS 5
#define INPUT_NAMES 15
#define UNIT 128.0
#define PEAK 127.0

static const uint32_t input_widths[INPUT_SEGMENTS] = {2560, 2560};
static const uint32_t down_widths[DOWN_SEGMENTS] = {2560, 2560, 2560, 2560, 2560};
static const char *input_names[INPUT_NAMES] = {
    "x0", "x1", "tx", "wg0", "wg1", "wu0", "wu1", "sg", "su",
    "wd0", "wd1", "wd2", "wd3", "wd4", "sd"
};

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
            width = down_widths[i - 9];
        } else {
            rows = HIDDEN;
            int8 = NO;
        }
        const uint32_t stride = row_bytes(width, int8);
        [parameters addObject:[NSString stringWithFormat:@"%@ %s", buffer_type(rows, width, stride, int8), input_names[i]]];
        char tensor_name[32];
        snprintf(tensor_name, sizeof tensor_name, "%s_t", input_names[i]);
        append_tensor(body, int8 ? "int8" : "fp16", rows, width, tensor_name,
                      [NSString stringWithFormat:@"tensor_buffer_to_tensor<ios17>(input = %s)", input_names[i]]);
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
        append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> hd%u = slice_by_size(x = hd, begin = tensor<int32, [4]>([0, 0, %u, 0]), size = tensor<int32, [4]>([1, 1, %u, %u]))", down_widths[i], M_ROWS, i, begin, down_widths[i], M_ROWS);
        append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> wd%u_d = dequantize(input = wd%u_t, scale = fp16(%a))", HIDDEN, down_widths[i], i, i, 1.0 / UNIT);
        append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> dm%u = matmul(transpose_x = bool(false), transpose_y = bool(false), x = wd%u_d, y = hd%u)", HIDDEN, M_ROWS, i, i, i);
        if (i == 1) {
            append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> dsum1 = add(x = dm0, y = dm1)", HIDDEN, M_ROWS);
        } else if (i > 1) {
            append_line(body, @"    tensor<fp16, [1, 1, %u, %u]> dsum%u = add(x = dsum%u, y = dm%u)", HIDDEN, M_ROWS, i, i - 1, i);
        }
        begin += down_widths[i];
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
    NSString *source = [NSString stringWithContentsOfFile:@"tests/fixtures/dynamic_ffn.mil" encoding:NSUTF8StringEncoding error:&error];
    if (!source) fail_api(@"read FFN fixture", error);
    return source;
}

static NSString *make_mil_simple(void) {
    const uint32_t stride = row_bytes(2560, YES);
    NSMutableString *body = [NSMutableString string];
    append_tensor(body, "int8", 2560, M_ROWS, "x0_t", @"tensor_buffer_to_tensor<ios17>(input = x0)");
    append_tensor(body, "int8", INTERMEDIATE, 2560, "wg0_t", @"tensor_buffer_to_tensor<ios17>(input = wg0)");
    append_tensor(body, "fp16", 2560, M_ROWS, "x0_d", @"dequantize(input = x0_t, scale = fp16(0x1p-7))");
    append_tensor(body, "fp16", INTERMEDIATE, 2560, "wg0_d", @"dequantize(input = wg0_t, scale = fp16(0x1p-7))");
    append_tensor(body, "fp16", INTERMEDIATE, M_ROWS, "y_t", @"matmul(transpose_x = bool(false), transpose_y = bool(false), x = wg0_d, y = x0_d)");
    const uint32_t out_stride = row_bytes(INTERMEDIATE, NO);
    append_line(body, @"    %@ y = tensor_to_tensor_buffer<ios17>(input = y_t, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([%llu, %llu, %u, 1]))",
                buffer_type(INTERMEDIATE, M_ROWS, out_stride, NO),
                (uint64_t)M_ROWS * out_stride / 2, (uint64_t)M_ROWS * out_stride / 2, out_stride / 2);
    return [NSString stringWithFormat:
        @"program(1.3)\n{\n  func ffn17408_1024<ios18>(%@ x0, %@ wg0) {\n%@    } -> (y);\n}\n",
        buffer_type(2560, M_ROWS, stride, YES), buffer_type(INTERMEDIATE, 2560, stride, YES), body];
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
        m.x[k] = make_surface(M_ROWS, input_widths[k], YES);
        for (uint32_t set = 0; set < 2; ++set) {
            m.wg[set][k] = make_surface(INTERMEDIATE, input_widths[k], YES);
            m.wu[set][k] = make_surface(INTERMEDIATE, input_widths[k], YES);
        }
    }
    m.tx = make_surface(M_ROWS, 1, NO);
    for (uint32_t i = 0; i < DOWN_SEGMENTS; ++i) {
        for (uint32_t set = 0; set < 2; ++set) m.wd[set][i] = make_surface(HIDDEN, down_widths[i], YES);
    }
    for (uint32_t set = 0; set < 2; ++set) {
        m.sg[set] = make_surface(INTERMEDIATE, 1, NO);
        m.su[set] = make_surface(INTERMEDIATE, 1, NO);
        m.sd[set] = make_surface(HIDDEN, 1, NO);
    }
    m.y = make_surface(M_ROWS, HIDDEN + 1, NO);
    return m;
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

static void fill_memory(ProbeMemory *m) {
    for (uint32_t k = 0; k < INPUT_SEGMENTS; ++k) {
        int8_t *x = surface_ptr(m->x[k]);
        for (uint32_t c = 0; c < input_widths[k]; ++c) {
            for (uint32_t t = 0; t < M_ROWS; ++t) x[(size_t)c * m->x[k].stride + t] = code_at(100 + k, c * M_ROWS + t, 2);
        }
        for (uint32_t set = 0; set < 2; ++set) {
            int8_t *wg = surface_ptr(m->wg[set][k]);
            int8_t *wu = surface_ptr(m->wu[set][k]);
            for (uint32_t c = 0; c < INTERMEDIATE; ++c) {
                for (uint32_t j = 0; j < input_widths[k]; ++j) {
                    const uint32_t index = c * input_widths[k] + j;
                    wg[(size_t)c * m->wg[set][k].stride + j] = code_at(1000 + set * 100 + k, index, 3);
                    wu[(size_t)c * m->wu[set][k].stride + j] = code_at(2000 + set * 100 + k, index, 3);
                }
            }
        }
    }
    uint16_t *tx = surface_ptr(m->tx);
    for (uint32_t t = 0; t < M_ROWS; ++t) tx[t] = f32_to_fp16(1.0);
    for (uint32_t i = 0; i < DOWN_SEGMENTS; ++i) {
        for (uint32_t set = 0; set < 2; ++set) {
            int8_t *wd = surface_ptr(m->wd[set][i]);
            for (uint32_t c = 0; c < HIDDEN; ++c) {
                for (uint32_t j = 0; j < down_widths[i]; ++j) {
                    wd[(size_t)c * m->wd[set][i].stride + j] = code_at(3000 + set * 100 + i, c * down_widths[i] + j, 3);
                }
            }
        }
    }
    uint16_t *y = surface_ptr(m->y);
    for (uint32_t i = 0; i < m->y.rows * m->y.stride / 2; ++i) y[i] = f32_to_fp16(1.0);
    for (uint32_t set = 0; set < 2; ++set) {
        uint16_t *sg = surface_ptr(m->sg[set]);
        uint16_t *su = surface_ptr(m->su[set]);
        uint16_t *sd = surface_ptr(m->sd[set]);
        for (uint32_t c = 0; c < INTERMEDIATE; ++c) {
            sg[c] = f32_to_fp16(0.25f);
            su[c] = f32_to_fp16(0.25f);
        }
        for (uint32_t c = 0; c < HIDDEN; ++c) sd[c] = f32_to_fp16(0.25f);
    }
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
        return fp16_to_f32(sd[channel]);
    }
    const uint16_t *s = kind == 0 ? surface_ptr(m->sg[set]) : surface_ptr(m->su[set]);
    return fp16_to_f32(s[channel]);
}

static double reference_layer(ProbeMemory *m, uint32_t set, double *rms_out) {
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
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t c = 0; c < INTERMEDIATE; ++c) {
            double gate = 0, up = 0;
            for (uint32_t k = 0; k < INPUT_SEGMENTS; ++k) {
                const uint32_t base = k == 0 ? 0 : input_widths[0];
                for (uint32_t j = 0; j < input_widths[k]; ++j) {
                    const float x = input_code(m, k, base + j, t);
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
        for (uint32_t c = 0; c < HIDDEN; ++c) {
            double sum = 0;
            uint32_t begin = 0;
            for (uint32_t i = 0; i < DOWN_SEGMENTS; ++i) {
                for (uint32_t j = 0; j < down_widths[i]; ++j) {
                    const double hr = rotated[begin + j];
                    const double inv = PEAK / floor;
                    const int q = (int)lrint(hr * inv);
                    const int clamped = q > 127 ? 127 : q < -127 ? -127 : q;
                    sum += weight_code(m, set, 2, i, c, j) * ((double)clamped / UNIT);
                }
                begin += down_widths[i];
            }
            joined[t * HIDDEN + c] = sum * scale_value(m, set, 2, c) * floor * (UNIT / PEAK);
        }
    }
    if (IOSurfaceLock(m->y.ref, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess) {
        fail(@"IOSurface read lock failed");
    }
    const uint16_t *actual = surface_ptr(m->y);
    const uint32_t stride = m->y.stride / 2;
    double error = 0, energy = 0;
    for (uint32_t t = 0; t < tokens; ++t) {
        const double hscale = fp16_to_f32(actual[t * stride + HIDDEN]);
        for (uint32_t c = 0; c < HIDDEN; ++c) {
            const double got = fp16_to_f32(actual[t * stride + c]) * hscale;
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

static void evaluate_layer(ProbeMemory *m, uint32_t set, id client, id model, NSNumber *procedure,
                           NSArray *symbols, NSArray *input_indices, NSNumber *output_index,
                           uint64_t *evaluate_count) {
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
            if ([name isEqualToString:@(input_names[i])]) {
                found = i;
                break;
            }
        }
        if (found == INPUT_NAMES) fail([NSString stringWithFormat:@"unknown input symbol %@", name]);
        [objects addObject:surface_object(surfaces[found])];
    }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLSharedEvent> event = [device newSharedEvent];
    event.signaledValue = 0;
    id signal = [NSClassFromString(@"_ANESharedSignalEvent") signalEventWithValue:2 symbolIndex:0 eventType:0 sharedEvent:event];
    id wait = [NSClassFromString(@"_ANESharedWaitEvent") waitEventWithValue:1 sharedEvent:event eventType:0];
    id events = [NSClassFromString(@"_ANESharedEvents") sharedEventsWithSignalEvents:@[signal] waitEvents:@[wait]];
    if (!signal || !wait || !events) fail(@"ANE shared event creation failed");
    id request = [NSClassFromString(@"_ANERequest") requestWithInputs:objects
        inputIndices:input_indices
        outputs:@[surface_object(m->y)]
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
    if (event.signaledValue != 2) fail([NSString stringWithFormat:@"ANE event did not complete: %llu", (unsigned long long)event.signaledValue]);
    ++*evaluate_count;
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

        NSFileManager *files = [NSFileManager defaultManager];
        NSString *root = [[NSString stringWithUTF8String:"artifacts/ane_dynamic_ffn_probe_20261203"] stringByStandardizingPath];
        NSString *model_dir = [root stringByAppendingPathComponent:@"model"];
        NSError *error = nil;
        if (![files createDirectoryAtPath:model_dir withIntermediateDirectories:YES attributes:nil error:&error]) {
            fail_api(@"create model directory", error);
        }
        const BOOL simple = argc == 2 && strcmp(argv[1], "--simple") == 0;
        const BOOL known = argc == 2 && strcmp(argv[1], "--known") == 0;
        if (known) model_dir = @"/var/folders/w2/t790g90s0bn2rk3symm2ykj40000gn/C/splash-ane/468de59d95a62ab6";
        printf("stage=mil\n");
        NSString *mil = simple ? make_mil_simple() : make_mil_fixture();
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

        uint32_t compile_count = 0, load_count = 0, unload_count = 0;
        uint64_t evaluate_count = 0;
        double max_rms = 0, max_growth = 0, max_residual = 0;
        BOOL monotonic_growth = NO;
        double previous_energy = 0;
        BOOL dynamic_changed = NO;
        for (uint32_t trial = 0; trial < 2; ++trial) {
            const uint64_t baseline = aned_rss_kib();
            double start = now_ms();
            if (![client compileModel:model options:@{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"}
                                  qos:QOS_CLASS_USER_INITIATED error:&error]) {
                fail_api(@"compile model", error);
            }
            ++compile_count;
            printf("trial=%u compile_ms=%.3f\n", trial, now_ms() - start);
            start = now_ms();
            if (![client loadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&error]) {
                fail_api(@"load model", error);
            }
            ++load_count;
            printf("trial=%u load_ms=%.3f\n", trial, now_ms() - start);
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
            if (input_indices.count != INPUT_NAMES || outputs.count != 1) fail(@"procedure symbol count mismatch");
            for (NSNumber *index in input_indices) {
                NSString *name = symbols[index.unsignedIntValue];
                BOOL known = NO;
                for (uint32_t i = 0; i < INPUT_NAMES; ++i) {
                    if ([name isEqualToString:@(input_names[i])]) known = YES;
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
            uint64_t peak = baseline;
            uint64_t last = baseline;
            for (uint32_t layer = 0; layer < 64; ++layer) {
                const double eval_start = now_ms();
                evaluate_layer(&memory, layer & 1, client, model, procedure, symbols, input_indices, output_index, &evaluate_count);
                printf("trial=%u layer=%u eval_ms=%.3f\n", trial, layer, now_ms() - eval_start);
                if (argc == 2 && strcmp(argv[1], "--one") == 0 && layer == 0) return 0;
                if (layer == 0 || layer == 31 || layer == 63) {
                    double rms = 1.0;
                    const double energy = reference_layer(&memory, layer & 1, &rms);
                    if (rms > max_rms) max_rms = rms;
                    if (previous_energy > 0 && fabs(energy - previous_energy) >= 1e-6) dynamic_changed = YES;
                    previous_energy = energy;
                    printf("trial=%u layer=%u rms=%.8f energy=%.8f\n", trial, layer, rms, energy);
                }
                if (layer == 0 || layer == 16 || layer == 32 || layer == 48 || layer == 63) {
                    const uint64_t rss = aned_rss_kib();
                    if (rss > peak) peak = rss;
                    if (layer > 32 && rss < last) monotonic_growth = NO;
                    if (layer > 32 && rss > last) monotonic_growth = YES;
                    last = rss;
                    printf("trial=%u layer=%u aned_rss_kib=%llu\n", trial, layer, (unsigned long long)rss);
                }
            }
            const uint64_t before_unload = aned_rss_kib();
            if (before_unload > peak) peak = before_unload;
            start = now_ms();
            if (![client unloadModel:model options:@{} qos:QOS_CLASS_USER_INITIATED error:&error]) {
                fail_api(@"unload model", error);
            }
            ++unload_count;
            const uint64_t after_unload = aned_rss_kib();
            const double growth = (double)(peak - baseline) / (1024.0 * 1024.0);
            const double residual = peak > baseline ? (double)(after_unload - baseline) / (double)(peak - baseline) : 0;
            if (growth > max_growth) max_growth = growth;
            if (residual > max_residual) max_residual = residual;
            printf("trial=%u unload_ms=%.3f growth_gib=%.6f residual_fraction=%.6f\n",
                   trial, now_ms() - start, growth, residual);
            release_memory(&memory);
        }
        const BOOL go = compile_count == 2 && load_count == 2 && evaluate_count == 128 && unload_count == 2 &&
            dynamic_changed && !monotonic_growth && max_growth <= 2.0 && max_residual <= 0.25 && max_rms < 0.10;
        NSString *verdict = [NSString stringWithFormat:
            @"{\n  \"compile_count\": %u,\n  \"load_count\": %u,\n  \"evaluate_count\": %llu,\n  \"unload_count\": %u,\n  \"max_aned_rss_growth_gib\": %.8f,\n  \"max_unload_residual_fraction\": %.8f,\n  \"max_rms_error\": %.8f,\n  \"decision\": \"%s\"\n}\n",
            compile_count, load_count, (unsigned long long)evaluate_count, unload_count,
            max_growth, max_residual, max_rms, go ? "GO" : "NO_GO"];
        if (![verdict writeToFile:[root stringByAppendingPathComponent:@"verdict.json"] atomically:YES encoding:NSUTF8StringEncoding error:&error]) {
            fail_api(@"write verdict", error);
        }
        printf("%s", verdict.UTF8String);
        return go ? 0 : 2;
    }
}
