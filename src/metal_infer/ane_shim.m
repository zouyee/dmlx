// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

#import "ane_common.h"
#include "ane_shim.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

@interface DmlxAneModelBox : NSObject {
@public
    id client;
    id model;
}
@end
@implementation DmlxAneModelBox
@end

@interface DmlxAneProcBox : NSObject {
@public
    DmlxAneModelBox *model_box;
    NSNumber *proc_id;
    NSArray *in_indices;
    NSArray *out_indices;
    uint32_t n_inputs;
    uint32_t *input_perm;
    Class surf_cls;
    Class req_cls;
    Class evs_cls;
    Class sig_cls;
    Class wait_cls;
}
@end
@implementation DmlxAneProcBox
- (void)dealloc {
    free(input_perm);
    input_perm = NULL;
}
@end

int32_t dmlx_ane_shim_available(void) {
    @autoreleasepool {
        return dmlx_ane_check_api() ? 1 : 0;
    }
}

DmlxAneModelHandle *dmlx_ane_shim_compile_load(
    const char *cache_subdir,
    const char *log_tag,
    const char *mil,
    size_t mil_len,
    const void *optional_weights,
    size_t optional_weights_len,
    uint32_t qos
) {
    if (!cache_subdir || !mil || mil_len == 0) return NULL;
    @autoreleasepool {
        if (!dmlx_ane_check_api()) return NULL;
        NSString *subdir = [NSString stringWithUTF8String:cache_subdir];
        if (!subdir) return NULL;
        NSData *weights = (optional_weights && optional_weights_len > 0)
            ? [NSData dataWithBytesNoCopy:(void *)optional_weights length:optional_weights_len freeWhenDone:NO]
            : nil;
        id client = nil;
        id model = nil;
        if (!dmlx_ane_compile_and_load(subdir, log_tag ? log_tag : "ane_shim", mil, mil_len, weights, qos, &client, &model)) {
            return NULL;
        }
        DmlxAneModelBox *box = [[DmlxAneModelBox alloc] init];
        box->client = client;
        box->model = model;
        return (DmlxAneModelHandle *)CFBridgingRetain(box);
    }
}

void dmlx_ane_shim_destroy(DmlxAneModelHandle *handle, uint32_t qos) {
    if (!handle) return;
    @autoreleasepool {
        DmlxAneModelBox *box = (DmlxAneModelBox *)CFBridgingRelease(handle);
        if (box->client && box->model) {
            NSError *err = nil;
            NSDictionary *opts = @{@"kANEFModelType": @"kANEFModelMIL", @"kANEFNetPlistFilenameKey": @"model.mil"};
            [box->client unloadModel:box->model options:opts qos:qos error:&err];
        }
        box->model = nil;
        box->client = nil;
    }
}

int dmlx_ane_shim_make_surface(
    void *mtl_dev,
    uint32_t rows,
    uint32_t width,
    int32_t is_int8,
    DmlxAneSurfaceHandle *out
) {
    if (!mtl_dev || !out || rows == 0 || width == 0) return -1;
    memset(out, 0, sizeof(*out));
    @autoreleasepool {
        DmlxAneSurf s = dmlx_ane_make_surf((__bridge id<MTLDevice>)mtl_dev, rows, width, is_int8 != 0);
        if (!s.ref || !s.buf) {
            dmlx_ane_free_surf(&s);
            return -2;
        }
        out->iosurface = (void *)s.ref;
        out->mtl_buf = (void *)CFBridgingRetain(s.buf);
        out->host_ptr = IOSurfaceGetBaseAddress(s.ref);
        out->stride = s.stride;
        out->alloc_bytes = IOSurfaceGetAllocSize(s.ref);
        return 0;
    }
}

void dmlx_ane_shim_free_surface(DmlxAneSurfaceHandle *surf) {
    if (!surf) return;
    @autoreleasepool {
        if (surf->mtl_buf) {
            id b = CFBridgingRelease(surf->mtl_buf);
            (void)b;
        }
        if (surf->iosurface) {
            CFRelease((IOSurfaceRef)surf->iosurface);
        }
        memset(surf, 0, sizeof(*surf));
    }
}

void *dmlx_ane_shim_lock_surface(DmlxAneSurfaceHandle *surf, int32_t read_only) {
    if (!surf || !surf->iosurface) return NULL;
    IOSurfaceLock((IOSurfaceRef)surf->iosurface, read_only ? kIOSurfaceLockReadOnly : 0, NULL);
    return IOSurfaceGetBaseAddress((IOSurfaceRef)surf->iosurface);
}

void dmlx_ane_shim_unlock_surface(DmlxAneSurfaceHandle *surf, int32_t read_only) {
    if (!surf || !surf->iosurface) return;
    IOSurfaceUnlock((IOSurfaceRef)surf->iosurface, read_only ? kIOSurfaceLockReadOnly : 0, NULL);
}

static id make_ane_request(
    const DmlxAneSurfaceHandle *inputs, uint32_t n_inputs,
    const DmlxAneSurfaceHandle *outputs, uint32_t n_outputs,
    id shared_events
) {
    Class surf_cls = NSClassFromString(@"_ANEIOSurfaceObject");
    Class req_cls = NSClassFromString(@"_ANERequest");
    if (!surf_cls || !req_cls) return nil;
    NSMutableArray *in_arr = [NSMutableArray arrayWithCapacity:n_inputs];
    NSMutableArray *in_idx = [NSMutableArray arrayWithCapacity:n_inputs];
    for (uint32_t i = 0; i < n_inputs; ++i) {
        if (!inputs[i].iosurface) return nil;
        [in_arr addObject:[surf_cls objectWithIOSurface:(IOSurfaceRef)inputs[i].iosurface]];
        [in_idx addObject:@(i)];
    }
    NSMutableArray *out_arr = [NSMutableArray arrayWithCapacity:n_outputs];
    NSMutableArray *out_idx = [NSMutableArray arrayWithCapacity:n_outputs];
    for (uint32_t i = 0; i < n_outputs; ++i) {
        if (!outputs[i].iosurface) return nil;
        [out_arr addObject:[surf_cls objectWithIOSurface:(IOSurfaceRef)outputs[i].iosurface]];
        [out_idx addObject:@(i)];
    }
    return [req_cls requestWithInputs:in_arr
                         inputIndices:in_idx
                              outputs:out_arr
                        outputIndices:out_idx
                        weightsBuffer:nil
                            perfStats:nil
                       procedureIndex:@0
                         sharedEvents:shared_events
                    transactionHandle:@0];
}

int dmlx_ane_shim_eval_sync(
    DmlxAneModelHandle *handle,
    const DmlxAneSurfaceHandle *inputs, uint32_t n_inputs,
    const DmlxAneSurfaceHandle *outputs, uint32_t n_outputs,
    uint32_t qos
) {
    if (!handle || !inputs || !outputs || n_inputs == 0 || n_outputs == 0) return -1;
    @autoreleasepool {
        DmlxAneModelBox *box = (__bridge DmlxAneModelBox *)handle;
        id req = make_ane_request(inputs, n_inputs, outputs, n_outputs, nil);
        if (!req) return -2;
        NSError *err = nil;
        BOOL ok = [box->client evaluateWithModel:box->model options:@{} request:req qos:qos error:&err];
        return ok ? 0 : -3;
    }
}

DmlxAneProcHandle *dmlx_ane_shim_resolve_procedure(
    DmlxAneModelHandle *handle,
    const char *proc_name,
    const char *const *input_names,
    uint32_t n_inputs
) {
    if (!handle || !proc_name || !input_names || n_inputs == 0) return NULL;
    @autoreleasepool {
        DmlxAneModelBox *box = (__bridge DmlxAneModelBox *)handle;
        NSDictionary *desc = [box->model modelAttributes][@"ANEFModelDescription"];
        NSArray *procedures = desc[@"ANEFModelProcedures"];
        NSArray *symbols = desc[@"kANEFModelInputSymbolsArrayKey"];
        NSDictionary *ids = desc[@"kANEFModelProcedureNameToIDMapKey"];
        NSString *pname = [NSString stringWithUTF8String:proc_name];
        NSNumber *id_val = pname ? ids[pname] : nil;
        if (!symbols || !procedures || !id_val || id_val.unsignedIntegerValue >= procedures.count) {
            return NULL;
        }
        NSDictionary *entry = procedures[id_val.unsignedIntegerValue];
        NSNumber *proc_id = entry[@"ANEFModelProcedureID"];
        NSArray *in_indices = entry[@"ANEFModelInputSymbolIndexArray"];
        NSNumber *out_idx = [entry[@"ANEFModelOutputSymbolIndexArray"] firstObject];
        if (!proc_id || in_indices.count != n_inputs || !out_idx) {
            return NULL;
        }

        Class surf_cls = NSClassFromString(@"_ANEIOSurfaceObject");
        Class req_cls = NSClassFromString(@"_ANERequest");
        if (!surf_cls || !req_cls) return NULL;

        uint32_t *perm = (uint32_t *)malloc(sizeof(uint32_t) * n_inputs);
        if (!perm) return NULL;
        for (uint32_t j = 0; j < n_inputs; ++j) {
            NSNumber *idx = in_indices[j];
            NSUInteger sym_idx = idx.unsignedIntegerValue;
            if (sym_idx >= symbols.count) {
                free(perm);
                return NULL;
            }
            const char *sym = [symbols[sym_idx] UTF8String];
            if (!sym) {
                free(perm);
                return NULL;
            }
            uint32_t matched = UINT32_MAX;
            for (uint32_t i = 0; i < n_inputs; ++i) {
                if (input_names[i] && strcmp(sym, input_names[i]) == 0) {
                    matched = i;
                    break;
                }
            }
            if (matched == UINT32_MAX) {
                free(perm);
                return NULL;
            }
            perm[j] = matched;
        }

        DmlxAneProcBox *pbox = [[DmlxAneProcBox alloc] init];
        pbox->model_box = box;
        pbox->proc_id = proc_id;
        pbox->in_indices = in_indices;
        pbox->out_indices = @[out_idx];
        pbox->n_inputs = n_inputs;
        pbox->input_perm = perm;
        pbox->surf_cls = surf_cls;
        pbox->req_cls = req_cls;
        pbox->evs_cls = NSClassFromString(@"_ANESharedEvents");
        pbox->sig_cls = NSClassFromString(@"_ANESharedSignalEvent");
        pbox->wait_cls = NSClassFromString(@"_ANESharedWaitEvent");
        return (DmlxAneProcHandle *)CFBridgingRetain(pbox);
    }
}

void dmlx_ane_shim_free_procedure(DmlxAneProcHandle *proc) {
    if (!proc) return;
    @autoreleasepool {
        DmlxAneProcBox *pbox = (DmlxAneProcBox *)CFBridgingRelease(proc);
        (void)pbox;
    }
}

int dmlx_ane_shim_eval_proc_sync(
    DmlxAneProcHandle *proc,
    const DmlxAneSurfaceHandle *inputs, uint32_t n_inputs,
    const DmlxAneSurfaceHandle *output,
    uint32_t qos
) {
    if (!proc || !inputs || !output || !output->iosurface) return -1;
    @autoreleasepool {
        DmlxAneProcBox *pbox = (__bridge DmlxAneProcBox *)proc;
        if (n_inputs != pbox->n_inputs) return -1;
        NSMutableArray *in_arr = [NSMutableArray arrayWithCapacity:n_inputs];
        for (uint32_t j = 0; j < n_inputs; ++j) {
            IOSurfaceRef surf = (IOSurfaceRef)inputs[pbox->input_perm[j]].iosurface;
            if (!surf) return -2;
            [in_arr addObject:[pbox->surf_cls objectWithIOSurface:surf]];
        }
        id out_obj = [pbox->surf_cls objectWithIOSurface:(IOSurfaceRef)output->iosurface];
        id req = [pbox->req_cls requestWithInputs:in_arr
                                     inputIndices:pbox->in_indices
                                          outputs:@[out_obj]
                                    outputIndices:pbox->out_indices
                                    weightsBuffer:nil
                                        perfStats:nil
                                   procedureIndex:pbox->proc_id
                                     sharedEvents:nil
                                transactionHandle:@0];
        if (!req) return -3;
        NSError *err = nil;
        BOOL ok = [pbox->model_box->client evaluateWithModel:pbox->model_box->model
                                                     options:@{}
                                                     request:req
                                                         qos:qos
                                                       error:&err];
        return ok ? 0 : -4;
    }
}

int dmlx_ane_shim_eval_proc_async_events(
    DmlxAneProcHandle *proc,
    const DmlxAneSurfaceHandle *inputs, uint32_t n_inputs,
    const DmlxAneSurfaceHandle *output,
    void *mtl_shared_event,
    uint64_t wait_value,
    uint64_t signal_value,
    uint32_t timeout_sec,
    uint32_t qos,
    DmlxAneCompletionFn cb,
    void *cb_ctx
) {
    id<MTLSharedEvent> sev_early = mtl_shared_event ? (__bridge id<MTLSharedEvent>)mtl_shared_event : nil;
    void (^fail_early)(void) = ^{
        if (sev_early && signal_value > 0 && sev_early.signaledValue < signal_value) {
            sev_early.signaledValue = signal_value;
        }
        if (cb) cb(cb_ctx, 0);
    };
    if (!proc || !inputs || !output || !output->iosurface) {
        fail_early();
        return -1;
    }
    @autoreleasepool {
        DmlxAneProcBox *pbox = (__bridge DmlxAneProcBox *)proc;
        if (n_inputs != pbox->n_inputs) {
            fail_early();
            return -1;
        }
        NSMutableArray *in_arr = [NSMutableArray arrayWithCapacity:n_inputs];
        for (uint32_t j = 0; j < n_inputs; ++j) {
            IOSurfaceRef surf = (IOSurfaceRef)inputs[pbox->input_perm[j]].iosurface;
            if (!surf) {
                fail_early();
                return -2;
            }
            [in_arr addObject:[pbox->surf_cls objectWithIOSurface:surf]];
        }

        id<MTLSharedEvent> sev = sev_early;
        id ev_obj = nil;
        if (sev && (wait_value > 0 || signal_value > 0)) {
            if (!pbox->evs_cls || !pbox->sig_cls || !pbox->wait_cls) {
                fail_early();
                return -2;
            }
            NSMutableArray *sigs = [NSMutableArray array];
            NSMutableArray *waits = [NSMutableArray array];
            if (signal_value > 0) {
                [sigs addObject:[pbox->sig_cls signalEventWithValue:signal_value symbolIndex:0 eventType:0 sharedEvent:sev]];
            }
            if (wait_value > 0) {
                [waits addObject:[pbox->wait_cls waitEventWithValue:wait_value sharedEvent:sev eventType:0]];
            }
            ev_obj = [pbox->evs_cls sharedEventsWithSignalEvents:sigs waitEvents:waits];
        }

        id out_obj = [pbox->surf_cls objectWithIOSurface:(IOSurfaceRef)output->iosurface];
        id req = [pbox->req_cls requestWithInputs:in_arr
                                     inputIndices:pbox->in_indices
                                          outputs:@[out_obj]
                                    outputIndices:pbox->out_indices
                                    weightsBuffer:nil
                                        perfStats:nil
                                   procedureIndex:pbox->proc_id
                                     sharedEvents:ev_obj
                                transactionHandle:nil];
        if (!req) {
            fail_early();
            return -3;
        }

        __block _Atomic int finished = 0;
        void (^finish)(BOOL) = ^(BOOL success) {
            if (atomic_exchange(&finished, 1)) return;
            if (!success && sev && signal_value > 0) {
                if (sev.signaledValue < signal_value) sev.signaledValue = signal_value;
            }
            if (cb) cb(cb_ctx, success ? 1 : 0);
        };
        DmlxAneProcBox *keep_proc = pbox;
        NSArray *keep_in = in_arr;
        id keep_out = out_obj;
        [req setCompletionHandler:^(BOOL success, NSError *error) {
            (void)error;
            (void)keep_proc;
            (void)keep_in;
            (void)keep_out;
            finish(success);
        }];
        if (timeout_sec > 0 && sev && signal_value > 0) {
            dispatch_after(
                dispatch_time(DISPATCH_TIME_NOW, (int64_t)timeout_sec * (int64_t)NSEC_PER_SEC),
                dispatch_get_global_queue(qos, 0),
                ^{
                    if (sev.signaledValue < signal_value) finish(NO);
                }
            );
        }

        NSError *err = nil;
        if (![pbox->model_box->client evaluateWithModel:pbox->model_box->model
                                                options:@{}
                                                request:req
                                                    qos:qos
                                                  error:&err])
        {
            fprintf(stderr, "[ane_shim] proc async evaluate failed (id=%@): %s\n",
                    pbox->proc_id, err.description.UTF8String);
            finish(NO);
            return -4;
        }
        return 0;
    }
}

int dmlx_ane_shim_eval_named_sync(
    DmlxAneModelHandle *handle,
    const char *proc_name,
    const char *const *input_names,
    const DmlxAneSurfaceHandle *inputs, uint32_t n_inputs,
    const DmlxAneSurfaceHandle *output,
    uint32_t qos
) {
    DmlxAneProcHandle *proc = dmlx_ane_shim_resolve_procedure(handle, proc_name, input_names, n_inputs);
    if (!proc) return -2;
    int rc = dmlx_ane_shim_eval_proc_sync(proc, inputs, n_inputs, output, qos);
    dmlx_ane_shim_free_procedure(proc);
    return rc;
}

int dmlx_ane_shim_eval_async_events(
    DmlxAneModelHandle *handle,
    const DmlxAneSurfaceHandle *inputs, uint32_t n_inputs,
    const DmlxAneSurfaceHandle *outputs, uint32_t n_outputs,
    void *mtl_shared_event,
    uint64_t wait_value,
    uint64_t signal_value,
    uint32_t qos,
    DmlxAneCompletionFn cb,
    void *cb_ctx
) {
    if (!handle || !inputs || !outputs || n_inputs == 0 || n_outputs == 0) return -1;
    @autoreleasepool {
        DmlxAneModelBox *box = (__bridge DmlxAneModelBox *)handle;
        id<MTLSharedEvent> sev = mtl_shared_event ? (__bridge id<MTLSharedEvent>)mtl_shared_event : nil;
        id ev_obj = nil;
        if (sev && (wait_value > 0 || signal_value > 0)) {
            Class evs_cls = NSClassFromString(@"_ANESharedEvents");
            Class sig_cls = NSClassFromString(@"_ANESharedSignalEvent");
            Class wait_cls = NSClassFromString(@"_ANESharedWaitEvent");
            if (!evs_cls || !sig_cls || !wait_cls) {
                if (signal_value > 0 && sev.signaledValue < signal_value) sev.signaledValue = signal_value;
                if (cb) cb(cb_ctx, 0);
                return -2;
            }
            NSMutableArray *sigs = [NSMutableArray array];
            NSMutableArray *waits = [NSMutableArray array];
            if (signal_value > 0) {
                id s_ev = [sig_cls signalEventWithValue:signal_value symbolIndex:0 eventType:0 sharedEvent:sev];
                if (!s_ev) {
                    if (sev.signaledValue < signal_value) sev.signaledValue = signal_value;
                    if (cb) cb(cb_ctx, 0);
                    return -2;
                }
                [sigs addObject:s_ev];
            }
            if (wait_value > 0) {
                id w_ev = [wait_cls waitEventWithValue:wait_value sharedEvent:sev eventType:0];
                if (!w_ev) {
                    if (signal_value > 0 && sev.signaledValue < signal_value) sev.signaledValue = signal_value;
                    if (cb) cb(cb_ctx, 0);
                    return -2;
                }
                [waits addObject:w_ev];
            }
            ev_obj = [evs_cls sharedEventsWithSignalEvents:sigs waitEvents:waits];
            if (!ev_obj) {
                if (signal_value > 0 && sev.signaledValue < signal_value) sev.signaledValue = signal_value;
                if (cb) cb(cb_ctx, 0);
                return -2;
            }
        }
        id req = make_ane_request(inputs, n_inputs, outputs, n_outputs, ev_obj);
        if (!req) {
            if (sev && signal_value > 0 && sev.signaledValue < signal_value) sev.signaledValue = signal_value;
            if (cb) cb(cb_ctx, 0);
            return -2;
        }
        __block _Atomic int finished = 0;
        void (^finish)(BOOL) = ^(BOOL success) {
            if (atomic_exchange(&finished, 1)) return;
            if (!success && sev && signal_value > 0 && sev.signaledValue < signal_value) {
                sev.signaledValue = signal_value;
            }
            if (cb) cb(cb_ctx, success ? 1 : 0);
        };
        [req setCompletionHandler:^(BOOL success, NSError *error) {
            (void)error;
            finish(success);
        }];
        NSError *err = nil;
        BOOL ok = [box->client evaluateWithModel:box->model options:@{} request:req qos:qos error:&err];
        if (!ok) {
            finish(NO);
            return -3;
        }
        return 0;
    }
}

int dmlx_ane_shim_discover_procedures(
    DmlxAneModelHandle *handle,
    const char *proc_prefix,
    uint32_t max_funcs,
    uint32_t *out_rows,
    uint32_t *out_count
) {
    if (!handle || !proc_prefix || !out_rows || !out_count || max_funcs == 0) return -1;
    *out_count = 0;
    @autoreleasepool {
        DmlxAneModelBox *box = (__bridge DmlxAneModelBox *)handle;
        NSDictionary *desc = [box->model modelAttributes][@"ANEFModelDescription"];
        NSArray *procedures = desc[@"ANEFModelProcedures"];
        NSArray *symbols = desc[@"kANEFModelInputSymbolsArrayKey"];
        NSDictionary *ids = desc[@"kANEFModelProcedureNameToIDMapKey"];
        if (!symbols || !procedures || !ids || procedures.count == 0 || procedures.count > max_funcs) {
            return -2;
        }
        NSString *prefix_base = [NSString stringWithUTF8String:proc_prefix];
        if (!prefix_base) return -2;
        NSString *prefix_str = [NSString stringWithFormat:@"%@_", prefix_base];
        uint32_t nf = 0;
        for (NSString *key in ids) {
            if (![key hasPrefix:prefix_str]) continue;
            int r = [[key substringFromIndex:prefix_str.length] intValue];
            if (r <= 0 || nf >= max_funcs) return -3;
            out_rows[nf++] = (uint32_t)r;
        }
        if (nf != (uint32_t)procedures.count) return -4;
        for (uint32_t i = 0; i < nf; ++i) {
            for (uint32_t j = i + 1; j < nf; ++j) {
                if (out_rows[j] < out_rows[i]) {
                    uint32_t tmp = out_rows[i];
                    out_rows[i] = out_rows[j];
                    out_rows[j] = tmp;
                }
            }
        }
        *out_count = nf;
        return 0;
    }
}

int dmlx_ane_shim_eval_named_async_events(
    DmlxAneModelHandle *handle,
    const char *proc_name,
    const char *const *input_names,
    const DmlxAneSurfaceHandle *inputs, uint32_t n_inputs,
    const DmlxAneSurfaceHandle *output,
    void *mtl_shared_event,
    uint64_t wait_value,
    uint64_t signal_value,
    uint32_t timeout_sec,
    uint32_t qos,
    DmlxAneCompletionFn cb,
    void *cb_ctx
) {
    DmlxAneProcHandle *proc = dmlx_ane_shim_resolve_procedure(handle, proc_name, input_names, n_inputs);
    if (!proc) {
        id<MTLSharedEvent> sev = mtl_shared_event ? (__bridge id<MTLSharedEvent>)mtl_shared_event : nil;
        if (sev && signal_value > 0 && sev.signaledValue < signal_value) {
            sev.signaledValue = signal_value;
        }
        if (cb) cb(cb_ctx, 0);
        return -2;
    }
    int rc = dmlx_ane_shim_eval_proc_async_events(
        proc, inputs, n_inputs, output,
        mtl_shared_event, wait_value, signal_value, timeout_sec, qos, cb, cb_ctx
    );
    dmlx_ane_shim_free_procedure(proc);
    return rc;
}
