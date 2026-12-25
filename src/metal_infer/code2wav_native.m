// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnontrivial-memaccess"
#import "metal_common.h"
#pragma clang diagnostic pop
#import "code2wav_native.h"
#import "code2wav_native_kernels.h"

typedef struct {
    DmlxQ4Buf projection;
    DmlxBufSlice bias;
} C2WLinearMetal;

typedef struct {
    C2WConvView view;
    DmlxBufSlice weight;
    DmlxBufSlice bias;
    id<MTLBuffer> history;
    const uint16_t *last_input;
    int32_t last_frames;
} C2WConvMetal;

typedef struct {
    C2WTransConvView view;
    DmlxBufSlice weight;
    DmlxBufSlice bias;
    id<MTLBuffer> overlap;
} C2WTransMetal;

typedef struct {
    DmlxBufSlice exp_alpha;
    DmlxBufSlice inv_exp_beta;
} C2WSnakeMetal;

typedef struct {
    DmlxBufSlice input_ln;
    DmlxBufSlice post_ln;
    DmlxQ4Buf q_proj;
    DmlxQ4Buf k_proj;
    DmlxQ4Buf v_proj;
    DmlxQ4Buf o_proj;
    DmlxBufSlice attn_scale;
    DmlxQ4Buf gate_proj;
    DmlxQ4Buf up_proj;
    DmlxQ4Buf down_proj;
    DmlxBufSlice mlp_scale;
} C2WLayerMetal;

typedef struct {
    C2WTransMetal transconv;
    C2WConvMetal dwconv;
    DmlxBufSlice norm_w;
    DmlxBufSlice norm_b;
    C2WLinearMetal pwconv1;
    C2WLinearMetal pwconv2;
    DmlxBufSlice gamma;
} C2WUpsampleMetal;

typedef struct {
    C2WSnakeMetal act1;
    C2WConvMetal conv1;
    C2WSnakeMetal act2;
    C2WConvMetal conv2;
} C2WResidualMetal;

typedef struct {
    C2WSnakeMetal snake;
    C2WTransMetal transconv;
    C2WResidualMetal residual[3];
} C2WBlockMetal;

typedef struct {
    id<MTLBuffer> b[4];
    int32_t frames;
    int32_t channels;
} C2WStage;

struct C2WNativeEngine {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> p_embed;
    id<MTLComputePipelineState> p_rmsnorm;
    id<MTLComputePipelineState> p_rope;
    id<MTLComputePipelineState> p_attention;
    id<MTLComputePipelineState> p_q4;
    id<MTLComputePipelineState> p_conv;
    id<MTLComputePipelineState> p_depthwise;
    id<MTLComputePipelineState> p_transconv;
    id<MTLComputePipelineState> p_layernorm;
    id<MTLComputePipelineState> p_gelu;
    id<MTLComputePipelineState> p_snake;
    id<MTLComputePipelineState> p_swiglu;
    id<MTLComputePipelineState> p_clamp;

    int32_t sliding_window;
    float rope_theta;
    float rms_norm_eps;
    uint32_t position;

    DmlxQ4Buf code_embedding;
    C2WLayerMetal layers[8];
    DmlxBufSlice pre_norm;
    C2WUpsampleMetal upsample[2];
    C2WConvMetal dec_in;
    C2WBlockMetal blocks[4];
    C2WSnakeMetal dec_snake;
    C2WConvMetal dec_out;

    id<MTLBuffer> kv_k[8];
    id<MTLBuffer> kv_v[8];
    id<MTLBuffer> codes;
    id<MTLBuffer> h[2];
    id<MTLBuffer> normed;
    id<MTLBuffer> q;
    id<MTLBuffer> k;
    id<MTLBuffer> v;
    id<MTLBuffer> q_rope;
    id<MTLBuffer> attention;
    id<MTLBuffer> gate;
    id<MTLBuffer> up;
    id<MTLBuffer> mid;
    id<MTLBuffer> final_snake;
    id<MTLBuffer> final_bf16;
    id<MTLBuffer> pcm;
    C2WStage up0;
    C2WStage up1;
    C2WStage input;
    C2WStage block[4];
    id<MTLResidencySet> rset API_AVAILABLE(macos(15.0));
};

static C2WSnakeMetal wrap_snake(C2WSnakeView view, id<MTLDevice> dev, NSMutableArray *res) {
    return (C2WSnakeMetal){
        .exp_alpha = dmlx_wrap_ptr(dev, view.exp_alpha.ptr, view.exp_alpha.nbytes, res),
        .inv_exp_beta = dmlx_wrap_ptr(dev, view.inv_exp_beta.ptr, view.inv_exp_beta.nbytes, res),
    };
}

static C2WConvMetal wrap_conv(C2WConvView view, id<MTLDevice> dev, NSMutableArray *res) {
    C2WConvMetal out = {
        .view = view,
        .weight = dmlx_wrap_ptr(dev, view.weight.ptr, view.weight.nbytes, res),
        .bias = dmlx_wrap_ptr(dev, view.bias.ptr, view.bias.nbytes, res),
    };
    return out;
}

static C2WTransMetal wrap_trans(C2WTransConvView view, id<MTLDevice> dev, NSMutableArray *res) {
    return (C2WTransMetal){
        .view = view,
        .weight = dmlx_wrap_ptr(dev, view.weight.ptr, view.weight.nbytes, res),
        .bias = dmlx_wrap_ptr(dev, view.bias.ptr, view.bias.nbytes, res),
    };
}

static C2WLinearMetal wrap_linear(C2WLinearView view, id<MTLDevice> dev, NSMutableArray *res) {
    return (C2WLinearMetal){
        .projection = dmlx_wrap_q4(dev, view.projection.w.ptr, view.projection.w.nbytes,
            view.projection.scales.ptr, view.projection.scales.nbytes,
            view.projection.biases.ptr, view.projection.biases.nbytes,
            view.projection.k, view.projection.n, res),
        .bias = dmlx_wrap_ptr(dev, view.bias.ptr, view.bias.nbytes, res),
    };
}

static C2WStage make_stage(id<MTLDevice> dev, int32_t frames, int32_t channels, int32_t intermediate, NSMutableArray *res) {
    C2WStage stage = { .frames = frames, .channels = channels };
    for (int i = 0; i < 4; ++i) {
        const int32_t width = (i == 3 && intermediate > channels) ? intermediate : channels;
        stage.b[i] = dmlx_alloc_shared_buf(dev, (size_t)frames * width * 2u, res);
    }
    return stage;
}

static int valid_q4(C2WQ4View view) {
    return view.w.ptr && view.scales.ptr && view.biases.ptr && view.k > 0 && view.n > 0;
}

C2WNativeEngine *c2w_native_create(const C2WModelView *desc) {
    if (!desc || desc->num_layers != 8 || desc->hidden_size != 1024 ||
        desc->num_heads != 16 || desc->head_dim != 64 || desc->intermediate_size != 3072 ||
        desc->sliding_window <= 1 || !valid_q4(desc->code_embedding)) return NULL;
    for (int i = 0; i < 8; ++i) {
        const C2WTransformerLayerView *layer = &desc->layers[i];
        if (!valid_q4(layer->q_proj) || !valid_q4(layer->k_proj) || !valid_q4(layer->v_proj) ||
            !valid_q4(layer->o_proj) || !valid_q4(layer->gate_proj) || !valid_q4(layer->up_proj) || !valid_q4(layer->down_proj)) return NULL;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) return NULL;
        id<MTLLibrary> lib = dmlx_compile_library(dev, kCode2WavNativeMetalSource, YES, 0, "code2wav_native");
        if (!lib) return NULL;
        C2WNativeEngine *eng = (C2WNativeEngine *)calloc(1, sizeof(C2WNativeEngine));
        if (!eng) return NULL;
        eng->dev = dev;
        eng->queue = queue;
        eng->lib = lib;
        eng->sliding_window = desc->sliding_window;
        eng->rope_theta = desc->rope_theta;
        eng->rms_norm_eps = desc->rms_norm_eps;
        eng->p_embed = dmlx_make_pso(dev, lib, "c2w_embed_q4", "code2wav_native");
        eng->p_rmsnorm = dmlx_make_pso(dev, lib, "c2w_rmsnorm", "code2wav_native");
        eng->p_rope = dmlx_make_pso(dev, lib, "c2w_rope_write", "code2wav_native");
        eng->p_attention = dmlx_make_pso(dev, lib, "c2w_ring_attention", "code2wav_native");
        eng->p_q4 = dmlx_make_pso(dev, lib, "c2w_q4_linear", "code2wav_native");
        eng->p_conv = dmlx_make_pso(dev, lib, "c2w_conv1d", "code2wav_native");
        eng->p_depthwise = dmlx_make_pso(dev, lib, "c2w_depthwise_conv1d", "code2wav_native");
        eng->p_transconv = dmlx_make_pso(dev, lib, "c2w_transconv1d", "code2wav_native");
        eng->p_layernorm = dmlx_make_pso(dev, lib, "c2w_layernorm", "code2wav_native");
        eng->p_gelu = dmlx_make_pso(dev, lib, "c2w_gelu", "code2wav_native");
        eng->p_snake = dmlx_make_pso(dev, lib, "c2w_snake", "code2wav_native");
        eng->p_swiglu = dmlx_make_pso(dev, lib, "c2w_swiglu", "code2wav_native");
        eng->p_clamp = dmlx_make_pso(dev, lib, "c2w_clamp_pcm", "code2wav_native");
        if (!eng->p_embed || !eng->p_rmsnorm || !eng->p_rope || !eng->p_attention || !eng->p_q4 ||
            !eng->p_conv || !eng->p_depthwise || !eng->p_transconv || !eng->p_layernorm ||
            !eng->p_gelu || !eng->p_snake || !eng->p_swiglu || !eng->p_clamp) {
            c2w_native_destroy(eng);
            return NULL;
        }

        NSMutableArray *res = [NSMutableArray arrayWithCapacity:512];
        eng->code_embedding = dmlx_wrap_q4(dev, desc->code_embedding.w.ptr, desc->code_embedding.w.nbytes,
            desc->code_embedding.scales.ptr, desc->code_embedding.scales.nbytes,
            desc->code_embedding.biases.ptr, desc->code_embedding.biases.nbytes,
            desc->code_embedding.k, desc->code_embedding.n, res);
        for (int i = 0; i < 8; ++i) {
            const C2WTransformerLayerView *src = &desc->layers[i];
            C2WLayerMetal *dst = &eng->layers[i];
            dst->input_ln = dmlx_wrap_ptr(dev, src->input_ln.ptr, src->input_ln.nbytes, res);
            dst->post_ln = dmlx_wrap_ptr(dev, src->post_ln.ptr, src->post_ln.nbytes, res);
            dst->q_proj = dmlx_wrap_q4(dev, src->q_proj.w.ptr, src->q_proj.w.nbytes, src->q_proj.scales.ptr, src->q_proj.scales.nbytes, src->q_proj.biases.ptr, src->q_proj.biases.nbytes, src->q_proj.k, src->q_proj.n, res);
            dst->k_proj = dmlx_wrap_q4(dev, src->k_proj.w.ptr, src->k_proj.w.nbytes, src->k_proj.scales.ptr, src->k_proj.scales.nbytes, src->k_proj.biases.ptr, src->k_proj.biases.nbytes, src->k_proj.k, src->k_proj.n, res);
            dst->v_proj = dmlx_wrap_q4(dev, src->v_proj.w.ptr, src->v_proj.w.nbytes, src->v_proj.scales.ptr, src->v_proj.scales.nbytes, src->v_proj.biases.ptr, src->v_proj.biases.nbytes, src->v_proj.k, src->v_proj.n, res);
            dst->o_proj = dmlx_wrap_q4(dev, src->o_proj.w.ptr, src->o_proj.w.nbytes, src->o_proj.scales.ptr, src->o_proj.scales.nbytes, src->o_proj.biases.ptr, src->o_proj.biases.nbytes, src->o_proj.k, src->o_proj.n, res);
            dst->attn_scale = dmlx_wrap_ptr(dev, src->attn_scale.ptr, src->attn_scale.nbytes, res);
            dst->gate_proj = dmlx_wrap_q4(dev, src->gate_proj.w.ptr, src->gate_proj.w.nbytes, src->gate_proj.scales.ptr, src->gate_proj.scales.nbytes, src->gate_proj.biases.ptr, src->gate_proj.biases.nbytes, src->gate_proj.k, src->gate_proj.n, res);
            dst->up_proj = dmlx_wrap_q4(dev, src->up_proj.w.ptr, src->up_proj.w.nbytes, src->up_proj.scales.ptr, src->up_proj.scales.nbytes, src->up_proj.biases.ptr, src->up_proj.biases.nbytes, src->up_proj.k, src->up_proj.n, res);
            dst->down_proj = dmlx_wrap_q4(dev, src->down_proj.w.ptr, src->down_proj.w.nbytes, src->down_proj.scales.ptr, src->down_proj.scales.nbytes, src->down_proj.biases.ptr, src->down_proj.biases.nbytes, src->down_proj.k, src->down_proj.n, res);
            dst->mlp_scale = dmlx_wrap_ptr(dev, src->mlp_scale.ptr, src->mlp_scale.nbytes, res);
            eng->kv_k[i] = dmlx_alloc_shared_buf(dev, 16u * (uint32_t)desc->sliding_window * 64u * 2u, res);
            eng->kv_v[i] = dmlx_alloc_shared_buf(dev, 16u * (uint32_t)desc->sliding_window * 64u * 2u, res);
        }
        eng->pre_norm = dmlx_wrap_ptr(dev, desc->pre_norm.ptr, desc->pre_norm.nbytes, res);
        for (int i = 0; i < 2; ++i) {
            const C2WUpsampleView *src = &desc->upsample[i];
            C2WUpsampleMetal *dst = &eng->upsample[i];
            dst->transconv = wrap_trans(src->transconv, dev, res);
            dst->dwconv = wrap_conv(src->dwconv, dev, res);
            dst->norm_w = dmlx_wrap_ptr(dev, src->norm_w.ptr, src->norm_w.nbytes, res);
            dst->norm_b = dmlx_wrap_ptr(dev, src->norm_b.ptr, src->norm_b.nbytes, res);
            dst->pwconv1 = wrap_linear(src->pwconv1, dev, res);
            dst->pwconv2 = wrap_linear(src->pwconv2, dev, res);
            dst->gamma = dmlx_wrap_ptr(dev, src->gamma.ptr, src->gamma.nbytes, res);
        }
        eng->dec_in = wrap_conv(desc->dec_in, dev, res);
        for (int i = 0; i < 4; ++i) {
            eng->blocks[i].snake = wrap_snake(desc->dec_blocks[i].snake, dev, res);
            eng->blocks[i].transconv = wrap_trans(desc->dec_blocks[i].transconv, dev, res);
            for (int j = 0; j < 3; ++j) {
                eng->blocks[i].residual[j].act1 = wrap_snake(desc->dec_blocks[i].residual[j].act1, dev, res);
                eng->blocks[i].residual[j].conv1 = wrap_conv(desc->dec_blocks[i].residual[j].conv1, dev, res);
                eng->blocks[i].residual[j].act2 = wrap_snake(desc->dec_blocks[i].residual[j].act2, dev, res);
                eng->blocks[i].residual[j].conv2 = wrap_conv(desc->dec_blocks[i].residual[j].conv2, dev, res);
            }
        }
        eng->dec_snake = wrap_snake(desc->dec_snake, dev, res);
        eng->dec_out = wrap_conv(desc->dec_out, dev, res);

        eng->codes = dmlx_alloc_shared_buf(dev, 16u * sizeof(uint32_t), res);
        eng->h[0] = dmlx_alloc_shared_buf(dev, 1024u * 2u, res);
        eng->h[1] = dmlx_alloc_shared_buf(dev, 1024u * 2u, res);
        eng->normed = dmlx_alloc_shared_buf(dev, 1024u * 2u, res);
        eng->q = dmlx_alloc_shared_buf(dev, 1024u * 2u, res);
        eng->k = dmlx_alloc_shared_buf(dev, 1024u * 2u, res);
        eng->v = dmlx_alloc_shared_buf(dev, 1024u * 2u, res);
        eng->q_rope = dmlx_alloc_shared_buf(dev, 1024u * 2u, res);
        eng->attention = dmlx_alloc_shared_buf(dev, 1024u * 2u, res);
        eng->gate = dmlx_alloc_shared_buf(dev, 3072u * 2u, res);
        eng->up = dmlx_alloc_shared_buf(dev, 3072u * 2u, res);
        eng->mid = dmlx_alloc_shared_buf(dev, 3072u * 2u, res);
        eng->final_snake = dmlx_alloc_shared_buf(dev, 1920u * 96u * 2u, res);
        eng->final_bf16 = dmlx_alloc_shared_buf(dev, 1920u * 2u, res);
        eng->pcm = dmlx_alloc_shared_buf(dev, 1920u * sizeof(float), res);
        eng->up0 = make_stage(dev, 2, 1024, 4096, res);
        eng->up1 = make_stage(dev, 4, 1024, 4096, res);
        eng->input = make_stage(dev, 4, 1536, 0, res);
        eng->block[0] = make_stage(dev, 32, 768, 0, res);
        eng->block[1] = make_stage(dev, 160, 384, 0, res);
        eng->block[2] = make_stage(dev, 640, 192, 0, res);
        eng->block[3] = make_stage(dev, 1920, 96, 0, res);

        C2WConvMetal *convs[] = {
            &eng->upsample[0].dwconv, &eng->upsample[1].dwconv, &eng->dec_in,
            &eng->blocks[0].residual[0].conv1, &eng->blocks[0].residual[1].conv1, &eng->blocks[0].residual[2].conv1,
            &eng->blocks[1].residual[0].conv1, &eng->blocks[1].residual[1].conv1, &eng->blocks[1].residual[2].conv1,
            &eng->blocks[2].residual[0].conv1, &eng->blocks[2].residual[1].conv1, &eng->blocks[2].residual[2].conv1,
            &eng->blocks[3].residual[0].conv1, &eng->blocks[3].residual[1].conv1, &eng->blocks[3].residual[2].conv1,
            &eng->dec_out,
        };
        for (size_t i = 0; i < sizeof(convs) / sizeof(convs[0]); ++i) {
            C2WConvMetal *conv = convs[i];
            const int32_t pad = (conv->view.kernel - 1) * conv->view.dilation + 1 - conv->view.stride;
            const int32_t in_channels = (int32_t)(conv->view.weight.nbytes / 2u) / (conv->view.kernel * (int32_t)(conv->view.bias.nbytes / 2u));
            if (conv->view.groups > 1) {
                conv->history = dmlx_alloc_shared_buf(dev, (size_t)pad * conv->view.bias.nbytes, res);
            } else {
                conv->history = dmlx_alloc_shared_buf(dev, (size_t)pad * in_channels * 2u, res);
            }
        }
        C2WTransMetal *trans[] = {
            &eng->upsample[0].transconv, &eng->upsample[1].transconv,
            &eng->blocks[0].transconv, &eng->blocks[1].transconv, &eng->blocks[2].transconv, &eng->blocks[3].transconv,
        };
        for (size_t i = 0; i < sizeof(trans) / sizeof(trans[0]); ++i) {
            const int32_t overlap = trans[i]->view.kernel - trans[i]->view.stride;
            trans[i]->overlap = dmlx_alloc_shared_buf(dev, (size_t)overlap * (trans[i]->view.bias.nbytes / 2u) * 2u, res);
        }
        if (@available(macOS 15.0, *)) eng->rset = dmlx_create_residency_set(dev, res, queue, "code2wav_native");
        c2w_native_reset(eng);
        return eng;
    }
}

static void encode_q4(
    id<MTLComputeCommandEncoder> enc, DmlxEncoderCache *ec, C2WNativeEngine *eng,
    id<MTLBuffer> input, DmlxQ4Buf weight, DmlxBufSlice bias, DmlxBufSlice scale,
    int32_t scale_mode, id<MTLBuffer> residual, id<MTLBuffer> output,
    int32_t frames, int32_t K, int32_t N
) {
    dmlx_enc_set_pso(enc, ec, eng->p_q4);
    dmlx_enc_set_buf(enc, ec, input, 0, 0);
    dmlx_enc_set_buf(enc, ec, weight.w.buf, weight.w.offset, 1);
    dmlx_enc_set_buf(enc, ec, weight.scales.buf, weight.scales.offset, 2);
    dmlx_enc_set_buf(enc, ec, weight.biases.buf, weight.biases.offset, 3);
    dmlx_enc_set_buf(enc, ec, bias.buf, bias.offset, 4);
    dmlx_enc_set_buf(enc, ec, scale.buf, scale.offset, 5);
    dmlx_enc_set_buf(enc, ec, residual, 0, 6);
    dmlx_enc_set_buf(enc, ec, output, 0, 7);
    const uint32_t params[] = { (uint32_t)K, (uint32_t)N, residual != nil, bias.buf != nil, (uint32_t)scale_mode };
    dmlx_enc_set_bytes(enc, ec, params, sizeof(params), 8);
    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)(N / 8), (uint32_t)frames, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encode_rms(id<MTLComputeCommandEncoder> enc, DmlxEncoderCache *ec, C2WNativeEngine *eng,
    id<MTLBuffer> input, DmlxBufSlice weight, id<MTLBuffer> output, int32_t frames) {
    dmlx_enc_set_pso(enc, ec, eng->p_rmsnorm);
    dmlx_enc_set_buf(enc, ec, input, 0, 0);
    dmlx_enc_set_buf(enc, ec, weight.buf, weight.offset, 1);
    dmlx_enc_set_buf(enc, ec, output, 0, 2);
    dmlx_enc_set_bytes(enc, ec, &eng->rms_norm_eps, sizeof(float), 3);
    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)frames, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void encode_snake(id<MTLComputeCommandEncoder> enc, DmlxEncoderCache *ec, C2WNativeEngine *eng,
    id<MTLBuffer> input, C2WSnakeMetal snake, id<MTLBuffer> output, int32_t frames, int32_t channels) {
    dmlx_enc_set_pso(enc, ec, eng->p_snake);
    dmlx_enc_set_buf(enc, ec, input, 0, 0);
    dmlx_enc_set_buf(enc, ec, snake.exp_alpha.buf, snake.exp_alpha.offset, 1);
    dmlx_enc_set_buf(enc, ec, snake.inv_exp_beta.buf, snake.inv_exp_beta.offset, 2);
    dmlx_enc_set_buf(enc, ec, output, 0, 3);
    const uint32_t params[] = { (uint32_t)frames, (uint32_t)channels };
    dmlx_enc_set_bytes(enc, ec, params, sizeof(params), 4);
    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)((channels + 255) / 256), (uint32_t)frames, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void encode_trans(id<MTLComputeCommandEncoder> enc, DmlxEncoderCache *ec, C2WNativeEngine *eng,
    id<MTLBuffer> input, C2WTransMetal *trans, id<MTLBuffer> output, int32_t frames) {
    const int32_t in_c = (int32_t)(trans->view.weight.nbytes / 2u) / (trans->view.kernel * (int32_t)(trans->view.bias.nbytes / 2u));
    const int32_t out_c = (int32_t)(trans->view.bias.nbytes / 2u);
    dmlx_enc_set_pso(enc, ec, eng->p_transconv);
    dmlx_enc_set_buf(enc, ec, input, 0, 0);
    dmlx_enc_set_buf(enc, ec, trans->overlap, 0, 1);
    dmlx_enc_set_buf(enc, ec, trans->weight.buf, trans->weight.offset, 2);
    dmlx_enc_set_buf(enc, ec, trans->bias.buf, trans->bias.offset, 3);
    dmlx_enc_set_buf(enc, ec, trans->overlap, 0, 4);
    dmlx_enc_set_buf(enc, ec, output, 0, 5);
    const uint32_t params[] = { (uint32_t)in_c, (uint32_t)out_c, (uint32_t)trans->view.kernel,
        (uint32_t)trans->view.stride, (uint32_t)frames };
    dmlx_enc_set_bytes(enc, ec, params, sizeof(params), 6);
    const int32_t output_frames = frames * trans->view.stride + trans->view.kernel - trans->view.stride;
    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)(out_c / 8), (uint32_t)output_frames, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encode_conv(id<MTLComputeCommandEncoder> enc, DmlxEncoderCache *ec, C2WNativeEngine *eng,
    id<MTLBuffer> input, C2WConvMetal *conv, id<MTLBuffer> residual, id<MTLBuffer> output, int32_t frames) {
    const int32_t out_c = (int32_t)(conv->view.bias.nbytes / 2u);
    const int32_t in_c = (int32_t)(conv->view.weight.nbytes / 2u) / (conv->view.kernel * out_c);
    const int32_t pad = (conv->view.kernel - 1) * conv->view.dilation + 1 - conv->view.stride;
    conv->last_input = (const uint16_t *)[input contents];
    conv->last_frames = frames;
    if (conv->view.groups == 1) {
        dmlx_enc_set_pso(enc, ec, eng->p_conv);
        dmlx_enc_set_buf(enc, ec, input, 0, 0);
        dmlx_enc_set_buf(enc, ec, conv->history, 0, 1);
        dmlx_enc_set_buf(enc, ec, conv->weight.buf, conv->weight.offset, 2);
        dmlx_enc_set_buf(enc, ec, conv->bias.buf, conv->bias.offset, 3);
        dmlx_enc_set_buf(enc, ec, residual, 0, 4);
        dmlx_enc_set_buf(enc, ec, output, 0, 5);
        const uint32_t params[] = { (uint32_t)in_c, (uint32_t)conv->view.kernel, (uint32_t)conv->view.dilation,
            (uint32_t)pad, residual != nil, (uint32_t)out_c };
        dmlx_enc_set_bytes(enc, ec, params, sizeof(params), 6);
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)((out_c + 7) / 8), (uint32_t)frames, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        dmlx_enc_set_pso(enc, ec, eng->p_depthwise);
        dmlx_enc_set_buf(enc, ec, input, 0, 0);
        dmlx_enc_set_buf(enc, ec, conv->history, 0, 1);
        dmlx_enc_set_buf(enc, ec, conv->weight.buf, conv->weight.offset, 2);
        dmlx_enc_set_buf(enc, ec, conv->bias.buf, conv->bias.offset, 3);
        dmlx_enc_set_buf(enc, ec, output, 0, 4);
        const uint32_t params[] = { (uint32_t)out_c, (uint32_t)conv->view.kernel, (uint32_t)conv->view.dilation, (uint32_t)pad };
        dmlx_enc_set_bytes(enc, ec, params, sizeof(params), 5);
        [enc dispatchThreadgroups:MTLSizeMake((uint32_t)((out_c + 255) / 256), (uint32_t)frames, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static id<MTLBuffer> encode_upsample(id<MTLComputeCommandEncoder> enc, DmlxEncoderCache *ec,
    C2WNativeEngine *eng, C2WStage *stage, C2WUpsampleMetal *up, id<MTLBuffer> current) {
    encode_trans(enc, ec, eng, current, &up->transconv, stage->b[0], 1);
    encode_conv(enc, ec, eng, stage->b[0], &up->dwconv, nil, stage->b[1], stage->frames);
    dmlx_enc_set_pso(enc, ec, eng->p_layernorm);
    dmlx_enc_set_buf(enc, ec, stage->b[1], 0, 0);
    dmlx_enc_set_buf(enc, ec, up->norm_w.buf, up->norm_w.offset, 1);
    dmlx_enc_set_buf(enc, ec, up->norm_b.buf, up->norm_b.offset, 2);
    dmlx_enc_set_buf(enc, ec, stage->b[2], 0, 3);
    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)stage->frames, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    encode_q4(enc, ec, eng, stage->b[2], up->pwconv1.projection, up->pwconv1.bias, (DmlxBufSlice){0}, 0, nil, stage->b[3], stage->frames, 1024, 4096);
    dmlx_enc_set_pso(enc, ec, eng->p_gelu);
    dmlx_enc_set_buf(enc, ec, stage->b[3], 0, 0);
    [enc dispatchThreadgroups:MTLSizeMake((uint32_t)(stage->frames * 4096 / 256), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    encode_q4(enc, ec, eng, stage->b[3], up->pwconv2.projection, up->pwconv2.bias, up->gamma, 2, stage->b[0], stage->b[1], stage->frames, 4096, 1024);
    return stage->b[1];
}

static id<MTLBuffer> encode_block(id<MTLComputeCommandEncoder> enc, DmlxEncoderCache *ec,
    C2WNativeEngine *eng, C2WStage *stage, C2WBlockMetal *block, id<MTLBuffer> current) {
    encode_snake(enc, ec, eng, current, block->snake, stage->b[1], stage->frames / block->transconv.view.stride, block->transconv.view.stride == 8 ? 1536 : stage->channels * 2);
    encode_trans(enc, ec, eng, stage->b[1], &block->transconv, stage->b[0], stage->frames / block->transconv.view.stride);
    id<MTLBuffer> residual = stage->b[0];
    id<MTLBuffer> other = stage->b[3];
    for (int i = 0; i < 3; ++i) {
        C2WResidualMetal *unit = &block->residual[i];
        encode_snake(enc, ec, eng, residual, unit->act1, stage->b[1], stage->frames, stage->channels);
        encode_conv(enc, ec, eng, stage->b[1], &unit->conv1, nil, stage->b[2], stage->frames);
        encode_snake(enc, ec, eng, stage->b[2], unit->act2, stage->b[1], stage->frames, stage->channels);
        encode_conv(enc, ec, eng, stage->b[1], &unit->conv2, residual, other, stage->frames);
        residual = other;
        other = (other == stage->b[3]) ? stage->b[0] : stage->b[3];
    }
    return residual;
}

static void update_history(C2WConvMetal *conv) {
    if (!conv->last_input || conv->view.kernel == 1) return;
    const int32_t out_c = (int32_t)(conv->view.bias.nbytes / 2u);
    const int32_t channels = conv->view.groups == 1
        ? (int32_t)(conv->view.weight.nbytes / 2u) / (conv->view.kernel * out_c)
        : out_c;
    const int32_t pad = (conv->view.kernel - 1) * conv->view.dilation + 1 - conv->view.stride;
    const int32_t frames = conv->last_frames;
    uint16_t *history = (uint16_t *)[conv->history contents];
    if (frames >= pad) {
        memcpy(history, conv->last_input + (size_t)(frames - pad) * channels, (size_t)pad * channels * 2u);
    } else {
        memmove(history, history + (size_t)frames * channels, (size_t)(pad - frames) * channels * 2u);
        memcpy(history + (size_t)(pad - frames) * channels, conv->last_input, (size_t)frames * channels * 2u);
    }
    conv->last_input = NULL;
}

static int encode_frame(C2WNativeEngine *eng, const uint32_t *codes, float *out_pcm) {
    @autoreleasepool {
        memcpy([eng->codes contents], codes, 16u * sizeof(uint32_t));
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (!cb) return -2;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return -3;
        DmlxEncoderCache ec;
        dmlx_enc_cache_reset(&ec);

        dmlx_enc_set_pso(enc, &ec, eng->p_embed);
        dmlx_enc_set_buf(enc, &ec, eng->codes, 0, 0);
        dmlx_enc_set_buf(enc, &ec, eng->code_embedding.w.buf, eng->code_embedding.w.offset, 1);
        dmlx_enc_set_buf(enc, &ec, eng->code_embedding.scales.buf, eng->code_embedding.scales.offset, 2);
        dmlx_enc_set_buf(enc, &ec, eng->code_embedding.biases.buf, eng->code_embedding.biases.offset, 3);
        dmlx_enc_set_buf(enc, &ec, eng->h[0], 0, 4);
        const uint32_t embed_params[] = { 1, 1024, 2048 };
        dmlx_enc_set_bytes(enc, &ec, embed_params, sizeof(embed_params), 5);
        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        id<MTLBuffer> hidden = eng->h[0];
        id<MTLBuffer> next_hidden = eng->h[1];
        for (int i = 0; i < 8; ++i) {
            C2WLayerMetal *layer = &eng->layers[i];
            encode_rms(enc, &ec, eng, hidden, layer->input_ln, eng->normed, 1);
            encode_q4(enc, &ec, eng, eng->normed, layer->q_proj, (DmlxBufSlice){0}, (DmlxBufSlice){0}, 0, nil, eng->q, 1, 1024, 1024);
            encode_q4(enc, &ec, eng, eng->normed, layer->k_proj, (DmlxBufSlice){0}, (DmlxBufSlice){0}, 0, nil, eng->k, 1, 1024, 1024);
            encode_q4(enc, &ec, eng, eng->normed, layer->v_proj, (DmlxBufSlice){0}, (DmlxBufSlice){0}, 0, nil, eng->v, 1, 1024, 1024);
            dmlx_enc_set_pso(enc, &ec, eng->p_rope);
            dmlx_enc_set_buf(enc, &ec, eng->q, 0, 0);
            dmlx_enc_set_buf(enc, &ec, eng->k, 0, 1);
            dmlx_enc_set_buf(enc, &ec, eng->v, 0, 2);
            dmlx_enc_set_buf(enc, &ec, eng->q_rope, 0, 3);
            dmlx_enc_set_buf(enc, &ec, eng->kv_k[i], 0, 4);
            dmlx_enc_set_buf(enc, &ec, eng->kv_v[i], 0, 5);
            const uint32_t rope_params[] = { 1, eng->position, (uint32_t)eng->sliding_window };
            dmlx_enc_set_bytes(enc, &ec, rope_params, sizeof(rope_params), 6);
            dmlx_enc_set_bytes(enc, &ec, &eng->rope_theta, sizeof(float), 7);
            [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            dmlx_enc_set_pso(enc, &ec, eng->p_attention);
            dmlx_enc_set_buf(enc, &ec, eng->q_rope, 0, 0);
            dmlx_enc_set_buf(enc, &ec, eng->kv_k[i], 0, 1);
            dmlx_enc_set_buf(enc, &ec, eng->kv_v[i], 0, 2);
            dmlx_enc_set_buf(enc, &ec, eng->attention, 0, 3);
            dmlx_enc_set_bytes(enc, &ec, rope_params, sizeof(rope_params), 4);
            [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            encode_q4(enc, &ec, eng, eng->attention, layer->o_proj, (DmlxBufSlice){0}, layer->attn_scale, 1, hidden, next_hidden, 1, 1024, 1024);
            encode_rms(enc, &ec, eng, next_hidden, layer->post_ln, eng->normed, 1);
            encode_q4(enc, &ec, eng, eng->normed, layer->gate_proj, (DmlxBufSlice){0}, (DmlxBufSlice){0}, 0, nil, eng->gate, 1, 1024, 3072);
            encode_q4(enc, &ec, eng, eng->normed, layer->up_proj, (DmlxBufSlice){0}, (DmlxBufSlice){0}, 0, nil, eng->up, 1, 1024, 3072);
            dmlx_enc_set_pso(enc, &ec, eng->p_swiglu);
            dmlx_enc_set_buf(enc, &ec, eng->gate, 0, 0);
            dmlx_enc_set_buf(enc, &ec, eng->up, 0, 1);
            dmlx_enc_set_buf(enc, &ec, eng->mid, 0, 2);
            [enc dispatchThreadgroups:MTLSizeMake(12, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encode_q4(enc, &ec, eng, eng->mid, layer->down_proj, (DmlxBufSlice){0}, layer->mlp_scale, 1, next_hidden, hidden, 1, 3072, 1024);
            id<MTLBuffer> swap = hidden;
            hidden = next_hidden;
            next_hidden = swap;
        }
        encode_rms(enc, &ec, eng, hidden, eng->pre_norm, next_hidden, 1);
        id<MTLBuffer> current = encode_upsample(enc, &ec, eng, &eng->up0, &eng->upsample[0], next_hidden);
        current = encode_upsample(enc, &ec, eng, &eng->up1, &eng->upsample[1], current);
        encode_conv(enc, &ec, eng, current, &eng->dec_in, nil, eng->input.b[0], eng->input.frames);
        current = eng->input.b[0];
        for (int i = 0; i < 4; ++i) current = encode_block(enc, &ec, eng, &eng->block[i], &eng->blocks[i], current);
        encode_snake(enc, &ec, eng, current, eng->dec_snake, eng->final_snake, 1920, 96);
        encode_conv(enc, &ec, eng, eng->final_snake, &eng->dec_out, nil, eng->final_bf16, 1920);
        dmlx_enc_set_pso(enc, &ec, eng->p_clamp);
        dmlx_enc_set_buf(enc, &ec, eng->final_bf16, 0, 0);
        dmlx_enc_set_buf(enc, &ec, eng->pcm, 0, 1);
        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        const int rc = dmlx_commit_and_wait(cb, "code2wav_native_frame");
        if (rc != 0) return rc;
        memcpy(out_pcm, [eng->pcm contents], 1920u * sizeof(float));

        C2WConvMetal *convs[] = {
            &eng->upsample[0].dwconv, &eng->upsample[1].dwconv, &eng->dec_in,
            &eng->blocks[0].residual[0].conv1, &eng->blocks[0].residual[1].conv1, &eng->blocks[0].residual[2].conv1,
            &eng->blocks[1].residual[0].conv1, &eng->blocks[1].residual[1].conv1, &eng->blocks[1].residual[2].conv1,
            &eng->blocks[2].residual[0].conv1, &eng->blocks[2].residual[1].conv1, &eng->blocks[2].residual[2].conv1,
            &eng->blocks[3].residual[0].conv1, &eng->blocks[3].residual[1].conv1, &eng->blocks[3].residual[2].conv1,
            &eng->dec_out,
        };
        for (size_t i = 0; i < sizeof(convs) / sizeof(convs[0]); ++i) update_history(convs[i]);
        eng->position += 1;
        return 0;
    }
}

void c2w_native_reset(C2WNativeEngine *eng) {
    if (!eng) return;
    eng->position = 0;
    for (int i = 0; i < 8; ++i) {
        memset([eng->kv_k[i] contents], 0, [eng->kv_k[i] length]);
        memset([eng->kv_v[i] contents], 0, [eng->kv_v[i] length]);
    }
    C2WConvMetal *convs[] = {
        &eng->upsample[0].dwconv, &eng->upsample[1].dwconv, &eng->dec_in,
        &eng->blocks[0].residual[0].conv1, &eng->blocks[0].residual[1].conv1, &eng->blocks[0].residual[2].conv1,
        &eng->blocks[1].residual[0].conv1, &eng->blocks[1].residual[1].conv1, &eng->blocks[1].residual[2].conv1,
        &eng->blocks[2].residual[0].conv1, &eng->blocks[2].residual[1].conv1, &eng->blocks[2].residual[2].conv1,
        &eng->blocks[3].residual[0].conv1, &eng->blocks[3].residual[1].conv1, &eng->blocks[3].residual[2].conv1,
        &eng->dec_out,
    };
    for (size_t i = 0; i < sizeof(convs) / sizeof(convs[0]); ++i) {
        memset([convs[i]->history contents], 0, [convs[i]->history length]);
        convs[i]->last_input = NULL;
    }
    C2WTransMetal *trans[] = {
        &eng->upsample[0].transconv, &eng->upsample[1].transconv,
        &eng->blocks[0].transconv, &eng->blocks[1].transconv, &eng->blocks[2].transconv, &eng->blocks[3].transconv,
    };
    for (size_t i = 0; i < sizeof(trans) / sizeof(trans[0]); ++i) memset([trans[i]->overlap contents], 0, [trans[i]->overlap length]);
}

int c2w_native_decode(C2WNativeEngine *eng, const uint32_t *frames, int32_t frame_count, float *out_pcm) {
    if (!eng || (!frames && frame_count != 0) || frame_count < 0 || (!out_pcm && frame_count != 0)) return -1;
    for (int32_t i = 0; i < frame_count; ++i) {
        const int rc = encode_frame(eng, frames + (size_t)i * 16u, out_pcm + (size_t)i * 1920u);
        if (rc != 0) return rc;
    }
    return 0;
}

static void release_q4(DmlxQ4Buf *q) {
    q->w.buf = nil;
    q->scales.buf = nil;
    q->biases.buf = nil;
}

static void release_conv(C2WConvMetal *conv) {
    conv->weight.buf = nil;
    conv->bias.buf = nil;
    conv->history = nil;
}

static void release_trans(C2WTransMetal *trans) {
    trans->weight.buf = nil;
    trans->bias.buf = nil;
    trans->overlap = nil;
}

static void release_stage(C2WStage *stage) {
    for (int i = 0; i < 4; ++i) stage->b[i] = nil;
}

void c2w_native_destroy(C2WNativeEngine *eng) {
    if (!eng) return;
    @autoreleasepool {
        if (@available(macOS 15.0, *)) {
            if (eng->rset) {
                dmlx_destroy_residency_set(eng->queue, eng->rset);
                eng->rset = nil;
            }
        }
        release_q4(&eng->code_embedding);
        for (int i = 0; i < 8; ++i) {
            eng->layers[i].input_ln.buf = nil;
            eng->layers[i].post_ln.buf = nil;
            release_q4(&eng->layers[i].q_proj);
            release_q4(&eng->layers[i].k_proj);
            release_q4(&eng->layers[i].v_proj);
            release_q4(&eng->layers[i].o_proj);
            eng->layers[i].attn_scale.buf = nil;
            release_q4(&eng->layers[i].gate_proj);
            release_q4(&eng->layers[i].up_proj);
            release_q4(&eng->layers[i].down_proj);
            eng->layers[i].mlp_scale.buf = nil;
            eng->kv_k[i] = nil;
            eng->kv_v[i] = nil;
        }
        eng->pre_norm.buf = nil;
        for (int i = 0; i < 2; ++i) {
            release_trans(&eng->upsample[i].transconv);
            release_conv(&eng->upsample[i].dwconv);
            eng->upsample[i].norm_w.buf = nil;
            eng->upsample[i].norm_b.buf = nil;
            release_q4(&eng->upsample[i].pwconv1.projection);
            eng->upsample[i].pwconv1.bias.buf = nil;
            release_q4(&eng->upsample[i].pwconv2.projection);
            eng->upsample[i].pwconv2.bias.buf = nil;
            eng->upsample[i].gamma.buf = nil;
        }
        release_conv(&eng->dec_in);
        for (int i = 0; i < 4; ++i) {
            eng->blocks[i].snake.exp_alpha.buf = nil;
            eng->blocks[i].snake.inv_exp_beta.buf = nil;
            release_trans(&eng->blocks[i].transconv);
            for (int j = 0; j < 3; ++j) {
                eng->blocks[i].residual[j].act1.exp_alpha.buf = nil;
                eng->blocks[i].residual[j].act1.inv_exp_beta.buf = nil;
                release_conv(&eng->blocks[i].residual[j].conv1);
                eng->blocks[i].residual[j].act2.exp_alpha.buf = nil;
                eng->blocks[i].residual[j].act2.inv_exp_beta.buf = nil;
                release_conv(&eng->blocks[i].residual[j].conv2);
            }
        }
        eng->dec_snake.exp_alpha.buf = nil;
        eng->dec_snake.inv_exp_beta.buf = nil;
        release_conv(&eng->dec_out);
        release_stage(&eng->up0);
        release_stage(&eng->up1);
        release_stage(&eng->input);
        for (int i = 0; i < 4; ++i) release_stage(&eng->block[i]);
        eng->codes = nil;
        eng->h[0] = nil;
        eng->h[1] = nil;
        eng->normed = nil;
        eng->q = nil;
        eng->k = nil;
        eng->v = nil;
        eng->q_rope = nil;
        eng->attention = nil;
        eng->gate = nil;
        eng->up = nil;
        eng->mid = nil;
        eng->final_snake = nil;
        eng->final_bf16 = nil;
        eng->pcm = nil;
        eng->p_embed = nil;
        eng->p_rmsnorm = nil;
        eng->p_rope = nil;
        eng->p_attention = nil;
        eng->p_q4 = nil;
        eng->p_conv = nil;
        eng->p_depthwise = nil;
        eng->p_transconv = nil;
        eng->p_layernorm = nil;
        eng->p_gelu = nil;
        eng->p_snake = nil;
        eng->p_swiglu = nil;
        eng->p_clamp = nil;
        eng->dev = nil;
        eng->queue = nil;
        eng->lib = nil;
        free(eng);
    }
}
