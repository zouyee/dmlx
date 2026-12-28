// Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
// SPDX-License-Identifier: Apache-2.0
// Attribution Notice: Any reuse, porting, adaptation, or re-implementation of
// code or algorithms from this file (including via AI coding agents) MUST
// retain attribution to the original repository: https://github.com/zouyee/dmlx

const std = @import("std");

pub const host_tensor_tests = @import("host_tensor.zig");
pub const tokenizer_tests = @import("tests/tokenizer_tests.zig");
pub const chat_template_tests = @import("tests/chat_template_tests.zig");
pub const sampling_tests = @import("sampling.zig");
pub const generation_tests = @import("generation.zig");
pub const model_registry_tests = @import("model_registry.zig");
pub const native_loader_config_tests = @import("tests/native_loader_config_tests.zig");
pub const server_tests = @import("server.zig");
pub const server_tokenize_tests = @import("server/tokenize.zig");
pub const server_embeddings_tests = @import("server/embeddings.zig");
pub const server_metrics_tests = @import("server/metrics.zig");
pub const embed_queue_tests = @import("engine/embed_queue.zig");
pub const grammar_tests = @import("grammar/mod.zig");
pub const memory_tests = @import("memory.zig");
pub const memory_property_tests = @import("tests/memory_property_tests.zig");
pub const benchmark_tests = @import("benchmark.zig");

pub const tool_calling_tests = @import("tool_calling.zig");

pub const vision_qwen38_preprocess_tests = @import("vision/qwen38_preprocess.zig");
pub const vision_inkling2_preprocess_tests = @import("vision/inkling2_preprocess.zig");
pub const vision_prompt_tests = @import("vision_prompt.zig");

pub const native_speculative_tests = @import("models/common/native_speculative.zig");
pub const engine_property_tests = @import("tests/engine_property_tests.zig");
pub const qwen38_loader_tests = @import("models/qwen38/loader.zig");
pub const qwen38_mrope_tests = @import("models/qwen38/mrope.zig");
pub const speculative_common_tests = @import("models/common/speculative_common.zig");
pub const inkling2_loader_tests = @import("models/inkling2/loader.zig");
pub const qwen4_loader_tests = @import("models/qwen4/loader.zig");
pub const qwen4_ple_tests = @import("models/qwen4/ple.zig");
pub const engine_loop_tests = @import("engine/engine_loop.zig");
pub const stop_matcher_tests = @import("engine/stop_matcher.zig");
pub const qwen3_omni_config_tests = @import("models/qwen3_omni/config.zig");
pub const qwen3_omni_code2wav_native_tests = @import("models/qwen3_omni/code2wav_native_runner.zig");
pub const qwen3_omni_talker_native_tests = @import("models/qwen3_omni/talker_native_runner.zig");
pub const qwen3_omni_audio_native_tests = @import("models/qwen3_omni/audio_tower_native.zig");
pub const qwen_vit_native_tests = @import("vision/qwen_vit_native.zig");
pub const vit_ane_tests = @import("vision/vit_ane.zig");
pub const lrfu_expert_cache_tests = @import("models/common/lrfu_expert_cache.zig");
pub const streaming_moe_tests = @import("models/common/streaming_moe.zig");
pub const prefix_slot_table_tests = @import("models/common/prefix_slot_table.zig");
pub const state_slab_tests = @import("models/common/state_slab.zig");
pub const verify_common_tests = @import("metal_infer/verify_common.zig");
pub const native_weights_common_tests = @import("models/common/native_weights.zig");
pub const native_adapter_tests = @import("models/common/native_adapter.zig");
pub const graph_engine_tests = @import("models/common/graph_engine.zig");
pub const generic_runner_tests = @import("models/common/generic_runner.zig");
pub const generic_adapter_tests = @import("models/generic/adapter.zig");
pub const inkling2_vit_native_tests = @import("vision/inkling2_vit_native.zig");
pub const muse_vision_native_tests = @import("models/muse_glimmer/vision_native.zig");
pub const multimodal_native_tests = @import("metal_infer/multimodal_native.zig");
pub const realtime_session_tests = @import("server/realtime_session.zig");
pub const realtime_coordinator_tests = @import("server/realtime_coordinator.zig");
pub const realtime_controls_tests = @import("server/realtime_controls.zig");
pub const realtime_sender_tests = @import("server/realtime_sender.zig");
pub const muse_glimmer_config_tests = @import("models/muse_glimmer/config.zig");
pub const muse_glimmer_metal_tests = @import("metal_infer/muse_glimmer_verify.zig");
pub const muse_glimmer_adapter_tests = @import("models/muse_glimmer/adapter.zig");
pub const muse_output_tests = @import("server/muse_output.zig");
pub const gemma4_config_tests = @import("models/gemma4/config.zig");
pub const gemma4_metal_tests = @import("metal_infer/gemma4_verify.zig");
pub const gemma4_vision_native_tests = @import("models/gemma4/vision_native.zig");
pub const gemma4_native_runner_tests = @import("models/gemma4/native_runner.zig");
pub const gemma4_adapter_tests = @import("models/gemma4/adapter.zig");
pub const gemma4_output_tests = @import("server/gemma4_output.zig");
pub const structured_output_tests = @import("server/structured_output.zig");
pub const audio_vad_tests = @import("audio/vad.zig");
pub const audio_aec_tests = @import("audio/aec.zig");
pub const metal_runtime_tests = @import("metal_infer/metal_runtime.zig");
pub const nvme_kv_tier_tests = @import("metal_infer/nvme_kv_tier.zig");
pub const paged_kv_pool_tests = @import("metal_infer/paged_kv_pool.zig");
pub const metal_prefill_gemm_tests = @import("metal_infer/metal_prefill_gemm.zig");
pub const metal_prefill_attn_tests = @import("metal_infer/metal_prefill_attn.zig");
pub const metal_lmhead_tests = @import("metal_infer/metal_lmhead.zig");
pub const native_safetensors_tests = @import("native_loader/safetensors.zig");
pub const native_gguf_tests = @import("native_loader/gguf.zig");
pub const native_tensor_store_tests = @import("native_loader/tensor_store.zig");
pub const qwen4_native_weights_tests = @import("models/qwen4/native_weights.zig");
pub const qwen4_native_state_tests = @import("models/qwen4/native_state.zig");
pub const qwen4_native_dspine2_tests = @import("models/qwen4/native_dspine2.zig");
pub const dsv4_kv_tests = @import("models/deepseek_v4/kv_transaction.zig");
pub const dsv4_mla_tests = @import("models/deepseek_v4/mla_attention.zig");
pub const dsv4_moe_tests = @import("models/deepseek_v4/moe_executor.zig");
pub const dsv4_dspark_tests = @import("models/deepseek_v4/dspark.zig");
pub const dsv4_runner_tests = @import("models/deepseek_v4/runner.zig");
pub const c_abi_leaves_tests = @import("metal_infer/c_abi_leaves.zig");
pub const shared_ops_exports = @import("metal_infer/shared_ops_exports.zig");
pub const p0_invariants_tests = @import("tests/p0_invariants_tests.zig");

comptime {
    _ = shared_ops_exports;
}

test {
    _ = host_tensor_tests;
    _ = tokenizer_tests;
    _ = chat_template_tests;
    _ = sampling_tests;
    _ = generation_tests;
    _ = model_registry_tests;
    _ = native_loader_config_tests;
    _ = server_tests;
    _ = server_tokenize_tests;
    _ = server_embeddings_tests;
    _ = server_metrics_tests;
    _ = embed_queue_tests;
    _ = grammar_tests;
    _ = memory_tests;
    _ = memory_property_tests;
    _ = benchmark_tests;

    _ = tool_calling_tests;
    _ = @import("tokenizer/chat_template.zig");
    _ = @import("tokenizer/pre_tokenizer.zig");

    _ = vision_qwen38_preprocess_tests;
    _ = vision_inkling2_preprocess_tests;
    _ = vision_prompt_tests;

    _ = native_speculative_tests;
    _ = engine_property_tests;
    _ = qwen38_loader_tests;
    _ = qwen38_mrope_tests;
    _ = speculative_common_tests;
    _ = inkling2_loader_tests;
    _ = qwen4_loader_tests;
    _ = qwen4_ple_tests;
    _ = engine_loop_tests;
    _ = stop_matcher_tests;
    _ = qwen3_omni_config_tests;
    _ = qwen3_omni_code2wav_native_tests;
    _ = qwen3_omni_talker_native_tests;
    _ = qwen3_omni_audio_native_tests;
    _ = qwen_vit_native_tests;
    _ = vit_ane_tests;
    _ = lrfu_expert_cache_tests;
    _ = streaming_moe_tests;
    _ = prefix_slot_table_tests;
    _ = state_slab_tests;
    _ = verify_common_tests;
    _ = native_weights_common_tests;
    _ = native_adapter_tests;
    _ = graph_engine_tests;
    _ = generic_runner_tests;
    _ = generic_adapter_tests;
    _ = inkling2_vit_native_tests;
    _ = muse_vision_native_tests;
    _ = multimodal_native_tests;
    _ = realtime_session_tests;
    _ = realtime_coordinator_tests;
    _ = realtime_controls_tests;
    _ = realtime_sender_tests;
    _ = muse_glimmer_config_tests;
    _ = muse_glimmer_metal_tests;
    _ = muse_glimmer_adapter_tests;
    _ = muse_output_tests;
    _ = gemma4_config_tests;
    _ = gemma4_metal_tests;
    _ = gemma4_vision_native_tests;
    _ = gemma4_native_runner_tests;
    _ = gemma4_adapter_tests;
    _ = gemma4_output_tests;
    _ = structured_output_tests;
    _ = audio_vad_tests;
    _ = audio_aec_tests;
    _ = metal_runtime_tests;
    _ = metal_prefill_gemm_tests;
    _ = metal_prefill_attn_tests;
    _ = metal_lmhead_tests;
    _ = native_safetensors_tests;
    _ = native_gguf_tests;
    _ = native_tensor_store_tests;
    _ = qwen4_native_weights_tests;
    _ = qwen4_native_state_tests;
    _ = qwen4_native_dspine2_tests;
    _ = dsv4_kv_tests;
    _ = dsv4_mla_tests;
    _ = dsv4_moe_tests;
    _ = dsv4_dspark_tests;
    _ = dsv4_runner_tests;
    _ = c_abi_leaves_tests;
    _ = shared_ops_exports;
    _ = p0_invariants_tests;
}
