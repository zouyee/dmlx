// Qwen3.8 dense FFN split between the GPU and a resident ANE program
// (two-step prefill). The ANE runs intermediate channels [512, 17408).
#pragma once
#include <stddef.h>
#include "qwen38_verify.h"

#define ANE_SPLIT_ROWS 1024
#define ANE_SPLIT_GPU_CHANNELS 512
#define ANE_SPLIT_INFLIGHT 96

typedef struct AneSplit AneSplit;

// `mil` is the program text for 16896 channels and ANE_SPLIT_ROWS rows.
AneSplit *ane_split_create(const Qwen38Q4View *gate, const Qwen38Q4View *up, const Qwen38Q4View *down,
                           int layers, const char *mil, size_t mil_len);
void ane_split_destroy(AneSplit *s);
// Encode the int8 requant of `layer` into weight set `set` (0 or 1) on `command_buffer`.
int ane_split_prepare(AneSplit *s, int layer, int set, void *command_buffer);
// Encode the pack of `rows` bf16 rows [rows, 5120] at `x` into half `half`, then the
// signal that lets its next ANE evaluation start.
int ane_split_pack(AneSplit *s, int half, const void *x, size_t x_bytes, int rows, void *command_buffer);
// Queue the ANE evaluation of `half` on weight set `set`. It waits for the pack signal.
int ane_split_queue(AneSplit *s, int half, int set);
// Encode a wait for the last queued evaluation of `half` on `command_buffer`.
int ane_split_encode_wait(AneSplit *s, int half, void *command_buffer);
// Nonzero once any evaluation failed or timed out (2 s); its output is then invalid.
int ane_split_failed(AneSplit *s);
// Output [5121, ANE_SPLIT_ROWS] fp16 (row 5120 holds hscale) and tx [ANE_SPLIT_ROWS] fp16.
// The sizes are page-rounded.
void *ane_split_output(AneSplit *s, int half, size_t *bytes);
void *ane_split_tx(AneSplit *s, int half, size_t *bytes);
