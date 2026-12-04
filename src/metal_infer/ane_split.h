// Qwen3.8 dense FFN split between the GPU and a resident ANE program
// (two-step prefill). The ANE runs intermediate channels [512, 17408).
#pragma once
#include <stddef.h>
#include "qwen38_verify.h"

#define ANE_SPLIT_ROWS 1024
#define ANE_SPLIT_GPU_CHANNELS 512

typedef struct AneSplit AneSplit;

// `mil` is the program text for 16896 channels and ANE_SPLIT_ROWS rows.
AneSplit *ane_split_create(const Qwen38Q4View *gate, const Qwen38Q4View *up, const Qwen38Q4View *down,
                           int layers, const char *mil, size_t mil_len);
void ane_split_destroy(AneSplit *s);
// Enqueue the int8 requant of `layer` into weight set `set` (0 or 1).
int ane_split_prepare(AneSplit *s, int layer, int set);
// Pack `rows` bf16 rows of [rows, 5120] at `x` into half `half` and start the ANE.
int ane_split_submit(AneSplit *s, int half, int set, const void *x, size_t x_bytes, int rows);
// Wait for the ANE work of `half` (2 s limit). 0 on success.
int ane_split_wait(AneSplit *s, int half);
// Output [5121, ANE_SPLIT_ROWS] fp16 (row 5120 holds hscale) and tx [ANE_SPLIT_ROWS] fp16.
// The buffers are page-rounded; `bytes` is the rounded size.
void *ane_split_output(AneSplit *s, int half, size_t *bytes);
void *ane_split_tx(AneSplit *s, int half, size_t *bytes);
