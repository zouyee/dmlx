// Qwen4 GDN dense in_proj_all ([12352, 2048]) on a resident ANE program
// for two-step prefill overlapping ANE dense projections with GPU MoE + GDN scan.
#pragma once
#include <stddef.h>
#include "qwen38_verify.h"

#define Q4_ANE_HIDDEN 2048
#define Q4_ANE_OUT 12352
#define Q4_ANE_MIN_ROWS 512
#define Q4_ANE_ROW_STEP 128
#define Q4_ANE_FUNCTIONS 5
#define Q4_ANE_MAX_ROWS (Q4_ANE_MIN_ROWS + (Q4_ANE_FUNCTIONS - 1) * Q4_ANE_ROW_STEP)
#define Q4_ANE_INFLIGHT 64

typedef struct Qwen4Ane Qwen4Ane;

Qwen4Ane *qwen4_ane_create(const Qwen38Q4View *projs, int n_layers, const char *mil, size_t mil_len);
void qwen4_ane_destroy(Qwen4Ane *s);
int qwen4_ane_prepare(Qwen4Ane *s, int gdn_idx, int set, void *command_buffer);
int qwen4_ane_pack(Qwen4Ane *s, int half, const void *x, size_t x_bytes, int rows, void *command_buffer);
int qwen4_ane_queue(Qwen4Ane *s, int half, int set, int rows);
int qwen4_ane_encode_wait(Qwen4Ane *s, int half, void *command_buffer);
int qwen4_ane_failed(Qwen4Ane *s);
void *qwen4_ane_output(Qwen4Ane *s, int half, size_t *bytes);
