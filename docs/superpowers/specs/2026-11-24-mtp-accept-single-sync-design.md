# MTP sampled accept: single-sync round resolution

Date: 2026-11-24
Status: implemented; opt-in after the measured performance gate failed

## Context

Sampled MTP currently splits round resolution into two dependent GPU drains:

1. `src/engine/accept_gpu.zig` computes acceptance scalars and reads back the
   accepted prefix length.
2. `src/engine/engine_loop.zig` fetches verify row `V_k`, then samples a bonus
   token or runs the CPU `(p-q)+` residual sampler.

A standalone GPU residual sampler was already measured neutral. The remaining
cost is the dependent round resolution and its second synchronization, not
host arithmetic alone.

The 2026-11-24 sequential baseline (`artifacts/accept_h2h_20261124/REPORT.md`)
used the same Qwen3.8-27B-4bit and DFlash2 weights on dmlx and TensorFold, with
thinking off/on at short/2k/8k contexts. Thinking-on decode is near parity
overall, while dmlx accept remains 21.4-31.7 ms/round in every cell. The
thinking-off TensorFold cells stop early and are not valid throughput
comparisons.

## Reference implementations

- omlx `_stochastic_verify_tokens` and its sparse variant:
  `../omlx/omlx/patches/mlx_lm_mtp/batch_generator.py:4212` and `:4288`.
  It computes the accepted length, every possible residual token, and the
  bonus token in one lazy graph, then performs one host read at `:4597`.
- TensorFold Qwen round resolution:
  `../TensorFold/zig/src/families/qwen27/dflash/round_gpu.zig`. Its bounded
  result and encode/read separation are useful structural references, but its
  target picks are deterministic argmax and do not implement sampled residual
  correction.

## Approaches considered

### A. Stock-MLX single-sync resolution, with sparse top-k support — selected

Extend the existing GPU accept module to produce the complete round result in
one graph and one readback. Precomputing all residual candidates costs extra
GPU elementwise work but removes the dependent row fetch and second drain.
The sparse variant restricts target-side residual work to at most 64 top-k
entries for the default serving configuration.

### B. Custom Metal round-resolution kernel

A custom kernel could select `k` on device and evaluate only the chosen
residual row. It has lower theoretical elementwise cost but substantially
higher numerical, sampling, and validation risk. Consider it only if approach
A misses its performance gate and profiling identifies residual candidate
work or launch count as the cause.

### C. Overlap sampled predraft

Predraft can hide the next draft behind verify/accept, but does not remove the
second accept synchronization. It remains a separate follow-up and is not
part of this change.

## Design

### `src/engine/accept_gpu.zig`

Replace the acceptance-only result with a round result containing:

- `used`: whether the GPU path produced a valid result;
- `k`: number of accepted drafts before the first rejection;
- `next_token`: residual token at `k` when `k < L`, otherwise the bonus token.

Keep the existing acceptance-only implementation as the default after the
measured gate failure. `DMLX_ACCEPT_ROUND_GPU=1` opts into single-sync round
resolution; `DMLX_NO_ACCEPT_ROUND_GPU=1` forces the legacy path and wins when
both are set. `DMLX_NO_ACCEPT_GPU=1` continues to force the original CPU path.

Build one lazy graph whose integer result is `[k, residual_0..residual_(L-1),
bonus]`. Read it once, then select `next_token` on the host. Token ids are
returned as i32; no full-vocab row is read back.

### Filtered target and draft densities

Align acceptance with the distributions actually used by the samplers:

- apply temperature and the configured top-k/top-p filters to target rows;
- apply the same shaping rules independently to draft rows;
- calculate `log(p_d)-log(q_d)` and `min(1,p_d/q_d)` from those filtered
  distributions;
- compute residuals as `max(p-q,0)` on that support;
- if a residual is identically zero, sample from filtered `p`, matching the
  omlx correction and preserving the target marginal;
- sample the bonus from the filtered target row `L`.

This intentionally changes the current sampled MTP behavior, which computes
acceptance and residuals from unfiltered softmax rows while applying top-k or
top-p only during sampling. The change is a correctness fix as well as a
performance prerequisite for the sparse path.

Greedy requests, copy rounds, stop-token handling, commit/rollback, hidden-row
selection, and depth control remain unchanged. Unsupported future processors
or sampling state must use the existing path rather than silently changing
their distribution.

### Sparse top-k path

For `0 < top_k <= 64` and positive temperature:

1. Select top-k target ids for all `L+1` rows with MLX argpartition, gather
   their values, and sort only those values.
2. Apply top-p on the sorted support when configured.
3. Normalize filtered target log probabilities on this support.
4. Gather the independently filtered draft densities at the target ids.
5. Compute acceptance ratios and residual candidates on `[L,K]`, not `[L,V]`.
6. Map sampled support positions back to vocabulary ids and sample the bonus
   from row `L` on the same support.

Use MLX random categorical operations with explicit keys derived from the
request PRNG. Bitwise equality with the old seeded stream is not required;
statistical equivalence to the filtered target distribution is required.

For other positive-temperature configurations, use the same single-sync graph
on dense vocabulary rows. Any setup or evaluation failure falls back to the
current implementation without changing commit semantics.

### Engine integration

In `processMtpRequest`, when the round result is valid:

- assign `k`, `rejected`, and `next_sample` directly from that result;
- skip the verify-row pre-pull, per-row CPU acceptance, separate `V_k` fetch,
  and CPU residual/bonus sampling;
- retain the existing stop-in-drafts early exit and emission caps;
- retain existing phase timers so accept cost remains directly comparable.

## Correctness verification

Add focused tests for `accept_gpu.zig` and include them in `src/tests.zig`:

- first-position, middle-position, and all-draft acceptance;
- residual token selection at every possible rejection position;
- zero-residual fallback to filtered `p`;
- dense and sparse top-k/top-p equivalence;
- a draft token outside target top-k support cannot be emitted;
- sampled output marginals match the filtered target distribution within a
  fixed statistical tolerance over at least 4096 trials;
- forced fallback preserves existing behavior and ownership.

Run `make test`, then real Qwen3.8 sampled MTP requests in streaming and
non-streaming modes. Greedy output must remain byte-identical before/after.

## Performance verification

Use the same binary and `DMLX_NO_ACCEPT_ROUND_GPU` for interleaved old/new A/B
on short/2k/8k, thinking off/on, temp 0.8, top-k 50, top-p 1.0. Record client
output counts, server phase timings, acceptance, and tokens/round.

Adoption gate:

- median accept time falls by at least 30% from the matching baseline;
- thinking-on decode has no regression beyond observed run-to-run spread;
- no request, cache, or termination correctness regression;
- report thinking-off early-stop cells rather than ranking unequal windows.

If the gate fails, keep the existing path as default and profile graph launch
and residual candidate costs before considering a custom Metal kernel.

Measured result: the gate failed in every cell. Median accept time increased
by 3.2–18.1%, and thinking-on 8k decode decreased 4.0%, beyond the baseline run
spread. The implementation is consequently opt-in rather than default. Full
AB/BA values, output counts, finish reasons, and provenance are in
`artifacts/accept_h2h_20261124/OPTIMIZATION.md`.

## Out of scope

- Custom Metal accept/residual kernels in the first iteration.
- Predraft scheduling, tree verify, drafter training, and verify QMM changes.
- TensorFold toolchain upgrades or modifications to omlx/TensorFold.
