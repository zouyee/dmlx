# MTP sampled accept: joint sparse support and selected-row resolution

Date: 2026-11-24
Status: approved for implementation by the user's request to refine, plan, and implement the optimization

## Context

The first single-sync implementation (`docs/superpowers/specs/2026-11-24-mtp-accept-single-sync-design.md`)
removed the dependent second host readback but regressed median accept time by
3.2–18.1%. Its result graph computes every residual candidate and independently
filters target and draft rows. The sparse target path still materializes a dense
filtered draft distribution and runs target/draft top-k selection separately.

The next optimization must reduce GPU work and graph launches, not merely reduce
readback size or synchronization count. Legacy GPU verdict + selected-row sampling
remains the default until the complete performance gate passes.

## Evidence and remaining uncertainty

Confirmed by code inspection:

- `filteredLogprobs` constructs dense `[L,V]` draft logprobs with scatters even
  when `top_k=50`.
- target support selection and draft filtering repeat the same row-independent
  top-k pipeline instead of batching all rows.
- sparse residuals and categorical samples are computed for all L positions,
  although only position k is consumed.
- one MLX graph still entails multiple Metal launches; one `dataSlice` only
  bounds host synchronization.

Confirmed by the previous AB/BA: the all-candidate implementation is slower.
Not yet measured: the individual cost of support selection, draft filtering,
residual/categorical work, and launch/synchronization overhead. A fixed-shape
microbenchmark is therefore a required first implementation task.

## Approaches

### A. Joint sparse support + device-k selected-row resolution — selected

Batch target and draft support selection into one `[2L+1,V]` pipeline, retain
both distributions in sparse `[rows,K]` form, and gather only row k for residual
correction. Return `[k,next_token]` with one final integer readback. This removes
dense draft materialization, duplicate support-pipeline launches, and unused
residual candidates while preserving the filtered-distribution semantics.

### B. Reuse draft-sampler support

Carry the draft sampler's top-k ids and normalized logprobs into accept so the
proposal distribution is not recomputed. This can remove the remaining draft
support pass but crosses the sampler/engine boundary and requires explicit
ownership and processor-equivalence rules. Use it only if profiling shows draft
support selection remains a material bottleneck after A.

### C. Custom Metal round resolver

Use device-side k and a selected-row residual kernel, potentially with a separate
acceptance kernel. This offers the largest launch-reduction potential but has the
highest numerical, sampling, and validation risk. It is a fallback if A/B and
targeted follow-ups cannot meet the gate, not the first implementation.

Predraft overlap is orthogonal: it may hide accept latency but does not reduce
accept time and is outside this optimization's critical path.

## Design

### Fixed-shape profiling

Add a standalone ReleaseFast benchmark for accept graph construction and
resolution using synthetic float32 rows with production-like shapes (`L=7`,
Qwen vocabulary, `K=50`). Report medians and spread for:

1. legacy acceptance verdict;
2. joint target/draft sparse support;
3. sparse acceptance and k;
4. all-candidate residual resolution;
5. selected-row residual resolution;
6. complete old and new round paths.

Each measurement evaluates a real output and uses warmup plus repeated samples.
Use monotonic wall-clock timing and report median/min/max. The benchmark must not
time lazy graph construction without evaluation. Production-like complete-round
measurements synchronize once per round; cumulative per-stage barriers are
explicitly diagnostic because they alter fusion/scheduling and may overestimate
total latency. Keep the benchmark out of normal serving and use it to choose
subsequent work, not as a substitute for end-to-end AB/BA.

### Joint sparse support

For `0 < top_k <= 64` and positive temperature:

1. Stack target `[L+1,V]` and draft `[L,V]` rows into `[2L+1,V]`.
2. Run deterministic top-k selection, sorting, top-p filtering, and normalization
   once over the combined rows.
3. Slice the resulting ids/logprobs into target and draft sparse supports.
4. Match drafted token ids against each row's target and draft supports to get
   `p_d` and `q_d`; absence from a support represents zero probability.
5. Compute acceptance and the accepted prefix k from these filtered densities.

Do not construct dense filtered draft `[L,V]` logprobs. Residual correction only
needs the target support: tokens present only in q have zero positive residual.
Preserve deterministic tie ordering and zero-residual fallback to filtered p.

### Selected-row resolution

Keep k on the GPU. For rejection correction use `residual_k=min(k,L-1)` as a
dynamic axis-0 gather index for both target and draft rows, so the all-accepted
`k=L` case cannot index past the L draft rows. Broadcast the index over K columns
as required by `takeAlongAxis`; never alter the k value returned to the engine.

For the selected target support row, gather q densities by sparse id matching and
compute one `(p-q)+` residual. Select the residual versus bonus logp row and its
corresponding token-id row with the original device-side predicate `k < L` before
sampling. Execute one categorical with one request-derived next-token key, map it
to a vocabulary id, concatenate only `[k,next_token]`, and read back those two
int32 values. Bonus logprobs/ids always come from target row L.

Apply the same selected-row and single-categorical rule to the dense fallback.
The dense path may keep its existing dense filtered distributions; it is not the
default top-k=50 performance path.

If stock MLX cannot express the dynamic row gather with acceptable cost, retain
the two-lightweight-sync legacy structure and fuse only selected-row resolution;
do not restore all-candidate computation.

### Engine integration and controls

Keep `DMLX_ACCEPT_ROUND_GPU=1` as the opt-in for the experimental complete-round
path. `DMLX_NO_ACCEPT_ROUND_GPU=1` forces legacy and takes precedence;
`DMLX_NO_ACCEPT_GPU=1` continues to select CPU. Greedy and copy rounds remain
unchanged. Setup/evaluation failure falls back without consuming an invalid round
result or changing commit semantics.

No production behavior switch occurs until the performance gate passes. If the
gate passes, make the optimized filtered round path the sampled default while
retaining the explicit legacy fallback; update documentation in the same commit.

## Correctness verification

Retain and extend the existing accept tests:

- first, middle, and all-draft acceptance at every possible k;
- residual/bonus selection from the two-int result;
- target/draft support absence, including both probabilities being zero;
- deterministic top-k ties, top-p masks, and zero-residual fallback;
- sparse joint-support results equivalent to the previous independent sparse
  implementation and dense reference;
- selected-row marginals equal filtered target marginals over at least 4096
  trials, counting all accepted drafts and next_token;
- dynamic gather handles k=0, interior k, and k=L without invalid indices;
- fallback, greedy, copy, stop-token, and ownership behavior remain unchanged.

Run `zig fmt`, `git diff --check`, clean `zig build test` without
`MLX_METAL_FAST_SYNCH`, and ReleaseFast build. Run real sampled streaming and
non-streaming requests, natural stop, old/new/CPU fallbacks, and greedy
byte-equivalence smoke tests.

## Performance verification and iteration

Use one ReleaseFast binary and environment toggles for sequential AB/BA over
thinking off/on × short/2k/8k, temp 0.8, top-k 50, top-p 1.0, 256 output tokens.
Retain raw client/server logs, output counts, finish reasons, acceptance,
tokens/round, accept ms/round, and decode throughput.

Adoption requires:

- at least 30% median accept reduction versus matching legacy in every cell;
- no decode regression beyond established run-to-run spread;
- equal comparable output/finish windows and no correctness regression.

If the first implementation misses the gate, use the microbenchmark and engine
phase data to choose the next single-variable change: further sparse support
launch reduction, draft-sampler support reuse, then custom Metal selected-row
resolution. Do not claim success from microbenchmarks alone and do not enable a
regressing path by default.

## Post-approval iteration record

The selected-row path missed the first valid six-cell gate (16.3–24.6% median
accept reductions). Profiling then established that the lazy accept timer
includes the pending verify/lm_head graph: forcing verify evaluation moved about
16.6 ms from new accept to verify and left only about 2.0 ms of accept graph
work. Moving that barrier earlier is therefore a timer relocation and remains
disallowed; subsequent work must reduce real graph execution or launches.

Two reviewed, opt-in-path follow-ups were implemented:

1. **Raw target selection.** Qwen target rows may enter the sparse round in
   native bf16. Top-k runs on raw values before temperature scaling; only the
   selected support is promoted to f32. This also fixes extreme-temperature
   overflow/underflow ties by making top-k temperature-invariant in the new
   path. Draft rows remain f32 and are selected separately so no mixed-dtype
   promotion occurs. Dense, old verdict, greedy, copy, and default behavior are
   unchanged. Short-request AB/BA measured only 15.56% accept reduction, so
   this was not sufficient for adoption.
2. **Reused draft sampler support.** `SamplerConfig.sample` already computes the
   filtered draft top-k/top-p distribution. With explicit opt-in sampled rounds,
   it retains owned `(token_id, filtered logq)` support, which accept uploads
   and uses to skip the second full-vocabulary draft top-k. Missing or invalid
   support falls back to the existing GPU path. A double-free ownership defect
   found in review was fixed with FailingAllocator coverage. Short-request AB/BA
   showed draft unchanged, accept down 18.87%, and total round time down 4.31%;
   this was a net improvement but still below the adoption gate.

Two candidate directions were measured and rejected before implementation:

- Cauchy per-column pruning of lm_head has 100% candidate retention on the real
  quantized model, so it cannot reduce exact top-k work.
- A CT/NSG sweep of the production verify-qmm kernels found the current geometry
  at or near the best swept setting; no adoption-worthy gain was available.

The opt-in `DMLX_ACCEPT_ROUND_GPU=1` path, `DMLX_NO_ACCEPT_ROUND_GPU=1`
legacy override, and `DMLX_NO_ACCEPT_GPU=1` CPU override remain unchanged.
Default sampled behavior remains the legacy GPU verdict + selected-row path
unless the complete six-cell 30% gate passes.

The current stack subsequently failed a second valid six-cell gate: accept
reductions were 13.02%, 22.22%, 12.79%, 16.96%, 17.62%, and 12.84%, and
`think-off/mid-2k` also failed the decode gate. Independent evidence review
accepted the experiment while confirming overall failure. This is recorded in
`artifacts/accept_selected_row_20261124/abba3/` and reinforces that the
remaining timer charge is shared verify execution rather than the selected-row
accept graph.

## Out of scope

- Predraft scheduling, tree verify, drafter training, and verify QMM changes.
- Changes to omlx or TensorFold.
- Unrelated MLX fast-synch numerical failures in the existing test suite.
