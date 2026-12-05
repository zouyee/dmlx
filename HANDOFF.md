# Handoff

## Start here (2026-12-06)

- **Qwen3.8-27B against Splash** — status, results, what was tried and the open work
  (8k prefill attention, short greedy decode, ANE on by default):
  [`docs/zh/analysis/qwen38-splash-gap-followup.md`](docs/zh/analysis/qwen38-splash-gap-followup.md).
  The ANE two-step prefill is behind `DMLX_ANE_SPLIT=1`.
- **Adapting a new model** — stages, acceptance gates, templates and known pitfalls:
  [`docs/en/analysis/model-adaptation-playbook.md`](docs/en/analysis/model-adaptation-playbook.md).

## Qwen3.8-27B text-only support (2026-10-20)

Branch `glm53-mlx-support`, HEAD after Task 7 + GDN prefill optimization: see
`git log` (commits `fb826f1`..`ae35a88` + acceptance commit + `9a42856`,
`26274ba`).

## What works

- **Qwen3.8 MTP speculative decoding (2026-10-23)** — see the dedicated
  section below. `--speculative-mtp N` (server/CLI) enables it;
  ~1.6-1.7× effective decode on greedy workloads.

- **Qwen3.8-27B-4bit (qwen3_5, hybrid GDN + full attention)** end to end:
  config parsing (`src/models/qwen38_loader.zig`), GDN linear-attention module
  (`qwen38_gdn.zig`), partial-RoPE full attention (`qwen38_attn.zig`), model
  assembly aligned to the mlx-lm oracle (cos >= 0.9999, `qwen38.zig`), serving
  model + registry arch `Qwen3_5ForConditionalGeneration` + CLI/server wiring
  (ChatML template, multi-EOS stop tokens 248046/248044).
- CLI: `dmlx chat --model /Users/zouyee/models/Qwen3.8-27B-4bit --prompt ... --max-tokens N`
  → coherent completions, clean `<|im_end|>` termination.
- Server: `dmlx server --model ... --port 8080`, `/v1/chat/completions`
  streaming + non-streaming; 7-prompt acceptance (short QA / code / long
  instruction) all returned `finish_reason: "stop"`, server survives
  sequential requests (per-layer GDN/attention caches reset on each prefill).
- Vision input: **supported since 2026-11-12** via `forwardTokensWithVision`
  (CLI `--image`, server `image_url` parts) — see the vision section at the end
  of this file. The plain `forwardTokens*` entries still reject vision token ids
  248053–248057 (`qwen38.rejectVisionTokens`); video (248057) is rejected
  everywhere.

## MTP speculative decoding (2026-10-23)

**Design** (commits `2bd5b34`, `41b4907`, `23d6321` + memory-hardening fix):
- Drafter: `mlx-community/Qwen3.8-27B-MTP-4bit` (239 MB, 4-bit gs=64) at
  `/Users/zouyee/models/Qwen3.8-27B-MTP-4bit`; override via
  `DMLX_QWEN38_MTP_DIR`. Loaded lazily on first `--speculative-mtp` request.
- `src/models/qwen38_mtp.zig` (`Qwen38Mtp`): pre_fc norms + fc(2H→H) + one
  full-attention decoder layer (own KV cache) + final norm → shared
  embed/lm_head. Chaining convention (verified against omlx/HF): the next
  pass consumes the POST-final-norm output.
- Backbone verify continuation (`forwardVerifyImpl`/`commitVerify`/
  `rollbackVerify` in `qwen38.zig`): L>1 without reset; GDN per-position
  states retained per round and committed/rolled back (`prefillVerify`,
  per-step recurrence — verify rounds are tiny, N+1 ≤ 4). Attention rollback
  is `len_` truncation. MLX fast SDPA `"causal"` is right-aligned (verified
  empirically) — no explicit mask needed.
- Engine loop `processMtpRequest` (non-streaming only; guided decoding is
  untouched): draft chain → one backbone verify → greedy longest-prefix at
  temperature 0 / speculative sampling with (p−q)+ resample at temp>0 →
  commit/rollback → bonus token on full acceptance. Drafter prompt pass at
  prefill (head processes the prompt so its KV/RoPE offsets are correct).
- Commit semantics (2026-10-24, `afe2886`): on commit the drafter cache is
  truncated to round start + t_next, then each accepted draft is REPLAYED
  through the head with the TARGET's pre-final-norm verify hidden rows
  (mlx-vlm `accept_verified_tokens` semantics; `MtpOps.commit` now takes the
  verify token ids). Replaces the full-acceptance tail-draft hack. A/B on
  fixed temp-0 prompts: acceptance 85.1/65.5/88.0% vs 85.1/63.4/88.0%
  (code/prose/math) — neutral-to-slightly-better; 128-token request wall
  5.39 s warm both sides. Acceptance is content-bound (mirrors mlx-vlm's
  98/61/88 spread), not cache-semantics-bound. Gotcha documented in
  `qwen38_mtp.loadNormF32`: the community drafter checkpoint is flat-layout
  (norms scale-encoded, NO +1 shift — adding it drops acceptance ~85→63%).
  Env-gated debug: `DMLX_MTP_STAGE` (per-stage checksums in the head),
  `DMLX_MTP_DEBUG` (per-round engine trace).
- Flags: `--speculative-mtp N`. **As of the 2026-10-24 depth-controller work
  below, N is the UPPER BOUND on draft depth, not a fixed depth** — the
  engine picks the per-round depth online. `DMLX_MTP_FIXED_N=1` pins it to N
  (for A/B). Benchmark script: `EXTRA_SERVE_FLAGS="--speculative-mtp 4"`.

**Measured (temp 0, M4 Pro 48 GB):**

| Metric | MTP off | MTP N=2 | MTP N=3 |
|---|---|---|---|
| 128-token request, code (best of 2) | 9.14 s | 5.54 s | 5.82 s |
| 128-token request, prose | 9.20 s | 5.98 s | 6.35 s |
| 128-token request, math | 9.44 s | 5.95 s | 5.94 s |
| Benchmark long-decode diagnostic | 13.8 tok/s | **24.05 tok/s** | — |
| Acceptance rate (code/prose/math) | — | 83–85% | 72–82% |

→ N=2 was the sweet spot at the time (~1.6-1.7× effective decode); after the
2026-10-24 replay-semantics + round-overhead fixes, **N=3 is the sweet spot**
(see the update sections below).

**2026-10-24 update (fused GDN verify, `ab078d5`):** the verify recurrence
runs as ONE Metal kernel per GDN layer with per-position states in `s_all`
(`deltaRulePrefillFusedRetain`), replacing the per-step eager retain loop.
Per-round profile (ms, N=2, code prompt): draft 11.0 / verify 82.4 /
accept 3.4 / commit 0.1 (verify was 94.2). Request wall 5.39 → **4.84 s**;
long-decode diagnostic 24.05 → **26.83 tok/s**; acceptance 86.2% (fused vs
eager numeric path flips near-ties). Kernel-side gotcha fixed en route: MLX
passes inputs smaller than its constant-space cutoff as `constant` — both
prefill recurrence kernel bodies now declare small-input pointers
(`g`/`beta`, [L, HV]) as `auto` instead of `const device float*`.

**2026-10-24 update 2 (batched argmax + GPU draft chain, `34ffb13`):**
accept-phase per-row sampling (L × full-vocab CPU pull+scan) replaced by one
batched GPU argmax (`MtpOps.verifyArgmax`): accept 3.4 → 0.2 ms/round.
Greedy draft chain now keeps token ids on GPU (`MtpOps.draftGreedy`,
`Qwen38Mtp.forwardGreedyGpu`), one sync per chain: draft 11.2 → 9.0
ms/round. With per-round overheads down, **N=3 is the new sweet spot**:
replay semantics keep acceptance flat at 85.2% through depth 3, while N=4
degrades (72% code / 51% prose — chained drafts past depth 3 are weak) and
loses. Results (temp 0, M4 Pro): 128-token code request 5.39 → 4.84 →
**4.45 s (N=3)**; long-decode diagnostic 24.05 → 26.83 → **29.37 tok/s
(N=3)** — within ~6% of mlx-vlm's 31.1 (was a 1.3-1.4× gap). Verify-cost
split (DMLX_MTP_DEBUG): N=2 verify 82.4 ms = 64.7 ms graph build (GPU mostly
overlaps it) + 17.8 ms eval drain; +1 verify position costs ~19 ms, mostly
build. **The "graph build" reading in this paragraph is a measurement
artifact — see the correction below.**

**2026-10-24: cross-engine standing, measured on a common basis.** The
"dmlx is 1.3-1.4x BELOW mlx-vlm speculative" verdict recorded further down
this file was a MEASUREMENT BASIS ARTIFACT — it compared dmlx's effective
tok/s (including prefill and the `<think>` block) against mlx-vlm's
generation-only rate. `scripts/compare_engines.py` now drives every engine
through its own OpenAI-compatible server with one client and one metric
definition, deriving a prefill-free decode rate from two non-streaming
requests (`(c_long - c_short) / (t_long - t_short)`):

| engine | code | prose | math | headline | TTFT |
|---|---|---|---|---|---|
| dmlx (adaptive MTP + verify kernels) | 27.8 | **26.7** | **33.3** | **29.3** | **0.25-0.38 s** |
| mlx-vlm 0.7.8 (`--draft-kind mtp`, same drafter) | **32.5** | 21.5 | 32.3 | 28.8 | 0.44-0.53 s |
| mlx-lm 0.31.3 (no speculation) | 15.6 | 15.4 | 16.6 | 15.9 | 0.85-1.13 s |
| omlx 0.7.1 (no speculation — see below) | 15.6 | 14.8 | 15.2 | 15.2 | 0.27-0.28 s |

**Scorecard, stated honestly: dmlx has NOT surpassed any of them.** With
speculation OFF — the only like-for-like decode comparison — dmlx is 13.9
headline vs mlx-lm 15.4 and omlx 15.1, i.e. **10% BEHIND both**; the 29.3
above comes entirely from speculation. The "1.84x" below is therefore not a
capability claim: it pits speculative dmlx against engines that cannot
speculate on THIS checkpoint (omlx's native MTP needs `mtp.*` in the main
checkpoint, which the community 4-bit export stripped; mlx-lm has no MTP for
this arch). The one true apples-to-apples comparison is dmlx vs mlx-vlm —
same drafter, same speculative semantics — and that is a TIE. **TTFT / prefill now measured directly** (§15 of the plan; the earlier TTFT
figure was DERIVED from an 8-token request and covered only ~20-token
prompts). `max_tokens=1` wall gives TTFT; differencing two PROMPT lengths at
`max_tokens=1` gives prefill throughput with the single decode step and all
fixed costs cancelled. Note raw `ttft@L` is NOT comparable across engines —
the same text tokenizes to 520/524/565 tokens — so compare slope (throughput)
and intercept (fixed overhead):

| engine | prefill tok/s | fixed overhead | short TTFT | ttft@2k (normalized) |
|---|---|---|---|---|
| dmlx | 117.4 → **123.7-129.6** (2026-11-05) | **-0.036 s** | **0.277 s** | 17.41 → ~16.3-17.3 s |
| mlx-vlm 0.7.8 | 133.1 | 0.224 s | 0.376 s | 15.61 s |
| omlx 0.7.1 | **134.5 → 137.5-139.4** (0.7.3) | 0.354 s | 0.762 s | **15.58-15.91 s** |

2026-11-05 (commits `5e8ef27`, `3356161`, `8ad3fd3`): the prefill gap was
-11.6% and is now ~-8.5% (median of medians; same-code spread is ±4%). The
biggest single piece was the GDN causal conv silently running its eager
fallback in every serving prefill (qmm returns bf16, the fused kernel only
accepted f32) — ~0.9 s at L=1790. Also landed: runtime-L conv kernel (one
compile per process, not per prompt length), a fused prefill out-gate
kernel, and v8-tile routing in `QuantLinear.apply`. Ruled out by
measurement: GEMM-floor optimism (cold-weight qmm streams at the same
6.4-6.7 TF/s), omlx's W4A8 backend (NAX/M5-only), omlx fused GDN prework
(Qwen3.5 prefill keeps the stock path), the prefill sync cadence, and — via
a synthetic one-layer bench (`b6480e2`) — any hidden structural overhead:
the serving per-layer cost equals the op-level sum. The "~15% over the v8
floor" reading in between was thermal drift. Priced and deliberately
deferred: the out_proj gate is f32 (conv emits f32), which bars the v8 tile
— ~240 ms at L=1901 — but rounding it bf16 is a dtype-policy change across
every tail path (numpy fixtures key on f32), not a local patch.

dmlx has by far the lowest fixed overhead (2.75x better than omlx) but the
lowest prefill throughput (-13%), so it wins TTFT only below ~258 tokens
(vs mlx-vlm) / ~360 tokens (vs omlx) and loses at agent-sized prompts.
Fixed en route: prefill applied lm_head to all L positions and discarded
every row but the last (778 ms wasted at L=2048) — prefill 109.6 -> 117.4
tok/s. Full scorecard and what is still missing:
`docs/analysis/beat-omlx-mlxvlm-plan.md` §14-§15.

So dmlx is at PARITY with mlx-vlm and 1.84x both non-speculative engines.
**Parity, not a win**: the rank flips between runs (28.9 vs 29.0, then 29.3 vs
28.8) and the 0.7% mean gap is smaller than dmlx's own 0.40 run-to-run spread.
Wins split by content: mlx-vlm +17% on code, dmlx +24% on prose, tied on math
— consistent with mlx-vlm using a fixed deeper draft while dmlx adapts depth
online. omlx is a decode/prefill reference only: its native `mtp_enabled` is
inactive on this checkpoint because the community 4-bit export stripped the
`mtp.*` weights that omlx expects in the MAIN checkpoint. Harness validation:
mlx-lm's 15.4-16.6 and omlx's 15.2 here reproduce the 15.41-15.6 / 15.42
recorded independently below.

Two harness traps worth remembering: the measurement MUST be non-streaming
(dmlx's `processMtpRequest` is non-streaming only, so a streaming harness
measures dmlx *without* speculation — 14.8 vs 27.9 tok/s), and mlx-lm's
server resolves the request's `model` field against HuggingFace, so a
placeholder id 404s every request. Details, environment repair, and the
remaining code-prompt gap: `docs/analysis/beat-omlx-mlxvlm-plan.md` §13.

**2026-10-24 correction: verify is GPU-bound, not build-bound.** The
`DMLX_MTP_DEBUG` lap timers attribute the blocking part of
`eval_mod.asyncEval` to whichever lap contains the call, and
`Qwen38GDN.prefillVerify` called it once per GDN layer (48×) to materialize
the retained states. That is why "build" appeared to be ~80 ms concentrated
in `gdn=`. Experiment (parked in `git stash` as the one-batched-asyncEval
variant): hoisting all 48 submissions into a single `asyncEval` after the
layer loop in `forwardVerifyImpl` moved the cost rather than removing it —

| variant | gdn | attn | other | eval | build+eval |
|---|---|---|---|---|---|
| per-layer asyncEval (shipped) | 80.0 | 0.2 | 0.3 | 22.4 | 102.8 |
| one batched asyncEval | 2.2 | 0.3 | 88.9 | 16.3 | 107.7 |

True CPU graph-build for a whole N=3 verify is **~2.8 ms**; the compiled
MLP/attn closures already cover the stack. Clean A/B at N=3 without the
debug env (benchmark long-decode diagnostic): 28.76 tok/s shipped vs 28.57
tok/s batched — neutral, so the variant was NOT merged.

Consistency check on the ~100 ms: an MTP-off decode step (full 27B 4-bit
forward at L=1) is 72.5 ms (13.8 tok/s), i.e. roughly the time to stream
~15 GB of weights once. An L=4 verify measures 103.7 ms, so the marginal
cost of the 3 extra verify positions is ~31 ms (~10 ms/position) of GDN
recurrence GPU work — weight reads are already amortized across positions.

**2026-10-24 update 3: the verify curve is MLX's qmv, and depth is now
chosen online.**

Measured per-round phase costs across depth (code prompt, temp 0, no debug
env; `draft` is perfectly linear at ~4.5 ms/position, which validates the
instrumentation):

| N | L=N+1 | draft ms | verify ms | acceptance | 128-tok wall |
|---|---|---|---|---|---|
| 1 | 2 | 4.9 | 77.0 | 85.5% | 6.00 s |
| 2 | 3 | 9.2 | 84.6 | 77.0% | 5.02 s |
| 3 | 4 | 13.7 | 102.7 | 63.6% | 5.45 s |
| 4 | 5 | 18.1 | 126.5 | 57.1% | 5.96 s |

Verify's marginal cost per position ACCELERATES (+7.6 / +18.1 / +23.8 ms),
which a weight-bandwidth-bound forward cannot do. `src/bench_verify_m.zig`
(scratch, `zig build run-bench-verify-m`) isolates the cause: it is entirely
MLX's 4-bit `quantizedMatmul` as a function of row count M. Summed over one
64-layer forward at the real shapes:

| M | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 14 | 18 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qmm ms | 59.4 | 62.0 | 68.5 | 84.6 | 105.8 | 136.0 | 169.3 | 213.4 | 254.4 | 257.2 | 259.0 | 259.2 |

The qmm marginals (+6.5 / +16.2 / +21.2 at M=3/4/5) match the measured verify
marginals (+7.6 / +18.1 / +23.8) almost exactly — GDN recurrence, `s_all`,
and attention are all noise by comparison. Mechanism, from
`mlx/backend/metal/quantized.cpp` `QuantizedMatmul::eval_gpu`: M below
`get_qmv_batch_limit(K, N)` goes to the batched `qmv` kernel, at or above it
to the split-K GEMM. For K=5120 (> 4096) the limit is 6..12 by arch gen, so
verify always rides `qmv`. **Padding M up to reach the GEMM path does not
help**: the GEMM path only engages at M>=14 for these shapes and plateaus at
~257 ms, ~3x worse in absolute terms than `qmv` at M=4. No *stock* MLX kernel
is cheaper for verify-sized batches.

**RETRACTED (same day): this paragraph originally concluded "~21 ms/position
is intrinsic". That is wrong — it only holds for stock MLX.** omlx ships
custom verify-shape Metal kernels (`omlx/patches/qwen35_verify_qmm.py`) whose
docstring states the same diagnosis we measured ("Stock MLX qmm is tuned for
M=1 and large-M; at M=3..6 it pays a steep per-row penalty") and then fixes
it with four morphologies: split-K (default), msg (N >= 100k, lm_head),
mma (7..32 rows, dequantizes a 16-column weight tile into threadgroup memory
once and multiplies it against every row via simdgroup matrices — a batch of
rows costs ONE pass over the weights), and sg8 (4..8 rows, exact `128 + q`
simdgroup operands in registers, plus a fused gate/up/SiLU launch). Reported:
`lm_head 2.6-3.3x at M=3-4`. They also fuse residual-add with the next
RMSNorm bit-exactly and submit the partial graph every few layers.

Crucially, omlx must gate this to `N >= 16384` because "each
`mx.fast.metal_kernel` invocation pays more Python/dispatch overhead than the
built-in fast path" across ~330 projections per verify. **That is a Python
tax, not a Metal one** — `qwen38_gdn.zig` already calls the mlx-c
metal-kernel C API directly, so dmlx can route every projection. See
`docs/analysis/beat-omlx-mlxvlm-plan.md` §0.5 for the port plan, the
projected round costs, and the licensing/attribution requirements (MTPLX /
dflash-mlx / Splash, all Apache-2.0).

Two knock-on effects: the optimal depth shifts deeper once the per-row cost
curve flattens, and the tree-draft rejection in lever 7 below must be
re-measured because it was derived from the convex qmv curve.

Consequence: the optimal depth is a per-content tradeoff between a fixed,
known, convex cost curve and a content-dependent acceptance curve. Round
economics from the table above (tokens/round = 1 + acceptance x N):

| N | round ms | tok/round | ms/token | model tok/s | measured tok/s |
|---|---|---|---|---|---|
| 1 | 81.9 | 1.85 | 44.2 | 22.6 | 21.3 |
| 2 | 93.8 | 2.54 | 36.9 | 27.1 | 25.5 |
| 3 | 116.4 | 2.91 | 40.0 | 25.0 | 23.5 |
| 4 | 144.6 | 3.28 | 44.0 | 22.7 | 21.5 |

So N=2 wins on a code prompt while N=3 wins on `"Count from 1 to 50."` —
**and the benchmark's long-decode diagnostic uses exactly that counting
prompt**, so the committed "N=3 is the sweet spot" was overfitted to an
unusually predictable prompt. Do not tune depth on that prompt alone.

Fix: `EngineLoop.MtpDepthController` picks the depth per round (see its doc
comment for the estimator design and for the EMA-of-realized-ms/token
estimator that was tried first and FAILED — tokens/round is a high-variance
integer, so per-arm ratio estimates collapse the controller onto depth 1).
The working estimator separates the two factors and pools acceptance
evidence across depths: `cost(n)` as an EMA of round wall time (near
deterministic, +-1 ms; a depth switch was measured to cost nothing, so there
is no switching penalty to amortize), and conditional per-depth acceptance
`p_i` observed by every round that reached depth i, giving analytic
`tokens(n) = 1 + sum_i prod_{j<=i} p_j` for every n including unrun ones.

Final interleaved A/B (3 reps each alternating to cancel thermal drift;
reps were within +-0.01 s):

| prompt | fixed N=3 | adaptive (bound 4) | delta | tok/s |
|---|---|---|---|---|
| code | 5.64 s | 5.24 s | **-7.1%** | 22.7 -> 24.4 |
| count | 4.40 s | 4.48 s | +1.7% | 29.1 -> 28.6 |
| prose | 6.21 s | 5.61 s | **-9.6%** | 20.6 -> 22.8 |

The +1.7% on the counting prompt is the price of the probe rounds; realistic
prompts gain 7-10%. Unit tests 468/469 (1 skipped); benchmark Paris ok,
E2E 7/7, peak RSS 15.0 GiB, long-decode diagnostic 27.7 tok/s (vs 28.8
fixed-N=3 — same counting-prompt effect).

The controller lives on `EngineLoop`, not on the request, so the cost
estimates survive across requests and only acceptance resets
(`resetForRequest`). Confirmed in the benchmark log: later requests show no
calibration rounds at all, just the chosen depth plus the periodic probe
(`MTP depth N=2:11r/34.7ms/tok N=4:1r/40.2ms/tok`). This matters for short
requests, where spending 4 of ~12 rounds calibrating was a third of the
request.

Remaining levers, re-ordered by all of the above:
1. **Bytes per token.** Decode qmm runs at 258 GB/s = ~97% of the DRAM
   roofline, so no kernel work can beat mlx-lm/omlx — the only structural
   win is reading fewer bytes. `src/bench_bits.zig` (scratch,
   `zig build run-bench-bits`) measured the payoff curve at the real decode
   shapes (M=1): 3b/gs128 45.5 ms / 11.2 GB/token vs 4b/gs64 61.9 ms /
   16.0 GB (8b is 1.98x, i.e. time is linear in bytes). The cost model built
   from it predicts 13.3 tok/s for today's config against 14.0 measured, so
   it is trustworthy: 3b/gs128 projects to ~17.1 tok/s decode, clearing
   mlx-lm's 15.6 and omlx's 15.42. Prerequisite already fixed:
   `mlx-zig/src/quantize.zig` restricted affine bits to {4, 8} while MLX
   supports {2,3,4,5,6,8} x gs {32,64,128} (all instantiated in
   `quantized.metal`); widened to match MLX, needs an mlx-zig v0.0.4 release
   since the vendored `zig-pkg/` copy is untracked and regenerable.
2. ~~**Acceptance.**~~ **Dead end — acceptance is NOT the gap.** mlx-vlm's
   qwen3_5_mtp drafter config sets `block_size: 3`, i.e. its default depth is
   2 drafts — exactly what dmlx's controller picks on code. Same drafter
   checkpoint plus same depth means the same acceptance curve (measured
   p1=0.895, p2=0.735, 2.553 tokens/round), so the code-prompt gap (32.5 vs
   27.8 tok/s) is entirely per-round machinery: dmlx's round is 91.8 ms with
   60.9 ms of qmm, mlx-vlm's is 78.5 ms with 67.3 ms of qmm — i.e. dmlx's qmm
   is FASTER (verify kernels) but it carries **19.7 ms/round more non-qmm
   overhead** (draft 9.0, of which ~3.0 ms/step is the drafter's full-vocab
   lm_head; verify non-qmm ~17.0; accept+commit ~0.5). Halving that reaches
   31.1 tok/s, removing it 35.4. Corollary at forced depth 4, dmlx is 25.2 vs
   mlx-vlm 11.4 — **2.2x faster**, so the verify kernels do work; mlx-vlm wins
   on code only by operating shallow where its fixed cost is lower. The
   drafter-training route (MTP-D / FastMTP, days of work for ~+7.5%
   acceptance) is therefore dropped in favour of the 19.7 ms, which is all in
   dmlx's own code. Details: plan doc §21.
3. Drafter-step compile (~4 ms of the 13.9 ms draft phase) — ~3% of a round.
4. `s_all` write elision (~2.6 ms GPU/round, needs failable commit) — ~2%.
5. ~~Compiled verify closures~~ — **dead**, only ~2.8 ms of build exists.
6. ~~Padding M into MLX's GEMM path~~ — **dead**, measured 3x worse.
7. ~~Tree / multi-branch drafts~~ — **dead**. An earlier version of this
   section called a branching verify attractive because "extra rows cost
   ~21 ms while a round costs ~95 ms"; that omitted the break-even
   threshold. Adding a row pays only if expected tokens rise by
   `tokens x c/cost` = 2.5 x 21/95 = 0.55; a second branch at depth 1 covers
   ~8% more probability mass x ~2 continuation tokens = ~0.16. Off by 3.4x,
   and the qmm curve is convex (M=5->6 is +30 ms, 6->8 is +33 ms), so wide
   trees lose harder.

Full plan to overtake both engines, with the measured cost model, the
excluded options and their evidence, and milestone gates:
`docs/analysis/beat-omlx-mlxvlm-plan.md`. Note its P0: the existing
cross-engine numbers are NOT on a common basis (mlx-vlm's are its own
generation tok/s, dmlx's are effective tok/s including prefill and
thinking), and `mlx_vlm` / `mlx_lm` / `omlx` are not currently installed, so
"beat them" is unfalsifiable until a shared harness exists.

**Correctness / losslessness (honest version):**
- MTP-on is fully deterministic at temperature 0 (after fixing the
  `req.sampler` bug below).
- 2/3 fixed prompts bitwise identical to MTP-off; the third diverges at one
  bf16 near-tie flip. Root cause measured: batched-verify vs decode-step
  logits drift up to 0.0625 (bf16 rounding) — argmax flips only when top-2
  gap < ~0.06. Strict bitwise equality is infeasible at bf16 (same for
  omlx/vLLM). Instead verified: self-consistency probe — every emitted token
  equals the model's own argmax in a fresh single batched re-prefill (9/9),
  i.e. MTP emits exactly the target model's greedy path under batched
  scoring.
- Benchmark with `--speculative-mtp 2`: Paris ✓, E2E 7/7.

**Memory (hardened before measurement):**
- All MTP round exits free the verify box + retained per-step GDN states
  (single `defer freeVerify`; previously error/max_tokens paths leaked
  ~150 MB × positions × 48 layers per round). h_cur/hidden_next ownership
  audited; stale drafter round state cleared in freeVerify.
- Per-round transient is bounded by design: (N+1) × ~150 MB × 48 GDN layers
  retained only within one round. Peak RSS (0.5 s polling during
  2×128-token requests): off 11.56 GB vs N=2 11.48 GB — no delta.
- Drafter loads once per adapter (idempotent enable), freed at adapter deinit.

**Bugs found and fixed along the way:**
- `req.sampler` was never initialized from the request in the serial engine
  path (only `prefillBatch` does) — `SamplerConfig` defaults to
  temperature **1.0**, so temperature=0 requests still sampled stochastically
  in the MTP loop. Fixed inside `processMtpRequest` (init from gen_config).
  **Known issue, unfixed**: the pre-existing ngram speculative path
  (`processSpeculativeRequest` fallback `generateStep` calls) uses the same
  uninitialized `req.sampler` and has the same latent bug.
- Emission overshoot past max_tokens (capped).
- mlx-lm has no native MTP for this arch (it strips the weights at load);
  omlx monkey-patches. dmlx's is a native implementation.

## Measured performance (M4 Pro, 48 GB)

**Prefill scaling (2026-10-22, warm best-of-3, interleaved same-session;
dmlx = Task 1 + Task 2 + sync-cadence fix):**

| L | dmlx tok/s | mlx-lm tok/s | omlx (custom kernels) tok/s |
|---|---|---|---|
| 512 | 112.6 | 117.5 | 123.7 |
| 1024 | 117.5 | 124.6 | 127.2 |
| 2048 | 117.2 | 124.8 | 128.2 |
| 4096 | 114.8 | 124.1 | 116.8 |

omlx measured 2026-10-22 via `omlx serve` + /v1/chat/completions
(prompt_tokens / prompt_eval_duration, fresh random-word prompts each
attempt — prefix cache confirmed defeated via cached_tokens=0; actual prompt
sizes undershot the target by up to ~8% at 2k/4k, harmless given flat
scaling). omlx's L=4096 attempts degraded across reps (116.8 → 93 → 73,
thermal/memory pressure), so its 4k number is a best-case outlier of a
declining series; dmlx was stable at 113-117 there. Interleaving note: dmlx
numbers above are from a solo run; when measured with the omlx server
co-resident (15 GB), dmlx lost ~10% at L=1024 to memory pressure.

**Speculative decode comparison (2026-10-23, temp 0, N=2 drafts both sides):**

| Engine | code tok/s | prose tok/s | math tok/s | acceptance |
|---|---|---|---|---|
| dmlx `--speculative-mtp 2` | 22.6 | 20.9 | 21.9 | 83–85% |
| mlx-vlm 0.7.8 `--draft-kind mtp` | 31.1 | 26.1 | 31.0 | 61–98% (avg draft 2) |

(mlx-vlm numbers are its own generation tok/s; dmlx numbers are effective
tok/s over 128-token requests incl. prefill + thinking — dmlx decode-only
diagnostic is 24.05. omlx's native `mtp_enabled` does NOT work with the
local 4-bit checkpoint: it was stripped of `mtp.*` weights, and omlx's
native MTP needs them in the main checkpoint ("Lightning MTP is inactive …
checkpoint has no MTP weights"); the mlx-vlm row uses the same community
drafter we use. Notable: acceptance varies by content on both sides
(mlx-vlm: 98% code / 61% prose / 88% math; dmlx: flat ~85% everywhere) —
yet mlx-vlm is faster even where OUR acceptance is higher (prose), so its
edge is pipeline efficiency (BatchGenerator verify loop, faster decode
baseline) more than acceptance. Verdict: dmlx is BELOW mlx-vlm speculative
today (~1.3–1.4× gap), roughly at parity nowhere but within ~20% on math.)

**Decode, same session (2026-10-22):**

| Engine | tok/s |
|---|---|
| dmlx | 14.0 |
| mlx-lm | 15.41 |
| omlx (custom kernels) | 15.42 |

Baseline before this work was 32.6 tok/s at L=512 (per-token GDN loop) and
flat ~32 at any L, so the improvement is ~3.5× across the range. NOTE: the
earlier "mlx-lm warm ~95" reference was measured at L=61 where fixed
overheads dominate; at matched lengths mlx-lm is ~123-124 tok/s, so dmlx is
within 4-7% at prefill (not ahead). The residual gap is 4-bit qmm compute
throughput at long-L shapes — prefill at long L is compute-bound (MLP ≈ 55%
of barrier-inflated section time at L=4096; SDPA measured in isolation:
40 ms/call at L=4096 = <2% of wall, so the omlx fa256 port is NOT
warranted). Decode: omlx ≈ mlx-lm ≈ 15.4 vs dmlx 14.0 — the ~9% delta is
the known residual qmm-wall/dispatch gap (decode SDPA kernels measured
wall-neutral at every context length), not attention.

- Task 1: one batched qmm per projection over `[1,L,*]`, whole-sequence
  causal conv (`convAccumSeq`), vectorized gates/out-gate; recurrence stayed
  a per-step eager loop (`deltaRulePrefillEager`, state synced every 16
  steps — never eval the stacked per-step ys: live Metal shared events are
  released only on array free and L×48 of them exhaust the pool).
- Task 2: the recurrence is one Metal kernel per GDN layer
  (`deltaRulePrefillFused`, port of mlx-lm `gated_delta.py`: grid
  (32, Dv, Hv), threadgroup (32,4,1), state in registers, serial for-t loop,
  `simd_sum` over Dk). Eligible when D%32==0 + f32; toy/small dims fall back
  to the eager loop. `prefill` dispatches via `deltaRulePrefill`.
- Sync cadence (2026-10-22): `prefill(..., sync)` — the serving loop syncs
  every 8th GDN layer + the last layer instead of every layer. Per-layer
  `out.eval()` was added for a memory blow-up that actually came from a
  slice-handle leak (fixed separately); removing the 48 per-prefill drains
  bought ~4-8% (L=4096: 107 → 115 tok/s). Peak MLX memory at L=4096 ≈ 35 GB
  regardless of cadence (dominated by the [1,L,248320] logits + qmm
  transients, not layer intermediates).
- Numerics gates hold: prefill-vs-per-token unit test (L=3/64, 1e-5),
  kernel-vs-eager recurrence test (HV=48/D=128, L=37/64/128, 1e-5), oracle
  cos ≥ 0.9999 all segments, benchmark Paris + 7/7 E2E.
- Gotcha fixed en route: inline `try ops.slice(...)` temporaries passed to
  `ops.reshape` leak their handle; each leaked slice pinned its 12.6 MB
  parent buffer (+2.2 GB per prefill iteration).

**Decode, long-diagnostic (2026-10-21, after round 2):**

| Engine | ms/token | tok/s |
|---|---|---|
| dmlx before optimization | 157 | 6.72 |
| dmlx after round 1 (phases 1–5b) | 78 | 12.8 |
| **dmlx now (fully fused GDN tail, 9025567 + bdb417e + 6c93624)** | **~69** | **~14.4** |
| mlx-lm 0.31.3 + mlx 0.32.3 (parity target) | 64 | 15.6 |

Round 4/5 (final, kernel-level):
- GPU kernel timeline (micro-bench, single-command-buffer timing): qmm is at
  **97% of the 52.8 ms DRAM roofline** (14.4 GB packed weights/token) — not
  the target. MLP qmm alone = 37.6 ms.
- **v3 conv+tail kernel** (bdb417e): the depthwise causal conv folded into
  the gdn_tail kernel (threadgroup-per-head; q/k conv via threadgroup-shared
  stage, v in registers; new conv state written in-kernel). GDN layer is now
  4 qmm + 1 kernel + out_proj qmm. Plus **fused add-rmsnorm** kernel for all
  128 ln/residual sites. A/B (200-token): 70.9 → 69.2 ms/token.
- **gate+up packed concat + silu_mul kernel** (6c93624): 128 fewer kernel
  launches/token; perf-neutral on wall (69.45 vs 69.25) — dispatch overhead
  is fully hidden behind GPU busy; kept for CPU-submit headroom.
- Stopping point rationale: wall ≈ GPU busy ≈ 69 ms; the residual gap to
  mlx-lm (64 ms) is inside qmm wall + tail-kernel state traffic; further
  gains need sub-roofline tricks (e.g. bf16 ssm state — numerics risk) or
  MLX qmm kernel work itself. Declared done at ~93% parity.
| omlx (no custom kernels) | — | 13.4 |
| flash-moe | n/a (MoE-only) | |

Round-1 phases: single eval barrier/token (5940174), embedding dequant-once
(2f89b63), slab KV cache + native GQA SDPA (f748a02), GDN op-count cuts
(88c6def), persistent layer modules (43abe0d, perf-neutral), mx.compile of
GDN step + SwiGLU core (863dee6) + attention pre-cache segment (fe04c3e).

Round-2 findings (measurement-driven):
- Stage 0 attribution: closure applies are only ~2.4 ms/token; the 63 ms
  "CPU" inside asyncEval is **GPU back-pressure** — MLX's scheduler blocks
  after 10 in-flight command buffers (`wait_for_one`), so wall ≈ GPU-bound
  at ~176 GB/s effective (roofline 273 GB/s). Eval-structure A/Bs and
  mlx 0.31→0.32.4 upgrade: no effect.
- DeepInfer (../DeepInfer) investigated: CUDA SM100/Ascend-only, no GDN, no
  int4 GEMV — nothing borrowable.
- **Fully fused GDN tail Metal kernel** (9025567): post-conv qkv + raw gate
  projections + f32 state → out_proj input + new state, ONE kernel per GDN
  layer (rmsNorm q/k with pre-folded scales, softplus/exp/sigmoid gates,
  delta rule, out-gate silu + gated rmsNorm, exact dtype round-trips).
  Interleaved A/B: 83.4 → 70.8 ms/token (Δ12.6 ms). NOTE: round-2's v1
  delta-rule kernel (9892ce7) was dtype-gated OFF in the real path (beta is
  bf16 there) — v2 is the first fusion that actually runs; v1 remains as the
  fallback inside the eager tail.
- Remaining ~5 ms gap to mlx-lm: wall ≈ GPU busy ≈ 69 ms; qmm is at 97% of
  the DRAM roofline. Further gains need sub-roofline tricks (bf16 ssm state —
  numerics risk vs the oracle gate; GDN state r/w is ~6.3 MB/layer) or MLX
  qmm kernel improvements upstream. Diminishing returns reached.
- **Decode SDPA port (9c9c166 + follow-up commit)**: omlx's
  `omlx_sdpa_decode` (mlx PR #4294) ported as the decode-path SDPA in
  `qwen38_attn.postCache`: 1-pass kernel (one 1024-thread group per q-head,
  KV striped over 32 simdgroups in 4-key tiles, fp32 online softmax,
  vectorized bf16 loads) plus the 2-pass split-KV variant for kv_len ≥ 1024
  (pass 1: grid (HKV,1,blocks) × (32,gqa,1) threads, ~256-key chunks, fp32
  partials + per-block max/sum; pass 2: LSE merge per q-head; block count is
  a runtime scalar so no per-length recompile). Gated to qL=1/bf16/D%32==0/
  contiguous slabs, stock SDPA fallback otherwise; `DMLX_NO_SDPA_DECODE=1`
  disables. Measured: barrier-isolated stock SDPA ≈ 2.7 ms/token at kv~300,
  but interleaved A/B shows **no wall gain** — ~71.4 vs ~71.3 ms/token at
  kv~300 and ~69.2 vs ~68.9 at kv~4100 (±4 ms run variance). The decode step
  is bound by the 14 GB weight read; SDPA traffic (≤25 MB/token even at 4k
  context) is irrelevant. Kept for correctness-validated parity with omlx
  and as the vehicle for any future long-context work, but it does NOT move
  decode. (Two-pass verified vs stock SDPA at kv_len 1025/2048/4097, 5e-3.)

Environment notes:
- mlx-c 0.7.0 (mlx 0.32.4) via homebrew. mlx_z dependency is upstream
  zouyee/mlx-zig **v0.0.3** (URL dep in build.zig.zon) — the 0.7.0 compat
  patches (SDPA force_fused, cumsum/cumprod axis API, metal-kernel new
  signature, vector add_value→append_value) and safetensors FP8 dtypes were
  upstreamed and released there. Note: qwen38_gdn.zig's fused kernel calls
  the mlx-c metal-kernel C API directly (written before the binding was
  fixed); migrating it to the v0.0.3 `custom_kernel.CustomMetalKernel`
  binding is a cleanup option.
- `zig build test` silently used a stale binary for a while (2>/dev/null
  hid compile failures after the mlx-c upgrade); always verify by running
  the newest test binary directly and checking the count.

Benchmark: `SKIP_PURGE=1 SKIP_BENCHMARK_BUILD=1 bash scripts/run_benchmark_qwen38.sh`
(Paris + 7-prompt E2E + median/decode tok/s). Profiler harness:
`zig build run-qwen38-profile -Doptimize=ReleaseFast -- --mode both --decode 50`
(src/test_qwen38_profile.zig; buildsplit shows CPU-build vs GPU-wait;
`DMLX_PROF_APPLY=1` adds apply/eval breakdown).

- CLI: model load + 32 tokens in ~15 s total.
- Prefill is vectorized + single-kernel recurrence + 8-layer sync cadence
  (see table above): ~113-117 tok/s warm from L=512 to 4096.

## Fixes made during acceptance (Task 7)

- **Sampler O(n²) fix (`src/sampling.zig`)**: `topKSampler` /
  `topKTopPSampler` full-sorted the entire vocab with insertion sort — fine at
  32k vocab, ~minutes/token at Qwen3.8's 248,320 vocab. Now a stable O(n·k)
  top-k selection (`selectTopK`); `topPSampler` uses stable `std.sort.block`.
  Semantics preserved (stable ordering, ties keep lower token id).
- **finish_reason threaded to the wire** (commit after acceptance): the engine
  always computed the real verdict but `openai.zig` / `streaming.zig` /
  `anthropic.zig` hardcoded `"stop"` / `"end_turn"`. Now threaded end-to-end:
  `StreamCallbackCtx` got `stop_tokens` (EOS → `.stop`, cap → `.length`), and
  the non-streaming/speculative/guided/DSV4 engine paths use
  `finishReasonForTokens` in `engine_loop.zig`. Anthropic maps
  `.stop`→`end_turn`, `.length`→`max_tokens`. Verified live on Qwen3.8:
  EOS → `stop`, max_tokens=8 → `length` (streaming final chunk too),
  Anthropic → `end_turn` / `max_tokens`.

## Known gaps / concerns

- glm53-inherited loader error-path leaks (minor, only on failure paths).
- CLI `--temperature 0.8` is the global default *and* a sentinel: qwen38 chat
  maps "left at default" to the recommended temp 1.0 / top_k 20 / top_p 0.95,
  so an explicit `--temperature 0.8` cannot be distinguished from the default.
- `zig build test` reports a failed step due to the Zig 0.16 `--listen=-`
  runner quirk; real signal is the test binary tail line
  (`454 passed; 1 skipped; 0 failed`).
- Sampled-MTP accept is at its structural floor: the 2026-11-25 verify
  fast-path spike (`artifacts/verify_fastpath_20261125/DECISION.md`) measured
  new-path accept within ~0.1 ms of floor. The "70 ms GDN host build" cited
  there was a measurement artifact (submission backpressure); verify is
  GPU-bound at ~85 ms/round, ~76 ms of it 4-bit qmm. The qmm bandwidth spike
  (same day, `docs/superpowers/specs/2026-11-25-mtp-verify-qmm-streaming-design.md`)
  confirmed ~175 GB/s as the structural ceiling: five kernel/access
  structures converge below ~185 against a 262 GB/s pure-sequential read.
  Decode gains now require fewer bytes per round (smaller verify batch /
  fewer rounds), not faster streaming.

## Regression status

- Full unit suite: 454 passed, 1 skipped, 0 failed (440 at Task 7; +2
  vision-rejection tests, +1 extended GDN prefill equivalence, +1 fused
  prefill recurrence kernel test).
- GLM-5.3 smoke (checkpoint present at
  `~/models/GLM-5.3-Flash-MLX-mixed-4_8bit-dmlx`): served on :8081, one
  non-streaming request → coherent text, `finish_reason: stop`, server alive.
  Note: `dmlx chat` CLI dispatch fails for GLM (`detectModelType` reads the
  first `model_type` key, which is the nested `glm5_next_text`); the server
  path detects by substring and works. Pre-existing.

## MTP round-cost ablation (2026-10-28) — plan doc §22

Priced the per-round overhead by **消除法**: one env switch per candidate, fixed
depth (`DMLX_MTP_FIXED_N=2`, verify M=3), median of `MTP round: ... ms=`.
Tools: `scripts/ab_verify_round.sh`, `scripts/verify_prof_once.sh`.

| removed | switch | round delta |
|---|---|---|
| verify per-position conv-state copies (~290 dispatches/round) | `DMLX_NO_VERIFY_LAZY_CONV=1` (reverse) | −0.3…−0.9 ms (noise) |
| `s_all` L-way state writes (288 MB/round) | `DMLX_VERIFY_NO_SALL=1` (wrong numerics) | −1.3 ms (−1.4%) |
| drafter full-vocab lm_head (636 MB × 2 steps) | `DMLX_MTP_NO_LM_HEAD=1` (wrong numerics) | −7.0 ms (−7.8%) |

Three hypotheses killed:
- **Not dispatch-bound.** Cutting ~290 small dispatches — an order of magnitude
  more than the conv fusion that gave −0.4% — still reads as noise. op-count is
  a dead end.
- **`s_all` has no headroom.** 1.3 ms for 288 MB ≈ 220 GB/s on a 273 GB/s part.
  (The earlier 2.6 ms estimate assumed 380 GB/s, which this machine does not have.)
- **drafter lm_head is at roofline, so FastMTP vocab compression is off the table
  for good.** 3.5 ms/step vs a 2.33 ms floor (636 MB / 273 GB/s) = 75% of peak;
  `bench_verify_kernel` shows stock at 3.22 ms (M=2) and our own sg8 flat at
  3.75-3.95 ms, i.e. we cannot beat stock at M=1 either.

Corrected round budget (N=2, ~90 ms): target verify qmm ~63.7 + drafter 10.2
(of which lm_head 7.0 is itself qmm) + verify non-qmm **~16** + accept/commit 0.4.
§21.2's "non-qmm 30.9 ms" counted the drafter's qmm as non-qmm.

Only remaining candidate for the ~16 ms: the **GDN recurrence kernel**
(`prefill_rec_retain_kernel_body`). Barriered share 9.8% → ~8 ms/round real
vs a 2.1 ms memory floor, and the write side is already proven at bandwidth.
Suspect the kernel shape: 4 state floats per thread, two 32-lane `simd_sum`
per step against ~16 FLOP of useful work. Fixing it is a real kernel rewrite
(wider per-thread state, narrower reduction) worth at most ~6 ms (6.7%).

Landed (performance-neutral, kept for simplicity/instrumentation):
`PrefillVerifyResult.conv_window` + `convStateAt` (conv state sliced at commit,
mirroring the `s_all` path), `Qwen38Mtp.forwardBodyIds` (lm_head split out of
`forwardIds`), and the two diagnostic switches above.

Verification: unit suite 472/473 (1 skip, unchanged); `--speculative-mtp 4`
decode 30.05 / 29.66 tok/s (recorded range 29.3-31.3 — neutral); Paris ✓;
E2E 7/7; peak RSS 15.0 GiB. `run_kernel_tests.sh` fails one DSV4 *performance*
threshold (`down target-shape M=4`, 0.730 vs 0.706 ms, wants ≥5%) — pre-existing
and unrelated.

### Correction (same day): the GDN recurrence costs 0 ms — plan doc §23

The "~6 ms kernel-rewrite headroom" claimed above is **wrong**. Two errors:

1. **No arithmetic check before proposing it.** ~36 instructions per thread-step
   × 196608 threads × 3 steps = 21 M thread-instructions per layer ≈ 5.6 µs on a
   3.8 T/s GPU → **0.27 ms for all 48 layers**. The reduction/compute ratio is
   indeed lopsided, but both sides are irrelevant in magnitude. Ratio describes
   structure, not size.
2. **The 8 ms baseline came from the barriered share**, which §22.6 had just
   declared unusable as an absolute number.

Decisive measurement (`DMLX_VERIFY_NO_RECUR=1`, zero-cost stand-in for the whole
recurrence — 48 launches, 600 MB of state traffic and all ALU removed):
**−0.7 ms, i.e. noise.** The recurrence fully overlaps the qmm work and is not on
the critical path. The 9.8% barriered share was a measurement artifact.

New lesson, stronger than §21.3: barrier-per-section does not merely inflate
absolute times by 37% — **it manufactures hotspots that do not exist**. Its
relative shares must not be used to pick optimization targets.

With all four candidates now priced (dispatches ~0.7 ms / `s_all` 1.3 ms /
drafter lm_head 7.0 ms / recurrence 0 ms) and none recoverable, the residual
re-estimates to **~9 ms** against a full-stock qmm baseline (69.6 + 10.2 + 0.4 =
80.2 vs ~89 measured), spread across prefill-front conv/gates/norms, embedding,
sampling and CPU graph build — no single item worth attacking.

**Honest scorecard: ~89 ms/round vs mlx-vlm's 78.5 at matched depth, and the
11 ms gap resists attribution after four rounds of ablation.** This closes the
"cut our own overhead" direction opened in §21.4. What remains are the two
routes the user already rejected (quantization / vocab compression).

### Found it: the decode GDN fused conv+tail kernel — plan doc §24/§25

§23 closed the "cut our own overhead" direction too early. All four things priced
there were **verify-only** code (per-position conv states, `s_all`, the
recurrence); the largest item lives in the **decode** layer both paths share and
had never been priced on its own.

**The overhead is a per-forward constant, not verify-specific.** `bench_verify_m`
already printed both halves: plain decode (M=1, MTP off) = 72.5 ms wall vs
58.72 ms of qmm → **13.8 ms non-qmm**; verify (M=3) = 84.6 vs 67.90 →
**16.7 ms**. Nearly equal. Same constant also explains the 10% plain-decode
deficit vs mlx-lm (64.9 ms/token, ~6 ms non-qmm). One target, two payoffs.

Ruled out along the way:
- **CPU is innocent.** `DMLX_PROF_APPLY=1`: graph build totals **0.6 ms/token**
  (0.9% of wall). Decode already has exactly ONE sync point per token
  (`asyncEvalCacheStates` + `logits.eval`), so there is no sync-point win either.
  The 78% on "barrier submit" is just where GPU work is forced to materialize.
- **More elementwise fusion is capped at 2.5 ms.** `DMLX_QWEN38_NO_COMPILE=1`
  turns off all four compiled closures (GDN step / MLP swiglu / fused gate_up /
  attn pre-cache): 69.83 → 72.32 ms/token. That is the entire value of the
  existing fusion work.

**The item: `gdnConvTailFused`** — the single non-qmm GPU kernel in a GDN decode
layer (conv + q/k rmsNorm + gates + delta rule + out-gate silu, already one
Metal kernel). `DMLX_DECODE_NO_GDN_TAIL=1` swaps it for a zero-cost stand-in
(all five qmm kept, so bytes/token is unchanged; identical-shape `reshape` is a
free view): **73.65 → 61.57 ms/token, −12.1 ms**, reproduced in all three
interleaved pairs. That is 0.254 ms/layer against a 23 µs memory floor — **11×**.

Root cause is the launch geometry (`qwen38_gdn.zig:811`, and `:335`/`:900` for
the two tail variants): `set_grid(d, hv, 1)` = **6144 threads**, one thread per
state row, each looping over D=128 serially. The prefill/verify recurrence uses
`set_grid(32, d, hv)` = **196608 threads** with a simdgroup per row — and §23
measured that one as free.

**Option A implemented and rejected.** `DMLX_DECODE_WIDE_REC=1` routes the decode
delta rule onto the prefill kernel's wide mapping, which requires bypassing both
monolithic kernels (hence `DMLX_DECODE_EAGER_TAIL=1` to price that separately):
**78.83 ms median, ~5 ms WORSE than mono.** Breaking the fusion costs more than
the re-mapping saves, and it also shows the 12 ms is **not** mostly the
recurrence — the conv/norm/gate/out-gate work is the bulk.

**Option B is the only route: re-map `gdnConvTailFused` in place** — grid
`(32, d, hv)` / tg `(32, 4, 1)`, row work split across lanes with `simd_sum`,
scalar gates on lane 0, fusion kept intact. Upside is bounded by 12.1 ms (the
stand-in deletes the work) and floored by the 1.1 ms memory cost of actually
doing it; landing within 3× of the floor is ~9 ms → ~65 ms/token ≈ 15.4 tok/s,
parity with mlx-lm without touching quality. The kernel is codegen'd
(`createConvTailKernel` / `ConvTailKernelKey`), and the M1 register-spill rule
applies: compile-time-constant indices, no thread-local arrays.

**Measurement protocol (nearly got burned again):** the first mono/eager/wide
batch read 72.0 / 76.9 / 77.4 — but re-measuring mono at the end of the same
sequence gave **77.99**. The machine heats up across consecutive runs and the
whole batch was thermally drifted. Any ms/token A/B must interleave, cool down
between runs, and bracket the sequence with a baseline at both ends. Sequential
blocks (A A B B) are unusable on this machine.

Default path is unchanged (all switches are env-gated and off); unit suite
472/473 (1 skip).

### Test status after §22-§25 (verified, not from memory)

| suite | result |
|---|---|
| `zig build test` | **472/473 pass** (1 skip) |
| └ `test-exact-q4-producer` step | fails under `zig build test`, passes **3/3 standalone** → its 1% timing assertion is squeezed by concurrent test steps; DSV4 `metal_infer` path, disjoint from any change here |
| oracle vs mlx-lm (`compare_qwen38_oracle.py`, 7 segments) | **7/7 PASS**, cos 0.99993-1.00000, max_abs_err ≤ 0.56 on logits |
| **MTP self-consistency (new, `scripts/mtp_self_consistency.py`)** | **5/5 byte-identical** between plain greedy and `--speculative-mtp 4` |
| `run_kernel_tests.sh` | correctness **58/58 OK**; one *performance* gate fails (DSV4 `down target-shape M=4`) |
| benchmark, no speculation | decode 13.07 tok/s, Paris ✓, E2E 7/7 |
| benchmark, `--speculative-mtp 4` | decode 30.05 / 29.66 tok/s, Paris ✓, E2E 7/7, peak RSS 15.0 GiB |

**New: `scripts/mtp_self_consistency.py`.** At temperature 0 speculative decoding
must emit exactly the greedy sequence (verify accepts a draft only when it equals
the target's argmax). This is the only real-dimension test covering
`commitVerifyStates` / the lazy conv-window path (§22.5) and the verify_qmm
kernels — the existing unit test runs at toy dims (D=4), where the fused kernels
are not even eligible. Runs the two configs serially, never two serves at once.

The DSV4 kernel perf gate flips direction between runs (earlier: bucket 0.730 vs
scalar4 0.706, i.e. slower; now bucket 0.929 vs 0.975, i.e. faster but only 4.7%
against a 5% gate), so it sits on the threshold rather than regressing.

**One false green worth recording.** The first version of the self-consistency
probe was a shell script; zsh mangled the nested quoting in the JSON builder, no
request was ever sent, both output files were empty — and the script reported
`PASS 5/5`, because empty output is trivially identical. The Python rewrite
asserts non-empty completions and exits 2 (harness failure, distinct from
divergence) if any completion is under 2 characters. **A comparison harness must
fail on absent data, not pass.**

Known gaps: the diagnostic switches (`DMLX_VERIFY_NO_SALL`,
`DMLX_MTP_NO_LM_HEAD`, `DMLX_VERIFY_NO_RECUR`, `DMLX_DECODE_NO_GDN_TAIL`,
`DMLX_DECODE_WIDE_REC`, `DMLX_DECODE_EAGER_TAIL`) are deliberately
numerics-breaking and have no tests; nothing automatically guards the §25
finding, so a future change to `gdnConvTailFused`'s launch geometry would need
the ablation re-run by hand.

### omlx native MTP now works — scorecard retracted, we are last on the speculative axis (plan doc §26)

The old reason omlx ran as a no-speculation row ("the community 4-bit export
stripped the `mtp.*` weights") was **a wrong diagnosis**. The weights ship as a
separate checkpoint (`Qwen3.8-27B-MTP-4bit`) in FLAT layout (`fc.weight`,
`layers.0.*`, `norm.weight`, `pre_fc_norm_{hidden,embedding}.weight`), and
omlx's `oq.combine_mtp_donor` only accepts donors whose keys already carry an
`mtp.` prefix. omlx's own head module is built from exactly those five
component names, so `mtp.` + flat key is the layout it wants.

`scripts/omlx_enable_native_mtp.py` normalizes the donor, builds a recipient
whose 14 GB of backbone shards are **symlinks** (~240 MB total cost), and calls
omlx's own `combine_mtp_donor` so the per-layer quantization entries and the
raw-HF-vs-MLX RMSNorm `+1` rule are handled by omlx rather than by hand. Every
`validate_mtp_donor_pair` precondition already held (family `qwen3_5` both
sides, `mtp_num_hidden_layers=1`, all geometry fields equal, byte-identical
`tokenizer.json`). Originals untouched. omlx then auto-sets `mtp_enabled` and
logs `Lightning MTP (qwen3_5, active)` + `MTP path activated`.

Validated before trusting any number: `scripts/omlx_mtp_consistency.py` checks
that omlx on the grafted checkpoint (MTP active) is **byte-identical at
temperature 0** to omlx on the original (plain decode) — the backbone shards are
the same files. **3/3 identical**, and the script fails if the log shows no MTP
activation. Without this, a graft that weakened the drafter would have looked
like a slower competitor and flattered us.

**Six-engine, common basis (interleaved, one server at a time):**

| axis | dmlx | best competitor | our rank |
|---|---|---|---|
| speculative decode (HEADLINE) | 28.5 | **omlx-mtp 33.2** (mlx-vlm 28.2) | **3/3, −16%** |
| plain decode | 13.7 | omlx 15.4 (mlx-lm 15.3) | **3/3, −11%** |
| TTFT fixed overhead | **0.281s** | mlx-vlm 0.386s (omlx 0.773s, mlx-lm 1.078s) | **1/5, 2.7-3.8× ahead** |
| prefill throughput | 112.4 t/s | omlx 137.0 | **5/5, −18%** |
| ttft@512 | 4.513s | mlx-vlm 4.290s | 2/5 |
| ttft@2048 | 18.210s | omlx 15.955s | 5/5 |

**RETRACTED:** the earlier headline "dmlx 29.3 / mlx-vlm 28.8 / mlx-lm 15.9 /
omlx 15.2 (tied for first)". That tie existed only because omlx could not
speculate.

**This reopens §21.4.** Per-prompt-class: omlx-mtp leads on predictable content
(code +29%, math +30%, count +43%) while **we lead only on prose** (25.7 vs
22.3). That is an acceptance/effective-depth difference, not a per-step speed
difference — at forced matched depth we measured 2.2× faster than mlx-vlm
(§21.3). §21.4 concluded "same drafter, same depth ⇒ identical acceptance, so
acceptance is not the gap", but omlx uses the **same drafter weights** and still
gets +30% on predictable text (count 50.2 vs our 35.2 is hard to explain any
other way than deeper chains). So that conclusion holds for mlx-vlm only, not
for omlx: next step is to read omlx's depth policy
(`mtp_adaptive_max_depth`, `patches/mlx_lm_mtp/batch_policy.py`) against our
`MtpDepthController`'s climb behaviour when p_i is high.

Meanwhile §25 remains the only known quality-neutral win on the plain-decode
axis: −12 ms/token would take dmlx-nospec 13.7 → ~16.3, past omlx's 15.4.

### §26.4's "deeper chains" claim is wrong — the gap is cost(n) slope (plan doc §27)

omlx's own log prints its depth distribution and it stops at **d4** — the same
ceiling our `--speculative-mtp 4` used (`mtp_adaptive_max_depth` defaults to 4
for Qwen 27B). The "deeper chains" story came from comparing OUR code-prompt
numbers against THEIR prose-prompt log. `scripts/mtp_round_decompose.py` now
puts both on the same prompt and splits the rate into its two factors.

**Same prompt (code, max_tokens=128, both capped at depth 4):**

| | dmlx | omlx-mtp |
|---|---|---|
| ms / round | **91.95** | **91.78** |
| tokens / round | 2.65 | **3.20** |
| mean depth used | 2.30 | ~4 |
| ms / emitted token | 39.7 | 31.2 |

**The same round cost buys them depth 4 and us depth 2.3.** Their cost(n) is
flat in depth; ours rises ~14 ms per level.

**The depth controller is not broken.** Forcing 3 deep rounds per request
(`DMLX_MTP_EXPLORE_ROUNDS`, now default **0**) raised tokens/round 2.65→2.93 and
depth 2.30→3.00 but ms/round 91.9→111.4, and the realized rate got **worse**
(39.7 → 43.5 ms/token). Its shallow choice was correct for our cost curve. Kept
as a tunable because the optimum moves up the moment cost(n) is flattened.

**Where their flatness comes from** (`batch_generator.py` `_CoarseDraftHead`):
a one-time **3-bit gs128 copy of lm_head** drives the draft chain, then only the
**top-64** candidates are rescored against the exact head's gathered rows. This
is strictly quality-neutral — a draft is only a guess, acceptance is decided by
the target's own argmax, so a coarser head can lower acceptance slightly but
**cannot change the temperature-0 output**; the top-64 exact rescore removes most
of even that loss.

Budget it by BYTES, not by their timer label: their `mtp=1.65ms` covers only the
head's 1-layer transformer, not the coarse lm_head (which lands in `backbone`).
I first misread that as 14× cheaper drafting.

| | weights | scales+biases | total | @231 GB/s |
|---|---|---|---|---|
| ours 4-bit gs64 | 636 MB | 79 MB | 715 MB | 3.10 ms/step (matches measurement) |
| 3-bit gs128 coarse | 477 MB | 40 MB | 517 MB | **2.24 ms/step** |

**Ranked, quantified, all quality-neutral (per round at depth 4):**

| item | gain | status |
|---|---|---|
| coarse 3-bit draft head + top-64 exact rescore | ~5 ms | not implemented, technique confirmed |
| drafter body dtype round-trips (`rmsNormBf16` does astype→norm→astype, 4 norms/step; theirs 0.41 ms/step vs our 1.6 ms) | ~4.8 ms (est) | unpriced |
| route verify `lm_head` to sg8 (`DMLX_VERIFY_QMM_LM_HEAD=1`; stock climbs 3.22→6.59 ms over M=2..5, sg8 is flat at 3.75) | ~2.8 ms | switch exists, needs the self-consistency probe first |
| | **~12.6 ms** | |

Flattening cost(n) is **multiplicative**: ms/round falls AND the controller then
picks deeper, so tokens/round climbs toward 3.20. But arithmetic says it is not
sufficient on its own — depth 4 at ~112 ms with 3.19 tok/round is 35.1 ms/token
vs omlx's 31.2, so part of §24's ~14 ms per-forward constant still has to come
back. §24/§25 and §27 are two fronts of the same fight, not alternatives.

Unit suite after the revert: 472/473 (1 skip).

**Method note:** comparing a single metric across different prompts manufactured
a causal story ("deeper chains") that did not exist. Decompose into
tokens/round × ms/round on an identical prompt before attributing anything.

### §27.5's three items, verified one by one — two hold, one retracted, net is break-even (plan doc §28)

**(c) verify `lm_head` routing — downside removed, still default-off.**
The fidelity gate passed (`mtp_self_consistency.py` 5/5 byte-identical) but the
performance was *negative* at the depth the controller actually picks: M=3 gave
86.5/87.6 ms default vs 90.5/87.8 ms routed, because sg8 needs M>=4 so at M=3
`lm_head` fell back to **split-K**, which the bench already showed loses on that
shape (stock 3.22/3.82/4.80 vs kp=2 3.22/4.11/5.59 at M=2/3/4). Fixed by making
`lm_head` **sg8-only** in `verify_qmm.pick`; M=3 is now neutral and the gain
lands only at M>=4 (M=5: 6.59 → 3.78 ms, −2.8 ms/round). Left default-off: five
prompts x 64 tokens is not enough to clear a change that alters the *emitted*
token (the ~0.07 logit deviation is the size of an argmax-flipping top-2 gap).

**(b) drafter body dtype round-trips — RETRACTED.** Two errors in my own
estimate. (1) Bytes forbid it: the whole drafter checkpoint is **228 MB**, so a
body step has a 0.99 ms floor at 273 GB/s and our measured 1.6 ms is already
62% of roofline — at most 0.6 ms/step of headroom. omlx's 0.41 ms/step would
need 556 GB/s, i.e. **impossible**, so their `mtp=` timer covers neither the
lm_head nor the body's GPU time (same misreading as §24.2). (2) Wrong magnitude:
8 extra small ops per step at ~2.4 us is **0.02 ms**, not 1.2 ms.
*Lesson: never budget from a competitor's timer label without a byte-level
feasibility check first.*

**New finding: the verify kernels deliver only part of their benchmarked gain.**
A/B against `DMLX_NO_VERIFY_QMM=1`: −2.8 ms at M=4 and −19.1 ms at M=5, versus
bench predictions of −16.6 / −27.7. Measured cost(n) per round
(`DMLX_MTP_FIXED_N`): 77.0 / 93.0 / 112.1 / 122.3 ms at N=1..4.
**It is not a routing-coverage problem** — new `DMLX_VERIFY_QMM_TALLY=1`
(`scripts/verify_qmm_tally.sh`) tallies hits per (M,K,N) and at M=5 everything
lands on sg8 except `lm_head` (and the sub-`min_route_n` tiny GDN projections,
skipped by design). So the shortfall is in-situ efficiency — the same effect as
§24.4's isolated-qmm 245 GB/s vs in-situ 206 GB/s — not something routing can
recover.

**Totals at depth 4:** lm_head sg8 −2.8 ms + coarse 3-bit draft head −4.4 ms =
**−7.2 ms**, taking the round 122.3 → ~115 ms. With tokens/round 3.30 that is
**34.8 ms/token**, against our current depth-2.3 figure of **34.7**. Both items
together only make depth 4 break even; they make no real progress against
omlx's 28.7.

**So the priority is unchanged and it is §25, not §27.** Subtracting qmm (stock
column) and the drafter from cost(n) leaves a ~12 ms **constant** present at
every depth (13% of a round) — the same per-forward constant §24.1 measured in
plain decode. In plain decode it is located and priced (§25: `gdnConvTailFused`
thread mapping, 12.2 ms, fix known = option B, re-map grid to `(32,d,hv)` in
place). In MTP rounds it is **not** located, because verify runs the prefill
path whose GDN mapping is the good one and whose recurrence §23 proved free.

Do §25 option B first (biggest, known fix, plain-decode axis), then locate the
verify-path 12 ms; treat the 7.2 ms above as follow-on. Doing it in the other
order spends the coarse-head implementation effort to buy a break-even.

Unit suite: 472/473 (1 skip).

### §25 option B executed: v4 wide tail is now the default, worth ~3% (plan doc §29)

`gdnConvTailWide` + `wide_tail_kernel_body` / `out_gate_kernel_body` in
`qwen38_gdn.zig`. **Default on**; `DMLX_DECODE_NO_WIDE_TAIL=1` restores v3.

v4 flips the geometry from grid `(D, HV)` / 6144 threads / one thread per state
row to grid `(32, D, HV)` / tg `(32, 4, 1)` = **1536 threadgroups**, with lane
`dk` owning float4 `dk` of the row so a simdgroup issues one coalesced 512 B
transaction instead of 32 separate 128 B lines (the 8x read+write amplification
§25.2 identified). The two row-length dot products become `simd_sum`, as does
the q/k RMSNorm reduction.

Two consequences handled: a threadgroup now holds only 4 state rows but still
needs the head's full D-length q/k, so phase 1 recomputes the whole head's conv
with one channel per thread (tg size == D == 128) — free in DRAM terms because
`conv_state`/`conv1d_t` are ~123 KB and stay L2-resident, with `conv_out` writes
gated to the first row-block so they happen once. And the out-gate RMSNorm spans
the head's whole y row, so it moved to a second cheap kernel. Requires D == 128;
anything else falls back to v3.

**Gain: ~2.2 ms/token (3.1%), which is SMALLER than this machine's noise.** Two
independent interleaved+cooldown experiments, 6 pairs total:

| | v3 | v4 |
|---|---|---|
| exp 1 | 73.98 / 76.04 / 68.55 | 71.80 / 70.73 / 67.63 |
| exp 2 | 71.84 / 67.48 / 70.91 | 71.99 / 67.30 / 67.43 |
| **median of all** | **71.4** | **69.2** |

v4 wins 4 pairs, ties 1, loses 1 by 0.15 ms. Reporting only exp 1 would have
claimed 3.25 ms. The benchmark's single-shot long-decode reading is useless here
(13.705 v4 vs 13.652 v3 — no visible gain at all).

**Why so far below the 13.9 ms headroom.** `DMLX_DECODE_NO_GDN_TAIL=1` is
60.1 ms; v4 is 69.2. Costing v4 by bytes gives only ~2 ms (state 1.05 + conv
redundancy 0.6 + extra launch 0.24 + conv DRAM 0.04). **The remaining ~7 ms is
not work — it looks like dependent kernel-launch latency**: each GDN layer is a
serial `qmm → conv_tail → out_gate → qmm` chain, and v4 makes that **two**
dependent kernels per layer, i.e. 96 dependent launches per token; at ~70-100 us
each that is 7-9.6 ms. This also explains §24.3 (four compiled fusions worth only
2.5 ms): they cut elementwise op *count*, not dependency *depth*.

**Real tension:** the wide mapping forces the out gate into its own kernel (its
reduction spans a head), while cutting dependent launches wants one kernel. The
only route that fixes coalescing WITHOUT adding dependency depth is transposing
the SSM state layout to `[HV, D/4, D, 4]` so v3's single-kernel shape coalesces
too — but that touches every decode/prefill/verify kernel, the eager fallbacks,
`commitVerifyStates`, cache init and the state-comparing tests.

**New gate, and it was mandatory:** `scripts/decode_env_ab_text.py` byte-compares
greedy output under two env configs. The GDN decode kernels are the one part of
the model **neither** existing gate covers — unit tests run at D=4 where
`gdnConvTailWide` is ineligible, and the mlx-lm oracle dump is a *prefill* pass.
Result **6/6 byte-identical**.

All gates: unit 472/473 (1 skip); oracle 7/7 (cos 0.99993-1.0); MTP
self-consistency 5/5; benchmark no-spec decode 13.7-14.0, Paris ✓, E2E 7/7;
benchmark `--speculative-mtp 4` decode **30.859** tok/s, Paris ✓, E2E 7/7,
peak RSS 15.0 GiB.

**One unreproduced anomaly, logged not dismissed:** one no-spec benchmark run
reported E2E 3/7 with `expected 'Paris', got ''`. A clean re-run gave 7/7 for
**both** v4 and v3. Empty strings point at client timeout rather than numerics (a
numeric fault yields *wrong* text, not none), and that run followed the oracle
dump process while memory was still being released. If it recurs, check the E2E
script's `--max-time`.

**Effect on the goal:** plain decode 13.7 → ~14.1 tok/s (+3%), still **8%**
behind omlx's 15.4. §25.4's estimate of "13.7 → 15.6-16.1, parity with mlx-lm"
did **not** materialise: it assumed ~9 of the 12.2 ms was recoverable, and only
2.2 ms was. The dominant term is dependency depth, not bandwidth.

### CORRECTION: §25's 12.2 ms was a measurement error — the real figure is 1.3 ms (plan doc §30)

Before committing to the SSM-state-layout transpose (large blast radius) on the
strength of §29.3's *inferred* "dependent launch latency" attribution, I priced
dependency depth directly. Two things collapsed.

**1. Dependency depth costs nothing.** `DMLX_DECODE_EXTRA_LAUNCH=N` inserts N
numerically-identity pass-through kernels into each GDN layer's serial chain
(+48 dependent launches per token each):

| extra | +launches/token | ms/token (2 runs) |
|---|---|---|
| 0 | 0 | 69.08 / 69.53 |
| 1 | +48 | 70.13 / 67.82 |
| 2 | +96 | 72.39 / 67.55 |
| 4 | +192 | 68.68 / 68.33 |

Zero slope. 192 extra dependent launches are free, so a dependent launch costs
**< 5 us**, not the 70-100 us §29.3 assumed. That attribution is retracted.

**2. The ablation behind all of §25 silently removed a qmm.** In the
`DMLX_DECODE_NO_GDN_TAIL` stand-in, `y_sub` was built from `z` alone, leaving
`qkv_lin` **unconsumed** — and MLX is lazy, so the whole `in_proj_qkv` qmm
([10240, 5120] 4-bit = 29.5 MB/layer = **1.42 GB/token ≈ 6.1 ms**) was pruned
along with the tail. §25.1 even claimed "all five qmm are kept, so bytes/token
is unchanged"; that sentence checked only the arrays I returned, not which
*inputs* had become dead code. Fixed by consuming both projections
(`add(slice(qkv_lin, 0..HV*D), z)`, ~24 KB).

**Corrected measurements (3 interleaved passes, cooldown):**

| | median ms/token |
|---|---|
| v4 (default) | **68.32** |
| v3 | 69.29 |
| tail removed (fixed stand-in) | **67.04** |

- The entire fused conv+tail kernel costs **1.3 ms/token**, not 12.2 — §25.1 was
  inflated ~9x.
- **v4 beats v3 by 1.0 ms, winning all three pairs**, i.e. it captures 77% of the
  headroom that actually exists. v4 stays the default (byte-identical output,
  6/6; better threadgroup scaling per §25.7), but it is a 1.4% win, not 3%.

**Retracted:** §25.1 ("12.2 ms, largest single inefficiency in the engine"),
§25.4 ("13.7 → ~16.3 tok/s, past omlx"), §29.2 ("v4 worth 2.2 ms"), §29.3
("remaining ~7 ms is dependent launch latency").

**Corrected global picture.** Plain decode is now 68.3 ms/token against a
58.72 ms qmm floor, so non-qmm is **~9.6 ms**, made up of: GDN conv+tail 1.3,
dispatch/dependency ~0, CPU graph build 0.6, and **~7.7 ms spread across the 16
attention layers, MLP activations, norms, residuals, embed and sampling** with no
single item above ~1-2 ms. That is the opposite of the "there is one 12 ms
hotspot" picture §24.1-§25 built. **The SSM-state-layout transpose proposed in
§29.3 is no longer worth doing** — its entire rationale was recovering the 8x
amplification, and with the kernel at 1.3 ms total and v4 already holding 1.0,
the remaining ceiling is 0.3 ms.

**Method rule added.** This is the second time lazy evaluation produced a wrong
number this session (§19.2 was the mirror image: a segment timer that failed to
force one output charged its qmm to the next segment). When writing an ablation
stand-in, **enumerate every input of the replaced block and confirm each is still
consumed downstream** — checking the outputs is not enough. The cheap self-check
is that the stand-in must read the same weight bytes per token; computing "does
the no-tail path still read in_proj_qkv's 29.5 MB/layer?" would have caught this
in minutes, instead of invalidating most of §25-§29.

Gates after the fix: unit 472/473 (1 skip), `decode_env_ab_text.py` 6/6
byte-identical.

### Optimization exhausted at the measurable op level (plan doc §31-§32)

**Landed this round**

1. **v4 wide GDN conv+tail mapping** (default; `DMLX_DECODE_NO_WIDE_TAIL=1`
   reverts) — 1.0 ms of the 1.3 ms that kernel actually costs; 6/6
   byte-identical.
2. **Coarse 3-bit draft head** (default; `DMLX_MTP_NO_COARSE_HEAD=1` reverts) —
   a 3-bit gs128 copy of lm_head proposes draft tokens, then the **top-64** are
   rescored against the exact head's gathered rows. **0.8 ms/step** (N=2:
   92.8→91.3; N=4: 129.8→126.5), matching the byte prediction (3.10→2.24 ms).
   Strictly quality-neutral because a draft is only a guess and acceptance is
   decided by the target's own argmax — confirmed by **MTP self-consistency
   5/5 byte-identical**. Costs +430 MB resident (peak RSS 15.0 → 15.4 GiB).
   Ported from omlx `batch_generator._CoarseDraftHead`.
3. `lm_head` made sg8-only in `verify_qmm.pick` so routing it can no longer
   lose at M=3. Still default-off: the gain only exists at M>=4 and the
   controller picks M≈3, plus it changes the emitted token.

**Plain-decode levers: all measured, all ~zero**

| lever | measured |
|---|---|
| kernel launch / dispatch count | **0** (+192 identity launches/token are free) |
| dependency depth | **0** (same probe) |
| **qmm call count** | **0** (`DMLX_QWEN38_NO_FUSE_GATEUP=1`, +64 calls/token: 72.07 vs 72.13) |
| GDN fused conv+tail | 1.3 ms (1.0 captured by v4) |
| attention non-qmm (16 layers) | 0.6 ms |
| CPU graph build | 0.6 ms |
| glue (128 addRmsNorm + 64 swiglu) by bytes | **0.04 ms** |

Notably the existing `fuseGateUp` has no measurable value, which also kills the
most promising-looking idea (fusing GDN's four input projections to remove 144
qmm calls) — calibrated at zero.

14.42 GB must stream per token: isolated qmm bench 58.7 ms (245 GB/s), mlx-lm
65.4 (222), dmlx ~72 (206). The ~7 ms gap to mlx-lm **is not attributable to any
ablatable op-level item.** The only remaining mechanism that could explain
"same bytes, same kernels, 7% less bandwidth" is weight memory layout / DRAM page
locality (we allocate per tensor; a per-layer arena would change it). That cannot
be priced by ablation — it has to be built first — so the risk/benefit is poor.

**Speculative axis standing** (same code prompt): ms/round dmlx **91.6** vs
omlx 96.6 — **we are now faster per round**. The entire remaining gap is
tokens/round (2.49 vs 3.20), and §27.3 measured that forcing ourselves deeper is
net-negative (cost(n) slope ~13-14 ms/level). Unexplained: their conditional
acceptance *rises* with depth (0.757/0.821/0.826/0.941) while ours falls
(0.863/0.682). Candidate causes are their prompt priming (`primed=62`) and how
the chained hidden is sourced — **unverified; do not act on it**, every
unverified attribution in this session was overturned by measurement.

**Two invalid-ablation rules learned (both cost real retractions)**
- Every input of the replaced block must still be consumed, or MLX's lazy graph
  prunes a qmm and inflates the result (§30: §25's 12.2 ms was really 1.3 ms).
- The stand-in must keep values bounded. `DMLX_DECODE_NO_NORMS` made the
  residual stream blow up and read **+22 ms** — an ablation that makes things
  slower is measuring its own stand-in, not the removed code.

Gates: unit 472/473 (1 skip), oracle 7/7, decode text A/B 6/6, MTP
self-consistency 5/5, benchmark spec decode 29.5 tok/s / Paris ✓ / E2E 7/7.

### Acceptance mystery closed; batched commit fold; depth>7 rejected by data (plan doc §43, 2026-10-29)

Commit `ee8cee2`. Session goal: close the speculative-decode gap to omlx-mtp.

- **Re-baseline** (interleaved, nonce, 3 reps; omlx 0.7.1 unchanged): dmlx 34.0
  vs omlx-mtp 41.3 vs mlx-vlm 30.7. The user's table (46.7) did not reproduce.
  NOTE: omlx-mtp's readings climb across a session (33.2 → 41.3 → 46.3 over
  three days) with prefix cache ruled out (§40.1) — mechanism still unknown;
  treat its absolute number as a moving target.
- **Chain-state audit** (`DMLX_MTP_CHAIN_DUMP=1` in model_registry.zig): every
  position invariant holds; RoPE offset == drafter cache.len(). Excluded.
- **Token-level drafter oracle** (`OMLX_CHAIN_DUMP` patch in ~/work/code/omlx,
  env-gated, uncommitted there): with the SAME raw prompt both engines emit
  byte-identical text; at matched positions draft mismatches are symmetric
  (5-5-3). **Same drafter weights → equal quality; the "p3 decay" (§34-§35)
  was a depth-mix/statistics artifact, not a defect.** Coarse-head bits and
  verify kernels measurably do NOT affect acceptance (4-way A/B identical
  p_i) — more evidence the coarse head is strictly neutral.
- **Trunk post-norm head input** (`DMLX_MTP_TRUNK_POSTNORM=1`, omlx's
  HEAD_HIDDEN_POST_NORM convention): fixed-depth p_i improved on code
  (E[tok] 3.41→3.60) but the interleaved harness says TIE (35.2 vs 35.0).
  Default OFF. Lesson: fixed-depth p_i wins do not guarantee end-to-end wins.
- **Batched commit fold**: commit replay of k accepted drafts is now ONE
  prefill-mode head forward (omlx fold semantics; `DMLX_MTP_NO_BATCH_FOLD=1`
  reverts). Interleaved harness A/B: fold ON 31.7 vs OFF 31.0 (prose +8%),
  i.e. neutral-to-positive — kept as default. Gates: self-consistency 5/5
  byte-identical, fidelity NEUTRAL (identical divergence positions),
  unit 464+1skip, benchmark Paris ✓ + E2E 7/7, RSS 15.0 GiB.
- **Depth 8-12 probed** (stock-priced rows, `DMLX_MTP_FIXED_N=1 --speculative-mtp 12`):
  p4 is the cliff (~0.54-0.64), p8+ starves; E[tokens] gain ≤ +0.5/round even
  if deep rows were free → **mma kernel port rejected by data** (plan doc §43.5).
- **Math gap attribution**: ms/round EQUAL (93.05 vs 92.99); the residual is
  tokens/round (3.56 vs 3.88) driven by cost(n) slope — all attributed items
  are at their measured floors.
- pre-commit hook fix: a failing test binary aborted the scan silently under
  `set -e` (`.git/hooks/pre-commit`, added `|| true` — .git is untracked,
  reapplied manually if hooks are reinstalled).

**Watch item:** cross-session dmlx drift this day: 34.0 (morning) → 31.7
(evening) with both fold arms equal in-session — ambient/thermal state, not
the fold. Compare same-session only.

## 2026-10-30 — catch-omlx-mtp: leak fix + chat-template parity (branch glm53-mlx-support @ 732316a)

- **Metal buffer leak fixed** in `qwen38_gdn.commitVerifyStates` (replay branch never
  freed the five retained recurrence inputs): +0.68 GB/request of leaked MLX active
  memory, progressive verify slowdown (95 ms -> 41 s/round), then metal::malloc /
  shared-event crashes at ~20 sustained MTP requests. Found with new
  `DMLX_MEM_PROBE` / `DMLX_MEM_PROBE_ROUNDS` instrumentation. Verified dead-flat
  over 25 temp-0.7 requests; self-consistency 5/5; unit 472/473+1skip.
- **Root cause of the omlx-mtp "gap" decomposed**: NOT weights (same drafter
  checkpoint, p_i equal at fixed depth 4: 0.87/0.78/0.80/0.78 vs 0.77/0.79/0.73/0.79),
  NOT controller (tokens/round 3.06 vs 3.04), NOT base decode (both ~93% of the
  231 GB/s roofline). Two real confounds: (1) chat template — omlx sends
  enable_thinking=false (empty think block), dmlx free-thought (fixed via
  `DMLX_CHAT_EMPTY_THINK=1` / `dmlx-nothink` harness arm); (2) our progressive
  slowdown from the leak. Residual real gap after both: ~7-10% steady-state decode
  (verify marginal ~3 ms/round at depth 3-4 + their lower host overhead); within
  cross-session drift. Effective throughput (incl TTFT) is a tie: 0.28s vs 0.8-1.2s TTFT.
- MTP-D self-distillation pipeline built but ON HOLD per user decision
  (scripts/mtpd_*.py, plan docs/superpowers/plans/2026-10-30-mtp-drafter-training.md).
  Corpus: artifacts/mtpd/corpus.jsonl (183 sequences).

## 2026-11-02 — fusion program refuted; trunk-postnorm flip (prose gap root cause)

- Session state: branch glm53-mlx-support, commits 490ef5f..de0ac2c. The
  whole close-decode-gap ledger is in
  docs/superpowers/plans/2026-10-30-close-decode-gap.md (2026-11-02 entries).
- **Fusion program (F1 sg8 group / F2 sg8 swiglu) ported from omlx and
  REFUTED by A/B at the parking depth** (worse at M=4, better at M=6 but
  deep chains still lose ms/token). Both kernels kept, OPT-IN via
  DMLX_VERIFY_GROUP_SG8=1 / DMLX_VERIFY_SWIGLU_SG8=1.
- **prose-gap root cause = trunk-hidden norm convention.** omlx feeds the
  MTP head the POST-final-norm trunk hidden (HEAD_HIDDEN_POST_NORM=True);
  we fed pre-norm. Flipped to default on (DMLX_MTP_NO_TRUNK_POSTNORM=1
  reverts): prose p1 0.64->0.78 (omlx 0.74), code p4 0.27->0.68,
  tok/round +7-12% at equal round cost. Harness effective: code and math
  flipped to WINS (+1.1% / +1.3%), prose gap halved (-29% -> -12%).
- New toggles for future A/B: DMLX_MTP_REPLAY_FREE=1 (omlx replay-free
  commit; measured NOT the acceptance difference).
- Harness methodology: compare_engines.py now records per-request raw
  samples (per_request_raw) — the best-of-N per-prompt pick compresses
  variance and hid the prose gap's true size. omlx decode numbers have
  stdev 5-10 tok/s vs our ~1; their headline is max-tail biased.
- Latent bug fixed: prefillVerify errdefer+defer double-free of y
  (segfaulted the server when a Metal compile failure propagated).
- verify_qmm test-gate repair: CPU-stream guard via mlx_stream_equal
  (mlx_stream_get_device SEGFAULTS in mlx-c 0.7.0 — do not use it).

### Final scorecard (2026-11-02, post postnorm+explore=9; raw-sample means, effective tok/s)

| prompt | dmlx (before -> final) | omlx-mtp (3 runs) | verdict |
|---|---|---|---|
| code  | 34.7 -> **42.7** (+23%) | 35.9 / 37.8 / 33.9 | **dmlx wins** |
| prose | 21.7 -> 22.3 (+3%) | 30.7 / 25.3 / 23.8 | -6%, inside omlx's own cross-run swing |
| math  | 33.9 -> 33.9 | 36.6 / 33.8 / 37.0 | tie (omlx swings 33.8-37.0) |

HEADLINE decode: 33.9 -> 38.0 (theirs 50.7/46.4/45.8, still max-tail biased).
omlx's cross-run spread is +/-10-20% per domain; dmlx's is +/-0.5 tok/s.
TTFT unchanged: 0.28s vs 0.78s; prefill 123 vs 141 tok/s (they keep the
prefill edge at 2048: 17.2s vs 15.7s TTFT).

### 2026-11-02 (later) — content-parity fix + fair-harness final state

- **The prose/math "gaps" were partly a CONTENT mismatch**: omlx defaults
  to thinking-ON + reasoning-effort system prompt (66-70 token prompts,
  110/128 reasoning tokens on prose); dmlx-nothink decoded pure answer
  prose. Fixed harness-side with the omlx-mtp-nothink arm
  (enable_thinking=false). Fair 6-rep: code eff +10.9% (we win),
  prose -8.6%, math -14.0%.
- **ChatML template now matches the official jinja byte-for-byte** (6/6
  cases vs HF apply_chat_template): default = system prompt + thinking ON;
  DMLX_CHAT_EMPTY_THINK=1 keeps the empty-think arm. NOTE: server default
  behavior for Qwen3.5 changed to thinking-on (HF parity).
  DMLX_CHAT_REASONING_EFFORT selects xhigh/medium/low.
- Residual honest gaps (fair basis): prose -8.6% / math -14% effective.
  math decomposes to the known verify marginal at depth 4-5 + deep-tail
  acceptance measured on non-alignable streams (backbone greedy diverges
  at char ~36 cross-engine, so per-position draft comparison is
  impossible on this content). Partial-graph flush tried, neutral, opt-in
  (DMLX_VERIFY_FLUSH=1).
- Self-consistency byte-exactness is content-length-bound: under
  thinking-on content it hits the documented fidelity class (near-tie
  flips). Gate = mtp_fidelity_profile (currently neutral: median
  first-divergence 209, 4/6 identical, both arms equal).

### FINAL fair scorecard (2026-11-02, both engines empty-think, 6-rep interleaved, raw-sample means)

| prompt | dmlx | omlx-mtp | delta |
|---|---|---|---|
| code  | 42.3 (dec 47.7) | 38.3 (dec 44.6) | **+10.3% dmlx wins** |
| prose | 22.7 (dec 25.2) | 23.9 (dec 25.5) | -5.3% |
| math  | 34.1 (dec 38.7) | 39.9 (dec 46.8) | -14.5% (real, see below) |
| count | 54.0 (dec 61.6) | 42.3 (dec 50.5) | **+27.7% dmlx wins** |

TTFT 0.28s vs 0.78s; prefill 122.8 vs 138.5 tok/s (they keep the long-prefill
edge: ttft@2048 17.5s vs 15.9s).

math residual (-14.5%) decomposes to: (a) the known verify marginal row at
depth 4-5 (~5.5 ms/round), (b) per-request calibration cost — each fresh
request pays explore rounds, and the harness restarts servers per visit so
no warm-up carries (their controller starts deep and sheds, paying nothing
upfront on easy content). math probes within a warm session measured 39.5
vs their 39.3 (parity) — the harness gap is partly cold-start calibration.

## 2026-11-05 — thinking-regime parity -> win: round-cost attribution and the fused verify tail

The aligned thinking pair (`dmlx-think-aligned` vs `omlx-mtp-aligned`,
SAME reasoning directive on both arms so content AND prompt length match)
opened the day at **-4.4%** (34.9 vs 36.5) and closed at **+8.2%**
(39.7 vs 36.7; code +12.9%, prose +6.8%, math +3.7%). Full attribution
chain, each step measured:

1. NOT drafter weights: dmlx's drafter (`~/models/Qwen3.8-27B-MTP-4bit`)
   and omlx's (`...-4bit-mtp/model-mtp.safetensors`) are the same 31
   tensors, byte-identical.
2. NOT acceptance semantics: the harness sends temperature 0, so both
   engines run greedy longest-prefix walks (ours: batched argmax compare
   in engine_loop.zig; theirs: mlx-vlm `_speculative_walk`).
3. NOT depth policy: fix3 == fix5 == adaptive == ~-4.4%. omlx pins
   block_size=3 and only extends when the last-32-round full-depth hit
   rate >= 65% (mlx-vlm `_effective_mtp_block_size`); observed tok/cycle
   3.46-4.13 with depth reaching d4.
4. REAL: round economics. dmlx adaptive won tok/round (~4.1 vs 3.46) but
   paid 110-114 ms/round vs omlx's ~90 ms. verify GPU grew +6.5 ms per
   verify token (L=4: 82 ms, L=8: 108 ms; DMLX_VERIFY_LAYER_SUBMIT=0 to
   isolate GPU from host build), and the draft chain cost 3.3 ms/step.

Commits, in order:

- `1cca39c` verify_qmm sg8 CT default 1->2 (-2.3 ms/round at M=8, neutral
  at M=4, bit-identical: CT only repacks output columns per threadgroup)
  + bf16 argpartition in the coarse draft head (draft stream
  bit-identical). Also added compare_engines `dmlx-think-fix3/fix5` arms
  and `scripts/mine_mtp_logs.py` (per-prompt round-economics miner for
  CMP_KEEP_PASS_LOGS server logs).
- `74de036` group/swiglu sg8 auto-enabled at M>=6 (they lose at M=4-5,
  win at M>=6; the controller parks deep on thinking content). verify
  104.8 -> 102.6 ms at L=8.
- `0ad07a0` **the big one**: fused GDN verify tail kernel (port of
  omlx's `_norm_gate`, one simdgroup per (token,head) row, MLX rms_norm
  reduction order, gated to L<=16) + bf16 gate storage while verify_qmm
  is armed so out_proj routes to the fast verify qmm instead of the
  stock f32 path (the 5e8ef27 conv-f32 promotion had silently excluded
  it). tail 0.66 -> 0.25 ms/layer; **verify 102.6 -> 84.7 ms/round at
  L=8 (-17.5%)**. Kill switches: DMLX_NO_VERIFY_TAIL_FUSION,
  DMLX_VERIFY_TAIL_F32_GATE. Watch item: the bf16 gate shifts the draft
  stream at ULP level; L=4 acceptance on one probe moved 58.3->50.7%
  (target-verify still decides tokens; thinking-pair result improved
  regardless).
- `de911fb` `zig build run-bench-verify-sg8`: per-shape GB/s harness for
  the production verify_qmm routing. Baseline: 160-200 GB/s at M=8 —
  the SAME class as omlx's kernels (shared lineage), which is what
  exonerated qmm bandwidth and pointed at the tail.

Refuted today: CHAIN_PRENORM for the p6/p7 acceptance cliff (p1 0.79 ->
0.49, rejected), lm_head sg8 routing (no A/B delta), GROUP/SWIGLU at
M=4 (confirmed worse, hence the M-gate), DMLX_VERIFY_QMM_SG8_NSG=4.

Remaining thinking-mode margin vs omlx is now POSITIVE; the known next
kernel-level upside (not needed for the win, would extend it): verify
qmm bandwidth 180 -> ~230 GB/s (mlx-lm's demonstrated 81% class; no
reference design at these shapes — research, not port), draft-step body
fusion (1.12 ms/step floor ~0.4). The prefill@2048 gap (~-4%, 16.2s vs
15.6s) is untouched by today's work; its remaining known item is the
out_proj f32 dtype policy (~270 ms) deferred earlier.

## 2026-11-06 — prefill out_proj bf16 gate (task A) + verify_qmm mma morphology (task C)

**A (commit `9599ced`)**: the last dtype-policy gap on the prefill side —
the GDN prefill/conv path handed an f32 gate to out_proj, which the dtype
policy kept off the fast quantized qmm route. All stored state stays f32;
only the gate handed to out_proj is bf16-rounded (and only when
`o_scales != null`; new `outGateDt()` decides; decode wide path stores
bf16 in-kernel; verify keeps `0ad07a0` behavior). `prefillTailFused`
untouched (serving never hits it; follow-up).
Measured: GDN prefill tail 1116→980 ms (−130 ms); ab_prefill span
−0.1..−0.26 s (inside ±0.3 s noise); decode throughput unchanged; L=8
acceptance 88/274 vs 87/275 (unchanged).
End-to-end prefill@2048 after A, two interleaved runs
(`artifacts/prefill_check_a1/a2_20261106.json`): dmlx 16.88/16.63 s vs
omlx 15.81/15.72 s → **−0.9..−1.1 s remains (−5.4..−6.3%)**, worse than
the 2026-11-05 baseline (−0.53 s) but BOTH engines drifted +0.1..+0.7 s
slower today, so A is neutral-to-small-positive and the residual gap is
NOT the out_proj dtype. Decode headline meanwhile: dmlx 46.1 vs omlx
36.7 (+25.6%). **Open: the remaining ~0.9 s prefill gap needs a fresh
span profile — the earlier ~1.0 s "unattributed" term is still the
whole story.**

**C (in progress)**: verify_qmm third morphology `mma`, adapted from
upstream MLX `affine_qmv_mma` (MIT): one uint4 (16 B) weight load per
lane per 128-wide K block (sg8 does four 4 B loads), fully unrolled
block body, inline dequant (half `1024+q` + fma scale/bias into the
fp32 A fragment — no xsum shuffle epilogue), WK=4 simdgroups splitting
K with a threadgroup reduction. Deliberate deviation: scale index is
`(k + 16*fn_)/GS` (the group of the nibbles the lane actually loaded);
upstream's `k/GS` is only right at GS=128. Gate: `DMLX_VERIFY_QMM_MMA=1`
(opt-in, M 4..8, K%128==0, N%16==0, BN=32 preferred/16 fallback).
Codegen keeps the no-thread-local-arrays discipline; unit tests assert
the source properties and the pick() gates.

**C VERDICT (commit `6c76797`)**: mma morphology implemented and
numerically validated (one-hot probes + bench rel diff 1e-5..4e-3;
two bugs found en route — upstream's per-block scale index is only
exact at GS=128, fixed per-element via `(fn_+e)/(GS/16)`; and a
Zig `@divExact(3,2)`-is-UB-in-ReleaseFast emission bug that scrambled
the g=3 weight words). **Bandwidth: 157-182 GB/s vs sg8's 165-198 —
parity.** Two morphologies with completely different load widths
(4x4B vs 1x16B per lane-block), epilogues (xsum shuffle vs inline
dequant), and unroll structure converge on ~175 GB/s, so the verify-qmm
ceiling is the DRAM access pattern of weight streaming at M<=8, NOT
kernel code. The mlx-lm 81% number must come from different
shapes/conditions. Kept opt-in (`DMLX_VERIFY_QMM_MMA=1`), not routed by
default. Remaining decode-side upside is elsewhere: draft-step fusion
(1.12 ms/step vs ~0.4 floor), and the ~0.9 s prefill@2048 residual
needs a fresh span profile.

## 2026-11-06 (pm) — conv v2 (prefill 残差) + drafter 编译步 + draft 阶段重新定性

**Prefill@2048 残差收敛（-1.0s -> -0.67s，已进噪声带 ±4%）**。
新归因（DMLX_LAYER_PROF + GDN_PREFILL_PROF @L=2345）：GDN front 的
conv 段 26 ms/层（~24 GB/s 有效）是最大项；PRICE_CONV 定价 0.61 s/
请求。修复（commit `b2c21fd`）：conv kernel v2 = 每线程 channel-quad
向量化（float4 / vec<bf16,4>）+ x bf16 直读（全张量 f32 promotion
变 lazy）。bench-gdn-chains：conv 1.18 ms/层（原定价 12.7 ms/层）。
位平等：同 prompt 温度 0 与 eager fallback 逐字一致。
compare_engines 复测（`artifacts/prefill_conv_fix_20261106.json`）：
ttft@2048 dmlx 16.22 vs omlx 15.55（-4.1%，前值 -5.4..-6.3%）。

**Drafter 编译步（commit `17f268f`）**：drafter decode 步 48 次 eager
dispatch 经 mx.compile 双段（pre/post，中段 KV append + decode SDPA
保持 eager）压到 ~13 次。kill-switch DMLX_MTP_NO_COMPILE；pre 段失败
在 cache append 前回退（状态安全）。**实测 wall time 中性**
（draft=9.9 vs 9.8 ms/round，acceptance 52.1% 逐 token 一致）——
因为单 sync 的 GPU 链里 CPU 构建时间本就藏在 GPU 后面；价值在并发
场景的 CPU 释放，不在单流 decode。

**Draft 阶段重新定性（推翻 launch-bound 假设）**：draft=9.9ms/round
(7 步) 是 GPU-bound：coarse 2-bit lm_head（318MB 读，microbench
1.69ms @188GB/s）+ argpartition top-64（1.33ms！）每步 ~3.0ms。
注意 microbench 与 in-context 的 2 倍差异未解（in-context 更快），
下一步先给 coarseDraftToken 加 in-context 计时再动手。
**下一个 decode 杠杆：coarse qmm + top-k 单 kernel 融合**（tile 局部
top-64 + merge，省 1MB logits 写回 + argpartition），预期
3.0 -> ~1.4ms/step，depth 7 时约 -10ms/round。

C 任务结论已在前一节（mma morphology，带宽上限判定）。

### 追平→超越分析（2026-11-06 pm2）

逐项定价（ab_prefill @~1900 tok, 单 rep, ±0.3-0.5s 噪声）：
- NORMS/TAIL/BCAST ≈ 0（bcast 是惰性死代码，profiler 假成本）
- RECUR +0.9-1.2s 是 verify 路径 hook，max_tokens=1 下被长短抵消，存疑
- **关键结构事实：omlx 的 packed_linear（tensor-unit GEMM）是 NAX/M5
  专属，本机 M4 Pro 不可用——两边 prefill GEMM 都是 stock MLX qmm
  6.67 TF/s，追平只需清非-GEMM 项，超越需要 GEMM 级突破（独立课题）**

修复序列：conv v2（b2c21fd，~0.4-0.6s）→ prefill tail 接受 bf16
norm_w（本次，~0.1s，md5 位平等）。tail 融合从此在 serving 激活。

**结果（61f94b2 后，artifacts/prefill_tail_fix_20261106.json）**：
ttft@2048 **dmlx 15.89s vs omlx 15.70s = -1.2%**（起点 -11.6%，噪声
±4% 内）——prefill 战线宣告实质性追平。轨迹：16.88 -> 16.63
(bf16 门控) -> 16.22 (conv v2) -> 15.89 (tail 融合生效)。

## 终验（2026-11-06 晚，reps=5/reps=3，artifacts/final_{nothink,think}_20261106.json）

**prefill@2048 追平确认**（两个 pair 一致）：
- 非思考对：dmlx 16.16s vs omlx 15.94s = **-1.3%**
- 思考对：dmlx 16.35s vs omlx 16.04s = **-1.9%**
- 均在 ±4% 机器噪声带内；dmlx 六场样本 15.89-16.88。战役起点 -11.6%。

**decode headline（同场，机器热漂移后）**：非思考对 dmlx 43.2 vs
omlx 36.1（**+19.7%**）；思考对 dmlx 38.0 vs omlx 35.7
（**+6.4%**）。全天峰值记录：非思考 46.9（+25.6%）、思考 39.7（+8.2%）。

全战线终态：decode 两对全胜，prefill 追平。coarse-head 融合证伪
（前提数字来自错误的 mlx 构建；真实上限 ~0.5ms/步 ≈ 3%，见
bench-coarse-head）。剩余长课题：Soft-MTP 接受率上限、M5/NAX
packed GEMM 移植（换机时）、ANE 混合 prefill（私有 API，灰色）。

## prefill 抖动归因（2026-11-06 晚）

用户观察到 dmlx prefill 抖动大于 omlx。对照探针（同一 server 10 连发
~2100-token 请求，max_tokens=1）：

- dmlx-plain: stdev 0.33s / dmlx-mtp: 0.59s / omlx-mtp: 0.32s
  （omlx 需排除 rep0 的 kernel 编译 warmup 22.1s）
- 之前引用的"四场 16.88/16.63/16.22/15.89"不是纯噪声——主体是
  conv/tail 修复的真实改进 + 跨场热漂移。
- MTP 模式残存稍高的方差来自更多 kernel 暴露于环境波动（非单调，
  无泄漏迹象；无状态累积）。

**顺带抓到一个生产 bug（08ba203）**：plain（非 MTP）路径的
prefix-cache store 缺 vtable_serial 门控 —— lookup 永不命中导致每
请求都 store（48 层 GDN 状态 ~160MB/请求，6-14s/请求！），且
pc_prompt 非引擎持有 → HTTP 释放后 dupe 触发 @memcpy 别名 panic
（~第 6 个长请求必崩）。修复后 plain 长 prompt 23-31s → 16.6-17.6s。

## 思考对 math 红格修复（2372805 + 复测 artifacts/think_latch_20261106.json）

深度彩票根因：梯子探针在 incumbent+2=5 打出 5/5 满接受，但
"近满接受重探索"门栓要求 n≥max_n-1=6 —— 探针永远够不到。慢局卡
N=3 到请求结束，快局与慢局差 38%。修复：门栓 floor 下探到
max_n-2（DMLX_MTP_REEXPLORE_FLOOR 可调）。

复测（思考对 reps=5，前值→现值）：
- math decode 38.5→**46.6** vs omlx 42.3：**-7.0% → +10.2%** ✅
- code 47.1 vs 37.7：**+24.9%**；prose +3.7%
- headline 38.0→**40.5** vs 35.6：+6.4% → **+13.8%**
- 思考对实现全领域无红格。

## "GEMM tile 差距"证伪（2026-11-06 深夜）——v8 tile 早已在分支上

调查 prefill 残差时发现：omlx 的 GEMM 优势（自定义 qmm tile
BM=64/BK=32/BN=64，实测 +4%）**本分支早已移植**——
`src/models/qwen38_qmm_v8.zig`（commit `10cc8f7`，flatten_qmm_v8.py
预扁平化 4813 行 steel header，M≥256 路由，bit-exact）。子代理重跑
run-bench-prefill-v8：7 个投影 shape 1.045-1.123x，dmlx tiled ≈
omlx tile（±2% 噪声内）。所以 prefill GEMM 从未落后——今日残差
-0.2~0.3s 全部是非 GEMM 散项（conv/tail 已清）+ 噪声。

子代理新增的冗余路由层（M≥1024 再路由到同一 kernel）已回退；
功能与 harness 都是重复建设。教训：开工前先 grep 现有 kernel 目录。

另一个被证伪的假设：MLX 运行时 JIT **不能**解析
`#include "mlx/backend/..."`（custom_kernel.cpp 只拼接扁平化
utils 文本，无 include 搜索路径；python 侧的"成功"是 lazy eval
没编译的假阳性）——v8 当年的预扁平化是必要的。

## 抖动治理终局 + Soft-MTP/pi-attn 评估(2026-11-06 深夜)

**抖动归因定论**(探针 DMLX_PREFILL_TRACE,commit 36eda65):
HTTP 墙钟方差 ≈ 引擎内部方差,host 侧增量恒定 ≤30ms —— 抖动 100%
在 GPU 执行内部(热/功耗/带宽),非代码可调度部分。三天数据 MTP
0.59/0.25/0.48、plain 0.33/0.53/0.17,模式间大小关系跨会话翻转,
omlx 0.32 同带。"dmlx 抖动更大"不成立,是采样时机差。无修复项。

**Soft-MTP 评估(~/work/code/Soft-MTP)**:推理侧 = 经典 Leviathan
speculative sampling(min(1,p/q) 接受 +(p-q)+ 重采样),dmlx 早已实现
(engine_loop.zig mtpAcceptProb/mtpResampleAdjusted,温度>0 无损)。
其增益全在训练侧(KL 梯度恢复 trick),与我们"不重训"定位冲突,不适用。

**pi-attn 评估(~/work/code/pi-attn)**:CUDA 专用(sm_80/89),核心
价值是 bitwise 确定性(fold-group attention 程序、row-invariant GEMM)
而非速度。移植到 Metal 是自研 kernel 大工程,无吞吐收益;若将来做
"确定性模式"差异化特性可再议。

## AV 接受率估计器评估(2026-11-06 深夜)——早退证伪,Phase 2 不做

缘起:vLLM 2026-10 PR #52228(Adaptive Verification 在线估计器,
logistic 回归 σ(ω·logit(q_max)+β_i),IRLS 在线拟合,免训练)。
评估是否移植到 dmlx 的 MTP 草稿链。

**Phase 1(DMLX_MTP_AVTRACE,本 commit)**:greedy GPU 链逐步从
coarse head 精确 rescore 提取 (l_max, top1-top2 margin) 特征,verify
后按 vLLM 规则打标签(首个拒绝位之前=1,拒绝位=0),写 JSONL。
4 prompt × 5 reps × 128 tok 采集 2178 条标注。

离线拟合(标准化特征,共享斜率+每位置截距,IRLS):
- **判别力优秀**:pooled AUC 0.918(vLLM 报 0.834),logloss 0.269,
  margin 特征权重最大(3.73 vs lmax 0.70,标准化后)
- **但早退模拟全线亏损**:τ=0.1..0.7 扫参,最好 +0.1%,普遍 -1~-11%。
  原因:我们 greedy+MTP 头的每位置接受率 0.76-0.96,survival 很难塌到
  阈值以下;draft 步成本(2-10ms)相对 verify(82-148ms)和被放弃的
  已接受 token(每个 ~25ms)太小,省一步不抵丢一个 token。
- vLLM 自己也有同样 caveat:"a smaller fixed length often outperforms
  AV"。他们的收益场景是 batch=64 compute-bound 裁 verify 宽度,与我们
  单请求带宽受限场景无关。

**结论**:早退(Phase 2)不做,EV 不成立。估计器唯一残余价值是给深度
控制器的 E[t] 模型供预测 p̂(解决跨深度证据陈旧问题),但需对未观测
深度外推,预期收益小,缓议。AVTRACE 作为诊断工具保留(默认关闭,
开销可忽略:64 元素 sort/步)。

## SpecExtend 前提实测(2026-11-07)——B 证伪,不适用

问题:我们的 MTP 头在长上下文是否像 EAGLE 系 drafter 那样退化
(论文:EAGLE-3 在 4K 后 τ 4.65→1.82)。方法:MTP server,重复
filler 词构造 1K/4K/8K/16K prompt,greedy 128 tok,每档 3 发,
读 server 日志的逐请求接受率:

- 1K: 52.0/50.0/44.9(均值 ~49%)
- 4K: 53.3/54.9/52.8(~54%)
- 8K: 49.2/48.0/53.6(~50%)
- 16K: 50.0/48.9/63.3(~54%)

接受率完全平坦(条件接受率 p1 稳定 0.71-0.87)。厂商 MTP 头训练
覆盖了长上下文,SpecExtend/CMR 针对的问题在我们这里不存在。
verify 时间随上下文增长(87→272ms/round)是 attention 成本,与
draft 质量无关。CMR 类方案不修不存在的问题,关闭。
caveat:filler 词内容只压 KV 长度不压语义检索;长推理(32K 生成)
场景未覆盖,但 16K 已远超 EAGLE-3 崩溃点(4K),前提已足够证伪。

## NPUMoE/ANE 方向 spike(2026-11-07)——D 证伪,不做

方法:scripts/bench_ane_gemm.py(coremltools 9.0,~/venvs/dmlx-ane
py3.13;cmp venv 的 py3.14 无 coremltools native wheel)。CoreML FP16
静态 matmul,CPU_AND_NE,M=2048,7 个 prefill 投影 shape vs dmlx v8
qmm 同 shape 实测(run-bench-prefill-v8,本机同日下午):

| shape | CoreML FP16 | dmlx v8 4bit | 比 |
|---|---|---|---|
| gdn_qkv | 38.8ms | 31.4ms | 0.81x |
| gdn_z | 24.0 | 19.0 | 0.79x |
| gdn_out | 34.8 | 18.9 | 0.54x |
| attn_q | 46.1 | 37.8 | 0.82x |
| attn_o | 34.6 | 18.8 | 0.54x |
| mlp_gate | 65.2 | 53.1 | 0.81x |
| mlp_down | 359.3(疑 fallback) | 53.4 | 0.15x |

加权全 pass:CoreML 33.1s(2.28 TF/s)vs dmlx 11.0s(6.75 TF/s)。
即使修掉 mlp_down 异常、扣掉 fp32 I/O cast 开销,天花板 ~5.6 TF/s
FP16 仍低于 4-bit qmm 的 6.75。另有结构性成本未计:CPU↔ANE 同步、
routing/top-k 留 CPU、GDN 层(64 层中 48 层)CoreML 无算子。

结论:ANE 的价值是相对 CPU 基线(NPUMoE 论文的基线正是 CoreML
CPU),不是相对调优 GPU;能效场景另说,但对"prefill 反超"目标
无益。方向关闭,不用 CoreML/ANE 做 GEMM 加速。

## 跨请求内容记忆(class-memory)——三次迭代证伪,默认关闭(2026-11-07)

动机(engine_loop.zig trendGatingOff 的 postmortem):区分"坚持"与
"放弃"需要超出本请求前 10 轮的信息——内容类型的先验。code 类付
~33% 探针税(15/45 轮在已证伪的 N=5/N=7),请求内自适应到顶。

实现(opt-in,DMLX_MTP_CLASS_MEMORY=1;置信门限
DMLX_MTP_CLASS_CONFIDENT,默认 2):
- src/engine/content_class.zig:prompt 文本启发式分类
  code/math/count/prose/general(错分代价低:种子 0.9/轮衰减,
  ~10 轮内被活证据冲掉;general 不读不写)。
- MtpDepthController 持久化 per-class 记忆:请求结束回写 p_i 曲线
  EMA + 前半/后半接受率差(rising 趋势);resetForRequest(class)
  按类播种 p_i(权重 3.0 轮当量);类趋势替代请求内 trend 选择
  give-up 比率(flat→紧 1.08/1.04,rising→松 1.15/1.10)。

三个机制变体,四场交错 A/B(dmlx vs dmlx-classmem,reps 3 ×
reps-prompt 3,nonce,artifacts/classmem_ab{,_2,_3,_4}_20261107.json):

- v1 仅播种:四域中位数全持平。归因(逐轮轨迹):种入的 p_i 让
  code 深层臂得分"不够好也不坏"(28.7 vs 29.0 ms/tok),早期退出
  阈值 1.15 不触发,9 轮 explore 照跑,探针税未省。
- v2 +confident-flat 免探:math +6.3%(种子+rising 判据帮 math
  停深层),但 count -7.7%——免探拿掉了托底的 9 轮深轮,argmin
  想爬 7(26.8 vs 29.9)却被 hysteresis 阈值 26.91 挡一根头发丝,
  卡 N=3 达 24/30 轮。
- v3 +confident 类直接以(记忆 p_i × 携带成本)argmin 播种
  incumbent:第一场 prose +9.7%/math -5.6%/code -2.5%,第二场
  (复跑)prose +0.3%/math +20%(基线 math 抽到慢模态 33.9-44.6
  的双峰彩票)/code -1.6%/count 持平。

结论:没有任何一个变体在四域上给出可复现的一致方向性收益;
prose 的 +9.7% 不能复现,math 的大幅波动是已知慢模态彩票而非
机制效应。128-token 请求尺度上,请求内自适应(0.9 衰减 ~4 轮
有效窗 + explore 9 轮)已经捕获了可得的几乎全部——"内容类先验"
省下的探针税在 tok/s 上兑现不出来。按负结果处理:代码保留为
opt-in(与既有 DMLX_MTP_* 死方向开关同一约定),默认关闭,
不再迭代。剩余差距回到清单第 1 项(KV cache 量化,长上下文
verify 成本 87→272ms/round 是实测的线性增长)。

## Verify split-KV SDPA(FlashDecoding 式)落地(2026-11-07)

动机:16K 上下文 verify 180-193ms/轮,DMLX_VERIFY_NO_ATTN_CORE=1
诊断显示 attention 核占 ~100-110ms(~55%)。M=1 decode 早有融合
SDPA + 2-pass split(kv>=1024),verify(L=2..8 行)一直走 stock
composed 路径(L*GQA=48 超出向量 kernel 32 行预算)。

实现(src/models/qwen38_attn.zig sdpaVerifySplit):移植 omlx
patches/qwen35_verify_sdpa_split.py 的 `_wide_causal_sdpa`——
每 (q head, KV 分块) 一个 threadgroup 持全部 8 行(4 个 simdgroup
各 64 维),32-key 块在线 softmax,第二个 kernel 按 LSE 合并分块。
硬编 D=256/H=24/HKV=4/bf16(落闸不满足即回退 stock);
`DMLX_VERIFY_SDPA_SPLIT=0` 可关。一次性日志 `[verify-split]`
报落闸原因/engaged。数值等价单测(L=3/8 × T=40/1500 含多分块,
bf16 容差 2e-2)随 473 测试全绿。

测量:
- kernel 级(scripts/bench_verify_sdpa.py,H24/HKV4/D256/L8/bf16,
  kv=16400):stock 63.2ms vs wide 8.0ms,8×,max|Δ|=3e-4。
  注意:stock 的 63ms 主要是 python 侧 composed 路径的 dispatch
  开销,引擎内 eager stream 里 stock 远没这么慢——kernel 微基准
  不能外推到引擎内收益。
- 引擎内 16K(scripts/ab_verify_split16k.sh,逐请求交错 3rep×2臂,
  verify ms/round):ON 108.0/121.0/110.2(均 113.1)vs OFF
  133.8/124.4/123.3(均 127.2)——**-11%**。非交错会话间绝对值
  漂到 143-193ms,只有交错数可信。
- 短上下文 4 域回归(artifacts/verify_split_shortctx_20261107.json,
  dmlx vs dmlx-nosplit):code 40.2/40.3、prose 32.5/32.7、
  math 38.6/39.1、count 38.7/38.5——零回退,默认 ON 安全。

遗留(下一个挖点):attention 核 100-110ms 里 SDPA 只兑现了 ~14ms;
其余 ~85ms 是每层 cacheAppend/转置/rope/gate 等 dispatch 密集小
op(16 层 × ~5 op),方向是把这些融进 kernel 或减少层间同步。

**2026-11-11 复查(三臂实测,scripts/ab_verify3_16k.sh,16K ctx,
逐请求交错 2 rep):** default 138.6/99.9 vs NO_ATTN_CORE 74.1/73.6
(nocore 臂很稳;default 臂 run 间方差 39ms,与已知的跨会话漂移一致)。
attention 核整体真实价值 ~45ms/round——不是 85ms,"小 op" 归因
(barrier 份额外推)再度高估。内部构成:split SDPA ~14ms(KV 读取
带宽地板 ~4ms)、**cacheAppend sliceUpdate 全 slab 拷贝 ~4-5ms**
(2×33MB×16 层 ≈ 1GB/round @16K,随 T 线性增长;同一函数也在
decode 路径,M=1 时每 token 同样 ~1GB,16K decode ~30ms/tok 里
占 ~13%——这是它真正值钱的地方)、rope/norm/gate/转置余量 ~20ms
(未再分解,按 §23 教训疑似大部分是伪影)。
结论:唯一值得动手的是 cacheAppend 的 O(T) 拷贝 → 需要分页/分块
KV 或 in-place slab 写(MLX 数组不可变,函数式 slice_update 必然
全拷贝),即清单第 1 项 KV cache 重构的入口;其余方向关闭。
nosplit 臂 114.7/155.6 vs default 之差在噪声内,split 的 -11% 以
2026-11-07 的交错测量为准。

## 发现:16K prefill 病态(未查)——2026-11-11 复查:不存在,基线错误

原记录(2026-11-07):12000 词 prompt wall ~112s,decode 占 ~7s,而
"2048 tok 只要 1.66s",看似超线性爆炸。**1.66s 基线是错的**:v8 kernel
头注释自己写着 2048 tok prefill wall 是 17.5s;今日实测同 server 路径
1746 tok = 14.7s(8.4ms/tok),13243 tok = 103s(7.8ms/tok),119 tok
= 1.9s(15.6ms/tok,小 L 是 dispatch 地板)。**prefill 从 119 到 13243
token 严格线性,且与 omlx/mlx-vlm 参考值(117-134 tok/s ≈ 7.5-8.5ms/tok)
持平**。112s = 线性 prefill ~103s + decode ~7s,无爆炸。之前观察到的
"qkv qmm 从 ~200ms 崩到 1.2-3.1s" 实为 v8 kernel 按 (m,n,k) JIT 的一次性
编译(QMM_TRACE 里首个该 shape 调用 1878ms,稳态 255ms)。

证据链(全部本机实测):
- 交错 A/B(scripts/ab_prefill_chunk16k.sh,16K,maxtok=8):
  chunk=2048 106.95/103.47s vs chunk=0 103.12/102.80s —— 中性。
- barriered 分段(qwen38-profile --prefill N,N=2048..16384):MLP/GDN
  每翻倍 ×2.0(线性);attn 分段 ×2.6/×3.2/×4.5 是 barrier 制造的伪热点
  (见 §23 教训)——server 内 LAYER_PROF(DMLX_LAYER_PROF=1)实测每 token
  成本与 chunk on/off 无关,恒 ~115µs/token/层。
- MLX fast SDPA 在 D=256/H24/HKV4/bf16、引擎式 slab 切片视图下仍是 fused
  kernel:16K 单层 212ms、峰值内存 0.75GB,16 层 ~3.4s,不是瓶颈。
- QMM_TRACE(DMLX_QMM_TRACE=1,新增于 qwen38_gdn.linearQuantParts):
  GDN qmm 在 M=16384 线性(qkv 268ms/out 255ms/z 169ms)。

chunked prefill 代码保留为 **opt-in 默认关**(`DMLX_PREFILL_CHUNK=2048`;
默认 0=monolithic),唯一真实价值是压峰值内存(monolithic 16K 峰值
53.5GB,>16K prompt 或 48GB 机型可能需要)。一致性单测
(chunked-vs-monolithic last-logits,容差 5e-2 bf16)随套件通过。

遗留真话:prefill ~8ms/token 里 qmm 占大头(~7 TF/s 有效,与 ANE 表
里的 6.75 TF/s 一致),再提速只能动 qmm 本身(超出本次范围)。

## KV cache append in-place spike——中性偏负,默认关,方案 2(分页 KV)不做(2026-11-11)

背景:cacheAppend 的 slice_update 是函数式全 slab 拷贝,16K 下
2×33MB×16 层 ≈ 1GB/token(decode)与 ~1GB/round(verify),账面
~13% decode 税。spike:自研 Metal kernel 把新行原地写进 slab
(`const device` 输入 + const_cast;`mlx_fast_metal_kernel_apply`
是惰性的,必须 asyncEval 哨兵输出才真正入队;全部 kernel 与 eval
共享 default GPU stream,顺序有保证)。正确性:贪心输出四臂 md5
逐字一致。

实测(scripts/ab_kvinplace_16k.sh,16K ctx,MTP 7,逐请求交错 2 rep):
in-place verify 157.1/109.3 vs slice_update 141.4/106.7 ms/round;
wall 112.6/109.3 vs 110.9/108.8s——差异在噪声内且两 rep 都是
in-place 略慢(每次 append 的强制提前 eval 打碎了惰性图融合)。
**拷贝与计算重叠,不占关键路径;拷贝与 SDPA 都随 T 线性增长,
比率在 32K 也不会反转。** 结论:拷贝税是账面假象(§23 教训的又一例),
in-place 保留为 opt-in(`DMLX_KV_INPLACE=1`,默认关),分页/分块 KV
重构的性能动机不成立——它剩余的价值只有 32K+ 容量与 KV 量化挂载点,
等真实需求驱动再做。清单第 1 项按此改写。

## qmm tile sweep(2026-11-11)——v8 (64,32,64) 已最优,tile 维度无空间

背景:prefill qmm 有效 ~6.75 TF/s vs dense bf16 GEMM 实测峰值 69 TF/s
(M4 Pro),想找 kernel 级空间。先把两个测量假象钉死:
- python 侧"stock qmm 33 TF/s"是惰性求值假象(循环里 `o=qmm(...)` 重绑定
  导致前几个输出从未被 eval);sync/持续实测 stock ≈ v8(zig bench 一致)。
- 单次 sync 调用受 GPU 时钟爬坡影响,只有持续负载数字可信。

工作:qmm_v8 kernel 的 BM/BK/BN 模板化(DMLX_QMM_TILE="bm,bk,bn" 实验
开关,entry 改为 template<T,BM,BK,BN>,threadgroup buffer 按
BM/(BK+8)/BN 推导),bench-prefill-v8 加 DMLX_BENCH_TILE_SWEEP=1 扫
omlx 全部 10 个实例化 tile 变体。

结果(M=2048 与 M=16384 × 7 个投影 shape,全部 bit-exact):
**(64,32,64) 在每个 shape、两个 M 点都是最优**,ratio 1.04-1.06× vs
stock;次优 (64,64,64) 仅 ~1.00×;大 tile(64,64,128)跌至 0.73×。
tile 维度零空间,默认不变。

剩余可行方向(未做,有精度风险需 eval 门禁):oq_a8 式 activation
量化 qmm(int8 激活 × int4 权重,omlx 有参考实现
omlx/custom_kernels/quant_matmul/csrc/oq_a8*.metal),预估 1.5-2×
prefill qmm 收益,但需要数值精度评估先行。

## Qwen3.8 视觉(图像输入)支持落地(2026-11-11~12)

分支 glm53-mlx-support,8 任务计划
(`docs/superpowers/plans/2026-11-11-qwen38-vision-support.md`)全部执行完毕,
每任务经 spec+质量双评审。提交链:`22d5671/987ccbb`(loader)→ `6613d61/1c6a47b`
(MRoPE)→ `a6146b8/d32422c`(ViT 塔)→ `212ea38/436da97`(预处理)→
`ab8b567/377e764`(forwardTokensWithVision)→ `2dd62bc/4132d24`(oracle 对拍)→
`0af1edf/3812189`(CLI/server 接线 + MTP rope_delta 传播)。

**什么能用:**
- CLI:`dmlx chat --model ~/models/Qwen3.8-27B-4bit --image <path>`(可重复,
  多图顺序编码)——对合成 fixture 的描述语义正确。
- Server:`/v1/chat/completions` 接受 OpenAI content parts(text + image_url;
  data:...;base64 与本地绝对路径;远程 URL 明确 400;decoded 上限 20MB,HTTP
  body 16MB 使其有效约 12MB)。`scripts/ab_vision_smoke.sh` PASS。
- MTP + 图像:drafter `rope_extra` 在 vision prefill 后传播(`mtpPrefillVision`,
  刻意在 drafter prompt pass 之后设置——prompt 行用原始 offset,delta 可能为负),
  文本 prefill 归零。vision 内容 pooled 接受率 ~47%(p1=0.65,内容类效应,
  非 rope 错位;输出由 verify 保证正确);文本 MTP 接受率不变(87.9%)。

**实现要点:**
- 视觉塔 `src/vision/qwen38_vit.zig`:bf16 非量化(权重直借 checkpoint,
  +~1.3GB 常驻,server 首个图像请求时惰性加载),27 层 ViT,conv3d patch embed
  (权重已是 MLX NDHWC 布局零转置)、host 端 f64 四点双线性 pos-embed 插值、
  2D rotary(merge-block 序)、非因果 SDPA、merger(exact erf GELU;block 内
  tanh GELU;LN eps=1e-6 **无 +1 shift**——那是 RMSNorm 专属约定)。
- 预处理 `src/vision/qwen38_preprocess.zig`:stb_image 解码(vendored v2.30,
  STBI_NO_STDIO,64MB 文件上限)、smart_resize 精确移植(含 Python round
  half-to-even;64×96 图会被 min_pixels=65536 上采样到 224×320——计划里的
  测试断言值曾因此错误,以参考实现为准)、bilinear resize(v1)、
  (c,t,ky,kx) patchify merge-block 序。
- MRoPE `src/models/qwen38_mrope.zig`:`get_rope_index` 图像子集纯整数移植
  (oracle 逐值对拍),interleaved selector(comptime+runtime 两版互证)。
  带图 prefill 后 decode/verify/MTP 的 rope offset = cache.len() + rope_delta
  (delta 默认 0,文本路径逐字不变)。
- 接线:`VisionOps` vtable(generation.zig,模型无关);adapter 惰性建塔;
  HTTP fiber 与 engine fiber 共享 MLX ctx 的竞态用 adapter 级 pthread mutex
  关闭(所有触 ctx 的 op 持锁;并发首图请求实测塔只加载一次)。

**Oracle 门禁(mlx-vlm 对拍,`zig build test-qwen38-vision-oracle`,独立可执行
——27B 加载会扰动同进程单测;产物 artifacts/qwen38_vision_oracle/ 由
`scripts/qwen38_vision_oracle_dump.py` 生成,gitignored):**
- tower features cos **0.99974** ≥ 0.999 ✅(参考塔自身 bf16-vs-f32 仅
  0.99934,我们已在参考自身噪声内;patch embed/pos/rope 表 bitwise 一致)
- position_ids / rope_delta 精确一致;cos/sin max_abs 1e-6
- merged embeddings 文本行 bitwise;图像行 min cos 0.997
- logits_last cos **0.99717**,门禁按证据放宽至 ≥0.995(计划原值 0.999 不可达:
  参考栈自身 fused-vs-naive GDN 单 flag 差异即 logits cos 0.99940 < 0.999;
  同输入下 Zig LM 0.99917,残差是 mlx-c 0.7.0 vs python-mlx 0.32.4 kernel
  数值差,非逻辑错误)

**已知限制(v1):** 无 video(248057 仍拒绝)、deepstack 不支持(该 checkpoint
为空)、多轮消息中的图像并入最后一条 user 消息、guided decoding + vision 未验证、
bilinear vs 参考 bicubic resize(fixture 无需 resize,64×96 上采样单测覆盖
resize 路径;若未来 parity 失败先换 bicubic 16-tap)、视觉塔 bf16 +~1.3GB 常驻、
图像逐张顺序编码。

### 视觉性能小杠杆收尾(2026-11-12)

测量先行结论(scripts 见下,M4 Pro,~30 组实测):
- TTFT 残差不在 LM 视觉路径:warm 后 vision-prefill ≈ 同长文本 prefill
  (mrope/merge 稳态开销 ~0);残差 = 塔 (~10-45% 慢于参考) + 已知文本
  prefill 速率差(~5%,与视觉无关)。
- **杠杆 2(drafter rope 约定)证伪**:mlx-vlm 的 MTP drafter 本来就不
  应用 rope_delta(qwen3_5_mtp.py 用纯 1D arange positions)。A/B
  (`DMLX_MTP_VISION_DRAFTER_DELTA=0/1`,scripts/ab_vision_drafter_delta.sh):
  接受率两臂完全相同(45.1%, 79/175, p_i 逐位接近)。视觉接受率是内容
  绑定的,策略侧无空间;delta 传播保留(更正确且无副作用)。
- **杠杆 1 落地(commit 75ed0f4)**:ViT block 经 mx.compile(shapeful,
  每 patch 数 N 一次 trace;shapeless 因 slice workaround 无法推断输出
  shape 而失败)编译,eager/编译共享同一 `blockCore` 实现。塔
  1016→797ms @3072 patches(-18~25%,≈mlx-vlm 参考 813ms);oracle
  tower cos 不变(0.99973569);eager/compiled 端到端输出 md5 逐字一致。
  kill switch `DMLX_VIT_NO_COMPILE=1`;compile/apply 失败一次性回退 eager。
- **附带真 bug(commit 82a1aee)**:mx.compile 的 tracer/eval 用当前线程
  默认 stream(transforms.cpp),塔前向跑在 HTTP worker fiber 上直接报
  "no Stream(gpu,N) in current thread"——且首次验证时静默回退 eager
  造成假绿。修复:fiber 上 `mlx_set_default_stream` 指向模型 GPU stream。
  教训:验证编译路径必须确认没有 fallback 日志,字节对拍才可能为空验证。

**最终对比(图像 prompt, temp 0, min-of-2; mlx-vlm 模板少 41 tok ≈0.3s):**

| 臂 | 小图 TTFT/decode | 大图 TTFT/decode | 大图 wall@128 |
|---|---|---|---|
| mlx-vlm / omlx(无投机) | 1.93-2.12s / 14.7-14.9 | 6.32-6.43s / 14.8-15.3 | 10.5-10.7s |
| dmlx 无投机 | 2.12s / 14.6 | 6.83s / 14.5 | 10.9s |
| mlx-vlm + MTP | 1.84s / 25.4 | 6.18s / 25.6 | 11.13s |
| **dmlx + MTP** | 2.15s / **28.2** | 6.84s / **26.2** | 11.69s |

decode 两臂全胜;大图端到端仍略输 mlx-vlm-mtp 5%(11.69 vs 11.13),
差值 ≈ 模板 41 tok(~0.33s)+ 文本 prefill 速率差(~5%),视觉段本身
已持平。vmlx 无需单列——它是 mlx-vlm 的封装壳。
工具:src/bench_vision_ttft.zig(`run-bench-vision-ttft` 分段计时)、
scripts/ab_vision_drafter_delta.sh、/tmp/bench_vision.py(三引擎 A/B/C)。

### Server API 面对齐补齐(2026-11-12)

对照 mlx-vlm/omlx/vmlx 源码盘点后按性价比补齐(commits
`e017eaa`+`990a7e8` → `03bd3db`+`2cb8541` → `85cc62c`+`a28f3b9`):

- **`GET /v1/models`**:OpenAI 形状,id = model_path basename,created =
  server 启动时间;model id 经 jsonEscape。
- **per-request `top_p`/`top_k`**:chat completions + Anthropic 双端,校验
  top_p∈(0,1]/top_k≥1(400),贯通 serial/streaming/MTP/batched-prefill
  全部引擎路径。
- **`tool_choice`**:auto(默认)/none(真剥离 tools)/required+named →
  明确 400(无强制调用机制,不静默错);Anthropic 侧 auto/none 接受、
  any/tool → 400。
- **`POST /v1/responses` 最小兼容层**(src/server/responses.zig):纯翻译到
  chat 机制——input string/array(input_text/input_image parts,图像走真
  vision 管线)、instructions→system、max_output_tokens(u32 溢出防护)、
  store/metadata 接受忽略;未知/不支持字段全部明确 400(allowlist)。
  响应对象 resp_/msg_ id、usage、status completed/incomplete。
  **流式也支持**:response.created → output_text.delta×N →
  output_text.done → response.completed。引擎错误映射 HTTP 500,
  请求错误 400。**真 OpenAI SDK 已验证**(openai 3.49.0,一次性 venv):
  models.list / chat.completions(流式+非流式)/ responses.create(非流式、
  流式、图像 input_image、incomplete+max_output_tokens、不支持字段 400)/
  embeddings(float+base64)10/10 PASS。
- **`POST /v1/tokenize`(+ /tokenize)**:复用 chat 同款 BpeTokenizer
  encode(与 HF transformers 逐 id 对拍一致,含多语言 golden 用例);
  无 chat 模板;>1MB 拒绝;add_special 对 Qwen BPE 是 no-op(文档化)。

单测 454→**525 passed / 2 skipped / 0 failed**。已知未修(pre-existing,
与本次无关):SSE 中途断连偶发 segfault(疑似 keepAliveLoop 竞态);
tool_calls 的 arguments JSON 转义缺陷;zig build test 的 --listen=-
runner 间歇假失败 + test-exact-q4-producer 1% 计时门槛并发下偶超。

剩余 API 缺口(未做,ROI 递减):embeddings/rerank、图像生成/音频、
Ollama 兼容、metrics/cache 管理端点、多模型池。

### embeddings + metrics 落地(2026-11-12)

- **`POST /v1/embeddings`**(commit `e334404`):last-token pooling(post-final-norm
  hidden)+ L2 归一化,raw text 无模板;batch ≤32/1MB;float 与 base64 两种
  encoding_format;非 qwen38 适配器 → 501 embedding_not_supported。
  **线程模型是重点**:MLX Metal backend 的 command encoder 是线程局部的,
  HTTP fiber 上跑 backbone 前向必崩(vision 塔是例外)——新增
  `src/engine/embed_queue.zig` MPSC 队列,embeddings 前向全部在 engine 线程
  执行,fiber 阻塞等 done 标志,shutdown 时 pending 任务统一失败。
  实测:dim 5120、norm≈1、cos(cat,dog)=0.68 > cos(cat,photosynthesis)=0.31、
  重复调用 bit-identical、与 chat 交错互不影响。
- **`GET /metrics`(+ /v1/metrics)**(commits `478ddf1`+`dfd5c233`):
  Prometheus 文本格式;requests_total{endpoint,status}、
  request_duration_seconds_sum/count、generation/prompt_tokens_total、
  active_requests、uptime、mtp drafts 接受计数。评审后修正:子处理器
  (responses/anthropic)的 400 原先被记成 200——status_out 出参修复;
  token 钩子补齐 anthropic/responses-streaming/embeddings 路径。
  实测计数与发出的请求逐条一致。
- 图像生成不做:dmlx 的 Flux 管线是 stub(无文本编码器/权重加载/VAE 解码),
  见 src/main.zig runImageGen——那不是 API 面缺口,是能力缺口。

### omlx API 对齐 + 遗留问题清扫(2026-11-13)

**omlx 对齐批次**(`6f27879`+`43505e2`,549→551 tests):
- `POST /v1/completions`(legacy 裸文本补全,无模板,string|数组 batch 串行,
  SSE 流式,vision token 拒绝继承)。
- `POST /v1/detokenize`(+别名):与 tokenize 精确往返(用全序列 decode,
  不受逐 token 丢空格影响)。
- `POST /v1/messages/count_tokens`:与真实 chat 请求 usage.prompt_tokens
  **逐字一致**(58/78 实测);图像按 smart_resize pad 数计(不走塔)。
- `GET/DELETE /v1/responses/{id}`:256 条有界内存 store(pthread mutex),
  store:false 不保留;**失败响应也保留**(含非流式——评审抓出的遗漏)。
- `GET /api/status`:model/uptime/active/requests_total。
- 不做(架构/能力限制):rerank(无 reranker 模型)、decisions/systemone
  (omlx 特有)、多模型 load/unload(单模型架构,http.zig 留有挂点)。

**遗留问题清扫(全部真凶修复,非症状):**
- **SSE 断连 segfault**(`ccded80`+`bfce9a6`):三个叠加根因——①engine 线程
  在 handler 因写失败 unwind 后继续向已释放的 CompletionSignal deliverToken
  (UAF);②全服务器 socket 写无 SIGPIPE 防护;③keepalive fiber 借用 handler
  栈帧。修复:abortStream(cancel + drain 到 engine 完成才 deinit,
  chat 与 responses 两条流式路径全覆盖)、SO_NOSIGPIPE、keepalive 原子停止
  +Future join。回归脚本 scripts/repro_sse_abort.sh(40 次断连存活)。
  **残余**:cancel 只在 dequeue 生效,in-flight 请求仍生成到 max_tokens
  (引擎内取消是 engine/ 的后续课题)。
- **tool_calls arguments JSON 转义**(`3808559`):id/name/arguments 全部
  过 jsonEscapeInto,arguments 保持 string 型(OpenAI 约定)。
- **zig build test 假失败**(`76ab670`):真因是 zig 0.16 build_runner 对
  任何 stderr 非空的 step 都打印 "failed command"(即使成功)——库代码的
  std.log/std.debug.print 在测试里输出。全部按 builtin.is_test 门控,
  5 连跑全绿。
- **q4-producer 计时 flake**(`60cbf21`):build 图排序,重计时步骤排到
  大测试二进制之后;阈值不动。
- **CLI --temperature 0.8 sentinel**(`5396050`):flag 改 Optional,
  显式 0.8 不再被重映射成推荐档位。
- **glm53 loader 泄漏 + layer_meta double free**(`217ae2d`):错误路径
  errdefer 补全;double free 实修(ExpertStreamProvider 统一持有)。
- **流式丢空格**(`357600c2`):新增 src/tokenizer/streaming.zig
  StreamingDetokenizer(累积 decode + 只发到最后一个完整 UTF-8 边界的新
  后缀;final flush),所有流式产生者(chat/completions/responses/DSV4/
  native)统一走它。拼接 deltas == 非流式 decode **逐字节一致**(单测 +
  三端点实测)。修复前缀稳定性的正确性依据:BPE decode 链是 append-单调的。
- 单测总数 **555 passed / 3 skipped / 0 failed**。

---

## CLI surface cleanup (2026-11-14, v0.0.8+)

Distribution and model management landed: `make bundle` self-contained
tarballs (scripts/make_bundle.sh), tag-triggered GitHub Releases
(.github/workflows/release.yml), Homebrew tap (zouyee/homebrew-tap),
`dmlx pull` (registry in src/catalog.zig, curl-based resumable downloads,
LFS sha256 via HF tree API `lfs.oid`), `dmlx doctor`, `--model` alias
resolution for serve/chat/benchmark/evaluate, build-time version injection
(git describe via build.zig build_options; root.zig no longer hardcodes).

Deferred decisions:

- **`dmlx convert` is hidden from `--help`** (command still works). Its
  HF→MLX path shells out to `python3 -m mlx_lm.convert`, which conflicts
  with the "no Python at runtime" positioning. Decide: (a) keep hidden and
  document as a developer tool requiring mlx-lm, or (b) reimplement the
  conversion natively. Recorded here so the flag is not "rediscovered" as
  a regression.
- **`dmlx image-gen` is a stub**: parse/validation exist, but the pipeline
  uses a default FluxConfig and does not load a real checkpoint. Either
  hide it like convert or finish the loader integration before advertising.
- `dmlx pull --source modelscope` is parsed but rejects with
  "not supported"; add when domestic-mirror demand shows up.
- Non-LFS files in pull are size-matched only (HF gives no digest for
  them); switch to git blob sha1 (tree API `oid`) if tamper-evidence for
  tokenizer/config files ever matters.

---

## Qwen3.8 prefix snapshot reuse (2026-11-16, `fc9cb82`)

The Qwen3.8 serving model (`vtable_serial` path) bypassed the generic
prefix cache entirely, so every non-continuation prefill rebuilt full
KV+GDN state. Agent harness workloads (one growing `messages` array per
session) paid full prompt prefill on every turn.

What landed:

- `Qwen38AttnCache.deepClone` / `Qwen38GdnCache.deepClone` (ops.copy +
  eval of the KV / conv / ssm slabs).
- `Qwen38ServingModel` keeps an LRU list of `PrefixSnapshot{prompt_tokens,
  caches, logits, hidden_all?}` entries, capped by `DMLX_QWEN38_PREFIX_SNAP`
  (default 4, 0 disables). After a full prefill the state is snapshotted;
  the next prefill finds the longest exact token-prefix match and only
  prefills the suffix (`forwardTokensCoreCont(..., continuation=true)`).
  Full-prefix hits replay stored logits with zero compute. `capture=.all`
  snapshots additionally retain `hidden_all` so MTP drafter priming still
  works; prefix+suffix hidden rows are concatenated on restore.
- Exclusions: vision requests, and any path that is not
  `last_logits_only` non-continuation prefill.

Measured (Debug build, ~2.2k-token multi-turn agent conversation):

- Repeat of the same 2k request: 16.58s → 0.02s (full-prefix hit).
- Simulated agent turns (`messages` appended): turn1 20.79s → turn2
  0.47s (~44x) → turn3 0.52s, with correct conversational continuity.
- Unrelated short session correctly falls back to full prefill.

Notes / follow-ups:

- Snapshot store does a synchronous deep copy + eval; turn 1 costs ~2-4s
  extra at 2.2k tokens. Could move to asyncEval or copy only the valid
  `len_` rows instead of full slabs.
- Memory: ~0.9GB per snapshot at 20k tokens of attn KV; default cap of 4
  bounds it, tune down on tighter budgets.
- Text-level prompt extension (string concatenation) does NOT hit — token
  boundaries shift. Agent `messages` appends hit because `empty_think`
  makes turn N's generation prompt token-identical to turn N+1's
  assistant opening.
- Snapshot path verified on Debug build; ReleaseFast not separately
  re-measured. `DMLX_QWEN38_PREFIX_SNAP=0` off-path not benchmarked.
- Streaming speculative decode (MTP under SSE) remains deferred.

---

## Streaming MTP (2026-11-16, `d9ce888`)

Streaming requests bypassed MTP: `--speculative-mtp` only applied to the
non-streaming path, so SSE clients (agent harnesses) got plain decode.

What landed:

- Dispatch (`engine_loop.zig`): streaming requests route through
  `tryMtpRequest` when the model has MTP (vision requires drafter
  `prefillVision`, else plain streaming fallback).
- `MtpStreamer` sink inside `processMtpRequest`: every emitted token (first
  token, accepted drafts, next-sample, plain-decode fallback) is delivered
  through the existing `StreamCallbackCtx`, so stop-token text suppression,
  incremental detok, stop-string detection, and finish reasons are
  identical to `processStreamingRequest`. Tokens commit k+1 per round, so
  each is held as pending until the next arrives; the last carries
  is_done, with `deliverDone` fallback on early cancel. Stop-string
  matches now also early-exit the round loop.
- Verified: streamed deltas concatenate byte-identically to non-streaming
  (temp=0), finish_reason=stop, depth controller + acceptance stats active
  on the streaming request; TTFT additionally benefits from prefix
  snapshots (repeat prompt streams ~instantly).

Note: `zig fmt` mangled nothing, but watch an earlier edit mishap — a
duplicated `processGuidedRequest` docstring was removed in the same
commit.

---

## Snapshot store cost trimmed; router hardening (2026-11-16, `13f8e58`)

- `Qwen38AttnCache.deepClone` copied the whole KV slab (capacity). After a
  cache grew large, snapshotting a short prompt copied multiples of the
  live data — the earlier 2-4s turn-1 store overhead. Now slices slabs to
  the first `len` rows before copying (restored caches regrow via the
  existing doubling append). A/B at ~6.3k prompt tokens: 54.17s with
  store vs 54.68s with `DMLX_QWEN38_PREFIX_SNAP=0` — store cost is within
  noise. The off-path was also validated live.
- `scripts/router.py`: `_proxy` now catches BrokenPipeError/
  ConnectionResetError (client disconnect mid-stream) instead of dying
  with a traceback; URLError still propagates so the cloud→local
  fallback works.
- Remaining follow-up from the prefill sprint: snapshot memory at very
  long prompts (>8k) not yet stress-measured; ReleaseFast rebuild of the
  snapshot path not separately benchmarked (Debug numbers throughout).

---

## ReleaseFast re-measure + large-prompt snapshot memory (2026-11-16)

Follow-up closure of the prefill sprint's deferred items, on a ReleaseFast
build (Debug numbers were used throughout the sprint):

- Prefill throughput: 123 tok/s at ~10k prompt tokens (ReleaseFast), in
  line with the earlier 120-131 tok/s band. 9,923-token cold prefill
  80.4s; turn-2 prefix hit (9,923/9,946 cached) 8.7s (~9x).
- Streaming parity re-verified on ReleaseFast (deltas == non-streaming
  bytes, finish reasons correct).
- Memory, measured with `footprint` (ps RSS is useless here: weights are
  mmap'd and GPU buffers are IOAccelerator): model+drafter idle is 23GB;
  with 4 snapshots resident (~50.5k total tokens) footprint reaches 36GB.
  Snapshot content theory: attn KV 64KB/token (16 attn layers x 4 KV
  heads x 256 dim x bf16 x K+V) + GDN conv/ssm state ~0.1-0.3GB per
  snapshot + hidden_all for capture=.all (138MB at 13.5k) -> ~1-1.2GB per
  large-prompt snapshot. The 13GB measured delta exceeds the ~5GB
  content estimate; the remainder is MLX pool retention/fragmentation.
  Practical guidance: default cap 4 is fine at 48GB with Qwen3.8 alone;
  set DMLX_QWEN38_PREFIX_SNAP=2 when sharing the machine.
- Expected-behavior caveat observed: with the cap at 4, a burst of
  distinct large prompts evicts earlier snapshots, so a "repeat" of an
  older prompt re-pays full prefill (an apparent non-hit is LRU
  eviction, not a bug).

---

## 42k-token end-to-end context test (2026-11-16)

First long-context validation beyond 13.5k (ReleaseFast, snapshots on):

- 42,373-token cold prefill: 397s @ 107 tok/s (some degradation from the
  123 tok/s seen at 10k; quadratic attn layers start to matter), answer
  correct.
- Turn-2 prefix hit: 13.2s (~30x vs cold).
- Memory (footprint): idle 25GB -> +11GB with one 42k snapshot resident
  (content theory ~3.3GB: KV 2.7GB + hidden_all 0.4GB + GDN ~0.2GB; the
  extra is MLX pool retention). 48GB machines should use
  DMLX_QWEN38_PREFIX_SNAP=2 (or 1) when expecting 40k+ prompts.
- The model config declares 262,144 positions; nothing in the vtable_serial
  path caps length (the 8192 clamp in server.zig applies only to the
  legacy MLX engine's KV config).

---

## DeepSeek Harness (dsh) integration (2026-11-16, `d039d51`)

dsh 0.2.2 drives dmlx through its pi-ai multi-provider adapter as a
hand-declared OpenAI-compatible gateway (profile patch under
~/.dsh/profiles/*/cordis.patch.yml; recipe now in llms.txt). Two
Node/undici-induced server bugs fixed on the way:

- Case-sensitive `Content-Length` matching made the request reader treat
  undici requests as bodiless (lowercase header names) -> truncated JSON
  -> invalid_json 400. Now case-insensitive per-line lookup.
- Strict chat JSON parsing rejected pi-ai's extra fields
  (stream_options/store) and it only sends max_completion_tokens; parser
  is now ignore_unknown_fields and honors max_completion_tokens as the
  max_tokens fallback.

Verified: one-shot answer and a bash/write tool-calling task through
`dsh headless` against Qwen3.8-27B-4bit. Note pi-ai requires an
apiKeyEnv credential reference even for keyless local routes
(DMLX_LOCAL_KEY=local works).

## Token-prefix-stable serving: HTTP token cache + MTP verify batching (2026-11-16)

Two fixes from the dsh multi-turn latency investigation:

- **Root cause of "every turn pays full prefill"**: the KV prefix snapshot
  (`fc9cb82`) matched on exact token prefixes, but re-tokenizing the
  rendered chat prompt each turn is not prefix-stable — BPE merges across
  the old boundary, so the last token or two of the shared text differ and
  the longest-prefix match fails outright (observed: `hit=false` with a
  2908-token snapshot vs a 2915-token exact-text-prefix follow-up).
  Fix: `tokenizeWithPrefixReuse` in `src/server/openai.zig` caches the last
  4 rendered prompt strings + their token arrays (spinlock-guarded, LRU);
  a new request reuses the cached tokens for its string-prefix and encodes
  only the new suffix. The suffix decodes to the same text (valid
  tokenization, possibly split differently at the seam) and the prefix is
  byte-identical, so the KV snapshot now hits on every agent-loop turn.
  Measured on a ~2.9k-token 3-turn conversation: turn 2 prefill 23.5s ->
  2.4s, turn 3 -> 1.7s (only ~34 suffix tokens prefilled per turn).
- **MTP verify batched logits fetch** (`src/engine/engine_loop.zig`):
  non-greedy rejection rounds previously pulled verify rows one at a time
  (one sync each); all N+1 rows (accepted + bonus/resample) are now
  gathered up front and submitted with a single `asyncEval` alongside the
  draft logits. Also added a defensive `synchronize` after MTP prefill.
  Steady-state long-context MTP decode holds ~130-180 ms/round at 15.6k
  context (~60 tok/s at 100% acceptance, temp=0).
- Note: the per-request first MTP round still shows a one-off ~3s spike at
  long context (temp>0 path); MEMROUND shows it is not an allocation event
  (memory flat across rounds), root cause still open.
- dsh image input fixed on the client side: the pi-ai model declaration
  needs `input: [text, image]` (default is text-only) — added to all three
  dsh profile patches. dmlx's Qwen3.8 ViT path already accepted
  `image_url` parts.
- Build gotcha: an *empty* `MLX_C_PREFIX` in the environment resolves to a
  relative `lib` path and fails the build with `unable to open library
  directory 'lib'`; unset it or pass `-Dmlx_prefix=/opt/homebrew`.

## Disk-persisted prefix snapshots (2026-11-16 晚)

`DMLX_QWEN38_SNAP_DIR=<dir>`: every in-memory snapshot store also writes
`<dir>/snap_latest.safetensors` (layer caches `l{i}.conv/ssm|k/v`, `logits`,
`hidden_all` when captured, `tokens` + a `kinds` layout string in metadata);
the first snapshot lookup after a restart lazily reloads it into
`prefix_snaps`. Measured: 2908-token snapshot = 378 MB, persist 114 ms;
a restarted server answers a turn-2 request in 2.5 s vs a 22.6 s cold
prefill. Only the latest store is kept on disk (agent sessions reuse one
growing prefix); layer-count/kind mismatches (different model) are rejected
with a warning. Complements `DMLX_PROMPT_DUMP` + `scripts/prompt_warmup.sh`
(body capture + replay warmup) which predates it and stays as the fallback
when persistence is off.

## WebP image input via ImageIO fallback (2026-11-16 晚)

dsh web re-encodes uploaded images to WebP, and stb_image has no WebP
support, so every dsh image turn failed in `preparePrompt` — surfaced
upstream as pi-ai's generic "prompt preparation failed". Added
`src/vision/imageio_decode.m` (ImageIO/CoreGraphics decode to RGB888 via a
32bpp draw + compact) as a fallback in
`qwen38_preprocess.preprocessImageBytes` when `stbi_load_from_memory`
returns null; build.zig links it (plus ImageIO/CoreGraphics frameworks)
into the CLI, lib, tests, and the vision harnesses. Verified end to end
with the failing dsh attachment (webp, 1342x824): correct description in
11.9 s including vision tower load.

## Agent-harness UX: default-on persistence + startup warmup + connect dsh (2026-11-16 晚)

Bundle of changes making `dmlx serve` restart-transparent for harness
users with zero environment variables:

- **Snapshot persistence defaults on for the server**: `server.start()`
  sets `DMLX_QWEN38_SNAP_DIR=~/.cache/dmlx/snaps` via putenv when unset
  (kept out of the model so library tests keep env-only behavior — an
  on-by-default read in the model made every test emit an MLX
  safetensors-open error log). Persist skips snapshots < 2048 tokens so
  small probes never displace the valuable big-prompt entry.
- **Prompt dump defaults on** (`~/.cache/dmlx/last_chat.json`) and is now
  keyed on prompt *tokens* (sidecar `<path>.tokens`), not body bytes — a
  base64 image request is byte-huge but token-cheap and previously evicted
  the 13k-token system prompt. Dump moved from the HTTP read path to
  after `preparePrompt` (both streaming and non-streaming), which is where
  the token count exists.
- **Startup warmup**: `warmupFromPromptDump` fiber replays the dump 3s
  after launch as a one-token non-streaming completion (self-POST via
  std.Io.net), so the snapshot exists before the first real turn. With the
  disk snapshot warm this costs ~1s; cold it pays the prefill in the
  background. Verified: restart -> turn-2-style request in 1.4s.
- **`dmlx connect dsh [--apply]`**: prints the recipe; `--apply` writes
  `~/.dsh/profiles/{web,headless,dsh-tui}/cordis.patch.yml` (backup first)
  with the pi-ai provider (`input: [text, image]`, `maxTokens: 16384`,
  `contextWindow: 40960`), the default model, and — for the web profile —
  the tool enables + welcome-notice dismissal. Launch dsh with
  `DMLX_LOCAL_KEY=local` (pi-ai requires a credential reference).

## Vision prefix snapshots: restore + suffix continuation, images kept in their own message (2026-11-17)

Multi-turn image requests used to re-run the full monolithic vision prefill
every turn (a 16k-token dsh image turn cost ~156 s). Two changes make the
image KV reusable across turns:

- **Prefix snapshots now work for vision prompts**
  (`Qwen38ServingModel.forwardTokensWithVisionImpl`): longest-prefix token
  match restores the post-prefill state; a full match returns the stored
  logits directly (identical repeat: 93 s -> 1.35 s), a partial match runs
  the new `forwardVisionSuffix` — embeds only the suffix tokens, splices the
  feature rows of images whose pads start at/after the boundary, and builds
  MRoPE cos/sin from the suffix slice of the full-prompt position ids
  (attn MRoPE tables use absolute positions, so restored-cache offsets are
  consistent). A boundary that would split an image pad run falls back to
  the monolithic prefill. The monolithic vision path now also stores a
  snapshot (prerequisite for any later hit). `PrefixSnapshot` carries the
  vision prefill's MRoPE `rope_delta` (persisted in the safetensors
  metadata, default 0 for older files) and `restoreSnapshot` re-applies it.
  Verified live: turn 2 -> `hit: 101/145, prefilling suffix` (2.8 s), turn
  3 -> `hit: 145/187` (4.6 s), correct image-grounded answers throughout.
- **Images stay in their own message** (`openai.zig` preparePrompt /
  countPromptTokens): vision blocks were previously collected from all
  messages and prepended to the LAST user message, so adding any turn moved
  the image block and broke token-prefix matching (snapshot could never
  hit). Blocks are now inserted into the message the image_url part came
  from (`buildVisionInserts`), which is both more faithful to the chat
  template and what makes multi-turn prefix reuse possible. Single-message
  requests render identically to before.

Debug aid: `DMLX_SNAP_DEBUG=1` logs the first-mismatch token index when a
stored snapshot fails to prefix-match.

## serve: default max_tokens 256 -> 16384 (2026-11-17)

Every OpenAI request is clamped to the server's per-request ceiling
(`openai.zig` `@min(mt, server_config.max_tokens)`), and the ceiling
defaulted to 256 — dsh asked for 16384 and got silently truncated at 256
tokens, surfaced in the harness as "已达到输出 token 上限回答被截断"
(finish_reason=length). Raised the default in both `ServerConfig` and the
`serve` CLI command (help text updated); `--max-tokens` still overrides.
Verified: 1200-token request now completes with finish_reason=stop at 692
tokens. CLI `dmlx chat` default (256) is unchanged.

## streaming: live tokens for tool-enabled requests (2026-11-17)

Root cause of "choppy" agent-harness output: any request carrying `tools`
took the `buffer_for_tools` branch and flushed the ENTIRE generation as one
SSE chunk (a tool call is only recognizable once complete), so dsh — always
tool-enabled — showed nothing until the reply finished (3 chunks for a
466-token reply). `handleStreamingCompletion` now streams content live and
only buffers while the output can still become a tool call: `.deciding`
holds the first few bytes while they match the family open marker (qwen
`<tool_call>`, llama `<|python_tag|>`, deepseek `<|tool|>`), `.streaming`
flushes everything but a rolling marker.len-1 tail (a marker beginning
mid-reply is caught, prose before it streams as content), `.buffering`
accumulates a detected call for end-of-reply parsing into
delta.tool_calls. Families without a reliable marker keep the old
full-buffer behavior. Verified: dsh-style 18k-tool-prompt reply now
arrives as 465 chunks (p90 gap 134 ms) at 17.7 tok/s; a forced tool call
still returns a single delta.tool_calls chunk with finish_reason
"tool_calls".

Also: at 18k context, `--speculative-mtp 3` beat 7 (18.2 vs 15.3 tok/s —
verify cost scales with draft depth at long KV), so the server now runs
with cap 3.

Follow-up fix to the hybrid tool streaming: the rolling holdback split
flushes at arbitrary byte offsets, which cut multi-byte UTF-8 characters
across chunks (CJK output arrived as U+FFFD replacement garbage whenever
tools were attached), and the deciding->streaming transition left the
already-buffered prose stranded in `buffered` (never flushed). Flushes now
back off to a UTF-8 codepoint boundary and the transition moves the
decided prose into the holdback. Verified: CJK poem with tools attached
streams intact; tool-call and no-tool paths unchanged.

## reasoning_content split: thinking on its own SSE channel (2026-11-17 午)

Agent harnesses showed the model's think block inline with the answer
("思维链与输出混在一起"). Root cause: with thinking enabled the Qwen
ChatML generation prompt opens "<think>\n" and everything the model
produces — reasoning AND answer — went out as delta.content. (The
DMLX_CHAT_EMPTY_THINK empty-block suppression did not reliably stop this
27B from reasoning, and when it did fire it just made the reasoning
appear untagged.) The server now splits at the first "</think>": text
before streams as delta.reasoning_content (DeepSeek/OpenRouter
convention, rendered collapsible by harnesses), text after is the content
path (tool-call buffering/marker watch unchanged, applied post-think;
reasoning chunks bypass the tool buffer). Splitting handles tags split
across tokens and never cuts multi-byte UTF-8. Non-streaming responses
split into message.reasoning_content + message.content, and tool
detection runs on the post-think content only. Serve now runs WITHOUT
DMLX_CHAT_EMPTY_THINK so the think block is well-formed. Verified:
reasoning/answer split cleanly in streaming + non-streaming; forced tool
call still returns a single delta.tool_calls chunk.

## MTP catch-up: replay-free commit + prenorm chain by default (2026-11-17 午后)

Head-to-head vs omlx (same M4 Pro, Qwen3.8-27B-4bit, MTP): our decode was
19.5 tok/s vs their 28.6. `scripts/mtp_round_decompose.py` showed the gap
was NOT draft speed or verify cost — it was conditional acceptance:
omlx's depth profile is flat (d1-d4 = 72-100%) while ours collapsed with
depth (p1..p4 = 0.64/0.34/0.11/0.11 on prose). Two pre-existing A/B
toggles fixed exactly that and are now DEFAULTS:

- **Replay-free commit** (`DMLX_MTP_REPLAY=1` restores the old path): the
  commit no longer replays accepted drafts through the drafter with the
  target's verify hidden rows; the drafter keeps its own chain states
  (bare truncation). The replay was misaligning the drafter cache —
  removing it took p1/p2 from 0.64/0.34 to 0.97/1.00 on code.
- **Pre-norm chaining** (`DMLX_MTP_NO_CHAIN_PRENORM=1` restores): each
  draft step chains on the pre-final-norm hidden, same distribution as
  draft 1's input, lifting deep-draft acceptance (p3/p4 ~0.11 -> 0.7-0.9).

Measured after the flip (temp 0.6, short prompts): code 19.5 -> **29.1
tok/s** (omlx: 28.65), prose 19.6 -> 26.1, math 28.2, count 31.1. dsh
replay (21.8k ctx): snapshot hit intact, reasoning split intact, 17.1
tok/s decode (long-KV verify cost is the remaining long-context gap).
Draft chain cost (26ms/round vs omlx's ~5.6ms) is the next lever.


## DFlash2 block drafter (2026-11-18, dflash2 branch)

z-lab/Qwen3.8-27B-DFlash2 is wired into the MtpOps channel as an
alternative to the sequential MTP head: `DMLX_QWEN38_DFLASH2_DIR` +
`--speculative-mtp 7`, greedy only. Implementation: `src/models/
qwen38_dflash2.zig` (loader / two-tap dynamic conv / 5-layer non-causal
block forward / greedy candidate selector / per-layer KV ring), hidden
taps at backbone layers 5/19/33/47/61 in `qwen38.zig`, adapter in
`model_registry.zig`. Golden parity against the mlx-vlm reference is
token-exact (`scripts/gen_dflash2_golden.py` → `src/models/testdata/
dflash2/`); e2e greedy output is bit-identical to the MTP path.

Perf on M4 Pro 48 GB (realistic_h2h, temp 0): 33.6 code / 26.3
multi-turn / 35.6 prose tok/s, repeat TTFT ~0.15 s. Key levers in
order: KV ring (draft rounds became context-length independent),
4-bit drafter weights (draft 30→25 ms, acceptance unchanged), drafter
context prefix cache (TTFT 12.5 s → 0.15 s).

Verify decomposition (2026-11-18, corrected same day): ~93 ms/round,
GPU-bound — DMLX_VERIFY_LAYER_SUBMIT=0 splits it as 5 ms host build /
94 ms eval, so the 68 ms "host build" is the per-layer submit overlap,
not host cost. Compiled GDN verify would NOT help (see follow-ups).
Predraft machinery is implemented (tentative ring feed, adopt/discard)
but opt-in (DMLX_DF2_PREDRAFT=1): conditioned on all-accepted, adoption
is too rare at ~40% draft acceptance to pay for the build; a
depth-controller-predicted acceptance target could make it profitable.

PRE-EXISTING BUG FOUND (main branch, not dflash2): bare temp-0 decode
is nondeterministic across requests on one server — outputs alternate
between two exact trajectories sharing a ~778-char prefix (fibonacci
prompt, no snapshots). Parity checks must compare against the
trajectory SET, not a single baseline.

Remaining gaps / follow-ups:
- Compiled GDN verify: REJECTED (GPU-bound, see below).
- Sampled drafting (temp > 0): DONE (2026-11-18, 7bedda0). DFlash2 keeps
  the [P,V] f32 block logits and serves them via MtpOps.draft; the
  engine's rejection sampler handles acceptance. temp=0.8 code: 17.8 vs
  13.2 tok/s plain (+35%); acceptance 24-36% at temp 0.8. Vision prefill
  still unsupported.
- pi-adapted LoRA: DONE (2026-11-18). `DMLX_LORA_ADAPTER` merges the
  adapter at load (src/models/lora_merge.zig); model-card parity items
  verified — thinking off via DMLX_CHAT_EMPTY_THINK=1, openai-completions,
  structured tool_calls, pi harness e2e (fix-failing-test loop green in
  58 s). Not done: Terminal-Bench score reproduction (needs the harbor
  harness; the card itself notes low-bit bases drift).
- KNOWN LATENT BUG: the engine's draft-failure plain-decode fallback
  segfaults after a mid-round draft error (reproduced twice). With
  sampled drafting wired, the realistic greedy_only trigger is gone, but
  the fallback itself needs a fix for OOM-class robustness.
- Verify kernel ceiling RE-VERIFIED (2026-11-18): custom verify_qmm
  kernels vs stock (DMLX_NO_VERIFY_QMM=1), same warm code prompt,
  256 tok greedy: 25.0 vs 22.1 tok/s (+13% end-to-end from the kernels).
  The "1.6x the bandwidth floor" gap was mis-estimated against the
  273 GB/s peak: two independent kernel morphologies (sg8, mma) converge
  at 157-198 GB/s on these shapes (verdict 2026-11-06), so the verify
  qmm is at the DRAM streaming ceiling for weight streaming at M <= 8.
  lm_head routing is ON by default (DMLX_NO_VERIFY_QMM_LM_HEAD=1
  disables). Remaining compressible GPU is only the GDN recurrence +
  small-op launches (~10-15 ms/round); a fused GDN verify megakernel
  would buy at most +3-5% end-to-end at high exactness risk. Verify
  kernel work is DONE for this hardware; further decode gains must come
  from acceptance (drafter quality/depth), not verify.

## Future directions — innovation backlog (2026-11-19)

Three differentiated bets formally tracked in
`artifacts/optimization_plan_20261118.md` (section 创新方向立项):

- **R1 — fused GDN tree-recurrence kernel**: tree-shaped speculative verify
  needs DeltaNet states indexed by tree parent, not flat row order. No public
  fused implementation exists (known implementations use scan+publish
  two-pass). Our qwen38_gdn verify snapshot+replay machinery is the entry
  point. Publishable-grade target.
- **R2 — acceptance-feedback dynamic speculation scheduler**: online
  draft depth/width/budget pricing from measured landing rate
  (observed acceptance swings 75%→36% across prompt regimes).
  MtpDepthController is the foundation.
- **R3 — persistent cross-session KV residency for agents**: segment-managed
  disk snapshots (hash index, LRU, partial-hit incremental prefill) so an
  agent's stable ~11k system prompt is prefilled once ever. Builds on the
  disk-persistent snapshot path shipped in P0.

Ordering: tree-verify catch-up (stage A/B) → R1 (the core of B) → R3 → R2.

## DFlash2 tree verify — negative result, shelved (2026-11-19)

Stage A/B landed a complete tree-verify pipeline (env-gated, default OFF):
selectTree host selector, masked split verify kernel, depth-synced batched
GDN tree verify, batched commit, copies injection (DMLX_DF2_TREE=1,
DMLX_DF2_TREE_NODES/CHILDREN knobs). Correctness is proven (Gate A3 green;
batched path output byte-identical to chain). Node sweep 8/10/12/15 shows
E[t] saturates at 6.18 (10 nodes) while round cost grows ~linearly with
nodes; even the idealized zero-overhead tree (~126ms/round x E[t] 6.18)
merely ties the chain (47.9 tok/s). Root cause: chain verify already runs at
the DRAM streaming ceiling (~224 GB/s), so extra verified rows are pure
overhead in our implementation. The tree stays available behind env gates
for a future higher-quality drafter. R1 (fused GDN tree kernel) shelved by
this data.

Tracked dependency: DNeo (arXiv:2611.21925) — same team as DFlash2, +25%
tau via drafter architecture (MoFA feature encoding, rejection memory,
fused causal head, prefix-only attention), explicitly WITHOUT draft trees.
Only Qwen3-4B weights exist (J-sandler/Qwen3-4B-DNeo); watch incoai/z-lab
for Qwen3.8-27B-DNeo — our DF2 integration path is a drop-in slot.

## Tree verify on thinking content + copy-chain rounds (2026-11-20)

Live measurement closed the question the offline sim left open: on thinking
content (greedy, 4.8k-token prompt) the 15-node tree's E[t] is 2.64 vs the
chain's 2.62 — at ~23% per-draft acceptance, extra branches buy nothing while
round cost grows ~2.2x (tree verify ~6.1 ms/GDN-layer vs chain ~2.8). Trees
only pay when acceptance is already high (E[t] 6.38 measured on repetitive
short content). R1 stays shelved; the premise that a fused tree kernel closes
the thinking gap is disproved by this data.

Cross-engine acceptance gaps reported earlier (23.5% vs ~50%) were
cross-PROMPT contamination: on the identical bench (pi_perf_bench.py,
temp 0.8) the same day, same machine, per-draft acceptance is 30-52% here vs
30-34% there, and server-side decode is short 26.7 vs 30.4, mid 26.4 vs 26.1,
long 29.0 vs 20.9 tok/s (both engines at 11GB swap pressure). Their
"+ copies" design (context-copy branch merged into the verify plan, trust
gated by hit rate) was confirmed as real but workload-dependent: on a
repetitive-prompt probe their E[t] dropped to 1.83 vs our chain's 2.62.

Shipped (opt-in, commit "mtp: context copy-chain rounds"): DMLX_MTP_COPIES=1
runs n-gram context continuations as verify-only rounds (no drafter pass).
Exact under greedy (argmax equality) and sampling (target-sample equality is
the point-mass proposal rule; rejection emits a plain target sample).
Adaptive trust: position-0 miss parks copies for 8 rounds. Greedy output
byte-identical on/off. Where rounds engage, copy acceptance runs 31-79%;
round share is 4-14% on the pi bench (limited by exact 3-gram repeats).

Verify remains the DRAM-floor item: full weight streaming per round ~= the
~85 ms GPU floor, matching the 2026-11-06 verdict that further decode gains
come from acceptance/drafter quality, not verify kernels.

## Copy-chain band model (2026-11-25) — shipped opt-in

`DMLX_MTP_COPIES_BANDS=1` (requires `DMLX_MTP_COPIES=1`) ports TensorFold
`lookup.zig`'s band model to the copy-chain proposal: candidates ranked by
(band tier of available continuation → suffix n → length/position), depth
caps 5/6/7 for available ≥8/16/32 (`copy_bands` in `src/speculative.zig`),
depth = min(7, max(n_round, band_cap)). The cap is pinned at 7 because the
tuned verify qmm paths stop at M=8.

AB/BA (same binary, n=4/cell/arm): client decode +16%/+2%/+16% (think-off
short/2k/8k) and +29%/+11%/−6% (think-on); all cells finish length at 256
both arms. Mechanism: copy round share 16%→23%, copy acceptance 63%→71%,
verify ms unchanged (~72). The −6% cell's ranges fully overlap — sampling
noise at n=4/temp 0.8. Gains scale with exact-match opportunities, same
workload dependence as copies themselves. Full data:
`artifacts/copy_bands_20261125/REPORT.md` (branch `mtp-copy-bands`).

Also ruled out this session: an omlx `norm_repair.py`-style audit of the
DFlash2 checkpoint (all 21 RMSNorm means +0.27..+2.66, no missing +1 shift
signature) — the conversion bug does not apply to our direct HF bf16 load.

## MTP top-k headroom measurement (2026-11-25)

`DMLX_MTP_TOPK=1` first real data (greedy, 12 requests, n≈710/depth) —
share of verify positions where the target's greedy token is in the
drafter's top-k:

| depth | top1 | top2 | top4 | top8 |
|---|---|---|---|---|
| d1 | 0.834 | 0.916 | 0.956 | 0.974 |
| d2 | 0.711 | 0.800 | 0.907 | 0.949 |
| d3 | 0.629 | 0.775 | 0.815 | 0.883 |
| d4 | 0.549 | 0.663 | 0.753 | 0.852 |
| d5 | 0.463 | 0.581 | 0.705 | 0.786 |

Chain E[t] at top1 = 3.10; idealized per-depth top2/4/8 marginals give
3.81/4.44/4.95 — but marginals are not jointly realizable, and the
2026-11-19/20 tree experiments measured the realized tree gain at ~zero
under linear verify-byte costs. Conclusion: drafter top-1 quality is the
binding constraint (p1 0.83 → 0.46 by d5); the top1→top8 gap is the
ceiling a DNeo-class drafter (better top-1, no trees — see the DNeo note
above) could approach. Raw: `artifacts/copy_bands_20261125/server_topk.log`.

## Sampled MTP single-sync round resolution — opt-in after A/B (2026-11-24)

Implementation landed in commits `358e057` through `7004526`:
`src/engine/accept_gpu.zig` now has a `RoundResult` containing accepted length
and the selected residual/bonus token. `computeRound` applies temperature and
independent target/draft top-k/top-p filtering, resolves all candidates in one
lazy graph, and reads back one `[L+2]` i32 result. Top-k <= 64 uses sparse
target support; other eligible sampled shapes use dense rows. Explicit MLX
random keys come from the request PRNG. Engine integration skips the dependent
verify-row fetch and CPU residual sampler only for a valid GPU round result;
greedy, stop handling, commit/rollback, and depth control are unchanged.

Correctness evidence: focused tests cover first/middle/all acceptance,
malformed result rejection, dense and sparse filtered marginals over 4096
trials, top-k/top-p tie order, zero-residual fallback, fractional acceptance,
and invalid-input fallback. `env -u MLX_METAL_FAST_SYNCH
MLX_C_PREFIX=/opt/homebrew zig build test` passed after the final opt-in
change. Real new/old/CPU requests in `artifacts/accept_h2h_20261124/task5_e2e.json`
show valid sampled streaming/non-streaming length stops and natural stops with
no post-stop content; greedy responses are byte-identical across all three
paths (SHA-256 `eff941b2...b740`). Raw server logs are beside that JSON.

Performance gate: the same ReleaseFast binary ran new/old/old/new at
short/2k/8k, thinking off/on, temp 0.8, top-k 50, top-p 1.0, max 256. Every
request produced 256 tokens with finish reason `length`. The new path did not
remove the measured accept bottleneck: median accept increased 3.2–18.1% in
all six cells instead of decreasing at least 30%. Thinking-on short/2k decode
did not regress, but 8k fell from 27.40 to 26.30 tok/s (-4.0%, -1.10 tok/s),
beyond the baseline 0.6 tok/s run spread. Full AB/BA values, phase metrics,
acceptance, tokens/round, binary/model provenance, and raw log links are in
`artifacts/accept_h2h_20261124/OPTIMIZATION.md`.

Adoption decision: **default remains legacy GPU verdict + subsequent row
sampling**. Set `DMLX_ACCEPT_ROUND_GPU=1` to opt into single-sync resolution.
`DMLX_NO_ACCEPT_ROUND_GPU=1` still forces legacy and takes precedence if both
round toggles are set; `DMLX_NO_ACCEPT_GPU=1` still forces CPU acceptance.
A truth-table unit test covers default-off, opt-in, legacy precedence, and
copy-round exclusion. Post-gate ReleaseFast smoke requests both completed 32
tokens with `length`; debug logs confirm default `legacy` and opted-in `round`
selection (`postgate_default_*` / `postgate_enabled_*` in the artifact directory).

Remaining limitations: the opt-in path's filtered acceptance/residual
semantics differ intentionally from legacy unfiltered acceptance, so sampled
streams are statistically validated rather than byte-comparable. Its extra
all-candidate graph/launch cost outweighed the saved synchronization on this
M4 Pro workload. No custom Metal kernel was added; any future retry needs
profiling of graph launches and residual candidate work, then a fresh A/B gate.


## Sampled accept selected-row iterations — still opt-in (2026-11-25)

The selected-row sampled round path was extended with two reviewed
optimizations: raw bf16 target support selection with temperature-invariant
sparse top-k in the opt-in path, and reuse of the exact filtered draft sampler
support to avoid a second full-vocabulary draft top-k in accept. Commits
`d845b10`, `126b09b`, `7f88521`, `072e756`, `b497761`, `de0f516`, `a74010c`,
and `c844e1a`; iteration evidence is in
`artifacts/accept_selected_row_20261124/ITERATIONS.md`.

Attribution is decisive: with lazy verify, new accept is about 18–24 ms per
round, but forcing verify evaluation moves roughly 16.6 ms of that charge to
verify and leaves about 2.0 ms of accept graph work. Early synchronization
would only move the timer boundary and was not used. Cauchy-based lm_head
candidate pruning retains 100% of the real 248k-vocabulary candidates, and a
verify-qmm CT/NSG sweep found the existing configuration at or near the best
swept setting.

The current stack then failed a second valid six-cell AB/BA against legacy GPU
verdict + row sampling. All 48 formal requests were valid (`256/256`,
`finish=length`, zero errors), but accept reductions were only 12.79–22.22%
across thinking off/on × short/2k/8k; every accept gate failed, and
`think-off/mid-2k` also failed the decode gate. Raw values, provenance, and
independent review are in `artifacts/accept_selected_row_20261124/abba3/`.

Adoption decision is unchanged: **default sampled acceptance remains the
legacy GPU verdict + selected-row sampling**. `DMLX_ACCEPT_ROUND_GPU=1`
enables the experimental selected-row stack; `DMLX_NO_ACCEPT_ROUND_GPU=1`
forces legacy with precedence; `DMLX_NO_ACCEPT_GPU=1` forces CPU acceptance.
The remaining measured accept bottleneck is shared verify/lm_head execution
caught by the first accept readback, not the residual/top-k graph. Meeting the
30% accept-timer gate without a forbidden timer relocation requires a new
verify-execution optimization that is specific to the opted-in path; shared
verify gains help both arms and do not close the relative gate.

## super-adapter = default agent model candidate (2026-11-22)

`netprojects/Qwen3.8-27B-super-adapter-MLX-4bit` (merged pi/OpenCode/Hermes
tool-format adapters, single MLX 4-bit drop-in, MTP-drafter-compatible) is now
the default model candidate for agent harnesses:

- Registered as alias `qwen3.8-27b-super-adapter-4bit` (src/catalog.zig);
  `dmlx connect codex` / `dmlx connect dsh` point their default model at it,
  and `dmlx doctor` recommends it for agent workloads. Plain chat keeps
  `qwen3.8-27b-4bit`.
- Evidence (artifacts/codex_suite_20261122/REPORT.md): 5-fixture x2 codex
  suite on this machine — super 9/10 pass vs base 8/10; on the 8 matched
  clean runs mean wall 54.9s vs 84.2s (1.53x). Fixed-token throughput is
  identical (adapter changes tool-call efficiency, not tok/s). Earlier
  single-shot "5.52x" did NOT reproduce — treat ~1.5x as the honest number.
- Pi path: XML tool-family root cause (buildToolSystem keyed on the request
  alias instead of the served model) fixed in src/server/openai.zig;
  post-fix pi base/super both complete the fixture task with 5 tool calls.

Two product issues surfaced by the suite, worth their own items:

1. **Long-lived server memory accumulation across agent runs**: same server
   serving sequential agent requests grows memory until swap spirals
   (observed 9.8GB -> 44.9GB before manual kill). Fresh-server-per-run stays
   flat at ~7GB. Suspect unbounded prefix-cache/KV or DF2/MTP runtime buffer
   growth; reproduce by serving N>3 sequential codex runs on one instance.
2. **48GB is marginal for 27B+MTP+DF2 under agent load**: with ~6GB ambient
   swap, a single long agent run can trip the memory guard (rejects new
   requests). Consider exposing the pressure level on a read-only HTTP
   endpoint so clients can back off.

## Long-lived server memory growth — root cause + fixes (2026-11-23)

Reproduction (artifacts/memory_growth_20261123/probe.py): ONE super-adapter
server (--speculative-mtp 7, DF2) serving 6 sequential codex runs on the
same fixture. Swap grew 3.9 -> 13.0 GB across the 6 runs; server log shows a
single 44,300-token snapshot = 3.07 GB on disk plus new 0.45/0.69 GB
snapshots and a memory-guard CRITICAL. Graceful shutdown was clean (1.2 s)
in this run — the earlier stuck-shutdown event is still unreproduced.
Note: `ps -o rss` is NOT a valid dmlx memory metric on Apple Silicon (read
0.1-1.3 GB while swap grew); use footprint/vm_stat/swap for this class of
measurement.

Root cause (code walk + historical footprint measurements HANDOFF
2139-2167), two compounding mechanisms:
1. prefix_snaps was capped by COUNT only (4 entries, largest-entry eviction
   protection), never by bytes. Each entry holds full attention KV + GDN
   state (+ hidden_all on MTP/DF2), ~1 GB per 20k tokens; 4 large entries +
   live caches + restore/store deep-copy transients is unbounded in practice.
2. The Qwen request path never called mlx_clear_cache(): the MLX buffer
   pool retains every distinct request shape's high-water mark, so footprint
   keeps growing across runs even after Zig-side deinit. Only the DeepSeek
   loader called it previously.
Also found: both plain-decode fallbacks (MTP give-up and draft-failure)
leaked one input Array per token (generateStep borrows, never frees).

Fixes (this worktree, verification below):
- qwen38.zig: PrefixSnapshot.nbytes measured via mlx_get_active_memory
  delta at store/load; enforceSnapshotRamBudget() evicts LRU by BYTES
  (default 6 GiB, DMLX_QWEN38_PREFIX_SNAP_RAM_GB, 0 disables). The newest
  entry always survives so store/restore index handling stays valid; a
  single over-budget snapshot is retained rather than breaking the callers.
  Count cap (DMLX_QWEN38_PREFIX_SNAP, default 4) unchanged.
- engine_loop.zig: after each request, if mlx_get_cache_memory exceeds
  DMLX_ENGINE_CACHE_CLEAR_GB (default 8, 0 disables) call mlx_clear_cache()
  and log. Below the threshold nothing changes, so steady-state decode
  performance is unaffected.
- engine_loop.zig: `defer arr.deinit()` in both fallback loops.

Pending verification: ReleaseFast build + make test + the same 6-run probe
(swap curve must flatten; TTFT/prefix-restore benefit must survive).
Draft-failure fallback SEGFAULT (the original latent bug) is a separate
item — the leak fix above does not claim to address the crash.
R2 (acceptance-feedback depth) and R3 (KV residency LRU/partial-hit) are
next after the memory fixes land; R3's RAM-budget half landed here.

super-adapter as the single agent model (2026-11-23): confirmed already
wired — alias qwen3.8-27b-super-adapter-4bit (netprojects merged
pi/OpenCode/Hermes adapters) is the default for every `dmlx connect`
harness and doctor's agent recommendation; the same installed weights
serve pi (XML tool family fix in openai.zig) and OpenCode/Codex
(structured tool_calls). Serve with DMLX_CHAT_EMPTY_THINK=1 +
--speculative-mtp 7; plain chat can stay on the base model (base 4bit not
currently installed on this machine).

### Shutdown anomaly investigation (2026-11-23, no fix yet)
Evidence from the 2026-11-23 05:39 incident: log ends at "Engine stopped,
initiating graceful shutdown..." with all HTTP request lifetimes completed,
and NO "Graceful shutdown timeout" warn. Code walk eliminated two
candidates: waitForActiveRequests' 30 s timeout math is CORRECT
(std.Io.Timestamp.durationTo(from,to)=to-from verified against Zig 0.16
stdlib), and CompletionSignal.deliverError never blocks on a consumer
(acquire/release + wakeWaiter only). Remaining suspects: request_queue
drainAll/CompletionSignal.acquire deadlock, or active_requests counter
leak combined with a stuck timestamp source. Next step is a reproduction
with a mid-stream client disconnect + SIGTERM, then `sample <pid>` to get
the blocked stack — do not speculate further without that stack.

### Verification round 1 (2026-11-23): fixes NOT sufficient — active leak, not pool
Same 6-run codex probe with the fixes: footprint 23 -> 36 -> 37 -> 39 -> 41
-> 41 -> 42 GB (still growing), swap 8.2 -> 12.2 GB. Crucially, NEITHER new
log fired: zero "snapshot RAM budget: evict" (snapshot set here is ~13.8k
token entries, under both caps) and zero "clearing MLX buffer pool" — pool
never exceeded 8 GiB. Conclusion: the dominant growth is ACTIVE MLX memory
(arrays never freed), NOT buffer-pool retention; the earlier pool hypothesis
is disproved for this workload. The two fallback leak fixes are real but not
on this path (no give-up/draft-failure in these runs). Next: per-request
active/cache logging (DMLX_MEM_REQUEST_LOG=1, added to logRequestCompletion)
plus a lightweight same-prompt HTTP repro (repro_http.py) to find which
allocation survives each request. Do NOT claim the memory issue fixed.

### Leak bisection (2026-11-23): MTP/DF2 path, ~0.2-0.36 GiB per request
Lightweight same-prompt HTTP repro (16k-token system prompt, 256 max tokens):
- MTP+DF2: footprint flat at 36 GB after run 0 BUT active climbs every
  request (31258 -> 33352 MiB over 8 requests, +200-360 MiB each) while
  cache shrinks — real per-request active leak.
- no-MTP: active PERFECTLY FLAT at 29023 MiB across all 8 requests.
=> the leak is in the MTP/DF2 serving path, not backbone snapshots/pool.
Ruled out by code read: draft_logits/verify_rows/gpu_toks/gpu_feats all
have full defers; dflash2Prefill frees res.hidden/tap rows and replaces
df2_cache_rows with deinit-first; engine's pf.hidden here is a single
[1,H] row (small), not the 300 MB hidden_all. Next: MEMROUND per-phase
probe (after-draft/verify/accept/commit) to see whether the growth is a
one-shot prefill residue or a steady per-round drip.

### MEMROUND analysis (2026-11-23): per-ROUND drip, not prefill residue
Steady rounds r2..r6: after-commit active climbs ~10-20 MiB EVERY round
(e.g. 31083.8 -> 31170.6 over 4 rounds), accumulating to the observed
200-360 MiB per request. after-verify peaks ~2.1 GiB above after-draft and
mostly falls back by after-commit (verify transients are freed); the leak
is the small net residue per full round cycle. VerifyOut/PrefillVerifyResult
deinit paths read clean (logits/hidden/tap/s_all/replay/conv_window all
freed). Added MEMFREEVERIFY instrumentation (active before/after v.deinit
in mtpFreeVerify) to measure exactly how much the verify teardown reclaims
vs what survives the whole round. Awaiting that run before naming the
allocation.

### MEMFREEVERIFY result (2026-11-23): verify teardown reclaims only ~7 MiB
v.deinit frees just ~7 MiB per round, while the round's net residue is
~20-145 MiB. Most verify-side arrays are LAZY (never materialized), so the
verify graph itself is not the leak. Request-end active stays at the last
round's level, and the NEXT request's first after-draft drops ~2.2 GiB
(snapshot/caches replacement) yet request-end active still climbs run over
run. Remaining suspect classes: per-round materialized accept-side rows
(verify_rows ~8 MiB + draft_logits ~7 MiB + target_rows ~8 MiB at L=8) or
snapshot replacement semantics. Running the decisive control:
DMLX_QWEN38_PREFIX_SNAP=0 with MTP on (nosnap) — flat active there would
pin the leak to snapshot store/replace, still-growing would pin it to the
engine's per-round accept path.

### nosnap control (2026-11-23): leak persists without snapshots
DMLX_QWEN38_PREFIX_SNAP=0 + MTP/DF2, 4 requests: active 26086 -> 26266 ->
26346 -> 26573 MiB (+80-227 MiB per request). Snapshot store/replace is
therefore NOT the leak either. Combined with the flat no-MTP control, the
leak sits in the MTP/DF2 per-round engine path or the DF2 adapter state.
Final bisect running: native MTP drafter WITHOUT the DF2 adapter (native
mode) — flat would convict the DFlash2 adapter (draft/predraft/ring),
still-growing would convict the engine's generic MTP accept path.
Also noted: with nosnap, cache pool hit 7.5 GiB — near the 8 GiB clear
threshold, explaining why the pool-clear never fired in earlier runs.

### Round-cycle accounting (2026-11-23): residue survives ALL round defers
Next round's after-draft == this round's MEMFREEVERIFY-after (to the MiB),
so draft phase is net-zero and the +20-150 MiB/round is materialized inside
the draft->commit segment yet escapes every round-scope defer AND
freeVerify. Note after-commit is sampled BEFORE the round-scope defers run,
so the true escaped amount = next_after_draft - this_after_draft.
Native-MTP control attempt FAILED for an unrelated reason: native drafter
on the super-adapter + 20k prompt errors "reshape: cannot reshape array of
size 18903040 into shape (20075,5120)" in MTP prefill — a SEPARATE latent
bug in the native MTP prefill path (super-adapter/long-prompt), logged
here for its own fix; do not use native MTP for this comparison.
Next control: temperature 0 (greedy accept: batched argmax path) vs 0.8
(sampled accept: verify_rows + draft_logits + mtpResampleAdjusted) — this
splits the two accept implementations without new code.

### greedy vs sampled (2026-11-23): leak is in the SAMPLED path only
temperature 0 (greedy accept, batched-argmax + draftGreedy): active FLAT at
31535 MiB from run 1 through run 7. Same everything else. Combined with
previous controls: no-MTP flat, greedy+MTP+DF2 flat, sampled+MTP+DF2 leaks
(+200-360 MiB/request), sampled+MTP+DF2+nosnap still leaks. Candidates
exhaustively code-read and cleared: accept_gpu.compute defers, target_rows/
verify_rows/draft_logits defers, mtpVerifyLogits/mtpVerifyHidden internals,
mtpAcceptProb/mtpResampleAdjusted (pure CPU, deferred), sampler.sample
(CPU; penalty array deinited), dflash2ComputeBlockLogits (all defers).
Next bisect: DMLX_NO_ACCEPT_GPU=1 sampled run — flat would convict the GPU
verdict path (accept_gpu.compute + its target_rows pull), still-growing
would convict the CPU sampled accept loop or the joint asyncEval pre-pull.

### ROOT CAUSE FOUND + fix (2026-11-23): leaked exp() temporaries in accept_gpu
DMLX_NO_ACCEPT_GPU=1 sampled control: active FLAT (31503-31537 MiB over 8
requests) — the leak was isolated to accept_gpu.compute. In
src/engine/accept_gpu.zig the per-row reductions were written as
    const t_se = try ops.sum(ctx, try ops.exp(ctx, t_norm));
    const q_se = try ops.sum(ctx, try ops.exp(ctx, q_norm));
The inner exp() Arrays were never bound to a variable, so they were never
deinited: 2*L leaked [1,V] f32 arrays per round (~0.95 MiB each, ~14 MiB
per round at L=7), materialized by the scalars concat/dataSlice. This
explains EVERY earlier observation: sampled-only (greedy never calls
accept_gpu), MTP-only, snapshot-independent, verify-graph-independent,
~10-20 MiB/round net residue, and freeVerify reclaiming almost nothing.
Fix: bind t_exp/q_exp and defer their deinit. Semantics unchanged (same
math, same eval order). Verification: default accept_gpu sampled repro
must go flat; then the 6-run codex probe for the original swap-spiral
scenario. Similar nested-temporary patterns elsewhere are only in test
code (qwen38_gdn.zig:6247) and the unused diffusion/flux.zig path — not
touched in this change.

### Fix confirmed at repro level (2026-11-23)
Post-fix default accept_gpu sampled repro: active FLAT (31503-31537 MiB,
8 requests), footprint flat at 37 GB, swap flat at 8.17 GB. This is the
first sampled run with zero per-request growth. Running the final gate:
make test + the original 6-run codex long-lived-server probe (pre-fix:
footprint 23 -> 42 GB, swap 8.2 -> 12.2 GB).

### FINAL VERIFICATION (2026-11-23): long-lived memory growth FIXED
make test: 583/592, identical 3 pre-existing failures as the untouched
baseline (no regression). Original 6-run codex probe with the accept_gpu
exp fix (+ snapshot RAM budget + pool threshold + fallback deinit):
- footprint: 23 -> 37 -> 37 -> 37 -> 37 -> 38 -> 38 GB (pre-fix: 23 -> 42
  GB and still climbing every run)
- swap: 8.15 -> 8.1 -> 8.07 -> 8.05 -> 8.05 -> 8.34 -> 8.73 GB (pre-fix:
  8.2 -> 12.2 GB monotonically increasing)
- all 6 runs unittest_pass=true (pre-fix had failures), graceful shutdown
  clean in 0.6 s.
Root cause shipped: accept_gpu.zig leaked 2*L exp() temporaries per round
(~14 MiB/round) on the sampled GPU-verdict path. Defensive additions kept:
snapshot RAM budget (DMLX_QWEN38_PREFIX_SNAP_RAM_GB, default 6 GiB),
request-end MLX pool clear above threshold (DMLX_ENGINE_CACHE_CLEAR_GB,
default 8 GiB), fallback input-array deinit, DMLX_MEM_REQUEST_LOG=1
diagnostics. MEMFREEVERIFY instrumentation remains behind
DMLX_MEM_PROBE_ROUNDS.

### Draft-failure fallback segfault (2026-11-23): NOT reproducible via fault injection
Added DMLX_MTP_FAIL_DRAFT_AT_STEP=N fault injection on BOTH draft paths
(sampled mtp.draft and draftGreedy). Injected mid-round failures at step=1
(first draft call of round 1), step=2 (mid-chain of round 1) and step=9
(later round): every run logged "MTP draft failed (error.MlxError);
finishing with plain decode", completed its tokens correctly, follow-up
requests stayed healthy, no crash reports. The historical latent segfault
(reproduced twice on 2026-11-18 builds) does NOT reproduce on the current
tree — plausibly fixed incidentally by later ownership/predraft changes.
The two real per-token input-Array leaks in those same fallback loops ARE
fixed (defer arr.deinit). Injection infra kept (env-gated, off by default)
for future regression reproduction. No speculative code change made.

### Shutdown anomaly repro attempt (2026-11-23): clean
repro_shutdown.py: 3 mid-stream client aborts (raw socket closed after a
few SSE chunks) then SIGTERM — server shut down CLEANLY. The 80-minute
incident does not reproduce with simple disconnects on the current build.
Investigation status stays: two candidates eliminated (timeout math,
deliverError blocking), reproduction script kept in
artifacts/memory_growth_20261123/ for the next occurrence; if it recurs,
capture `sample <pid>` BEFORE SIGKILL (script does this automatically).

### R2 depth controller A/B (2026-11-23): running
The acceptance-feedback depth controller is already live (per-request
reset, per-round pick/record, E[t]/cost scoring, class/trend gating).
Fixed-depth control needs NO new code: DMLX_MTP_FIXED_N=1 pins depth to
--speculative-mtp N. A/B running with scripts/client_ab_bench.py (TTFT +
client decode tok/s, short/2k/8k, temp 0.8, serial arms).

### R2 A/B result (2026-11-23): first round ENV-CONTAMINATED, no verdict
adaptive r1: short 33.83 / 2k 34.48 / 8k 23.50 tok/s; adaptive r2 COLLAPSED
to 12.80 / 13.40 / 10.04 (2.6x swing between reps of the SAME arm), while
fixed was consistent at ~16 / ~13 / ~9 across both reps. A 2.6x intra-arm
swing means machine-state drift (swap pressure/background load) dominated
this run — it is NOT evidence for or against the controller. What the data
does show: the adaptive arm can reach 33.8/34.5/23.5 on this bench when the
machine is quiet, and fixed-7 sits at ~16/13/9 under pressure. Raw JSONL +
server logs in artifacts/r2_depth_ab_20261123/. Verdict deferred to a
clean-machine rerun (interleave arms A-B-A-B to cancel drift).

### Shutdown segfault + R2/R3 closure summary (2026-11-24)
1/4 memory: FIXED and verified. 2: fallback segfault not reproducible
(fault injection green at 3 sites); shutdown not reproducible (clean after
mid-stream aborts); native-MTP long-prompt reshape bug logged as a NEW
separate issue. 3/R2: controller live, first A/B contaminated, needs
interleaved rerun. 4/R3: confirmed already implemented (multi-slot hash
index, 2048-token buckets, disk LRU DMLX_QWEN38_SNAP_MAX_MB, partial-hit
incremental prefill) + this round's RAM byte budget.
