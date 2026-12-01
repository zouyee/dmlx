# Client-throughput P0–P3 design

## Goal

Improve real Codex/pi client-side completion time on Qwen3.8-27B without
regressing output correctness, tool-call success, or long-context throughput.
Work is strictly sequential: P0 measurement, P1 copies, P2 local accept/commit
fusion, P3 bounded kernel autotuning. Verify-qmm, whole-model megakernels, an
MLX removal, and Flint support are outside this milestone.

## P0 — trustworthy measurement and agent baseline

Extend the existing benchmark tooling rather than adding a framework. One
Python standard-library driver will support fixed prompts and seeds, streaming
TTFT/decode measurements, output hashes, finish reasons, request metadata, and
JSONL output. A run manifest will record the dmlx commit, binary build mode,
model/drafter, environment switches, and swap usage. Server logs will be stored
beside client results and joined in request order, with request IDs where
available.

The A/B runner will execute one inference server at a time in OFF → ON → ON →
OFF order. It will reject cells with errors or unequal token counts from
like-for-like aggregate comparisons. Fixed seeds are treated as experimental
metadata, not a proof of identical output; greedy checks provide strict output
equality, while sampled runs use repeated measurements and report variance.

The agent baseline will use the existing Codex/pi fixtures and configurations.
Measure task wall time, client decode, TTFT, tool-call success, and prefix/cache
hits. Do not modify persistent user agent configuration except temporarily for
a test, and restore it afterward. Preserve raw artifacts under `artifacts/`.

P0 gate: the driver reproduces greedy output across copies OFF/ON, all sampled
measurements include hashes and machine state, no servers overlap, and a
repeatable Codex/pi baseline is recorded. A failure to establish trustworthy
measurement blocks later optimization claims.

## P1 — copies correctness and default-on decision

Keep R2 unchanged between arms. Review and test copy proposal, adaptive trust,
and rejection behavior in `src/engine/engine_loop.zig`. Add tests only within
the existing Zig test structure. Greedy output must remain byte-identical with
copies OFF/ON. Sampling correctness must be checked through the target-sample
and rejection paths; a differing fixed-seed stream alone is not considered a
correctness failure because different proposal paths consume randomness
differently.

Run the P0 A/B matrix with copies OFF/ON. Improve long-context selection or
trust only if measurements identify a specific regression. Consider default-on
only if short/mid improve consistently and 8K has no regression beyond measured
noise; otherwise retain explicit opt-in and document the workload boundary.

P1 gate: correctness tests and the standard build/test suite pass; greedy
outputs match; the default-on decision is supported by the P0 matrix.

## P2 — bounded accept+commit fusion prototype

First split accept timing into verify-tail synchronization, probability
readback, host first-rejection scan, residual sampling, and commit. Implement
the smallest fusion candidate that removes measured work, using existing MLX
stock operations and the current accept GPU path. Do not revive the abandoned
fast-custom-kernel binding route and do not fuse verify itself.

Preserve a runtime escape hatch and automatic fallback for unsupported shapes.
Compare numerical verdicts and emitted tokens against the existing path. Use
P0's short/mid/long A/B matrix and real-agent baseline.

P2 gate: at least 5% stable client-token improvement on short and mid, no
long-context or correctness regression. If the prototype cannot clear 5%, stop
and retain the existing path.

## P3 — bounded MAP-Elites kernel autotuning

Build a small offline tuner for existing DF2 draft qmm configurations. Candidate
genomes are existing safe dispatch parameters, not generated model code. The
feature key includes chip, kernel, dtype, and matrix shape. Fitness is robust
real-device latency after warmup, with numerical correctness as a hard gate.
Persist an archive mapping feature cells to elite configurations and include a
plain grid/random baseline so MAP-Elites must justify its added complexity.

Start with 200–500 evaluations on one draft-qmm shape. Add local hill climbing
only around archive elites. Do not target verify qmm. If P2 succeeds, its new
kernel may become a second tuning target after the draft-qmm gate.

P3 gate: at least 3% stable improvement over the current tuned configuration
across repeated measurements, exact numerics, and no worse result than a simpler
search baseline. Otherwise stop without adding a general autotuning platform.

## Verification and delivery

For each phase, run `zig build -Doptimize=ReleaseFast && zig build test` when
source changes; run the existing kernel test scripts for Metal changes. Store
raw benchmark artifacts and a concise report. Never run two inference servers
concurrently. Commit messages must not mention competing engine names.
