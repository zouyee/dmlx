# Tree Verify M-row Cost Reduction — Design

## Goal

Reduce the M-row cost of DFlash2 tree verify enough to make tree mode worth re-evaluating, without changing greedy decoding semantics and without routing sampled requests to an unproven path.

## Evidence

- 15-node tree verify: about 367 ms/round.
- GDN tree breakdown: `prefillProj` about 239 ms/round, recurrence about 65 ms, tail/out-proj about 45 ms, tree conv about 17 ms.
- Disabling grouped qmm dispatch (`DMLX_VERIFY_NO_GROUP_SG8=1`) does not materially change the result.
- Full-forward qmm microbenchmark: total qmm rises from about 57 ms at M=1 to about 254 ms at M=16; M>=14 enters a slow, nearly flat region. The M=9..16 kernel morphology is therefore the main target.

## Approach

### 1. Exact-shape qmm optimization

Benchmark the real Qwen3.8 tree-verify shapes at M=7, 8, 11, 12, 15, and 16. Search the existing sg8/split-K/group kernel geometries and promote a better route only if output parity holds and the whole tree verify improves materially.

Primary shapes:

- GDN qkv projection: [10240, 5120], 48 layers/round
- GDN z projection: [6144, 5120], 48 layers/round
- GDN out projection: [5120, 6144], 48 layers/round
- MLP gate/up/down and lm_head stay in the whole-forward A/B because they share the same row count

Success target: 15-node tree verify improves by at least 20% versus the current worktree, with bitwise or near-bitwise parity on fixed fixtures.

### 2. M-aware tree cap

Replace the fixed `DMLX_DF2_TREE_NODES=15` policy in tree mode with a runtime cap chosen from a small set, initially 7, 11, and 15. The controller maximizes:

```text
E[t] / (draft_ms + verify_ms(M) + commit_ms)
```

It must preserve the existing greedy tree guarantee: the seeded greedy chain is always present, so a smaller node budget remains a strict sub-tree of the larger tree.

## Non-goals

- No sampled-tree promotion in this work item.
- No two-stage or speculative tree verification that changes acceptance/cache semantics.
- No broad scheduler or prefill changes.
- No new third-party dependency.

## Verification

- Unit/numerical parity for any qmm route change.
- Chain-degenerate tree parity tests remain green.
- ReleaseFast build and standard test suite pass.
- Serial A/B only, one inference server at a time:
  - current tree vs qmm-optimized tree at M=15
  - fixed-node tree vs M-aware cap
  - sampled chain regression to ensure the normal production path did not regress

## Rollback

Keep every route behind kill switches or explicit env gates until the A/B passes. If the qmm route or M-aware cap fails parity or throughput, remove that integration and leave only the measurements.