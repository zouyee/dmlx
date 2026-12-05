# Adapting a new model to dmlx

Updated 2026-12-06. This playbook takes a new model from "it loads" to "it matches or beats a reference engine". Each stage lists what to change, how to accept it, and which existing model to copy. Line numbers drift; search for the function names.

Related documents:

- Qwen3.8 against Splash, with the open work: `docs/zh/analysis/qwen38-splash-gap-followup.md`
- DSV4, the generation API and the registry: `docs/en/analysis/03-models-and-inference.md` (§3.6)
- MTP framework: `docs/analysis/mtp-framework-plan.md`; DSpark: `docs/analysis/dspark-integration-design.md`
- Qwen3.8 MTP history: `HANDOFF.md`

## 0. Answer four questions first

Answer these from the model's `config.json` and its reference implementation before writing code. The answers decide which stages apply and which model to use as a template.

| Question | Answer | Template |
|---|---|---|
| Layer structure | Standard transformer (attention + MLP) | `llama.zig` |
| | Hybrid (linear attention / GDN / SSM + attention) with recurrent state the model owns | `qwen38*.zig` |
| | MoE | `qwen4*.zig` (resident, DFlash2), `deepseek_v4*.zig` (streamed experts), `inkling2*.zig` |
| Can it reuse a loader? | Llama variant (Mistral, Qwen2/3 and Phi already reuse `llamaLoader`) | Register only |
| | No | New `*_loader.zig` |
| Speculative decoding? | No | Skip stage 4 |
| | MTP / DFlash2 / DSpark | Stage 4 |
| Batched decode with model-owned sequence state? | Yes | `inkling2_adapter.zig` (the only model that sets `.sequences`) |

Also find the reference implementation (mlx-lm, mlx-vlm or HF transformers) and confirm that it can dump per-layer activations as a numeric oracle. Without one, stage 2 cannot be accepted.

## 1. Stage 1: load and produce tokens

### 1.1 Register the architecture

In `src/model_registry.zig`:

1. Add the HF `architectures` name to the `model_registry` map.
2. Add it to `supported_architectures`.

The unsupported-architecture warning is built from `supported_architectures`, and a test checks that the list and the map hold the same names. `detectArchitecture` (`src/server/utils.zig`) reads the name from `config.json` and normally needs no change.

### 1.2 Loader and `ModelVTable`

A loader has the `ModelLoader` signature and returns a `ModelVTable` (`src/generation.zig`):

| Field | Required | Meaning |
|---|---|---|
| `forward(ctx, input, mask, caches)` | Yes | Returns logits |
| `deinit`, `config`, `ptr` | Yes | `config` is a `ModelConfig`: layers, KV heads, head_dim, vocab, hidden |
| `forwardWithHidden` | No | Needed by EAGLE |
| `mtp: ?*const MtpOps` | No | Speculative decoding (stage 4) |
| `vision: ?*const VisionOps` | No | Image input |
| `sequences: ?*const SequenceOps` | No | Batched decode with model-owned sequence state |
| `embed` | No | `/v1/embeddings`; without it the server returns 501 |

There are two adapter styles:

- A simple model follows `LlamaVTableAdapter`: cast and forward, with KV caches owned by the engine.
- A model with internal state (recurrent state, snapshots, a drafter) follows `Qwen38VTableAdapter`: the adapter holds a mutex, the caches live inside the model, and `num_kv_heads` is set to 1.

### 1.3 Weights

- Sharded checkpoints use `safetensors_reader.loadOrBuildIndex` (see `qwen38Loader`); a single file can use `llama_loader.loadFromSafetensorsPaths`.
- Quantization: the Llama path detects it from `.scales`/`.biases` (bits default to 4); Qwen3.8 reads the top-level `quantization` block (defaults `bits=4`, `group_size=64`). State which formats the new model supports. MLX affine 4-bit gs=64 is the baseline for every fast path, including ANE and native verify.
- A missing `lm_head.weight` means the head is tied to the embedding (`llama_loader`).
- Vision weights load on first use (`ensureVit`).

### 1.4 Chat template, tool calls and thinking

| Concern | Where | Watch out for |
|---|---|---|
| Chat template | `ChatTemplateType` in `src/tokenizer/chat_template.zig` | An unknown name silently becomes `.raw`; a new format needs an enum arm and render code |
| Tool-call format | `ModelFamily` / `detectFamily` in `src/tool_calling.zig` | Matched by substring of the model name; `openai.zig` also hard-codes the Qwen3.8 architecture name in one place |
| `<think>` split | `src/server/streaming.zig` | Runs only for `tool_family == .qwen`; a thinking model of another family gets no `reasoning_content` |
| `enable_thinking` | `chat_template_kwargs` in `src/server/openai.zig` | |
| Separate output mode | `inkling_output.zig` (Inkling) | |

### 1.5 Stage 1 acceptance

- `dmlx serve` starts and logs the detected architecture.
- A fixed set of factual prompts (capitals, small arithmetic) gives correct greedy answers that stop on a stop token without leaking control tokens.
- For a thinking model, streaming separates `reasoning_content` from `content`.
- Three identical requests on one server give identical greedy text. This catches state leaking through cache or snapshot reuse (see §7).

## 2. Stage 2: numeric alignment

### 2.1 Build an oracle

Dump from the reference implementation, for the same prompt: each layer's input and output hidden states, the final logits and the greedy tokens. Existing examples: `src/test_qwen38_oracle_dump.zig`, `src/test_qwen4_oracle_dump.zig`, `test_glm53_oracle_dump.zig`, `test_*_vision_oracle.zig`, `scripts/gen_*_golden.py`.

### 2.2 Gates

| Level | Gate |
|---|---|
| Single op or kernel | Within ulp or relative-error tolerance of a CPU or reference result (Splash uses: bf16 ops within 2 ulp, projections ≤1e-2 relative error, attention cosine > 0.999) |
| Per layer | Relative RMS of each layer's hidden state must not keep growing with depth; a jump points at that layer |
| Whole model | Next-token top-1 matches the reference; greedy text matches on short answers |
| Speculative decoding | Greedy output matches non-speculative decoding exactly; sampling uses exact rejection sampling |

dmlx accumulates in a different order from the reference, so long greedy outputs may not match token for token. When they cannot, use next-token KL and top-1 instead (Splash's `dev/benchmarks/logit_compare.py` gates around 1e-3 mean KL with top-1 unchanged), and record the tolerance in the spec.

### 2.3 Register tests

A test in a model file runs only when both hold:

1. `src/tests.zig` has `pub const X_tests = @import(...)`.
2. The `test {}` block in the same file has `_ = X_tests;`.

The same applies to server submodules in the `test {}` block of `src/server.zig`; `streaming` was missing there until 2026-12-06, so its tests never ran. After adding a test, check that the reported test count went up.

## 3. Stage 3: serving features

Implement as needed and accept each one on its own:

| Feature | Where | Acceptance |
|---|---|---|
| Prefix snapshots (skip prefill for a repeated prefix) | `Qwen38ServingModel.storeSnapshot/restoreSnapshot` | Greedy text after a hit matches the cold run; copy state with `ownedCopy` |
| Chunked prefill | `forwardChunkedPrefill` | Within tolerance of monolithic prefill |
| Vision | `VisionOps`, `src/vision/*` | Vision oracle |
| Batched decode | `SequenceOps`, `adoptSerial` | Batched output matches serial |
| Embeddings | `embed` | L2-normalized output matches the reference |

## 4. Stage 4: speculative decoding

### 4.1 What the model must provide

| Capability | Used by | Qwen3.8 implementation |
|---|---|---|
| Verify forward continuing k tokens | All speculative methods | `forwardVerifyImpl`, `forwardVerifyTree` |
| Per-position rollback of recurrent state | Hybrid models | Per-position GDN states + `commit`/`rollback` |
| Hidden taps on chosen layers | DFlash2 drafter conditioning | `HiddenTap`, layers in `dflash2_tap_layer_ids` |
| Hidden state from prefill | MTP / DFlash2 start | `MtpOps.prefill` |

`MtpOps` requires `enable`, `prefill`, `draft`, `verify` and `verifyLogits`. The rest are optional: `predraft`, `verifyHidden`, `commit`, `rollback`, `freeVerify`, `draftTree`, `draftTreeSampled` and others. The engine picks the path in `tryMtpRequest` from whether `model.mtp` is set; when it is not, it logs one warning and falls back to plain decoding.

### 4.2 Which drafter

- **MTP head**: the model ships MTP weights; follow `qwen38_mtp.zig`.
- **DFlash2**: an external drafter (`DMLX_QWEN38_DFLASH2_DIR`). The vocab-subset split in `model_registry.zig` is tied to Qwen vocab sizes; Qwen4 passes its own split (`selectGreedyGpuRemap`). A new model needs its own.
- **DSpark**: Inkling2 only (`--dspark`).

### 4.3 Acceptance

- Greedy speculative output matches non-speculative output exactly.
- Record acceptance, draft and verify time per round, and tokens per round (the `[Engine] MTP request ...` log line).
- The first speculative round after prefill should not be much slower than later rounds. If it is, check whether the drafter context is computed lazily in round 1 (Qwen3.8 now computes it inside prefill).

## 5. Stage 5: performance against a reference engine

### 5.1 Measurement

1. Measure the reference engine **on the same machine, checkpoint, prompts and protocol**. Do not reuse published numbers: Qwen3.8's original target table was 4% off a same-machine rerun.
2. **Restart the server for every sample, alternate ABBA and take medians**: `scripts/ab_ctx2k.sh BIN_A BIN_B ROUNDS OUT_DIR CASE_ID`. A single benchmark run moves with thermal state; the same build varied about 7% between runs, which hides 1–4% changes.
3. **Read TTFT and decode separately.** Decode is `(n−1)/(t_end − t_first)`, so when the first token goes out earlier, time moves from TTFT into decode while end-to-end time stays the same. When a change affects the first token, score it the way the reference engine does.
4. **Before measuring**, confirm that only one server runs, the port is free and the prompt does not hit a prefix snapshot.

### 5.2 Attribute first, then optimize

1. Get the reference engine's "feature off" variant. Splash's `--disable-ane` showed that the whole TTFT gap came from ANE, not from GPU kernels.
2. Read the reference engine's source for its actual structure instead of guessing: whether the first token is sent at once, where the drafter context is computed, whether long-context pipelines are created at startup, how the ANE work is split.
3. Remove one component at a time with a diagnostic switch and time what is left (outputs are wrong; use it only to split the cost, then revert). On Qwen3.8 this overturned several estimates: the join and the CPU sync were not bottlenecks, while the fixed cost of a 512-channel GPU FFN was large.
4. Set a gate before each optimization (for example "micro-benchmark ≤0.6× GPU-only"). A miss is a NO_GO and goes into the spec so it is not repeated.

### 5.3 Does the ANE prefill split apply?

The conditions match Splash's `AneFfn::unsupported`:

- Every layer has a dense FFN of the same shape. MoE does not qualify: Splash rejects it as "not all dense", and Qwen4-35B-A3B does not qualify.
- Weights are MLX affine 4-bit gs=64 (the only format the requant kernel reads).
- The FFN is a large share of prefill time (Qwen3.8: about 71% at 2k).

If it applies, follow the Qwen3.8 path:

1. Parameterize the engine: hidden size, intermediate size, layer count and function row range in `ane_split.{h,m}`.
2. Generate the MIL with `scripts/gen_dynamic_ffn_mil.py`; `HIDDEN=5120` and `SEG=2560` are hard-coded there and must become parameters.
3. Pass the engine gate first: `zig build run-test-ane-split` on real weights, relative RMS ≤10% for every function.
4. Wire it into prefill behind a switch that is off by default, then run ABBA.

## 6. Stage 6: delivery

- The model's correctness gate passes: greedy outputs match the golden file and RSS stays within budget. `.auto/` holds the harness of the model currently under work (on `main` it is the Qwen4 oracle gate); the Qwen3.8 harness is at commit `b43c9e3` (`git show b43c9e3:.auto/checks.sh`). Its golden file lives at `/tmp/dmlx_auto_golden_greedy.json`, not in the repository.
- `zig build test` adds no failures (the known baseline is three: fuseGateUp, compiled fused SwiGLU, verify_qmm sg16).
- Metal kernel changes also run `scripts/run_kernel_tests.sh`.
- The default path behaves as before; new features stay behind a switch until they pass a quality check (KL / top-1).
- Every experiment has a spec in `docs/superpowers/specs/`; results and NO_GOs go back into it, and raw data goes into `artifacts/<name>_<date>/`.

## 7. Pitfalls already hit

| Pitfall | Effect | Fix |
|---|---|---|
| MLX `ops.copy` shares the source buffer | A snapshot shared memory with the live cache; native kernels wrote it in place and repeated requests gave wrong greedy text | Copy state with `ownedCopy` (`qwen38_gdn.zig`) and add an in-place-write regression test |
| MLX buffers are untracked | A pass encoded into MLX's command buffer has no automatic ordering against MLX kernels | Signal and wait on an event before and after the pass (`barrier` in `ane_split.m`); the command buffer does not retain resources, so keep them alive yourself |
| `mlx::core::Event` is not exported | MLX events cannot be used directly | Use only the exported `metal::get_command_encoder` and `CommandEncoder::commit` (`mlx_gpu_stream.cpp`) |
| A loader returns the model by value | Config pointers and the `WeightSource` point into a dead stack frame | Re-point them on the heap, as `llamaLoader` and `qwen38Loader` do |
| A test module not referenced in `test {}` | The tests never run | Check the test count after adding tests |
| Zig 0.16 | `std.process.args()` is gone | Standalone programs use `pub fn main(init: std.process.Init)` and `init.minimal.args.toSlice` |
| Unknown template or tool family | Silent fallback, no error | Check logs and streamed output explicitly during adaptation |
| ANE procedure IDs follow sorted function names | The wrong function runs and RMS jumps | Look IDs up by name with `kANEFModelProcedureNameToIDMapKey` |
| libdispatch traps when a semaphore is released below its initial count | Server crashed on exit | Restore the count before destruction |
| A leftover server holds the port | New servers fail to bind but the script continued; a batch of A/B runs all measured one process | `ab_ctx2k.sh` checks the port; kill with `pkill -f "[s]erve --model"` |
| Reusing one prompt across samples | Prefix snapshot hits make TTFT and decode incomparable | Vary the prompt per sample or turn snapshots off |
| MLX kernel selection rules change between versions | Local `../mlx` and the installed library behave differently | Read the installed version's source (`git show vX.Y.Z:`) |

## 8. Checklist

- [ ] §0 answered; template chosen; reference implementation and oracle available
- [ ] Registry entry, loader, adapter
- [ ] Chat template, tool family, thinking split
- [ ] Stage 1 acceptance, including three identical requests on one server
- [ ] Oracle and per-layer alignment; tests registered and confirmed running
- [ ] Serving features accepted one by one (snapshots, chunking, vision, batched, embeddings)
- [ ] Speculative decoding: greedy matches exactly; acceptance and per-round times recorded
- [ ] Same-machine comparison (ABBA, server restarted per sample); attribution written into a spec
- [ ] ANE split applicability decided; engine gate passed if it applies
- [ ] Delivery: correctness gate, unit tests, kernel tests, default path unchanged, docs and raw data in place
