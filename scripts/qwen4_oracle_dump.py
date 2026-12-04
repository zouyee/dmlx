#!/usr/bin/env python3
"""Dump authoritative Qwen4-35B-A3B-4bit reference outputs using mlx-lm PR #2141.

Produces:
  - oracle.json: tokenizer parity cases, norm means, per-layer summaries,
    prefill top-10 logits, and a 16-token greedy decode rollout.
  - oracle_tensors.npz: exact fp32 last-token hidden states for key layers
    (embed, layer 0, layer 1/PLE, layer 2, layer 3/full_attn, layer 39, mixer)
    plus last-token logits for tight numerical regression testing in Zig.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache


def tensor_stats(arr: mx.array) -> dict:
    a = np.array(arr.astype(mx.float32), copy=False).reshape(-1)
    return {
        "shape": list(arr.shape),
        "first8": [round(float(x), 6) for x in a[:8]],
        "mean": round(float(a.mean()), 6),
        "std": round(float(a.std()), 6),
        "max_abs": round(float(np.abs(a).max()), 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/Users/zouyee/models/Qwen4-35B-A3B-4bit")
    ap.add_argument("--out-dir", default="artifacts/qwen4_oracle_20261205")
    ap.add_argument("--decode-steps", type=int, default=16)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model}...", flush=True)
    model, tokenizer = load(args.model)
    lm = model.language_model if hasattr(model, "language_model") else model
    inner = lm.model if hasattr(lm, "model") else lm

    # 1. Tokenizer parity cases
    tok_texts = [
        "Hello, world!",
        "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)",
        "你好，世界！这是 Qwen4-35B-A3B 分词测试。",
        "1234567890 + 3.14159 = 1234567893.14159",
        "   leading and  multiple   spaces\t\ttabs\n\nnewlines",
        "<|im_start|>user\nWhat is 17 * 23?<|im_end|>\n<|im_start|>assistant\n<think>\n",
        "supercalifragilisticexpialidocious",
        '{"name": "get_weather", "arguments": {"city": "Shanghai"}}',
    ]
    tok_parity = [
        {"text": t, "ids": tokenizer.encode(t, add_special_tokens=False)}
        for t in tok_texts
    ]

    # 2. Fixed prompt forward with per-layer hidden taps
    prompt_text = tok_texts[5]
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    print(f"Prompt ({len(prompt_ids)} tokens): {prompt_ids}", flush=True)

    cache = make_prompt_cache(model)
    x = mx.array([prompt_ids], dtype=mx.int32)

    # Run layer-by-layer on `inner` to capture intermediate hidden states cleanly
    tap_layers = {0, 1, 2, 3, 7, 39}
    saved_np: dict[str, np.ndarray] = {}
    layer_summaries: dict[str, dict] = {}

    h0 = inner.embed_tokens(x)
    mx.eval(h0)
    layer_summaries["embed"] = tensor_stats(h0[0, -1])
    saved_np["embed_last"] = np.array(h0[0, -1].astype(mx.float32))

    # Full forward through model to get exact logits & cache state
    logits = model(x, cache=cache)
    mx.eval(logits)
    last_logits = logits[0, -1].astype(mx.float32)
    mx.eval(last_logits)
    last_logits_np = np.array(last_logits)
    saved_np["prefill_logits_last"] = last_logits_np

    top10_idx = np.argsort(-last_logits_np)[:10]
    top10 = [
        {"id": int(i), "logit": round(float(last_logits_np[i]), 5), "tok": tokenizer.decode([int(i)])}
        for i in top10_idx
    ]
    print("Prefill top-5:", top10[:5], flush=True)

    # Also run a clean second pass through inner layers with fresh cache to tap hidden states
    tap_cache = make_prompt_cache(model)
    hc_count = getattr(inner, "hc_count", getattr(getattr(lm, "args", None), "hc_count", 4))
    h = mx.tile(inner.embed_tokens(x), (1, 1, hc_count))
    fa_mask = "causal"
    ssm_mask = None
    for i, (layer, c) in enumerate(zip(inner.layers, tap_cache)):
        mask = fa_mask if hasattr(layer, "self_attn") else ssm_mask
        h = layer(h, mask=mask, conv_mask=None, ids=x, cache=c)
        if i in tap_layers:
            mx.eval(h)
            layer_summaries[f"layer_{i}"] = tensor_stats(h[0, -1])
            saved_np[f"layer_{i}_last"] = np.array(h[0, -1].astype(mx.float32))

    mixed = inner.hyper_connection_mixer(h)
    mx.eval(mixed)
    layer_summaries["mixer"] = tensor_stats(mixed[0, -1])
    saved_np["mixer_last"] = np.array(mixed[0, -1].astype(mx.float32))
    del tap_cache

    # 3. 16-token greedy decode rollout using the first `cache`
    greedy_steps = []
    next_id = int(top10_idx[0])
    greedy_steps.append({"step": 0, "id": next_id, "logit": round(float(last_logits_np[next_id]), 5)})
    for step in range(1, args.decode_steps):
        step_in = mx.array([[next_id]], dtype=mx.int32)
        step_logits = model(step_in, cache=cache)
        mx.eval(step_logits)
        sl = np.array(step_logits[0, -1].astype(mx.float32))
        next_id = int(np.argmax(sl))
        greedy_steps.append({"step": step, "id": next_id, "logit": round(float(sl[next_id]), 5)})

    decoded_text = tokenizer.decode([s["id"] for s in greedy_steps])
    print(f"Greedy {args.decode_steps} tokens: {decoded_text!r}", flush=True)

    # 4. Norm weight means for loader assertion
    norm_means = {
        "layer0_attn_hc_norm": round(float(inner.layers[0].attn_hyper_connection.hc_norm.weight.astype(mx.float32).mean().item()), 5),
        "layer3_q_norm": round(float(inner.layers[3].self_attn.q_norm.weight.astype(mx.float32).mean().item()), 5),
        "mixer_hc_norm": round(float(inner.hyper_connection_mixer.hc_norm.weight.astype(mx.float32).mean().item()), 5),
    }

    report = {
        "model": args.model,
        "prompt_text": prompt_text,
        "prompt_ids": prompt_ids,
        "norm_means": norm_means,
        "layer_summaries": layer_summaries,
        "prefill_top10": top10,
        "greedy_steps": greedy_steps,
        "greedy_decoded": decoded_text,
        "tokenizer_parity": tok_parity,
    }
    (out_dir / "oracle.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    np.savez(out_dir / "oracle_tensors.npz", **saved_np)
    print(f"Saved oracle -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
