#!/usr/bin/env python3
"""Serial SSE A/B client with fixed prompts, seeds, hashes, and JSONL output."""

import hashlib
import json
import sys
import time
import urllib.request


def make_prompt(n_tokens_approx):
    base = (
        "You are debugging a Python CLI tool that crashes with KeyError when a "
        "config section is missing. Read the transcript and fix it.\n"
    )
    filler = (
        "src/config.py:42: section = cfg['paths']\n"
        "ASSISTANT: reading config.py around the KeyError.\n"
        "TOOL[read] src/config.py:30-60\n"
        "def load(path):\n    cfg = parse_ini(path)\n"
        "    section = cfg['paths']\n    return [Path(p) for p in section]\n"
    )
    return base + "\n" + filler * max(1, n_tokens_approx // 75)


def run_request(port, model, prompt, max_tokens, temperature, thinking, seed, tag, ignore_eos=False):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": ignore_eos,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    request = urllib.request.Request(
        f"http://localhost:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.time()
    ttft = None
    pieces = []
    finish = None
    usage = None
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                if line.strip() == b"data: [DONE]":
                    break
                try:
                    data = json.loads(line[5:])
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if data.get("usage"):
                    usage = data["usage"]
                choice = (data.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                if piece:
                    pieces.append(piece)
                    if ttft is None:
                        ttft = time.time() - started
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    except Exception as exc:
        return {"tag": tag, "seed": seed, "error": str(exc)}
    wall = time.time() - started
    text = "".join(pieces)
    return {
        "tag": tag,
        "seed": seed,
        "ttft": ttft or 0,
        "decode": (len(pieces) - 1) / max(1e-9, wall - (ttft or wall)),
        "chunks": len(pieces),
        "wall": wall,
        "finish": finish,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "text": text,
        "prompt_tokens": usage.get("prompt_tokens") if usage else None,
        "completion_tokens": usage.get("completion_tokens") if usage else None,
    }


def emit(handle, label, row):
    row = {"label": label, **row}
    line = json.dumps(row)
    print(line, flush=True)
    handle.write(line + "\n")
    handle.flush()


def main():
    if len(sys.argv) not in (4, 5):
        raise SystemExit("usage: client_ab_bench.py PORT LABEL OUTPUT_JSONL [TEMPERATURE]")
    port = int(sys.argv[1])
    label = sys.argv[2]
    temperature = float(sys.argv[4]) if len(sys.argv) == 5 else 0.8
    with open(sys.argv[3], "w") as output:
        emit(output, label, run_request(port, "m", "hi", 8, 0.0, False, 1, "warmup"))
        for rep in (1, 2):
            for size, tokens, seed in (("short", 100, 4101), ("mid-2k", 2000, 4202), ("long-8k", 8000, 4303)):
                row = run_request(port, "m", make_prompt(tokens), 256, temperature, True, seed, f"think-on/{size}/r{rep}")
                emit(output, label, row)


if __name__ == "__main__":
    main()
