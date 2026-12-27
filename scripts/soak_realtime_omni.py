#!/usr/bin/env python3
"""Long Qwen3-Omni Realtime soak with per-turn audio, cancellation, vision reuse and RSS."""

from __future__ import annotations

import argparse
import base64
import faulthandler
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools", "skydive_poc"))
from skydive_client import MinimalWebSocket, make_synthetic_png  # noqa: E402


def rss_bytes(pid: int) -> int:
    output = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True)
    return int(output.strip()) * 1024


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.path.expanduser("~/models/Qwen3-Omni-30B-A3B-Instruct-4bit"))
    parser.add_argument("--port", type=int, default=18120)
    parser.add_argument("--turns", type=int, default=12)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument("--context-budget", type=int, default=2048)
    parser.add_argument("--turn-timeout-seconds", type=int, default=180)
    parser.add_argument("--max-rss-gib", type=float, default=40.0)
    parser.add_argument("--image-every", type=int, default=3, help="send an image on turns where turn %% N == 1; 0 disables images")
    parser.add_argument("--cancel-every", type=int, default=4, help="cancel turns where turn %% N == N-1; 0 disables cancels")
    args = parser.parse_args()
    if args.turns < 1:
        parser.error("--turns must be positive")

    faulthandler.dump_traceback_later(120, repeat=True)
    log_path = f"/tmp/dmlx_omni_soak_{args.port}.log"
    with open(log_path, "w") as log:
        proc = subprocess.Popen(
            [
                os.path.join(os.path.dirname(__file__), "..", "zig-out", "bin", "dmlx"),
                "serve",
                "--model",
                args.model,
                "--speculative-mtp",
                "4",
                "--port",
                str(args.port),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        samples = []
        cache_hits = 0
        compactions = 0
        cancelled = 0
        try:
            deadline = time.monotonic() + 180
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited {proc.returncode}; see {log_path}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except Exception:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"server health timeout; see {log_path}")
                    time.sleep(0.5)

            ws = MinimalWebSocket(f"ws://127.0.0.1:{args.port}/v1/realtime", timeout=120)
            try:
                assert ws.recv_json()["type"] == "session.created"
                ws.send_json({
                    "type": "session.update",
                    "session": {
                        "instructions": "Speak clearly and produce the full requested story without abbreviating.",
                        "modalities": ["text", "audio"],
                        "voice": "alloy",
                        "temperature": 0.0,
                        "max_response_output_tokens": args.max_output_tokens,
                        "context_budget": args.context_budget,
                    },
                })
                assert ws.recv_json()["type"] == "session.updated"
                frame = make_synthetic_png(256, 256, (18, 24, 48), (200, 200, 200))

                for turn in range(args.turns):
                    should_cancel = args.cancel_every > 0 and turn > 0 and turn % args.cancel_every == args.cancel_every - 1
                    include_image = args.image_every > 0 and turn % args.image_every == 1
                    prompt = (
                        f"Story {turn + 1}: write at least 200 words about a robot learning music lesson {turn + 1}. "
                        "Include a beginning, a challenge and a resolution."
                    )
                    if include_image:
                        ws.send_json({
                            "type": "conversation.item.create",
                            "item": {
                                "role": "user",
                                "content": [
                                    {"type": "input_text", "text": prompt},
                                    {
                                        "type": "input_image",
                                        "image_url": "data:image/png;base64," + base64.b64encode(frame).decode("ascii"),
                                    },
                                ],
                            },
                        })
                    else:
                        ws.send_json({
                            "type": "conversation.item.create",
                            "item": {"role": "user", "content": [{"type": "input_text", "text": prompt}]},
                        })
                    ws.send_json({"type": "response.create"})

                    audio_bytes = 0
                    text_deltas = 0
                    text_chars = 0
                    cancel_sent = False
                    started = time.monotonic()
                    response = None
                    while response is None:
                        if time.monotonic() - started > args.turn_timeout_seconds:
                            raise TimeoutError(f"turn {turn + 1} exceeded {args.turn_timeout_seconds}s")
                        event = ws.recv_json()
                        kind = event.get("type")
                        if kind == "response.text.delta":
                            text_deltas += 1
                            text_chars += len(event.get("delta", ""))
                            if should_cancel and text_deltas >= 3 and not cancel_sent:
                                ws.send_json({"type": "response.cancel"})
                                cancel_sent = True
                        elif kind == "response.audio.delta":
                            audio_bytes += len(base64.b64decode(event["delta"]))
                        elif kind == "response.done":
                            response = event["response"]
                        elif kind == "error":
                            raise AssertionError(event)

                    expected_status = "cancelled" if should_cancel else "completed"
                    assert response["status"] == expected_status, response
                    if should_cancel:
                        cancelled += 1
                    else:
                        assert audio_bytes > 1000, response
                    cache_hits += int(response.get("vision_cached", False))
                    compactions += int(response.get("compacted", False))
                    rss = rss_bytes(proc.pid)
                    samples.append(rss)
                    assert rss <= args.max_rss_gib * 1024**3, (rss, args.max_rss_gib)
                    print(json.dumps({
                        "turn": turn + 1,
                        "status": response["status"],
                        "audio_bytes": audio_bytes,
                        "text_chars": text_chars,
                        "cache_hit": response.get("vision_cached", False),
                        "compacted": response.get("compacted", False),
                        "rss_gib": round(rss / 1024**3, 3),
                        "elapsed_s": round(time.monotonic() - started, 2),
                        "audio_x_realtime": round((audio_bytes / 48000.0) / max(time.monotonic() - started, 1e-6), 2),
                    }), flush=True)
            finally:
                ws.close()

            if args.turns >= 8 and args.image_every > 0:
                assert cache_hits > 0, "no vision cache hit exercised"
            if args.turns >= 8:
                assert compactions > 0, "no context compaction exercised"
            print(json.dumps({
                "result": "PASS",
                "turns": args.turns,
                "cancelled": cancelled,
                "cache_hits": cache_hits,
                "compactions": compactions,
                "rss_initial_gib": round(samples[0] / 1024**3, 3),
                "rss_final_gib": round(samples[-1] / 1024**3, 3),
                "rss_peak_gib": round(max(samples) / 1024**3, 3),
                "rss_growth_gib": round((samples[-1] - samples[0]) / 1024**3, 3),
            }), flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
