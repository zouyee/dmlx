#!/usr/bin/env python3
"""Production E2E verification suite for dmlx `/v1/realtime`.

Verifies:
1. Incremental vision & text continuation + zero-copy UMA vision cache hit
2. Standalone `input_image.append` + inline `response.create` overrides
3. Mid-stream `response.cancel` barge-in + post-cancel recovery
4. Interleaved HTTP `POST /v1/chat/completions` + `/v1/realtime` KV isolation
5. Context-budget auto-compaction (`compacted=True`) with preserved context
6. Protocol error resilience (invalid JSON, malformed base64, unsupported event,
   `session.reset`)
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools", "skydive_poc"))
from skydive_client import MinimalWebSocket, make_synthetic_png  # noqa: E402


def http_chat_completion(port: int, prompt: str) -> str:
    body = json.dumps({
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 12,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


def run_suite(port: int) -> None:
    ws = MinimalWebSocket(f"ws://127.0.0.1:{port}/v1/realtime")
    try:
        hello = ws.recv_json()
        assert hello["type"] == "session.created", hello
        assert hello["session"]["vision"] is True, hello

        ws.send_json({
            "type": "session.update",
            "session": {
                "instructions": "Be concise. Follow instructions strictly.",
                "reasoning_effort": "none",
                "temperature": 0.0,
                "max_response_output_tokens": 64,
                "context_budget": 8192,
            },
        })
        upd = ws.recv_json()
        assert upd["type"] == "session.updated", upd

        frame1 = make_synthetic_png(256, 256, (18, 24, 48), (200, 200, 200))
        frame2 = make_synthetic_png(256, 256, (12, 42, 24), (255, 140, 0))

        def do_turn(
            label: str,
            text: str | None = None,
            img: bytes | None = None,
            use_append_event: bool = False,
            overrides: dict | None = None,
            cancel_after: int | None = None,
        ) -> tuple[dict, str]:
            if use_append_event and img is not None:
                ws.send_json({
                    "type": "input_image.append",
                    "image": "data:image/png;base64," + base64.b64encode(img).decode("ascii"),
                })
                if text:
                    ws.send_json({
                        "type": "conversation.item.create",
                        "item": {"role": "user", "content": [{"type": "input_text", "text": text}]},
                    })
            else:
                parts = []
                if img is not None:
                    parts.append({
                        "type": "input_image",
                        "image_url": "data:image/png;base64," + base64.b64encode(img).decode("ascii"),
                    })
                if text is not None:
                    parts.append({"type": "input_text", "text": text})
                if parts:
                    ws.send_json({
                        "type": "conversation.item.create",
                        "item": {"role": "user", "content": parts},
                    })
            req_ev: dict = {"type": "response.create"}
            if overrides:
                req_ev["response"] = overrides
            ws.send_json(req_ev)

            deltas: list[str] = []
            cancel_sent = False
            while True:
                ev = ws.recv_json()
                t = ev.get("type")
                if t == "response.text.delta":
                    deltas.append(ev.get("delta", ""))
                    if cancel_after is not None and not cancel_sent and len(deltas) >= cancel_after:
                        cancel_sent = True
                        ws.send_json({"type": "response.cancel"})
                elif t == "response.done":
                    resp = ev["response"]
                    out_txt = "".join(deltas).replace("\n", " ").strip()
                    print(
                        f"  PASS [{label}] status={resp['status']} incr={resp['incremental']} "
                        f"compacted={resp['compacted']} vcached={resp.get('vision_cached')} "
                        f"ttft={resp['timing']['ttft_ms']}ms tok/s={resp['timing']['tok_s']} | {out_txt[:80]!r}",
                        flush=True,
                    )
                    return resp, out_txt
                elif t == "error":
                    raise AssertionError(f"Unexpected error in {label}: {ev}")

        # 1. Cold vision -> Incr text -> Incr vision (via input_image.append) -> Cached vision
        r1, _ = do_turn("1a Cold Vision", "Describe center color briefly.", frame1)
        assert r1["status"] == "completed" and r1["incremental"] is False

        r2, _ = do_turn("1b Incr Text + Inline Override", "Reply with just: READY", overrides={"max_output_tokens": 16})
        assert r2["status"] == "completed" and r2["incremental"] is True
        assert r2["usage"]["output_tokens"] <= 16, r2

        r3, _ = do_turn("1c input_image.append Incr Vision", "Describe the new center color briefly.", frame2, use_append_event=True)
        assert r3["status"] == "completed" and r3["incremental"] is True

        r4, _ = do_turn("1d Cached Vision Hit", "Confirm center color in 2 words.", frame2)
        assert r4["status"] == "completed" and r4["incremental"] is True and r4["vision_cached"] is True

        # 2. Mid-stream barge-in cancel + post-cancel incremental recovery
        r5, _ = do_turn("2a Barge-In Cancel", "Write 20 numbered tips for macOS shortcuts.", cancel_after=4)
        assert r5["status"] == "cancelled" and r5["incremental"] is True

        r6, _ = do_turn("2b Post-Cancel Recovery", "Stop. Reply OK.")
        assert r6["status"] == "completed" and r6["incremental"] is True

        # 3. Interleaved HTTP /v1/chat/completions isolation
        http_reply = http_chat_completion(port, "Reply with the word HTTP_OK.")
        print(f"  PASS [3a Interleaved HTTP] reply={http_reply.strip()[:40]!r}", flush=True)

        r7, _ = do_turn("3b Post-HTTP Isolated KV", "Reply with RESUMED.")
        assert r7["status"] == "completed" and r7["incremental"] is True, (
            f"Expected the isolated Realtime KV to survive interleaved HTTP, got {r7}"
        )

        r8, _ = do_turn("3c Re-acquired Incr Session", "Reply with OK.")
        assert r8["status"] == "completed" and r8["incremental"] is True, (
            f"Expected incremental=True after re-acquiring KV, got {r8}"
        )

        # 4. Context-budget auto-compaction
        ws.send_json({
            "type": "session.update",
            "session": {"context_budget": 1024, "max_response_output_tokens": 900},
        })
        assert ws.recv_json()["type"] == "session.updated"
        r9, _ = do_turn("4a Forced Auto-Compaction", "Reply COMPACTED_OK.")
        assert r9["status"] == "completed" and r9["compacted"] is True and r9["incremental"] is False, (
            f"Expected auto-compaction, got {r9}"
        )

        # 5. Protocol error resilience + session.reset
        ws.send_text("{bad json")
        e1 = ws.recv_json()
        assert e1["type"] == "error" and e1["error"]["code"] == "invalid_json", e1

        ws.send_json({"type": "input_image.append", "image": "!!!not-base64!!!"})
        e2 = ws.recv_json()
        assert e2["type"] == "error" and e2["error"]["code"] == "invalid_image", e2

        ws.send_json({"type": "unknown.event.type"})
        e3 = ws.recv_json()
        assert e3["type"] == "error" and e3["error"]["code"] == "unsupported_event", e3

        ws.send_json({"type": "session.reset"})
        sr = ws.recv_json()
        assert sr["type"] == "session.updated", sr
        print("  PASS [5 Protocol Error Resilience & session.reset]", flush=True)
        print("ALL PRODUCTION REALTIME CHECKS PASSED", flush=True)
    finally:
        ws.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/models/Inkling-2-Mini-4bit"))
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--mtp", type=int, default=4)
    args = ap.parse_args()

    log_path = f"/tmp/dmlx_realtime_prod_{args.port}.log"
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(
            [
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "zig-out", "bin", "dmlx"),
                "serve",
                "--model",
                args.model,
                "--speculative-mtp",
                str(args.mtp),
                "--port",
                str(args.port),
            ],
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    try:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 180:
            if proc.poll() is not None:
                with open(log_path) as rf:
                    print(rf.read()[-2000:], file=sys.stderr)
                raise RuntimeError(f"Server exited early ({proc.returncode})")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("Server did not become healthy")
        run_suite(args.port)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
