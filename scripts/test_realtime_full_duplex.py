#!/usr/bin/env python3
"""Complete Full-Duplex E2E verification suite for dmlx `/v1/realtime` (Qwen3-Omni).

Verifies real M4 Pro end-to-end behavior against a live `dmlx serve`:
1. Binary WebSocket raw PCM16 ingress + VAD `.pause_prefetch` AudioTower hit
2. Pure-Zig NLMS Acoustic Echo Cancellation (looped-back playback does not false barge-in)
3. Full-duplex mid-stream barge-in (`output_audio_buffer.cleared` + cancel) with
   automatic VAD speech handoff -> `.speech_stopped` -> Turn 2 coherent reply
4. Exact `conversation.item.truncate` Thinker KV rollback (`kv_len` shrinks cleanly)
5. Mid-stream `response.create` cancel-and-replace + voice switch (`ethan`) + sampling
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import queue
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools", "skydive_poc"))
from skydive_client import MinimalWebSocket  # noqa: E402


class FullDuplexWs(MinimalWebSocket):
    """Thread-safe extension of MinimalWebSocket with binary PCM16 frames and async reader."""

    def __init__(self, url: str, timeout: float = 120.0):
        super().__init__(url, timeout=timeout)
        self._send_lock = threading.Lock()
        self.events: queue.Queue[dict] = queue.Queue()
        self._stop = threading.Event()
        self._reader_err: Exception | None = None
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def send_text(self, text: str) -> None:
        with self._send_lock:
            self._send_frame(0x1, text.encode("utf-8"))

    def send_binary(self, data: bytes) -> None:
        with self._send_lock:
            self._send_frame(0x2, data)

    def _read_loop(self) -> None:
        try:
            while not self._stop.is_set():
                ev = self.recv_json()
                ev["_recv_t"] = time.perf_counter()
                self.events.put(ev)
        except Exception as exc:
            if not self._stop.is_set():
                self._reader_err = exc
                self.events.put({"type": "_reader_eof", "error": str(exc)})

    def next_event(self, timeout: float = 60.0) -> dict:
        ev = self.events.get(timeout=timeout)
        if ev.get("type") == "_reader_eof":
            raise ConnectionError(f"WebSocket reader ended unexpectedly: {ev.get('error')}")
        return ev

    def drain_until(self, predicate, timeout: float = 90.0) -> list[dict]:
        collected: list[dict] = []
        deadline = time.perf_counter() + timeout
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0:
                types = [e.get("type") for e in collected[-12:]]
                raise TimeoutError(f"Timed out waiting for event; recent={types}")
            ev = self.next_event(timeout=rem)
            collected.append(ev)
            if predicate(ev):
                return collected

    def close(self) -> None:
        self._stop.set()
        super().close()
        self._reader.join(timeout=2.0)


def synthesize_speech_pcm24k(text: str) -> bytes:
    """Use macOS built-in `say` to produce real 24 kHz mono PCM16-LE speech."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name
    try:
        subprocess.run(
            ["say", "-o", wav_path, "--data-format=LEI16@24000", "--channels=1", text],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        with wave.open(wav_path, "rb") as wf:
            assert wf.getframerate() == 24000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2
            return wf.readframes(wf.getnframes())
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


def make_silence_pcm24k(ms: int) -> bytes:
    n_samples = (24000 * ms) // 1000
    return b"\x00\x00" * n_samples


def scale_pcm16(pcm: bytes, gain: float) -> bytes:
    n = len(pcm) // 2
    samples = struct.unpack(f"<{n}h", pcm[: n * 2])
    out = [max(-32767, min(32767, int(round(s * gain)))) for s in samples]
    return struct.pack(f"<{n}h", *out)


def stream_pcm_chunks(ws: FullDuplexWs, pcm: bytes, chunk_ms: int = 20, pace_s: float = 0.005, binary: bool = True) -> None:
    chunk_bytes = ((24000 * chunk_ms) // 1000) * 2
    for off in range(0, len(pcm), chunk_bytes):
        part = pcm[off : off + chunk_bytes]
        if binary:
            ws.send_binary(part)
        else:
            ws.send_json({
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(part).decode("ascii"),
            })
        if pace_s > 0:
            time.sleep(pace_s)


def run_suite(port: int) -> None:
    print("[1/5] Generating real 24 kHz PCM16 speech fixtures via macOS say...", flush=True)
    speech_hello = synthesize_speech_pcm24k("Hello! Please reply in one short sentence.")
    speech_interrupt = synthesize_speech_pcm24k("Stop right there! Just say the word banana.")

    ws = FullDuplexWs(f"ws://127.0.0.1:{port}/v1/realtime")
    try:
        hello = ws.next_event()
        assert hello["type"] == "session.created", hello
        assert hello["session"]["echo_cancellation"] is True, hello

        ws.send_json({
            "type": "session.update",
            "session": {
                "instructions": "You are a concise real-time voice assistant. Follow user interruptions immediately.",
                "modalities": ["text", "audio"],
                "voice": "chelsie",
                "echo_cancellation": True,
                "temperature": 0.0,
                "max_response_output_tokens": 96,
                "turn_detection": {
                    "type": "server_vad",
                    "silence_duration_ms": 650,
                    "create_response": True,
                    "interrupt_response": True,
                },
            },
        })
        upd = ws.next_event()
        assert upd["type"] == "session.updated", upd

        # ------------------------------------------------------------------
        # Test 1: Binary PCM16 ingress + VAD `.pause_prefetch` hit
        # ------------------------------------------------------------------
        print("[Test 1] Binary PCM16 ingress + VAD pause_prefetch speculative AudioTower...", flush=True)
        stream_pcm_chunks(ws, speech_hello, chunk_ms=20, pace_s=0.004, binary=True)
        # Stream 340 ms silence to trigger `.pause_prefetch` (300 ms), then wait 300 ms
        # while worker speculatively finishes AudioTower before final 360 ms silence arrives.
        stream_pcm_chunks(ws, make_silence_pcm24k(340), chunk_ms=20, pace_s=0.004, binary=True)
        time.sleep(0.45)
        stream_pcm_chunks(ws, make_silence_pcm24k(400), chunk_ms=20, pace_s=0.004, binary=True)

        evs1 = ws.drain_until(lambda e: e.get("type") == "response.done", timeout=120.0)
        types1 = [e["type"] for e in evs1]
        assert "input_audio_buffer.speech_started" in types1, types1
        assert "input_audio_buffer.speech_stopped" in types1, types1
        assert "input_audio_buffer.committed" in types1, types1
        audio_chunks1 = [e for e in evs1 if e["type"] == "response.audio.delta"]
        assert len(audio_chunks1) > 0, "Expected 24 kHz audio deltas in Test 1"
        done1 = evs1[-1]["response"]
        txt1 = "".join(e.get("delta", "") for e in evs1 if e["type"] == "response.text.delta").strip()
        assert done1["status"] == "completed", done1
        assert done1["audio_prefetch_hit"] is True, f"Expected audio_prefetch_hit=True, got {done1}"
        print(
            f"  PASS [Test 1] prefetch_hit={done1['audio_prefetch_hit']} audio_chunks={len(audio_chunks1)} "
            f"kv={done1['kv_len']} ttft={done1['timing']['ttft_ms']}ms | {txt1[:70]!r}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Test 2: Pure-Zig NLMS Acoustic Echo Cancellation (zero false barge-in)
        # ------------------------------------------------------------------
        print("[Test 2] Open-speaker AEC echo loopback (must NOT self-interrupt)...", flush=True)
        ws.send_json({
            "type": "conversation.item.create",
            "item": {
                "role": "user",
                "content": [{"type": "input_text", "text": "Count from one to six in words, one sentence."}],
            },
        })
        ws.send_json({"type": "response.create", "response": {"max_output_tokens": 48}})

        echo_delay_bytes = ((24000 * 12) // 1000) * 2  # 12 ms acoustic delay
        echo_pipe = bytearray(b"\x00" * echo_delay_bytes)
        echo_sent_bytes = 0
        evs2: list[dict] = []
        while True:
            ev = ws.next_event(timeout=90.0)
            evs2.append(ev)
            if ev["type"] == "response.audio.delta":
                far_pcm = base64.b64decode(ev["delta"])
                echo_pipe.extend(scale_pcm16(far_pcm, 0.45))
                send_now = bytes(echo_pipe[: len(far_pcm)])
                del echo_pipe[: len(far_pcm)]
                # Feed attenuated delayed speaker echo back into mic while assistant speaks!
                stream_pcm_chunks(ws, send_now, chunk_ms=20, pace_s=0.0, binary=True)
                echo_sent_bytes += len(send_now)
            elif ev["type"] == "response.done":
                break
        done2 = evs2[-1]["response"]
        cleared2 = [e for e in evs2 if e["type"] == "output_audio_buffer.cleared"]
        assert done2["status"] == "completed", f"AEC failed — echo caused false barge-in: {done2}"
        assert len(cleared2) == 0, f"Unexpected audio buffer clear during pure echo: {cleared2}"
        assert echo_sent_bytes > 0
        print(
            f"  PASS [Test 2] looped {echo_sent_bytes // 48} ms speaker echo back to mic -> "
            f"status={done2['status']} false_barge_in=0 kv={done2['kv_len']}",
            flush=True,
        )
        # Let AEC tail settle and clear any idle residual buffer.
        stream_pcm_chunks(ws, make_silence_pcm24k(400), chunk_ms=20, pace_s=0.002, binary=True)
        ws.send_json({"type": "input_audio_buffer.clear"})
        ws.drain_until(lambda e: e.get("type") == "input_audio_buffer.cleared", timeout=10.0)

        # ------------------------------------------------------------------
        # Test 3: Full-Duplex Mid-Stream Barge-In -> Seamless VAD Handoff -> Turn 2
        # ------------------------------------------------------------------
        print("[Test 3] Full-duplex mid-stream barge-in + automatic VAD speech handoff to Turn 2...", flush=True)
        ws.send_json({
            "type": "conversation.item.create",
            "item": {
                "role": "user",
                "content": [{
                    "type": "input_text",
                    "text": "Explain twenty different facts about the solar system in long detail.",
                }],
            },
        })
        ws.send_json({"type": "response.create", "response": {"max_output_tokens": 160}})

        # Wait until assistant actively starts streaming audio deltas.
        first_audio_ev = ws.drain_until(lambda e: e.get("type") == "response.audio.delta", timeout=90.0)[-1]
        assert first_audio_ev["type"] == "response.audio.delta"
        barge_start_t = time.perf_counter()

        # Stream interrupting user speech + 800 ms trailing silence concurrently!
        def send_interruption() -> None:
            stream_pcm_chunks(ws, speech_interrupt, chunk_ms=20, pace_s=0.005, binary=True)
            stream_pcm_chunks(ws, make_silence_pcm24k(800), chunk_ms=20, pace_s=0.004, binary=True)

        sender_th = threading.Thread(target=send_interruption, daemon=True)
        sender_th.start()

        # Collect events across BOTH the cancelled Turn A AND the auto-triggered Turn B!
        done_events: list[dict] = []
        cleared_t: float | None = None
        saw_speech_started = False
        saw_speech_stopped = False
        turn_b_text: list[str] = []
        current_resp_id: str | None = None

        deadline = time.perf_counter() + 120.0
        while len(done_events) < 2:
            ev = ws.next_event(timeout=max(1.0, deadline - time.perf_counter()))
            t = ev["type"]
            if t == "output_audio_buffer.cleared" and cleared_t is None:
                cleared_t = ev["_recv_t"]
            elif t == "input_audio_buffer.speech_started":
                saw_speech_started = True
            elif t == "input_audio_buffer.speech_stopped":
                saw_speech_stopped = True
            elif t == "response.created":
                current_resp_id = ev["response"]["id"]
            elif t == "response.text.delta" and len(done_events) == 1:
                turn_b_text.append(ev.get("delta", ""))
            elif t == "response.done":
                done_events.append(ev["response"])

        sender_th.join(timeout=10.0)
        turn_a_done, turn_b_done = done_events[0], done_events[1]
        assert cleared_t is not None, "Expected output_audio_buffer.cleared on barge-in"
        assert saw_speech_started, "Expected speech_started on barge-in"
        assert saw_speech_stopped, "Expected automatic speech_stopped after barge-in (handoff bug!)"
        assert turn_a_done["status"] == "cancelled", f"Turn A should be cancelled: {turn_a_done}"
        assert turn_b_done["status"] == "completed", f"Turn B should complete: {turn_b_done}"
        assert turn_b_done["incremental"] is True, f"Turn B should keep incremental KV: {turn_b_done}"
        b_out = "".join(turn_b_text).strip()
        assert len(b_out) > 0, "Expected non-empty Turn B response after barge-in"
        print(
            f"  PASS [Test 3] TurnA=cancelled(kv={turn_a_done['kv_len']}) -> auto speech_stopped -> "
            f"TurnB=completed(kv={turn_b_done['kv_len']}, incr={turn_b_done['incremental']}) | {b_out[:70]!r}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Test 4: Exact `conversation.item.truncate` Thinker KV rollback
        # ------------------------------------------------------------------
        print("[Test 4] Exact conversation.item.truncate Thinker KV rollback...", flush=True)
        ws.send_json({
            "type": "conversation.item.create",
            "item": {
                "role": "user",
                "content": [{"type": "input_text", "text": "Write three short sentences about oceans."}],
            },
        })
        ws.send_json({"type": "response.create", "response": {"max_output_tokens": 64}})
        evs4 = ws.drain_until(lambda e: e.get("type") == "response.done", timeout=90.0)
        done4 = evs4[-1]["response"]
        item_id4 = done4["item_id"]
        kv_before_trunc = done4["kv_len"]
        assert done4["status"] == "completed" and kv_before_trunc > 20, done4

        ws.send_json({
            "type": "conversation.item.truncate",
            "item_id": item_id4,
            "content_index": 0,
            "audio_end_ms": 160,
        })
        trunc_ev = ws.drain_until(lambda e: e.get("type") == "conversation.item.truncated", timeout=20.0)[-1]
        kv_after_trunc = trunc_ev["kv_len"]
        assert kv_after_trunc < kv_before_trunc, (
            f"Expected KV rollback after truncate: before={kv_before_trunc} after={kv_after_trunc}"
        )

        # Duplicate truncate at the same audio_end_ms must be idempotent (no duplicate <|im_end|>\n).
        ws.send_json({
            "type": "conversation.item.truncate",
            "item_id": item_id4,
            "content_index": 0,
            "audio_end_ms": 160,
        })
        trunc_ev2 = ws.drain_until(lambda e: e.get("type") == "conversation.item.truncated", timeout=20.0)[-1]
        assert trunc_ev2["kv_len"] == kv_after_trunc, (
            f"Duplicate truncate mutated KV: first={kv_after_trunc} second={trunc_ev2['kv_len']}"
        )

        # Verify subsequent turn stays coherent on rolled-back KV.
        ws.send_json({
            "type": "conversation.item.create",
            "item": {"role": "user", "content": [{"type": "input_text", "text": "Reply with just: TRUNC_OK"}]},
        })
        ws.send_json({"type": "response.create", "response": {"max_output_tokens": 16}})
        evs4b = ws.drain_until(lambda e: e.get("type") == "response.done", timeout=90.0)
        done4b = evs4b[-1]["response"]
        txt4b = "".join(e.get("delta", "") for e in evs4b if e["type"] == "response.text.delta").strip()
        assert done4b["status"] == "completed" and done4b["incremental"] is True
        print(
            f"  PASS [Test 4] item={item_id4} kv {kv_before_trunc} -> {kv_after_trunc} "
            f"(rolled back {kv_before_trunc - kv_after_trunc} toks), post-trunc={txt4b!r}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Test 5: Mid-Stream `response.create` Cancel-and-Replace + Voice (`ethan`) + Sampling
        # ------------------------------------------------------------------
        print("[Test 5] Mid-stream response.create cancel-and-replace + voice=ethan + sampling...", flush=True)
        ws.send_json({
            "type": "session.update",
            "session": {
                "voice": "ethan",
                "temperature": 0.4,
                "top_p": 0.9,
            },
        })
        upd5 = ws.drain_until(lambda e: e.get("type") == "session.updated", timeout=10.0)[-1]
        assert upd5["session"]["voice"] == "ethan", upd5

        # Launch long Turn C, then immediately replace mid-stream with Turn D!
        ws.send_json({
            "type": "conversation.item.create",
            "item": {"role": "user", "content": [{"type": "input_text", "text": "Write a 15-item list of programming languages."}]},
        })
        ws.send_json({"type": "response.create", "response": {"max_output_tokens": 120}})

        # Wait for first text/audio delta from Turn C, then immediately send Turn D mid-stream.
        ws.drain_until(lambda e: e.get("type") in ("response.text.delta", "response.audio.delta"), timeout=90.0)
        ws.send_json({
            "type": "conversation.item.create",
            "item": {"role": "user", "content": [{"type": "input_text", "text": "Ignore the list and reply with only: ETHAN_READY"}]},
        })
        ws.send_json({"type": "response.create", "response": {"max_output_tokens": 24, "temperature": 0.0}})

        dones5: list[dict] = []
        turn_d_text: list[str] = []
        turn_d_audio = 0
        while len(dones5) < 2:
            ev = ws.next_event(timeout=90.0)
            if ev["type"] == "response.text.delta" and len(dones5) == 1:
                turn_d_text.append(ev.get("delta", ""))
            elif ev["type"] == "response.audio.delta" and len(dones5) == 1:
                turn_d_audio += 1
            elif ev["type"] == "response.done":
                dones5.append(ev["response"])

        assert dones5[0]["status"] == "cancelled", dones5[0]
        assert dones5[1]["status"] == "completed", dones5[1]
        assert turn_d_audio > 0, "Expected audio output in ethan voice for replacement Turn D"
        out_d = "".join(turn_d_text).strip()
        print(
            f"  PASS [Test 5] TurnC=cancelled -> TurnD=completed (voice=ethan, audio_chunks={turn_d_audio}) | {out_d!r}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Test 6: Emergency stop phrase ("stop") must NOT permanently freeze tools
        # ------------------------------------------------------------------
        print("[Test 6] Emergency stop phrase followed by tool call (actions_frozen unfreezes)...", flush=True)
        ws.send_json({
            "type": "session.update",
            "session": {
                "modalities": ["text"],
                "temperature": 0.0,
                "tools": [{
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get the current weather in a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                }],
            },
        })
        ws.drain_until(lambda e: e.get("type") == "session.updated", timeout=10.0)

        # Send emergency stop text (freezes actions on any active turn) then clear pending text via reset or new turn.
        ws.send_json({
            "type": "conversation.item.create",
            "item": {"role": "user", "content": [{"type": "input_text", "text": "stop"}]},
        })
        ws.send_json({"type": "response.create", "response": {"max_output_tokens": 16}})
        ws.drain_until(lambda e: e.get("type") == "response.done", timeout=90.0)

        # Subsequent turn requesting a tool must unfreeze actions and emit function_call_arguments.done.
        ws.send_json({
            "type": "conversation.item.create",
            "item": {
                "role": "user",
                "content": [{"type": "input_text", "text": "Call get_weather for Tokyo now."}],
            },
        })
        ws.send_json({"type": "response.create", "response": {"max_output_tokens": 64}})
        evs6 = ws.drain_until(lambda e: e.get("type") == "response.done", timeout=90.0)
        fc6 = [e for e in evs6 if e.get("type") == "response.function_call_arguments.done"]
        assert len(fc6) >= 1 and fc6[0].get("name") == "get_weather", f"Expected tool call after stop, got events={evs6}"
        print(f"  PASS [Test 6] tool_call emitted after stop: name={fc6[0]['name']} args={fc6[0]['arguments']}", flush=True)

        print("ALL FULL-DUPLEX REALTIME E2E CHECKS PASSED", flush=True)
    finally:
        ws.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default=os.path.join(os.path.dirname(__file__), "..", "zig-out", "bin", "dmlx"))
    ap.add_argument("--model", default=os.path.expanduser("~/models/Qwen3-Omni-30B-A3B-Instruct-4bit"))
    ap.add_argument("--port", type=int, default=18098)
    args = ap.parse_args()

    log_path = f"/tmp/dmlx_full_duplex_e2e_{args.port}.log"
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(
            [args.binary, "serve", "--model", args.model, "--port", str(args.port)],
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    try:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 240:
            if proc.poll() is not None:
                with open(log_path) as rf:
                    print(rf.read()[-3000:], file=sys.stderr)
                raise RuntimeError(f"Server exited early ({proc.returncode})")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("Server did not become healthy within 240s")
        run_suite(args.port)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
