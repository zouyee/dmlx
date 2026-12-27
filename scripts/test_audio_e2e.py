#!/usr/bin/env python3
"""End-to-end verification suite for OpenAI-standard Audio API & Realtime Audio events.

Verifies:
1. POST /v1/audio/speech (wav 24kHz PCM16, raw pcm, mp3) + input validation (400)
2. POST /v1/audio/transcriptions & /v1/audio/translations (multipart/form-data, json/verbose_json/text/vtt)
3. /v1/realtime session.update modalities=["text","audio"] -> response.audio.delta/done + audio_transcript.done
4. /v1/realtime input_audio_buffer.append / clear / commit -> committed + input_audio_transcription.completed
"""

from __future__ import annotations

import argparse
import base64
import faulthandler
import json
import os
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools", "skydive_poc"))
from skydive_client import MinimalWebSocket  # noqa: E402


def post_speech(port: int, payload: dict) -> tuple[int, str, bytes]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/audio/speech",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


def post_multipart_audio(port: int, path: str, wav_bytes: bytes, response_format: str = "json") -> tuple[int, str, bytes]:
    boundary = "----DmlxAudioTestBoundary77"
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-1\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\n{response_format}\r\n".encode(),
        (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"file\"; filename=\"sample.wav\"\r\n"
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode() + wav_bytes + b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    body = b"".join(parts)
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read()


def run_suite(port: int) -> None:
    # 1. /v1/audio/speech: WAV (24kHz mono PCM16)
    st, ct, wav_bytes = post_speech(port, {
        "model": "tts-1",
        "input": "Hello from dmlx audio.",
        "voice": "alloy",
        "response_format": "wav",
        "speed": 1.1,
    })
    assert st == 200, f"expected 200, got {st}: {wav_bytes[:200]}"
    assert ct == "audio/wav", f"unexpected content-type: {ct}"
    assert wav_bytes[:4] == b"RIFF" and wav_bytes[8:12] == b"WAVE", "invalid WAV header"
    sr = struct.unpack_from("<I", wav_bytes, 24)[0]
    assert sr == 24000, f"expected 24000Hz, got {sr}"
    assert len(wav_bytes) > 4000, f"WAV too small: {len(wav_bytes)}"
    print(f"  PASS [1a /v1/audio/speech wav] {len(wav_bytes)} bytes, 24kHz mono PCM16")

    # 1b. /v1/audio/speech: raw PCM & MP3
    st, ct, pcm_bytes = post_speech(port, {"model": "tts-1", "input": "OK.", "voice": "nova", "response_format": "pcm"})
    assert st == 200 and ct == "audio/pcm" and len(pcm_bytes) > 1000
    st, ct, mp3_bytes = post_speech(port, {"model": "tts-1", "input": "OK.", "voice": "echo", "response_format": "mp3"})
    assert st == 200 and ct == "audio/mpeg" and len(mp3_bytes) > 500
    print(f"  PASS [1b /v1/audio/speech pcm+mp3] pcm={len(pcm_bytes)}B mp3={len(mp3_bytes)}B")

    # 1c. Validation errors
    st, _, _ = post_speech(port, {"model": "tts-1", "input": "", "voice": "alloy"})
    assert st == 400
    st, _, _ = post_speech(port, {"model": "tts-1", "input": "hi", "response_format": "bogus"})
    assert st == 400
    st, _, _ = post_speech(port, {"model": "tts-1", "input": "hi", "speed": 9.0})
    assert st == 400
    print("  PASS [1c /v1/audio/speech validation] 400 on empty/bogus/bad-speed")

    # 2. /v1/audio/transcriptions & /v1/audio/translations (with DMLX_STT_CMD test harness)
    st, ct, body = post_multipart_audio(port, "/v1/audio/transcriptions", wav_bytes, "json")
    assert st == 200 and "application/json" in ct, f"transcription failed: {st} {body}"
    j = json.loads(body.decode("utf-8"))
    assert "transcribe:" in j["text"], f"unexpected transcript: {j}"

    st, ct, body = post_multipart_audio(port, "/v1/audio/translations", wav_bytes, "verbose_json")
    assert st == 200
    jv = json.loads(body.decode("utf-8"))
    assert jv["task"] == "translate" and jv["duration"] > 0.1 and "translate:" in jv["text"]
    print(f"  PASS [2 /v1/audio/transcriptions+translations] dur={jv['duration']}s text={jv['text']!r}")

    # 3. /v1/realtime audio output + input_audio_buffer events
    ws = MinimalWebSocket(f"ws://127.0.0.1:{port}/v1/realtime")
    try:
        created = ws.recv_json()
        assert created["type"] == "session.created"
        assert created["session"]["input_audio_format"] == "pcm16"

        ws.send_text(json.dumps({
            "type": "session.update",
            "session": {
                "instructions": "Reply with one word: READY.",
                "modalities": ["text", "audio"],
                "voice": "alloy",
                "max_response_output_tokens": 12,
                "temperature": 0.0,
            },
        }))
        upd = ws.recv_json()
        assert upd["type"] == "session.updated"
        assert "audio" in upd["session"]["modalities"]

        # 3a. input_audio_buffer.append + clear
        ws.send_text(json.dumps({
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(pcm_bytes[:1024]).decode("ascii"),
        }))
        ws.send_text(json.dumps({"type": "input_audio_buffer.clear"}))
        cleared = ws.recv_json()
        assert cleared["type"] == "input_audio_buffer.cleared"

        # 3b. input_audio_buffer.append + commit -> committed + transcription.completed
        ws.send_text(json.dumps({
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(pcm_bytes[:4096]).decode("ascii"),
        }))
        ws.send_text(json.dumps({"type": "input_audio_buffer.commit"}))
        ev1 = ws.recv_json()
        ev2 = ws.recv_json()
        assert ev1["type"] == "input_audio_buffer.committed"
        assert ev2["type"] == "conversation.item.input_audio_transcription.completed"
        assert "transcribe:" in ev2["transcript"]
        print(f"  PASS [3a Realtime input_audio_buffer] committed + transcript={ev2['transcript']!r}")

        # 3c. response.create -> response.audio.delta + response.audio.done + response.audio_transcript.done + response.done
        ws.send_text(json.dumps({"type": "response.create"}))
        audio_bytes_rx = 0
        got_audio_done = False
        got_transcript_done = False
        while True:
            ev = ws.recv_json()
            t = ev["type"]
            if t == "response.audio.delta":
                audio_bytes_rx += len(base64.b64decode(ev["delta"]))
            elif t == "response.audio.done":
                got_audio_done = True
            elif t == "response.audio_transcript.done":
                got_transcript_done = True
            elif t == "response.done":
                break
        assert audio_bytes_rx > 1000, f"expected audio delta bytes, got {audio_bytes_rx}"
        assert got_audio_done and got_transcript_done
        print(f"  PASS [3b Realtime response.audio.*] received {audio_bytes_rx} PCM16 bytes")
    finally:
        ws.close()

    print("ALL OPENAI AUDIO E2E CHECKS PASSED")


def main() -> None:
    faulthandler.dump_traceback_later(60, repeat=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/models/Inkling-2-Mini-4bit"))
    ap.add_argument("--port", type=int, default=18925)
    args = ap.parse_args()

    env = os.environ.copy()
    # Deterministic local STT hook for E2E verification (verifies file existence, task, and stdout plumbing)
    env["DMLX_STT_CMD"] = 'test -s "$1" && echo "$3:ok"'
    log_path = "/tmp/dmlx_audio_e2e.log"
    with open(log_path, "w") as lf:
        proc = subprocess.Popen(
            [
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "zig-out", "bin", "dmlx"),
                "serve",
                "--model",
                args.model,
                "--speculative-mtp",
                "7",
                "--port",
                str(args.port),
            ],
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    try:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 180:
            if proc.poll() is not None:
                with open(log_path) as rf:
                    print(rf.read()[-1500:], file=sys.stderr)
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
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
