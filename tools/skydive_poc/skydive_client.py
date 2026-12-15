#!/usr/bin/env python3
"""Minimal macOS Skydive PoC client for dmlx `/v1/realtime`.

Zero third-party dependencies (stdlib WebSocket client).
- Default mode: dry-run (captures changed screen frames, streams structured JSON actions, prints preview).
- `--execute`: executes click/type/scroll via macOS Quartz CGEvent (requires PyObjC / Accessibility permission).
- `--bench-e2e`: runs a 5-turn automated E2E latency & barge-in benchmark against a live `dmlx serve`.
"""

import argparse
import base64
import hashlib
import json
import os
import select
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import zlib


class MinimalWebSocket:
    """Zero-dependency RFC 6455 WebSocket client over stdlib socket."""

    def __init__(self, url: str, timeout: float = 120.0):
        parsed = urllib.parse.urlparse(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        path = parsed.path or "/v1/realtime"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))

        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("EOF during WebSocket handshake")
            buf += chunk
        hdr, rest = buf.split(b"\r\n\r\n", 1)
        if b"101 " not in hdr.splitlines()[0]:
            raise ConnectionError(f"WebSocket upgrade rejected: {hdr.decode('utf-8', 'replace')}")
        expected = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected.encode("ascii") not in hdr:
            raise ConnectionError("Invalid Sec-WebSocket-Accept")
        self._buf = bytearray(rest)

    def send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        self._send_frame(0x1, payload)

    def send_json(self, obj: dict) -> None:
        self.send_text(json.dumps(obj))

    def close(self) -> None:
        try:
            self._send_frame(0x8, struct.pack("!H", 1000))
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        n = len(payload)
        hdr = bytearray([0x80 | (opcode & 0x0F)])
        if n < 126:
            hdr.append(0x80 | n)
        elif n <= 0xFFFF:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", n))
        hdr.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self.sock.sendall(bytes(hdr) + masked)

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise ConnectionError("WebSocket closed by peer")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def recv_json(self) -> dict:
        while True:
            b0, b1 = self._read_exact(2)
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._read_exact(8))[0]
            mask = self._read_exact(4) if masked else None
            payload = self._read_exact(length)
            if mask:
                payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
            if opcode == 0x9:  # ping
                self._send_frame(0xA, payload)
                continue
            if opcode == 0x8:  # close
                raise ConnectionError("WebSocket closed")
            if opcode == 0x1:
                return json.loads(payload.decode("utf-8"))


def make_synthetic_png(width: int, height: int, rgb: tuple[int, int, int], box_rgb: tuple[int, int, int]) -> bytes:
    """Create a valid RGB PNG image without external image libraries."""
    rows = []
    for y in range(height):
        row = bytearray([0])  # filter type 0
        for x in range(width):
            in_box = (width // 4 <= x < 3 * width // 4) and (height // 4 <= y < 3 * height // 4)
            row.extend(box_rgb if in_box else rgb)
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def capture_screen_jpeg(max_width: int = 1024) -> bytes:
    """Capture main macOS display to a resized JPEG using built-in tools."""
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
        path = tf.name
    try:
        subprocess.run(["screencapture", "-x", "-t", "jpg", path], check=True)
        subprocess.run(["sips", "-Z", str(max_width), path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        with open(path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(path):
            os.remove(path)


def extract_dirty_roi(prev_jpg: bytes | None, curr_jpg: bytes, pad: int = 32) -> tuple[bytes, str | None]:
    """Compute dirty bounding box against `prev_jpg` when Pillow is available.
    Returns `(image_bytes_to_send, roi_note_or_none)`. Falls back to full frame."""
    if prev_jpg is None:
        return curr_jpg, None
    try:
        import io
        from PIL import Image, ImageChops  # type: ignore

        im0 = Image.open(io.BytesIO(prev_jpg)).convert("RGB")
        im1 = Image.open(io.BytesIO(curr_jpg)).convert("RGB")
        if im0.size != im1.size:
            return curr_jpg, None
        diff = ImageChops.difference(im0, im1).point(lambda p: 255 if p > 12 else 0)
        bbox = diff.getbbox()
        if bbox is None:
            return b"", None  # visually identical
        w, h = im1.size
        x0 = max(0, bbox[0] - pad)
        y0 = max(0, bbox[1] - pad)
        x1 = min(w, bbox[2] + pad)
        y1 = min(h, bbox[3] + pad)
        area_ratio = ((x1 - x0) * (y1 - y0)) / float(w * h)
        if area_ratio >= 0.45 or (x1 - x0) < 64 or (y1 - y0) < 64:
            return curr_jpg, None
        buf = io.BytesIO()
        im1.crop((x0, y0, x1, y1)).save(buf, format="JPEG", quality=85)
        return buf.getvalue(), f"[Changed ROI ({x0},{y0})-({x1},{y1}) inside {w}x{h}]"
    except Exception:
        return curr_jpg, None


class HumanOverrideGuard:
    """Polls physical mouse movement and double-Esc on macOS Quartz so the user
    can interrupt generation (`response.cancel`) and pause execution anytime."""

    def __init__(self) -> None:
        self.available = False
        self._last_pos: tuple[float, float] | None = None
        self._last_esc_t: float = 0.0
        self._esc_was_down: bool = False
        self._ignore_mouse_until: float = 0.0
        try:
            import Quartz  # type: ignore

            self._quartz = Quartz
            self.available = True
            self._last_pos = self._mouse_pos()
        except Exception:
            self._quartz = None

    def _mouse_pos(self) -> tuple[float, float] | None:
        if not self.available:
            return None
        ev = self._quartz.CGEventCreate(None)
        loc = self._quartz.CGEventGetLocation(ev)
        return (float(loc.x), float(loc.y))

    def mark_synthetic_motion(self, duration_s: float = 0.25) -> None:
        self._ignore_mouse_until = time.perf_counter() + duration_s
        self._last_pos = self._mouse_pos()

    def check_override(self) -> str | None:
        if not self.available:
            return None
        now = time.perf_counter()
        # Double-Esc detection (macOS virtual keycode 53 = Escape)
        esc_down = bool(self._quartz.CGEventSourceKeyState(self._quartz.kCGEventSourceStateCombinedSessionState, 53))
        if esc_down and not self._esc_was_down:
            if now - self._last_esc_t <= 0.45:
                self._esc_was_down = esc_down
                return "double_esc"
            self._last_esc_t = now
        self._esc_was_down = esc_down

        # Physical mouse displacement > 24px outside synthetic agent motion
        pos = self._mouse_pos()
        if pos is not None and self._last_pos is not None and now >= self._ignore_mouse_until:
            dx = pos[0] - self._last_pos[0]
            dy = pos[1] - self._last_pos[1]
            if dx * dx + dy * dy > 24.0 * 24.0:
                self._last_pos = pos
                return "mouse_move"
        self._last_pos = pos
        return None


def execute_cgevent_action(action: dict) -> None:
    """Execute a structured desktop action via Quartz CGEvent (requires PyObjC)."""
    import Quartz  # type: ignore

    kind = action.get("action", "")
    if kind == "click":
        x, y = float(action["x"]), float(action["y"])
        pt = Quartz.CGPoint(x, y)
        for ev_type in (Quartz.kCGEventMouseMoved, Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp):
            ev = Quartz.CGEventCreateMouseEvent(None, ev_type, pt, Quartz.kCGMouseButtonLeft)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
            time.sleep(0.02)
    elif kind == "scroll":
        dy = int(action.get("dy", -3))
        ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 1, dy)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def run_bench_e2e(ws_url: str) -> None:
    """Run a 5-turn automated E2E benchmark: vision cold, incremental text,
    incremental vision, live barge-in cancel, and post-cancel recovery."""
    ws = MinimalWebSocket(ws_url)
    try:
        hello = ws.recv_json()
        print(f"[Connected] {hello}", flush=True)

        ws.send_json({
            "type": "session.update",
            "session": {
                "instructions": "You are a concise macOS desktop agent. Reply in one short sentence or compact JSON action.",
                "reasoning_effort": "none",
                "temperature": 0.0,
                "max_response_output_tokens": 96,
                "context_budget": 8192,
            },
        })
        upd = ws.recv_json()
        print(f"[Updated] {upd}", flush=True)

        frame1 = base64.b64encode(make_synthetic_png(256, 256, (20, 40, 80), (220, 220, 220))).decode("ascii")
        frame2 = base64.b64encode(make_synthetic_png(256, 256, (20, 80, 40), (240, 120, 30))).decode("ascii")

        def run_turn(label: str, text: str, img_b64: str | None = None, cancel_after_deltas: int | None = None):
            content = []
            if img_b64 is not None:
                content.append({"type": "input_image", "image_url": f"data:image/png;base64,{img_b64}"})
            content.append({"type": "input_text", "text": text})
            ws.send_json({"type": "conversation.item.create", "item": {"role": "user", "content": content}})
            ws.send_json({"type": "response.create"})

            deltas = []
            cancel_sent_t = None
            while True:
                ev = ws.recv_json()
                t = ev.get("type")
                if t == "response.text.delta":
                    deltas.append(ev.get("delta", ""))
                    if cancel_after_deltas is not None and cancel_sent_t is None and len(deltas) >= cancel_after_deltas:
                        cancel_sent_t = time.perf_counter()
                        ws.send_json({"type": "response.cancel"})
                elif t == "response.done":
                    resp = ev["response"]
                    cancel_ms = (time.perf_counter() - cancel_sent_t) * 1000.0 if cancel_sent_t else 0.0
                    snippet = "".join(deltas).replace("\n", " ")[:100]
                    print(
                        f"[{label}] status={resp['status']} incremental={resp['incremental']} "
                        f"compacted={resp['compacted']} vcached={resp.get('vision_cached', False)} "
                        f"in={resp['usage']['input_tokens']} "
                        f"out={resp['usage']['output_tokens']} sess={resp['usage']['session_tokens']} "
                        f"vision={resp['timing']['vision_ms']}ms ttft={resp['timing']['ttft_ms']}ms "
                        f"tok/s={resp['timing']['tok_s']} cancel_lat={cancel_ms:.1f}ms | {snippet!r}",
                        flush=True,
                    )
                    return resp
                elif t == "error":
                    raise RuntimeError(f"Server error during {label}: {ev}")

        run_turn("Turn1 Cold Vision", "Describe the center color of this screen in 10 words.", frame1)
        run_turn("Turn2 Incr Text", "Now output a JSON click action for the center: {\"action\":\"click\",\"x\":128,\"y\":128}.")
        run_turn("Turn3 Incr Vision", "The screen changed. Describe the new center color briefly.", frame2)
        run_turn("Turn4 Barge-In Cancel", "List 20 detailed steps to organize desktop folders.", cancel_after_deltas=4)
        run_turn("Turn5 Post-Cancel Incr", "Stop listing. Just reply OK.")
        run_turn("Turn6 Cached Vision", "Confirm the center color again in 3 words.", frame2)
    finally:
        ws.close()


def run_desktop_loop(ws_url: str, instruction: str, fps: float, execute: bool) -> None:
    """Live macOS screen-diff loop (dry-run by default; --execute enables CGEvent)."""
    ws = MinimalWebSocket(ws_url)
    try:
        hello = ws.recv_json()
        print(f"[Connected] {hello}", flush=True)
        ws.send_json({
            "type": "session.update",
            "session": {
                "instructions": (
                    "You are a macOS desktop assistant. Respond ONLY with a compact JSON object: "
                    "{\"action\":\"click|scroll|wait\",\"x\":int,\"y\":int,\"dy\":int,\"reason\":str}."
                ),
                "reasoning_effort": "none",
                "temperature": 0.0,
                "max_response_output_tokens": 96,
            },
        })
        _ = ws.recv_json()

        last_digest = None
        last_jpg: bytes | None = None
        guard = HumanOverrideGuard()
        interval = 1.0 / max(fps, 0.2)
        print(
            f"[Skydive PoC] mode={'EXECUTE' if execute else 'DRY-RUN'} fps={fps} "
            f"override_guard={guard.available} goal={instruction!r}",
            flush=True,
        )
        while True:
            t0 = time.perf_counter()
            if (reason := guard.check_override()) is not None:
                print(f"[Human Override: {reason}] Pausing session.", flush=True)
                ws.send_json({"type": "response.cancel"})
                break
            jpg = capture_screen_jpeg()
            digest = hashlib.sha256(jpg).digest()
            if digest != last_digest:
                payload_jpg, roi_note = extract_dirty_roi(last_jpg, jpg)
                last_digest = digest
                last_jpg = jpg
                if not payload_jpg:
                    continue
                b64 = base64.b64encode(payload_jpg).decode("ascii")
                prompt_text = f"{roi_note} Goal: {instruction}" if roi_note else f"Goal: {instruction}"
                ws.send_json({
                    "type": "conversation.item.create",
                    "item": {
                        "role": "user",
                        "content": [
                            {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"},
                            {"type": "input_text", "text": prompt_text},
                        ],
                    },
                })
                ws.send_json({"type": "response.create"})
                out_chunks = []
                cancelled_by_user = False
                while True:
                    if (reason := guard.check_override()) is not None and not cancelled_by_user:
                        print(f"[Human Override: {reason}] Sending response.cancel...", flush=True)
                        ws.send_json({"type": "response.cancel"})
                        cancelled_by_user = True
                    ev = ws.recv_json()
                    if ev.get("type") == "response.text.delta":
                        out_chunks.append(ev.get("delta", ""))
                    elif ev.get("type") == "response.done":
                        text = "".join(out_chunks).strip()
                        print(f"[Action] roi={roi_note is not None} timing={ev['response']['timing']} text={text}", flush=True)
                        if execute and not cancelled_by_user:
                            try:
                                act = json.loads(text)
                                guard.mark_synthetic_motion()
                                execute_cgevent_action(act)
                            except Exception as exc:
                                print(f"[Execute skipped] {exc}", flush=True)
                        break
                if cancelled_by_user:
                    break
            dt = time.perf_counter() - t0
            if dt < interval:
                time.sleep(interval - dt)
    except KeyboardInterrupt:
        print("\n[Stopped]", flush=True)
    finally:
        ws.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="dmlx local Skydive PoC client (/v1/realtime)")
    ap.add_argument("--url", default="ws://127.0.0.1:8080/v1/realtime", help="dmlx realtime WebSocket URL")
    ap.add_argument("--bench-e2e", action="store_true", help="Run automated 5-turn E2E latency & barge-in benchmark")
    ap.add_argument("--goal", default="Observe the screen and suggest the next step.", help="Desktop task goal")
    ap.add_argument("--fps", type=float, default=1.0, help="Screen polling FPS (static frames are skipped)")
    ap.add_argument("--execute", action="store_true", help="Enable real CGEvent mouse/scroll execution (default: dry-run)")
    args = ap.parse_args()

    if args.bench_e2e:
        run_bench_e2e(args.url)
    else:
        run_desktop_loop(args.url, args.goal, args.fps, args.execute)


if __name__ == "__main__":
    main()
