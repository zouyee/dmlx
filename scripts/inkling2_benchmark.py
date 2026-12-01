#!/usr/bin/env python3
"""Reproducible Inkling 2 benchmark collection against a running server."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import http.client
import json
import math
import os
import pathlib
import platform
import statistics
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any

SCHEMA = "dmlx.inkling2_benchmark.v1"
SAMPLE_PERIOD_S = 0.1
RUSAGE_INFO_V4 = 4


class BenchmarkError(ValueError):
    pass


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        raise BenchmarkError("cannot summarize an empty series")
    ordered = sorted(values)
    rank = fraction * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def stats(values: list[float]) -> dict[str, float]:
    median = statistics.median(values)
    return {
        "median": median,
        "p90": percentile(values, 0.9),
        "min": min(values),
        "max": max(values),
        "mad": statistics.median(abs(value - median) for value in values),
    }


def abba_schedule(arms: list[str], repetitions: int) -> list[str]:
    if len(arms) != 2:
        raise BenchmarkError("ABBA scheduling requires exactly two arms")
    if repetitions < 1:
        raise BenchmarkError("repetitions must be positive")
    blocks = ([arms[0], arms[1], arms[1], arms[0]],
              [arms[1], arms[0], arms[0], arms[1]])
    return [arm for index in range(repetitions) for arm in blocks[index % 2]]


def balanced_latin_schedule(arms: list[str], repetitions: int) -> list[str]:
    """Return deterministic Williams rows, balanced for immediate carryover."""
    if len(arms) < 3:
        raise BenchmarkError("Latin scheduling requires at least three arms")
    if repetitions < 1:
        raise BenchmarkError("repetitions must be positive")
    n = len(arms)
    first = [0]
    for position in range(1, n):
        first.append((position + 1) // 2 if position % 2 else n - position // 2)
    rows = [[arms[(value + shift) % n] for value in first] for shift in range(n)]
    if n % 2:
        rows += [list(reversed(row)) for row in rows]
    return [arm for index in range(repetitions) for arm in rows[index % len(rows)]]


def schedule(arms: list[str], repetitions: int) -> list[str]:
    if len(set(arms)) != len(arms) or len(arms) < 2:
        raise BenchmarkError("config requires at least two uniquely named arms")
    return abba_schedule(arms, repetitions) if len(arms) == 2 else balanced_latin_schedule(arms, repetitions)


@dataclass(frozen=True)
class ParsedSSE:
    events: list[dict[str, Any]]
    raw: bytes
    semantic_indices: list[int]
    completion_tokens: int
    event_blocks: list[int]
    block_count: int


def parse_sse(raw: bytes) -> ParsedSSE:
    """Parse a complete SSE body without normalizing or discarding its bytes."""
    if not raw:
        raise BenchmarkError("empty SSE response")
    events: list[dict[str, Any]] = []
    semantic: list[int] = []
    completion_tokens: int | None = None
    done = False
    offset = 0
    blocks: list[bytes] = []
    while offset < len(raw):
        lf = raw.find(b"\n\n", offset)
        crlf = raw.find(b"\r\n\r\n", offset)
        choices = [(position, length) for position, length in ((lf, 2), (crlf, 4)) if position >= 0]
        if not choices:
            raise BenchmarkError("SSE response ends without a blank-line event delimiter")
        end, delimiter = min(choices)
        blocks.append(raw[offset:end])
        offset = end + delimiter
    event_blocks: list[int] = []
    for block_index, block in enumerate(blocks):
        data_parts: list[bytes] = []
        for line in block.replace(b"\r\n", b"\n").split(b"\n"):
            if not line or line.startswith(b":"):
                continue
            if line.startswith(b"data:"):
                value = line[5:]
                data_parts.append(value[1:] if value.startswith(b" ") else value)
            elif line.startswith((b"event:", b"id:", b"retry:")):
                continue
            else:
                raise BenchmarkError(f"invalid SSE field: {line[:40]!r}")
        if not data_parts:
            continue
        payload = b"\n".join(data_parts)
        if payload == b"[DONE]":
            if done:
                raise BenchmarkError("duplicate SSE terminal marker")
            done = True
            continue
        if done:
            raise BenchmarkError("SSE data follows terminal marker")
        try:
            event = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BenchmarkError(f"invalid SSE JSON: {exc}") from exc
        if not isinstance(event, dict):
            raise BenchmarkError("SSE JSON event must be an object")
        index = len(events)
        events.append(event)
        event_blocks.append(block_index)
        choices_value = event.get("choices", [])
        if isinstance(choices_value, list):
            for choice in choices_value:
                delta = choice.get("delta", {}) if isinstance(choice, dict) else {}
                content = delta.get("content") if isinstance(delta, dict) else None
                reasoning = delta.get("reasoning_content") if isinstance(delta, dict) else None
                if ((isinstance(content, str) and content) or
                        (isinstance(reasoning, str) and reasoning)):
                    semantic.append(index)
                    break
        usage = event.get("usage")
        if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
            completion_tokens = usage["completion_tokens"]
    if not done:
        raise BenchmarkError("missing SSE terminal marker")
    if completion_tokens is None or completion_tokens < 0:
        raise BenchmarkError("missing terminal completion_tokens usage")
    if not semantic:
        raise BenchmarkError("response contains no semantic generated event")
    return ParsedSSE(events, raw, semantic, completion_tokens, event_blocks, len(blocks))


def process_memory_sample(pid: int) -> dict[str, int]:
    if platform.system() != "Darwin":
        raise BenchmarkError("process memory sampling requires macOS")
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    buffer = (ctypes.c_uint64 * 64)()
    if libc.proc_pid_rusage(pid, RUSAGE_INFO_V4, buffer) != 0:
        raise BenchmarkError(f"cannot sample memory for PID {pid}")
    return {"rss_bytes": int(buffer[8]), "footprint_bytes": int(buffer[9])}


class MemorySampler:
    def __init__(self, pid: int):
        self.pid = pid
        self.samples: list[dict[str, int]] = []
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        deadline = time.monotonic()
        while not self._stop.is_set():
            try:
                sample = process_memory_sample(self.pid)
                sample["monotonic_ns"] = time.monotonic_ns()
                self.samples.append(sample)
            except BenchmarkError as exc:
                self.error = str(exc)
                return
            deadline += SAMPLE_PERIOD_S
            self._stop.wait(max(0.0, deadline - time.monotonic()))

    def __enter__(self) -> "MemorySampler":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()


def request_once(base_url: str, path: str, body: dict[str, Any], headers: dict[str, str],
                 barrier: threading.Barrier) -> dict[str, Any]:
    parsed_url = urllib.parse.urlsplit(base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
        raise BenchmarkError(f"invalid server URL: {base_url}")
    connection_type = http.client.HTTPSConnection if parsed_url.scheme == "https" else http.client.HTTPConnection
    connection = connection_type(parsed_url.hostname, parsed_url.port, timeout=120)
    payload = canonical_bytes(body)
    request_headers = {"Content-Type": "application/json", "Accept": "text/event-stream", **headers}
    barrier.wait()
    connection.request("POST", (parsed_url.path.rstrip("/") + "/" + path.lstrip("/")), payload, request_headers)
    request_write_complete_ns = time.monotonic_ns()
    response = connection.getresponse()
    headers_ns = time.monotonic_ns()
    content_type = response.getheader("Content-Type", "")
    if response.status < 200 or response.status >= 300:
        raw = response.read()
        raise BenchmarkError(f"HTTP {response.status}: {raw[:200]!r}")
    if "text/event-stream" not in content_type.lower():
        raise BenchmarkError(f"expected text/event-stream, got {content_type!r}")
    raw_parts: list[bytes] = []
    event_times: list[int] = []
    pending = b""
    while True:
        chunk = response.read(1)
        if not chunk:
            break
        raw_parts.append(chunk)
        pending += chunk
        if pending.endswith(b"\n\n") or pending.endswith(b"\r\n\r\n"):
            event_times.append(time.monotonic_ns())
            pending = b""
    connection.close()
    raw = b"".join(raw_parts)
    parsed = parse_sse(raw)
    if len(event_times) != parsed.block_count:
        raise BenchmarkError("SSE timing/block count mismatch")
    # Comment-only keepalive blocks carry no event, so map through block index.
    semantic_times = [event_times[parsed.event_blocks[index]] for index in parsed.semantic_indices]
    return {
        "request_write_complete_ns": request_write_complete_ns,
        "headers_ns": headers_ns,
        "semantic_event_ns": semantic_times,
        "response_end_ns": time.monotonic_ns(),
        "completion_tokens": parsed.completion_tokens,
        "raw_sse_hex": raw.hex(),
        "raw_sse_sha256": sha256(raw),
    }


def intervals_overlap(results: list[dict[str, Any]]) -> bool:
    intervals = [(item["semantic_event_ns"][0], item["semantic_event_ns"][-1])
                 for item in results if len(item.get("semantic_event_ns", [])) >= 2]
    for index, left in enumerate(intervals):
        for right in intervals[index + 1:]:
            if max(left[0], right[0]) < min(left[1], right[1]):
                return True
    return False


def collect_group(arm: dict[str, Any], request: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, int]]]:
    concurrency = request.get("concurrency", 1)
    if not isinstance(concurrency, int) or concurrency < 1:
        raise BenchmarkError("request concurrency must be a positive integer")
    body = request.get("body")
    if not isinstance(body, dict) or body.get("stream") is not True or body.get("stream_options", {}).get("include_usage") is not True:
        raise BenchmarkError("request body must enable stream and stream_options.include_usage")
    barrier = threading.Barrier(concurrency)
    results: list[dict[str, Any] | None] = [None] * concurrency
    errors: list[BaseException] = []

    def worker(index: int) -> None:
        try:
            results[index] = request_once(arm["base_url"], request.get("path", "/v1/chat/completions"),
                                          body, arm.get("headers", {}), barrier)
        except BaseException as exc:
            errors.append(exc)

    sampler = MemorySampler(arm["process_pid"])
    with sampler:
        threads = [threading.Thread(target=worker, args=(index,)) for index in range(concurrency)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    if errors:
        raise BenchmarkError(str(errors[0]))
    if sampler.error:
        raise BenchmarkError(sampler.error)
    completed = [item for item in results if item is not None]
    if concurrency > 1 and not intervals_overlap(completed):
        raise BenchmarkError("serialized decode: no pair of decode intervals overlaps")
    return completed, sampler.samples


def exclusive_write(path: pathlib.Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        raise


def sealed_artifact(value: dict[str, Any]) -> bytes:
    artifact = dict(value)
    artifact["semantic_sha256"] = sha256(canonical_bytes(value))
    return canonical_bytes(artifact) + b"\n"


def validate_artifact(path: pathlib.Path) -> dict[str, Any]:
    try:
        artifact = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BenchmarkError(f"{path}: unreadable artifact: {exc}") from exc
    digest = artifact.pop("semantic_sha256", None)
    if digest != sha256(canonical_bytes(artifact)):
        raise BenchmarkError(f"{path}: semantic checksum mismatch")
    if artifact.get("schema_version") != SCHEMA:
        raise BenchmarkError(f"{path}: schema mismatch")
    results = artifact.get("results")
    if not isinstance(results, list) or not results:
        raise BenchmarkError(f"{path}: missing results")
    for result in results:
        try:
            raw = bytes.fromhex(result["raw_sse_hex"])
        except (KeyError, TypeError, ValueError) as exc:
            raise BenchmarkError(f"{path}: invalid raw SSE encoding") from exc
        if result.get("raw_sse_sha256") != sha256(raw):
            raise BenchmarkError(f"{path}: raw SSE checksum mismatch")
        parsed = parse_sse(raw)
        if parsed.completion_tokens != result.get("completion_tokens"):
            raise BenchmarkError(f"{path}: terminal usage mismatch")
    concurrency = artifact.get("concurrency")
    if concurrency != len(results):
        raise BenchmarkError(f"{path}: concurrency/result count mismatch")
    if concurrency > 1 and not intervals_overlap(results):
        raise BenchmarkError(f"{path}: serialized decode")
    samples = artifact.get("memory_samples")
    if not isinstance(samples, list) or not samples:
        raise BenchmarkError(f"{path}: missing memory samples")
    previous = -1
    for sample in samples:
        if set(sample) != {"monotonic_ns", "rss_bytes", "footprint_bytes"}:
            raise BenchmarkError(f"{path}: memory sample schema mismatch")
        if sample["monotonic_ns"] <= previous or sample["rss_bytes"] <= 0 or sample["footprint_bytes"] <= 0:
            raise BenchmarkError(f"{path}: invalid memory sample")
        previous = sample["monotonic_ns"]
    artifact["semantic_sha256"] = digest
    return artifact


def summarize_paths(paths: list[pathlib.Path]) -> dict[str, Any]:
    valid: list[dict[str, Any]] = []
    invalid: list[dict[str, str]] = []
    for path in sorted(paths, key=lambda item: str(item)):
        try:
            valid.append(validate_artifact(path))
        except BenchmarkError as exc:
            invalid.append({"path": str(path), "reason": str(exc)})
    grouped: dict[tuple[str, str, int], dict[str, list[float]]] = {}
    for artifact in valid:
        key = (artifact["arm"], artifact["request_id"], artifact["concurrency"])
        target = grouped.setdefault(key, {"ttft_ms": [], "delivery_tokens_per_second": [],
                                          "peak_rss_bytes": [], "peak_footprint_bytes": []})
        for result in artifact["results"]:
            semantic = result["semantic_event_ns"]
            target["ttft_ms"].append((semantic[0] - result["request_write_complete_ns"]) / 1e6)
            if len(semantic) > 1 and result["completion_tokens"] > 1:
                target["delivery_tokens_per_second"].append(
                    (result["completion_tokens"] - 1) * 1e9 / (semantic[-1] - semantic[0]))
        target["peak_rss_bytes"].append(max(item["rss_bytes"] for item in artifact["memory_samples"]))
        target["peak_footprint_bytes"].append(max(item["footprint_bytes"] for item in artifact["memory_samples"]))
    rows = []
    for key in sorted(grouped):
        metrics = {name: stats(values) for name, values in grouped[key].items() if values}
        rows.append({"arm": key[0], "request_id": key[1], "concurrency": key[2], "metrics": metrics})
    return {"schema_version": SCHEMA + ".summary", "valid_artifacts": len(valid),
            "invalid_artifacts": invalid, "rows": rows}


def load_config(path: pathlib.Path) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BenchmarkError(f"invalid config: {exc}") from exc
    arms = config.get("arms")
    requests = config.get("requests")
    if not isinstance(arms, list) or not all(isinstance(item, dict) for item in arms):
        raise BenchmarkError("config arms must be a list of objects")
    if not isinstance(requests, list) or not requests:
        raise BenchmarkError("config requests must be a non-empty list")
    names = [item.get("id") for item in arms]
    schedule(names, config.get("repetitions", 1))
    for arm in arms:
        if not isinstance(arm.get("base_url"), str) or not isinstance(arm.get("process_pid"), int):
            raise BenchmarkError("each arm requires id, base_url, and process_pid")
    return config


def run(config_path: pathlib.Path, output: pathlib.Path) -> None:
    config = load_config(config_path)
    arms = {item["id"]: item for item in config["arms"]}
    order = schedule(list(arms), config.get("repetitions", 1))
    sequence = 0
    for block_index, arm_id in enumerate(order):
        for request in config["requests"]:
            results, memory = collect_group(arms[arm_id], request)
            artifact = {
                "schema_version": SCHEMA,
                "arm": arm_id,
                "request_id": request["id"],
                "concurrency": request.get("concurrency", 1),
                "schedule_index": block_index,
                "results": results,
                "memory_samples": memory,
            }
            filename = f"{sequence:06d}_{arm_id}_{request['id']}.json"
            exclusive_write(output / filename, sealed_artifact(artifact))
            sequence += 1


def discover_json(paths: list[str]) -> list[pathlib.Path]:
    found: list[pathlib.Path] = []
    for raw in paths:
        path = pathlib.Path(raw)
        if path.is_dir():
            found.extend(item for item in sorted(path.rglob("*.json")) if item.name[:6].isdigit())
        else:
            found.append(path)
    return found


def self_test() -> None:
    assert abba_schedule(["A", "B"], 2) == list("ABBA" "BAAB")
    latin = balanced_latin_schedule(["A", "B", "C", "D"], 4)
    assert len(latin) == 16 and all(latin.count(arm) == 4 for arm in "ABCD")
    raw = (b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'
           b'data: {"choices":[],"usage":{"completion_tokens":1}}\n\n'
           b'data: [DONE]\n\n')
    parsed = parse_sse(raw)
    assert parsed.raw == raw and parsed.completion_tokens == 1 and parsed.semantic_indices == [0]
    values = stats([1.0, 2.0, 3.0])
    assert values == {"median": 2.0, "p90": 2.8, "min": 1.0, "max": 3.0, "mad": 1.0}
    print("inkling2_benchmark self-test: PASS")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("config", type=pathlib.Path)
    run_parser.add_argument("output", type=pathlib.Path)
    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("paths", nargs="+")
    summarize_parser = subparsers.add_parser("summarize")
    summarize_parser.add_argument("paths", nargs="+")
    subparsers.add_parser("self-test")
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            run(args.config, args.output)
        elif args.command == "validate":
            paths = discover_json(args.paths)
            failures = []
            for path in paths:
                try:
                    validate_artifact(path)
                except BenchmarkError as exc:
                    failures.append(str(exc))
            if failures:
                raise BenchmarkError("\n".join(failures))
            print(canonical_bytes({"valid": len(paths)}).decode())
        elif args.command == "summarize":
            print(canonical_bytes(summarize_paths(discover_json(args.paths))).decode())
        else:
            self_test()
    except BenchmarkError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
