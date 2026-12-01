from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT = Path(__file__).parents[1] / "scripts" / "inkling2_benchmark.py"
SPEC = importlib.util.spec_from_file_location("inkling2_benchmark", SCRIPT)
assert SPEC and SPEC.loader
benchmark = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmark
SPEC.loader.exec_module(benchmark)


class SSEHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        length = int(self.headers["Content-Length"])
        request = json.loads(self.rfile.read(length))
        if request.get("stream") is not True:
            self.send_error(400)
            return
        chunks = [
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":"alpha"}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":" beta"}}]}\n\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":2}}\n\n',
            b'data: [DONE]\n\n',
        ]
        body_length = sum(map(len, chunks))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Content-Length", str(body_length))
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(chunk)
            self.wfile.flush()
            time.sleep(0.04)

    def log_message(self, _format: str, *args: object) -> None:
        pass


class Server:
    def __enter__(self) -> "Server":
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), SSEHandler)
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}"


class ScheduleTests(unittest.TestCase):
    def test_abba_is_deterministic_and_alternates_blocks(self) -> None:
        self.assertEqual(benchmark.abba_schedule(["A", "B"], 2), list("ABBABAAB"))

    def test_balanced_latin_rows_balance_positions_and_predecessors(self) -> None:
        arms = ["A", "B", "C", "D"]
        result = benchmark.balanced_latin_schedule(arms, 4)
        rows = [result[index:index + 4] for index in range(0, len(result), 4)]
        for position in range(4):
            self.assertEqual({row[position] for row in rows}, set(arms))
        pairs = [(row[index], row[index + 1]) for row in rows for index in range(3)]
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertEqual(result, benchmark.balanced_latin_schedule(arms, 4))

    def test_odd_latin_adds_reversed_rows(self) -> None:
        result = benchmark.balanced_latin_schedule(["A", "B", "C"], 6)
        pairs = [(result[index], result[index + 1]) for index in range(len(result) - 1)
                 if index % 3 != 2]
        counts = {pair: pairs.count(pair) for pair in set(pairs)}
        self.assertEqual(set(counts.values()), {2})


class SSETests(unittest.TestCase):
    def test_parser_preserves_raw_bytes_and_requires_terminal_usage(self) -> None:
        raw = (b': comment\r\n'
               b'data: {"choices":[{"delta":{"reasoning_content":"r"}}]}\r\n\r\n'
               b'data: {"choices":[{"delta":{"content":"x"}}]}\r\n\r\n'
               b'data: {"choices":[],"usage":{"completion_tokens":2}}\r\n\r\n'
               b'data: [DONE]\r\n\r\n')
        parsed = benchmark.parse_sse(raw)
        self.assertEqual(parsed.raw, raw)
        self.assertEqual(parsed.semantic_indices, [0, 1])
        self.assertEqual(parsed.event_blocks, [0, 1, 2])
        self.assertEqual(parsed.block_count, 4)
        self.assertEqual(parsed.completion_tokens, 2)

    def test_keepalive_blocks_do_not_shift_event_times(self) -> None:
        raw = (b': keepalive\n\n'
               b': keepalive\n\n'
               b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'
               b'data: {"choices":[],"usage":{"completion_tokens":1}}\n\n'
               b'data: [DONE]\n\n')
        parsed = benchmark.parse_sse(raw)
        self.assertEqual(parsed.block_count, 5)
        self.assertEqual(parsed.event_blocks[parsed.semantic_indices[0]], 2)

    def test_parser_rejects_malformed_or_incomplete_streams(self) -> None:
        cases = [
            b'data: {bad}\n\n',
            b'data: {"choices":[{"delta":{"content":"x"}}]}\n\ndata: [DONE]\n\n',
            b'data: {"choices":[],"usage":{"completion_tokens":1}}\n\ndata: [DONE]\n\n',
        ]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(benchmark.BenchmarkError):
                benchmark.parse_sse(raw)


class CollectionTests(unittest.TestCase):
    def test_concurrent_collection_has_overlap_and_memory_samples(self) -> None:
        with Server() as server:
            arm = {"base_url": server.url, "process_pid": os.getpid()}
            request = {
                "id": "short",
                "concurrency": 2,
                "body": {"stream": True, "stream_options": {"include_usage": True}},
            }
            results, samples = benchmark.collect_group(arm, request)
        self.assertEqual(len(results), 2)
        self.assertTrue(benchmark.intervals_overlap(results))
        self.assertTrue(samples)
        self.assertTrue(all(sample["rss_bytes"] > 0 for sample in samples))
        self.assertTrue(all(sample["footprint_bytes"] > 0 for sample in samples))

    def test_serialized_decode_is_rejected(self) -> None:
        results = [
            {"semantic_event_ns": [10, 20]},
            {"semantic_event_ns": [20, 30]},
        ]
        self.assertFalse(benchmark.intervals_overlap(results))


class ArtifactTests(unittest.TestCase):
    def artifact(self) -> dict[str, object]:
        raw = (b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
               b'data: {"choices":[{"delta":{"content":"b"}}]}\n\n'
               b'data: {"choices":[],"usage":{"completion_tokens":2}}\n\n'
               b'data: [DONE]\n\n')
        result = {
            "request_write_complete_ns": 0,
            "headers_ns": 1,
            "semantic_event_ns": [10, 20],
            "response_end_ns": 30,
            "completion_tokens": 2,
            "raw_sse_hex": raw.hex(),
            "raw_sse_sha256": benchmark.sha256(raw),
        }
        return {
            "schema_version": benchmark.SCHEMA,
            "arm": "A",
            "request_id": "short",
            "concurrency": 1,
            "schedule_index": 0,
            "results": [result],
            "memory_samples": [{"monotonic_ns": 1, "rss_bytes": 100, "footprint_bytes": 120}],
        }

    def test_exclusive_artifact_validation_and_deterministic_summary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.json"
            benchmark.exclusive_write(path, benchmark.sealed_artifact(self.artifact()))
            with self.assertRaises(FileExistsError):
                benchmark.exclusive_write(path, b"replacement")
            benchmark.validate_artifact(path)
            first = benchmark.summarize_paths([path])
            second = benchmark.summarize_paths([path])
            self.assertEqual(first, second)
            metrics = first["rows"][0]["metrics"]
            self.assertEqual(metrics["ttft_ms"]["median"], 0.00001)
            self.assertEqual(metrics["delivery_tokens_per_second"]["median"], 100000000.0)

    def test_summary_reports_invalid_reason(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text("{}")
            summary = benchmark.summarize_paths([path])
            self.assertEqual(summary["valid_artifacts"], 0)
            self.assertIn("checksum", summary["invalid_artifacts"][0]["reason"])

    def test_run_validate_and_summarize_cli(self) -> None:
        with Server() as server, tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {
                "arms": [
                    {"id": "A", "base_url": server.url, "process_pid": os.getpid()},
                    {"id": "B", "base_url": server.url, "process_pid": os.getpid()},
                ],
                "requests": [{
                    "id": "short",
                    "concurrency": 2,
                    "body": {"stream": True, "stream_options": {"include_usage": True}},
                }],
                "repetitions": 1,
            }
            config_path = root / "config.json"
            output = root / "artifacts"
            config_path.write_text(json.dumps(config))
            run_result = subprocess.run(
                [sys.executable, str(SCRIPT), "run", str(config_path), str(output)],
                text=True, capture_output=True, check=False)
            self.assertEqual(run_result.returncode, 0, run_result.stderr)
            self.assertEqual(len(list(output.glob("*.json"))), 4)
            validate = subprocess.run(
                [sys.executable, str(SCRIPT), "validate", str(output)],
                text=True, capture_output=True, check=False)
            self.assertEqual(validate.returncode, 0, validate.stderr)
            self.assertEqual(json.loads(validate.stdout), {"valid": 4})
            summary = subprocess.run(
                [sys.executable, str(SCRIPT), "summarize", str(output)],
                text=True, capture_output=True, check=False)
            self.assertEqual(summary.returncode, 0, summary.stderr)
            self.assertEqual(json.loads(summary.stdout)["valid_artifacts"], 4)

    def test_self_test_cli(self) -> None:
        result = subprocess.run([sys.executable, str(SCRIPT), "self-test"],
                                text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
