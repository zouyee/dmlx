#!/usr/bin/env python3
"""Restart-per-slot driver for scripts/inkling2_benchmark.py.

Each schedule slot launches one server, warms it, collects every request
group, and stops it before the next slot. Only one server runs at a time.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import inkling2_benchmark as bench  # noqa: E402


def wait_ready(url: str, process: subprocess.Popen, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise bench.BenchmarkError(f"server exited with {process.returncode} before ready")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if 200 <= response.status < 300:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise bench.BenchmarkError("server did not become ready")


def stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    time.sleep(5)


def system_snapshot() -> str:
    parts = []
    for command in (["memory_pressure", "-Q"], ["sysctl", "vm.swapusage"]):
        try:
            parts.append(subprocess.run(command, capture_output=True, text=True, timeout=10).stdout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            parts.append(f"{command[0]} unavailable: {exc}\n")
    return "".join(parts)


def warm(base_url: str, requests: list[dict], count: int) -> None:
    for _ in range(count):
        for request in requests:
            body = dict(request["body"])
            body["max_tokens"] = min(int(body.get("max_tokens", 16)), 16)
            bench.request_once(base_url, request.get("path", "/v1/chat/completions"),
                               body, {}, threading.Barrier(1))


def run(config_path: pathlib.Path, output: pathlib.Path) -> int:
    config = json.loads(config_path.read_text())
    arms = {arm["id"]: arm for arm in config["arms"]}
    order = bench.schedule(list(arms), config.get("repetitions", 1))
    output.mkdir(parents=True, exist_ok=False)
    bench.exclusive_write(output / "schedule.json", bench.canonical_bytes({"order": order}) + b"\n")
    bench.exclusive_write(output / "config.json", config_path.read_bytes())
    failures = 0
    sequence = 0
    for slot, arm_id in enumerate(order):
        arm = arms[arm_id]
        slot_dir = output / f"slot{slot:03d}_{arm_id}"
        slot_dir.mkdir()
        bench.exclusive_write(slot_dir / "system_before.txt", system_snapshot().encode())
        env = {**os.environ, **arm.get("env", {})}
        with open(slot_dir / "server.log", "xb") as log:
            process = subprocess.Popen(arm["command"], env=env, stdout=log, stderr=subprocess.STDOUT)
        base_url = f"http://127.0.0.1:{arm['port']}"
        try:
            wait_ready(base_url + arm.get("health_path", "/health"), process, arm.get("ready_timeout_s", 900))
            warm(base_url, config["requests"], config.get("warmup", 1))
            for request in config["requests"]:
                for repetition in range(config.get("measured_per_slot", 1)):
                    name = f"{sequence:06d}_{arm_id}_{request['id']}_r{repetition}"
                    try:
                        results, memory = bench.collect_group(
                            {"base_url": base_url, "process_pid": process.pid}, request)
                    except bench.BenchmarkError as exc:
                        failures += 1
                        bench.exclusive_write(slot_dir / f"{name}.failure.txt", f"{exc}\n".encode())
                    else:
                        artifact = {
                            "schema_version": bench.SCHEMA,
                            "arm": arm_id,
                            "request_id": request["id"],
                            "concurrency": request.get("concurrency", 1),
                            "schedule_index": slot,
                            "results": results,
                            "memory_samples": memory,
                        }
                        bench.exclusive_write(slot_dir / f"{name}.json", bench.sealed_artifact(artifact))
                    sequence += 1
        except bench.BenchmarkError as exc:
            failures += 1
            bench.exclusive_write(slot_dir / "slot.failure.txt", f"{exc}\n".encode())
        finally:
            stop(process)
            bench.exclusive_write(slot_dir / "system_after.txt", system_snapshot().encode())
        print(f"slot {slot} {arm_id} done", flush=True)
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    args = parser.parse_args()
    failures = run(args.config, args.output)
    print(f"failures={failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
