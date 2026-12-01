#!/usr/bin/env python3
"""Bounded one-cell MAP-Elites versus grid search for the draft qmm geometry."""

import argparse
import json
import os
import random
import statistics
import subprocess


def grid_configs():
    return [(ct, nsg) for ct in (1, 2, 3, 4) for nsg in (4, 8)]


def mutate(config, rng):
    ct, nsg = config
    if rng.random() < 0.5:
        choices = [v for v in (ct - 1, ct + 1) if 1 <= v <= 4]
        return rng.choice(choices), nsg
    return ct, 4 if nsg == 8 else 8


def update_archive(archive, row):
    if row.get("rel_diff", 1.0) >= 0.01 or row.get("median_ms", 0) <= 0:
        return False
    key = row["shape"]
    if key in archive and archive[key]["median_ms"] <= row["median_ms"]:
        return False
    archive[key] = row
    return True


def evaluate(ct, nsg, cwd):
    env = os.environ.copy()
    env["DMLX_VERIFY_QMM_SG8_CT"] = str(ct)
    env["DMLX_VERIFY_QMM_SG8_NSG"] = str(nsg)
    proc = subprocess.run(
        ["zig", "build", "run-bench-draft-qmm", "-Doptimize=ReleaseFast"],
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    )
    rows = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    if not rows:
        raise RuntimeError(f"no benchmark JSON for ct={ct} nsg={nsg}: {proc.stdout[-500:]}")
    row = json.loads(rows[-1])
    if row["ct"] != ct or row["nsg"] != nsg:
        raise RuntimeError(f"geometry mismatch: requested {(ct, nsg)}, got {row}")
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluations", type=int, default=200)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cwd = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rng = random.Random(150404909)
    archive = {}
    current = (2, 8)
    with open(args.output, "w") as output:
        def record(phase, row):
            event = {"phase": phase, **row}
            output.write(json.dumps(event) + "\n")
            output.flush()
            print(json.dumps(event), flush=True)
            update_archive(archive, row)

        for ct, nsg in grid_configs():
            record("grid", evaluate(ct, nsg, cwd))
        record("map", evaluate(*current, cwd))
        for _ in range(args.evaluations - 1):
            elite = archive["m8-k5120-n10240"]
            ct, nsg = mutate((elite["ct"], elite["nsg"]), rng)
            record("map", evaluate(ct, nsg, cwd))

        grid_best = min(grid_configs(), key=lambda cfg: next(
            row["median_ms"] for row in map(json.loads, open(args.output))
            if row["phase"] == "grid" and (row["ct"], row["nsg"]) == cfg
        ))
        map_elite = archive["m8-k5120-n10240"]
        map_best = (map_elite["ct"], map_elite["nsg"])
        finalists = list(dict.fromkeys((current, grid_best, map_best)))
        finals = {cfg: [] for cfg in finalists}
        for _ in range(7):
            for cfg in finalists:
                row = evaluate(*cfg, cwd)
                row["final_for"] = list(cfg)
                record("final", row)
                finals[cfg].append(row["median_ms"])
        summary = {
            "grid_best": grid_best,
            "map_best": map_best,
            "final_medians_ms": {str(cfg): statistics.median(vals) for cfg, vals in finals.items()},
        }
        output.write(json.dumps({"phase": "summary", **summary}) + "\n")
        print(json.dumps({"phase": "summary", **summary}), flush=True)


if __name__ == "__main__":
    main()
