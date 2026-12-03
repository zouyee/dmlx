#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

M2_RATIO = 72.265417 / 82.352916
TARGET_TOK_S = 49.71


def ratio(rows):
    if rows <= 2:
        return M2_RATIO
    if rows >= 8:
        return 1.0
    return M2_RATIO + (1.0 - M2_RATIO) * (rows - 2) / 6.0


def validate(round_):
    tokens = round_["tokens"]
    parents = round_["parents"]
    path = round_["path"]
    if len(tokens) != len(parents) or not tokens or not path or path[0] != 0:
        raise ValueError("invalid tree shape")
    for i, parent in enumerate(parents):
        if parent >= i or parent < -1:
            raise ValueError("invalid parent order")
    if any(row <= 0 or row > len(tokens) for row in path[1:]):
        raise ValueError("invalid path row")


def emitted_for_cap(round_, cap):
    if cap < 1 or cap > len(round_["tokens"]):
        raise ValueError("invalid cap")
    accepted = 0
    for row in round_["path"][1:]:
        if row > cap:
            break
        accepted += 1
    return accepted + 1


def cost_for_cap(round_, cap):
    return round_["draft_ms"] + round_["verify_ms"] * ratio(cap + 1)


def aggregate(rounds, choose):
    emitted = 0
    milliseconds = 0.0
    rows = 0
    retained_path = 0
    caps = []
    used = 0
    for round_ in rounds:
        validate(round_)
        cap = choose(round_)
        round_emitted = emitted_for_cap(round_, cap)
        milliseconds += cost_for_cap(round_, cap)
        emitted += round_emitted
        rows += cap + 1
        retained_path += round_emitted - 1
        caps.append(cap)
        used += 1
        if emitted >= 256:
            break
    return {
        "emitted": emitted,
        "milliseconds": milliseconds,
        "tok_s": 1000 * emitted / milliseconds,
        "mean_rows": rows / used,
        "retained_path_tokens": retained_path,
        "caps": caps,
        "rounds": used,
    }


def analyze(rounds):
    if not rounds:
        raise ValueError("empty trace")
    max_cap = max(len(round_["tokens"]) for round_ in rounds)
    fixed = []
    for cap in range(1, max_cap + 1):
        eligible = [round_ for round_ in rounds if len(round_["tokens"]) >= cap]
        if len(eligible) != len(rounds):
            continue
        result = aggregate(rounds, lambda _round, cap=cap: cap)
        result["cap"] = cap
        fixed.append(result)

    def oracle_choice(round_):
        candidates = range(1, len(round_["tokens"]) + 1)
        return max(candidates, key=lambda cap: (emitted_for_cap(round_, cap) / cost_for_cap(round_, cap), -cap))

    oracle = aggregate(rounds, oracle_choice)
    full = aggregate(rounds, lambda round_: len(round_["tokens"]))
    expected_ms = 0.0
    expected_emitted = 0
    for round_ in rounds:
        expected_ms += round_["draft_ms"] + round_["verify_ms"]
        expected_emitted += len(round_["path"])
        if expected_emitted >= 256:
            break
    full_valid = full["emitted"] == 256 and abs(full["milliseconds"] - expected_ms) < 1e-6
    return {
        "rounds": len(rounds),
        "full_replay": {"valid": full_valid, **full, "expected_milliseconds": expected_ms},
        "fixed": fixed,
        "oracle": oracle,
        "decision": "NO_GO" if oracle["tok_s"] <= TARGET_TOK_S else "UPPER_BOUND_ABOVE_TARGET",
    }


def parse_groups(path):
    groups = []
    current = []
    previous_generated = None
    for line in Path(path).read_text().splitlines():
        if not line.startswith("DF2_ROUND_TRACE "):
            continue
        round_ = json.loads(line[len("DF2_ROUND_TRACE "):])
        if previous_generated is not None and round_["generated"] < previous_generated:
            groups.append(current)
            current = []
        current.append(round_)
        previous_generated = round_["generated"]
    if current:
        groups.append(current)
    return groups


def self_test():
    round_ = {
        "generated": 0,
        "tokens": [10, 11, 12, 13, 14, 15, 16],
        "parents": [-1, -1, 0, 0, 1, 2, 4],
        "path": [0, 1, 3, 6],
        "draft_ms": 8.0,
        "verify_ms": 80.0,
    }
    validate(round_)
    assert emitted_for_cap(round_, 1) == 2
    assert emitted_for_cap(round_, 3) == 3
    assert emitted_for_cap(round_, 7) == 4
    assert ratio(8) == 1.0
    assert ratio(2) == M2_RATIO
    invalid = dict(round_)
    invalid["parents"] = list(round_["parents"])
    invalid["parents"][4] = 4
    try:
        validate(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid parent accepted")
    print("SELF TEST PASS")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--log")
    parser.add_argument("--result")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.log:
        parser.error("--log is required without --self-test")
    groups = parse_groups(args.log)
    if not groups:
        raise ValueError("no trace groups")
    rounds = groups[-1]
    result = analyze(rounds)
    if args.result:
        short = json.loads(Path(args.result).read_text())
        result["actual_short_greedy"] = {
            "completion_tokens": short["completion_tokens"],
            "decode_tok_s": short["decode_tok_s"],
        }
        result["full_replay"]["valid"] = result["full_replay"]["valid"] and short["completion_tokens"] == 256
    if not result["full_replay"]["valid"]:
        raise ValueError("INVALID_FULL_REPLAY")
    text = json.dumps(result, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
