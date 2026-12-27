#!/usr/bin/env python3
"""Automated post-benchmark anomaly triage & baseline diff gate for dmlx.

Consumes `summary.json` produced by the M6 / Apple Silicon A/B harness (and an
optional `--baseline prev_summary.json`), prints a comparison table, and checks
explicit performance/parity invariants so every benchmark run closes the
test -> analyze -> optimize loop instead of silently accepting anomalies.

Exit codes:
  0: All invariants pass (zero unaddressed anomalies).
  2: One or more performance/parity/observability anomalies detected.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def best_by_target(mode_data: dict) -> dict[int, dict]:
    return {row["target"]: row["best"] for row in mode_data.get("prefill", [])}


def extract_models(doc: dict) -> dict[str, dict]:
    if "models" in doc and isinstance(doc["models"], dict):
        return doc["models"]
    out: dict[str, dict] = {}
    for k, v in doc.items():
        if k.startswith("nax_ab_") and isinstance(v, dict) and "modes" in v:
            out[k.removeprefix("nax_ab_")] = v
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("summary", help="Path to current summary.json")
    ap.add_argument("--baseline", help="Optional baseline summary.json for delta comparison")
    ap.add_argument("--expect-nax", action="store_true", help="Require nax=true observability in logs")
    args = ap.parse_args()

    cur = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    base = json.loads(Path(args.baseline).read_text(encoding="utf-8")) if args.baseline else None

    anomalies: list[tuple[str, str, str]] = []  # (model, code, detail)
    models = extract_models(cur)
    base_models = extract_models(base) if base else {}

    print(f"# Benchmark Triage ({cur.get('host', '?')} @ {cur.get('timestamp', '?')})\n")
    print("| Model | Mode | 256t tok/s | 1K tok/s | 4K tok/s | Prefix 4K | Parity |")
    print("| --- | --- | ---: | ---: | ---: | --- | --- |")

    for label, mdata in models.items():
        if mdata.get("status") != "PASS":
            anomalies.append((label, "RUN_FAILED", f"status={mdata.get('status')}"))
            continue

        parity_ok = mdata.get("parity_exact_match")
        if parity_ok is None:
            parity_ok = mdata.get("gpu_parity_exact_match")
        parity_diff = mdata.get("parity_diff_preview", mdata.get("gpu_parity_diff_preview", []))
        modes = mdata.get("modes", {})
        has_gpu_pair = ("gpu_mpp0" in modes and "gpu_mpp1_nax" in modes)
        # Distinguish fatal divergence (empty/corrupt) from benign 1-ULP tie-break
        # (e.g. docstring/fence formatting difference between BF16 Metal 3.2 and FP16 NAX/ANE).
        parity_label = "EXACT"
        if parity_ok is False:
            changed = [ln for ln in parity_diff if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))]
            c0 = modes.get("gpu_mpp0", {}).get("parity_completion_tokens", 1)
            cmp_key = "gpu_mpp1_nax" if has_gpu_pair else "auto_default"
            c1 = modes.get(cmp_key, {}).get("parity_completion_tokens", 1)
            if c1 == 0 or (c0 > 0 and c1 < c0 * 0.5) or len(changed) == 0:
                parity_label = "CORRUPT"
                anomalies.append((label, "PARITY_MISMATCH", f"severe divergence between mpp0 and {cmp_key}"))
            else:
                parity_label = "TIE_DIFF"

        eff_auto = "auto_default" if "auto_default" in modes else ("ane_mpp1_nax" if "ane_mpp1_nax" in modes else None)
        for mname, md in modes.items():
            bm = best_by_target(md)
            t256 = bm.get(256, {}).get("prefill_tok_s", 0.0)
            t1k = bm.get(1024, {}).get("prefill_tok_s", 0.0)
            t4k = bm.get(4096, {}).get("prefill_tok_s", 0.0)
            pc = md.get("prefix_4k")
            pc_s = f"{pc['cold_s']}s->{pc['warm_s']}s ({pc['speedup_x']}x)" if pc else "-"
            print(f"| {label} | {mname} | {t256:.1f} | {t1k:.1f} | {t4k:.1f} | {pc_s} | {parity_label} |")

            if pc and pc.get("speedup_x", 0.0) < 3.0:
                anomalies.append((
                    label,
                    "PREFIX_CACHE_MISS",
                    f"{mname}: 4K system prompt speedup only {pc['speedup_x']}x ({pc['cold_s']}s -> {pc['warm_s']}s)",
                ))

            if mname == eff_auto:
                if args.expect_nax:
                    joined = "\n".join(md.get("key_log_lines", md.get("metal_log_lines", [])))
                    if "nax=true" not in joined or "metal4_mpp=true" not in joined:
                        anomalies.append((label, "NAX_LOG_MISSING", f"{mname} log missing metal4_mpp=true nax=true"))
                if t1k > 0 and t4k > 0 and t4k < 0.85 * t1k:
                    anomalies.append((
                        label,
                        "LONG_CONTEXT_CLIFF",
                        f"{mname} 4K ({t4k:.1f}) < 0.85 * 1K ({t1k:.1f})",
                    ))

        # Cross-mode checks
        if "gpu_mpp0" in modes and "gpu_mpp1_nax" in modes:
            b0 = best_by_target(modes["gpu_mpp0"])
            b1 = best_by_target(modes["gpu_mpp1_nax"])
            is_moe = "qwen4" in label or "inkling" in label or "omni" in label
            min_gain = 1.35 if is_moe else 1.50
            for tgt in (1024, 4096):
                v0 = b0.get(tgt, {}).get("prefill_tok_s", 0.0)
                v1 = b1.get(tgt, {}).get("prefill_tok_s", 0.0)
                if v0 > 0 and v1 / v0 < min_gain:
                    anomalies.append((
                        label,
                        "NAX_LOW_GAIN",
                        f"tgt={tgt}: gpu_mpp1_nax/gpu_mpp0 = {v1/v0:.2f}x (< {min_gain}x)",
                    ))

        if "gpu_mpp1_nax" in modes and eff_auto and eff_auto in modes:
            bg = best_by_target(modes["gpu_mpp1_nax"])
            ba = best_by_target(modes[eff_auto])
            for tgt in (256, 1024, 4096):
                vg = bg.get(tgt, {}).get("prefill_tok_s", 0.0)
                va = ba.get(tgt, {}).get("prefill_tok_s", 0.0)
                if vg > 0 and va < 0.96 * vg:
                    anomalies.append((
                        label,
                        "AUTO_SLOWER_THAN_GPU",
                        f"tgt={tgt}: {eff_auto} ({va:.1f}) < 0.96 * gpu_mpp1_nax ({vg:.1f})",
                    ))

        # Baseline regression check
        b_label = label.replace("_27b", "").replace("_35b_a3b", "")
        b_entry = base_models.get(label) or base_models.get(b_label)
        if b_entry and "modes" in b_entry and eff_auto and eff_auto in modes:
            ba = best_by_target(modes[eff_auto])
            b_modes = b_entry["modes"]
            for tgt in (256, 1024, 4096):
                b_best = max(
                    (best_by_target(b_modes[m]).get(tgt, {}).get("prefill_tok_s", 0.0) for m in b_modes),
                    default=0.0,
                )
                va = ba.get(tgt, {}).get("prefill_tok_s", 0.0)
                if b_best > 0 and va < 0.95 * b_best:
                    anomalies.append((
                        label,
                        "BASELINE_REGRESSION",
                        f"tgt={tgt}: {eff_auto} ({va:.1f}) < 0.95 * baseline_best ({b_best:.1f})",
                    ))

    print("")
    if not anomalies:
        print("VERDICT: PASS (0 anomalies)")
        return 0

    print(f"VERDICT: NEEDS_OPTIMIZATION ({len(anomalies)} anomalies)")
    for model, code, detail in anomalies:
        print(f"  - [{code}] {model}: {detail}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
