#!/usr/bin/env python3
"""Automated post-benchmark anomaly triage & baseline diff gate for dmlx.

Consumes `summary.json` produced by `scripts/nax_ab_bench.py` (and an optional
`--baseline prev_summary.json`), prints a comparison table, and enforces strict
performance, parity, cache-isolation, and observability invariants.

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


def is_moe_model(label: str, mdata: dict) -> bool:
    if isinstance(mdata.get("is_moe"), bool):
        return mdata["is_moe"]
    ne = mdata.get("num_experts")
    if isinstance(ne, int) and ne > 1:
        return True
    # Legacy fallback when older summary files lack explicit metadata.
    return any(tok in label.lower() for tok in ("qwen4", "inkling", "omni", "a3b", "a4b", "moe"))


def classify_parity(
    mdata: dict,
    modes: dict,
    allow_tie_diff: bool,
    min_tie_similarity: float,
) -> tuple[str, str | None]:
    """Return (display_label, anomaly_detail_or_None)."""
    parity_ok = mdata.get("parity_exact_match")
    if parity_ok is None:
        parity_ok = mdata.get("gpu_parity_exact_match")
    if parity_ok is True:
        return "EXACT", None
    if parity_ok is None:
        return "MISSING", "parity_exact_match missing from summary"

    has_gpu_pair = ("gpu_mpp0" in modes and "gpu_mpp1_nax" in modes)
    cmp_key = "gpu_mpp1_nax" if has_gpu_pair else "auto_default"
    c0 = modes.get("gpu_mpp0", {}).get("parity_completion_tokens", 0)
    c1 = modes.get(cmp_key, {}).get("parity_completion_tokens", 0)
    parity_diff = mdata.get("parity_diff_preview", mdata.get("gpu_parity_diff_preview"))
    changed = (
        [ln for ln in parity_diff if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))]
        if isinstance(parity_diff, list)
        else []
    )
    sim = mdata.get("parity_similarity")

    if c1 == 0 or c0 == 0:
        return "CORRUPT", f"zero completion tokens (mpp0={c0}, {cmp_key}={c1})"
    len_ratio = min(c0, c1) / max(c0, c1)
    if len(changed) == 0:
        return "CORRUPT", "parity_exact_match=False but parity_diff_preview is missing or empty"
    if len_ratio < 0.90:
        return "CORRUPT", f"completion length diverged (mpp0={c0}, {cmp_key}={c1}, ratio={len_ratio:.2f})"
    if not isinstance(sim, (int, float)) or sim < min_tie_similarity:
        sim_s = f"{sim:.3f}" if isinstance(sim, (int, float)) else "missing"
        return (
            f"DIFF({sim_s})",
            f"non-exact greedy output between mpp0 and {cmp_key} (similarity={sim_s} < {min_tie_similarity:.2f})",
        )
    if allow_tie_diff:
        return f"TIE_DIFF({sim:.3f})", None
    return (
        f"NON_EXACT({sim:.3f})",
        f"greedy mismatch between mpp0 and {cmp_key} (similarity={sim:.3f}; pass --allow-tie-diff to downgrade verified ULP ties)",
    )


def evaluate_summary(
    cur: dict,
    base: dict | None = None,
    expect_nax: bool | None = None,
    allow_tie_diff: bool = False,
    min_tie_similarity: float = 0.90,
) -> tuple[list[str], list[tuple[str, str, str]]]:
    lines: list[str] = []
    anomalies: list[tuple[str, str, str]] = []
    models = extract_models(cur)
    base_models = extract_models(base) if base else {}
    if expect_nax is None:
        hw_cls = str(cur.get("hardware_class") or "").lower()
        if hw_cls == "nax":
            expect_nax = True
        elif hw_cls == "non_nax":
            expect_nax = False
        else:
            expect_nax = False

    has_32k = any(
        32768 in best_by_target(md)
        for mdata in models.values()
        for md in (mdata.get("modes") or {}).values()
    )
    has_64k = any(
        65536 in best_by_target(md)
        for mdata in models.values()
        for md in (mdata.get("modes") or {}).values()
    )
    prof_tag = f", profile={cur['profile']}" if cur.get("profile") else ""
    lines.append(f"# Benchmark Triage ({cur.get('host', '?')} @ {cur.get('timestamp', '?')}{prof_tag})\n")
    hdr_cols = ["Model", "Mode", "256t tok/s", "1K tok/s", "4K tok/s", "8K tok/s"]
    sep_cols = ["---", "---", "---:", "---:", "---:", "---:"]
    if has_32k:
        hdr_cols.append("32K tok/s")
        sep_cols.append("---:")
    if has_64k:
        hdr_cols.append("64K tok/s")
        sep_cols.append("---:")
    hdr_cols.extend(["Decode", "Prefix 4K", "Parity"])
    sep_cols.extend(["---", "---", "---"])
    lines.append("| " + " | ".join(hdr_cols) + " |")
    lines.append("| " + " | ".join(sep_cols) + " |")

    evaluated_models = 0
    for label, mdata in models.items():
        status = mdata.get("status")
        if status == "SKIP":
            reason = mdata.get("reason") or "skipped"
            extra_dashes = ["-" for _ in ((["32k"] if has_32k else []) + (["64k"] if has_64k else []))]
            lines.append("| " + " | ".join([label, "SKIP", "-", "-", "-", "-", *extra_dashes, "-", reason, "-"]) + " |")
            continue
        evaluated_models += 1
        if status != "PASS":
            detail = mdata.get("error") or mdata.get("reason") or ""
            suffix = f" ({detail})" if detail else ""
            anomalies.append((label, "RUN_FAILED", f"status={status}{suffix}"))
            continue

        modes = mdata.get("modes", {})
        parity_label, parity_err = classify_parity(mdata, modes, allow_tie_diff, min_tie_similarity)
        if parity_err is not None:
            anomalies.append((label, "PARITY_MISMATCH", parity_err))

        auto_exact = mdata.get("parity_auto_exact_match")
        auto_sim = mdata.get("parity_auto_similarity")
        if auto_exact is False:
            if not allow_tie_diff or not isinstance(auto_sim, (int, float)) or auto_sim < min_tie_similarity:
                sim_s = f"{auto_sim:.3f}" if isinstance(auto_sim, (int, float)) else "missing"
                anomalies.append((
                    label,
                    "AUTO_PARITY_MISMATCH",
                    f"auto_default vs gpu_mpp0 greedy mismatch (similarity={sim_s})",
                ))

        ane_exact = mdata.get("parity_ane_exact_match")
        ane_sim = mdata.get("parity_ane_similarity")
        ane_parity_label = parity_label
        if ane_exact is True:
            ane_parity_label = "EXACT"
        elif ane_exact is False:
            sim_s = f"{ane_sim:.3f}" if isinstance(ane_sim, (int, float)) else "missing"
            if allow_tie_diff and isinstance(ane_sim, (int, float)) and ane_sim >= min_tie_similarity:
                ane_parity_label = f"TIE_DIFF({sim_s})"
            else:
                ane_parity_label = f"DIFF({sim_s})"
                anomalies.append((
                    label,
                    "ANE_PARITY_MISMATCH",
                    f"ane_mpp0 vs gpu_mpp0 greedy mismatch (similarity={sim_s})",
                ))

        eff_auto = "auto_default" if "auto_default" in modes else ("ane_mpp1_nax" if "ane_mpp1_nax" in modes else None)
        iso = mdata.get("prefix_disable_check")
        if eff_auto == "auto_default" and not isinstance(iso, dict):
            anomalies.append((
                label,
                "PREFIX_DISABLE_UNVERIFIED",
                "auto_default present but prefix_disable_check is missing",
            ))
        elif isinstance(iso, dict):
            pair_kv = int(iso.get("pair_kv_reused_tokens") or 0)
            pair_l2 = int(iso.get("pair_l2_hit_lines") or 0)
            total_l2 = int(iso.get("total_l2_hit_lines") or 0)
            api_ct2 = int(iso.get("second_cached_tokens") or 0)
            if (not iso.get("passed", False)) or pair_kv > 0 or pair_l2 > 0 or total_l2 > 0 or api_ct2 > 0:
                anomalies.append((
                    label,
                    "PREFIX_DISABLE_LEAK",
                    f"--prefix-cache-mb 0 leaked cache: {iso.get('detail', iso)}",
                ))

        b_label = label.replace("_27b", "").replace("_35b_a3b", "")
        b_entry = base_models.get(label) or base_models.get(b_label)

        for mname, md in modes.items():
            bm = best_by_target(md)
            t256 = bm.get(256, {}).get("prefill_tok_s", 0.0)
            t1k = bm.get(1024, {}).get("prefill_tok_s", 0.0)
            t4k = bm.get(4096, {}).get("prefill_tok_s", 0.0)
            t8k = bm.get(8192, {}).get("prefill_tok_s", 0.0)
            t32k = bm.get(32768, {}).get("prefill_tok_s", 0.0)
            t64k = bm.get(65536, {}).get("prefill_tok_s", 0.0)
            fmt_t = lambda v: f"{v:.1f}" if v > 0 else "-"
            dc_row = md.get("decode_curve")
            dc_s = "-"
            if isinstance(dc_row, dict) and dc_row.get("1024"):
                d1r = float(dc_row["1024"].get("decode_tok_s") or 0.0)
                long_ks = sorted((int(k) for k in dc_row if k.isdigit() and int(k) >= 8192))
                if d1r > 0 and long_ks:
                    if len(long_ks) == 1:
                        dl = float(dc_row[str(long_ks[0])].get("decode_tok_s") or 0.0)
                        dc_s = f"{d1r:.1f}->{dl:.1f} ({(dl / d1r):.2f}x)" if dl > 0 else "-"
                    else:
                        parts = [
                            f"{k//1024}K:{float(dc_row[str(k)].get('decode_tok_s') or 0.0):.1f}"
                            for k in long_ks
                            if float(dc_row[str(k)].get("decode_tok_s") or 0.0) > 0
                        ]
                        dc_s = f"1K:{d1r:.1f} -> " + ", ".join(parts) if parts else "-"
            pc = md.get("prefix_4k")
            pc_s = f"{pc['cold_s']}s->{pc['warm_s']}s ({pc['speedup_x']}x)" if pc else "-"
            row_cells = [label, mname, fmt_t(t256), fmt_t(t1k), fmt_t(t4k), fmt_t(t8k)]
            if has_32k:
                row_cells.append(fmt_t(t32k))
            if has_64k:
                row_cells.append(fmt_t(t64k))
            row_cells.extend([dc_s, pc_s, ane_parity_label if mname == "ane_mpp0" else parity_label])
            lines.append("| " + " | ".join(row_cells) + " |")

            # Every cold prefill trial (not just best) must not silently consume cached tokens.
            for row in md.get("prefill", []):
                trials = row.get("trials")
                if not isinstance(trials, list) or not trials:
                    trials = [row.get("best", {})]
                for idx, tr in enumerate(trials):
                    if not isinstance(tr, dict):
                        continue
                    ct = max(
                        int(tr.get("cached_tokens") or 0),
                        int(tr.get("api_cached_tokens") or 0),
                        int(tr.get("kv_prefix_reused_tokens") or 0),
                    )
                    l2_hits = int(tr.get("l2_hit_lines") or 0)
                    if ct > 0 or l2_hits > 0:
                        anomalies.append((
                            label,
                            "COLD_PREFILL_CONTAMINATED",
                            f"{mname} tgt={row.get('target')} trial={idx}: cached_tokens={ct} l2_hits={l2_hits} (expected 0)",
                        ))

            if pc and pc.get("speedup_x", 0.0) < 3.0:
                anomalies.append((
                    label,
                    "PREFIX_CACHE_MISS",
                    f"{mname}: 4K system prompt speedup only {pc['speedup_x']}x ({pc['cold_s']}s -> {pc['warm_s']}s)",
                ))
            if pc and int(pc.get("warm_kv_reused_tokens") or 0) > 0 and int(pc.get("warm_cached_tokens") or 0) == 0:
                anomalies.append((
                    label,
                    "PREFIX_USAGE_MISSING",
                    f"{mname}: 4K prefix reused {pc['warm_kv_reused_tokens']} KV tokens but API usage.cached_tokens=0",
                ))

            if mname == eff_auto:
                if expect_nax:
                    joined = "\n".join(md.get("key_log_lines", md.get("metal_log_lines", [])))
                    if "nax=true" not in joined or "metal4_mpp=true" not in joined:
                        anomalies.append((label, "NAX_LOG_MISSING", f"{mname} log missing metal4_mpp=true nax=true"))
                if t1k > 0 and t4k > 0:
                    cur_ratio = t4k / t1k
                    base_ratio = None
                    if b_entry and "modes" in b_entry and eff_auto in b_entry["modes"]:
                        bb = best_by_target(b_entry["modes"][eff_auto])
                        b1k = bb.get(1024, {}).get("prefill_tok_s", 0.0)
                        b4k = bb.get(4096, {}).get("prefill_tok_s", 0.0)
                        if b1k > 0 and b4k > 0:
                            base_ratio = b4k / b1k
                    if base_ratio is not None:
                        if cur_ratio < 0.85 * base_ratio:
                            anomalies.append((
                                label,
                                "LONG_CONTEXT_CLIFF",
                                f"{mname} 4K/1K ratio {cur_ratio:.2f} < 0.85 * baseline {base_ratio:.2f}",
                            ))
                    else:
                        min_ratio = 0.65 if mdata.get("is_full_attn") else 0.80
                        if cur_ratio < min_ratio:
                            anomalies.append((
                                label,
                                "LONG_CONTEXT_CLIFF",
                                f"{mname} 4K ({t4k:.1f}) < {min_ratio:.2f} * 1K ({t1k:.1f})",
                            ))
                # Cross-threshold (4K -> 8K) prefill decay check to catch PagedKV or chunk-bucket cliffs.
                if t4k > 0 and t8k > 0:
                    r84 = t8k / t4k
                    base_r84 = None
                    if b_entry and "modes" in b_entry and eff_auto in b_entry["modes"]:
                        bb = best_by_target(b_entry["modes"][eff_auto])
                        b4k = bb.get(4096, {}).get("prefill_tok_s", 0.0)
                        b8k = bb.get(8192, {}).get("prefill_tok_s", 0.0)
                        if b4k > 0 and b8k > 0:
                            base_r84 = b8k / b4k
                    if base_r84 is not None:
                        if r84 < 0.85 * base_r84:
                            anomalies.append((
                                label,
                                "LONG_CONTEXT_CLIFF",
                                f"{mname} 8K/4K ratio {r84:.2f} < 0.85 * baseline {base_r84:.2f}",
                            ))
                    else:
                        min_r84 = 0.65 if mdata.get("is_full_attn") else 0.78
                        if r84 < min_r84:
                            anomalies.append((
                                label,
                                "LONG_CONTEXT_CLIFF",
                                f"{mname} 8K ({t8k:.1f}) < {min_r84:.2f} * 4K ({t4k:.1f})",
                            ))
                # Long-context decode scaling check (1K -> 8K) to catch bandwidth/KV-tier cliffs.
                dc = md.get("decode_curve")
                if isinstance(dc, dict):
                    d1k = float((dc.get("1024") or {}).get("decode_tok_s") or 0.0)
                    d8k = float((dc.get("8192") or {}).get("decode_tok_s") or 0.0)
                    if d1k > 0 and d8k > 0:
                        rd = d8k / d1k
                        if mdata.get("is_full_attn") and is_moe_model(label, mdata):
                            min_rd = 0.50
                        elif mdata.get("is_full_attn"):
                            min_rd = 0.60
                        else:
                            min_rd = 0.70
                        if rd < min_rd:
                            anomalies.append((
                                label,
                                "DECODE_CONTEXT_CLIFF",
                                f"{mname} 8K decode ({d8k:.1f}) < {min_rd:.2f} * 1K decode ({d1k:.1f})",
                            ))

        # Cross-mode checks
        if "gpu_mpp0" in modes and "ane_mpp0" in modes:
            b0 = best_by_target(modes["gpu_mpp0"])
            bane = best_by_target(modes["ane_mpp0"])
            for tgt in (256, 1024, 4096, 8192, 16384):
                v0 = b0.get(tgt, {}).get("prefill_tok_s", 0.0)
                vane = bane.get(tgt, {}).get("prefill_tok_s", 0.0)
                if v0 > 0 and vane > 0 and vane < 0.96 * v0:
                    anomalies.append((
                        label,
                        "ANE_BASELINE_SLOWER",
                        f"tgt={tgt}: ane_mpp0 ({vane:.1f}) < 0.96 * gpu_mpp0 ({v0:.1f})",
                    ))

        if "ane_mpp0" in modes and eff_auto and eff_auto in modes:
            bane = best_by_target(modes["ane_mpp0"])
            ba = best_by_target(modes[eff_auto])
            for tgt in (256, 1024, 4096, 8192, 16384, 32768, 65536):
                vane = bane.get(tgt, {}).get("prefill_tok_s", 0.0)
                va = ba.get(tgt, {}).get("prefill_tok_s", 0.0)
                if vane > 0 and va > 0 and va < 0.98 * vane:
                    anomalies.append((
                        label,
                        "NAX_REGRESSES_ANE",
                        f"tgt={tgt}: {eff_auto} ({va:.1f}) < 0.98 * ane_mpp0 ({vane:.1f})",
                    ))

        if expect_nax and "gpu_mpp0" in modes and "gpu_mpp1_nax" in modes:
            b0 = best_by_target(modes["gpu_mpp0"])
            b1 = best_by_target(modes["gpu_mpp1_nax"])
            min_gain = 1.35 if is_moe_model(label, mdata) else 1.50
            for tgt in (1024, 4096, 8192, 16384):
                v0 = b0.get(tgt, {}).get("prefill_tok_s", 0.0)
                v1 = b1.get(tgt, {}).get("prefill_tok_s", 0.0)
                if v0 > 0 and v1 / v0 < min_gain:
                    anomalies.append((
                        label,
                        "NAX_LOW_GAIN",
                        f"tgt={tgt}: gpu_mpp1_nax/gpu_mpp0 = {v1/v0:.2f}x (< {min_gain}x)",
                    ))

        gpu_ref = "gpu_mpp1_nax" if "gpu_mpp1_nax" in modes else ("gpu_mpp0" if "gpu_mpp0" in modes else None)
        if gpu_ref and eff_auto and eff_auto in modes:
            bg = best_by_target(modes[gpu_ref])
            ba = best_by_target(modes[eff_auto])
            for tgt in (256, 1024, 4096, 8192, 16384):
                vg = bg.get(tgt, {}).get("prefill_tok_s", 0.0)
                va = ba.get(tgt, {}).get("prefill_tok_s", 0.0)
                if vg > 0 and va < 0.96 * vg:
                    anomalies.append((
                        label,
                        "AUTO_SLOWER_THAN_GPU",
                        f"tgt={tgt}: {eff_auto} ({va:.1f}) < 0.96 * {gpu_ref} ({vg:.1f})",
                    ))

        # Baseline regression check (prefill + decode)
        if b_entry and "modes" in b_entry and eff_auto and eff_auto in modes:
            ba = best_by_target(modes[eff_auto])
            b_modes = b_entry["modes"]
            for tgt in (256, 1024, 4096, 8192, 16384, 32768, 65536):
                b_best = 0.0
                b_tok = 0
                for m in b_modes:
                    entry_m = best_by_target(b_modes[m]).get(tgt, {})
                    v = float(entry_m.get("prefill_tok_s") or 0.0)
                    if v > b_best:
                        b_best = v
                        b_tok = int(entry_m.get("delta_tokens") or entry_m.get("prompt_tokens") or 0)
                cur_entry = ba.get(tgt, {})
                va = float(cur_entry.get("prefill_tok_s") or 0.0)
                cur_tok = int(cur_entry.get("delta_tokens") or cur_entry.get("prompt_tokens") or 0)
                if cur_tok > 0 and b_tok > 0 and abs(cur_tok - b_tok) / b_tok > 0.10:
                    continue
                if b_best > 0 and va > 0 and va < 0.95 * b_best:
                    anomalies.append((
                        label,
                        "BASELINE_REGRESSION",
                        f"tgt={tgt}: {eff_auto} ({va:.1f}) < 0.95 * baseline_best ({b_best:.1f})",
                    ))
            b_dec = max(
                (float(b_modes[m].get("parity_tok_s") or 0.0) for m in b_modes),
                default=0.0,
            )
            c_dec = float(modes[eff_auto].get("parity_tok_s") or 0.0)
            if b_dec > 0 and c_dec > 0 and c_dec < 0.90 * b_dec:
                anomalies.append((
                    label,
                    "DECODE_REGRESSION",
                    f"{eff_auto} decode {c_dec:.1f} tok/s < 0.90 * baseline {b_dec:.1f} tok/s",
                ))
            b_dc = (b_modes.get(eff_auto) or {}).get("decode_curve")
            c_dc = modes[eff_auto].get("decode_curve")
            if isinstance(b_dc, dict) and isinstance(c_dc, dict):
                for ctx_k in ("1024", "8192", "32768", "65536"):
                    bd = float((b_dc.get(ctx_k) or {}).get("decode_tok_s") or 0.0)
                    cd = float((c_dc.get(ctx_k) or {}).get("decode_tok_s") or 0.0)
                    if bd > 0 and cd > 0 and cd < 0.90 * bd:
                        anomalies.append((
                            label,
                            "DECODE_REGRESSION",
                            f"{eff_auto} {ctx_k}t decode {cd:.1f} tok/s < 0.90 * baseline {bd:.1f} tok/s",
                        ))

    if evaluated_models == 0:
        anomalies.append(("*", "NO_MODELS_RUN", "0 models evaluated (empty summary or all SKIP)"))

    lines.append("")
    if not anomalies:
        lines.append("VERDICT: PASS (0 anomalies)")
    else:
        lines.append(f"VERDICT: NEEDS_OPTIMIZATION ({len(anomalies)} anomalies)")
        for model, code, detail in anomalies:
            lines.append(f"  - [{code}] {model}: {detail}")
    return lines, anomalies


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("summary", help="Path to current summary.json")
    ap.add_argument("--baseline", help="Optional baseline summary.json for delta comparison")
    ap.add_argument("--expect-nax", action="store_true", default=None, help="Require NAX checks (auto-detected from summary hardware_class when omitted)")
    ap.add_argument("--no-expect-nax", dest="expect_nax", action="store_false", help="Explicitly disable NAX-specific checks")
    ap.add_argument(
        "--allow-tie-diff",
        action="store_true",
        help="Downgrade non-exact greedy outputs to warnings ONLY when quantitative similarity >= --min-tie-similarity and length ratio >= 0.90",
    )
    ap.add_argument("--min-tie-similarity", type=float, default=0.90, help="Minimum SequenceMatcher similarity for --allow-tie-diff (default: 0.90)")
    args = ap.parse_args()

    cur = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    base = json.loads(Path(args.baseline).read_text(encoding="utf-8")) if args.baseline else None
    lines, anomalies = evaluate_summary(
        cur,
        base=base,
        expect_nax=args.expect_nax,
        allow_tie_diff=args.allow_tie_diff,
        min_tie_similarity=args.min_tie_similarity,
    )
    print("\n".join(lines))
    return 0 if not anomalies else 2


if __name__ == "__main__":
    sys.exit(main())
