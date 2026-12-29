#!/usr/bin/env python3
# Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
# SPDX-License-Identifier: Apache-2.0
"""Generate light/dark README SVG benchmark charts directly from archived JSON artifacts."""

from __future__ import annotations

import argparse
import html
import json
import xml.etree.ElementTree as ET
from pathlib import Path

FONT = "ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"

THEMES = {
    "light": {
        "bg": "#ffffff",
        "card": "#f6f8fa",
        "border": "#d0d7de",
        "text": "#1f2328",
        "muted": "#59636e",
        "grid": "#e6ebf1",
        "bar_primary": "#f59e0b",      # Zig amber
        "bar_primary_hi": "#d97706",
        "bar_secondary": "#2563eb",    # ANE blue
        "bar_base": "#94a3b8",         # Baseline slate
        "badge_bg": "#ecfdf5",
        "badge_fg": "#047857",
    },
    "dark": {
        "bg": "#0d1117",
        "card": "#161b22",
        "border": "#30363d",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "grid": "#21262d",
        "bar_primary": "#f7a41d",      # Zig amber
        "bar_primary_hi": "#fbbf24",
        "bar_secondary": "#38bdf8",    # ANE sky
        "bar_base": "#484f58",         # Baseline slate
        "badge_bg": "#0d2818",
        "badge_fg": "#3fb950",
    },
}


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def _best_target(mode_data: dict, tgt: int) -> float:
    for row in mode_data.get("prefill", []):
        if row.get("target") == tgt:
            return float((row.get("best") or {}).get("prefill_tok_s") or 0.0)
    return 0.0


def render_h2h_svg(h2h: dict, theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 880, 344
    order = [
        ("Qwen4-35B-A3B-4bit", "Qwen4-35B-A3B"),
        ("Inkling-2-Mini-4bit", "Inkling-2-Mini"),
        ("Qwen3.8-27B-4bit", "Qwen3.8-27B"),
        ("Muse-Glimmer-1.5-30B-4bit", "Muse-Glimmer-30B"),
    ]
    models = h2h["models"]
    panels = [
        ("Sampled Decode (code T=1, tok/s)", "code_t1_tps", 210.0),
        ("Concurrent Batch-2 (agg tok/s)", "batch2_agg_tps", 250.0),
    ]

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',
        f'  <rect width="{w}" height="{h}" rx="12" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>',
        f'  <text x="24" y="34" font-family="{FONT}" font-size="16" font-weight="700" fill="{t["text"]}">Flagship Speculative Decode &amp; Concurrent Batching — dmlx vs Splash 1.9.1</text>',
        f'  <text x="24" y="54" font-family="{FONT}" font-size="12" fill="{t["muted"]}">Apple M4 Pro (48 GB · 273 GB/s) · Single 7.9 MB Zero-MLX binary · --speculative-mtp 7 · 24/24 scenes won</text>',
        # Legend top-right
        f'  <rect x="688" y="22" width="12" height="12" rx="3" fill="{t["bar_primary"]}"/>',
        f'  <text x="706" y="32" font-family="{FONT}" font-size="12" font-weight="600" fill="{t["text"]}">dmlx</text>',
        f'  <rect x="756" y="22" width="12" height="12" rx="3" fill="{t["bar_base"]}"/>',
        f'  <text x="774" y="32" font-family="{FONT}" font-size="12" fill="{t["muted"]}">Splash 1.9.1</text>',
    ]

    panel_w = 408
    panel_x0 = [24, 448]
    panel_y = 72
    panel_h = 236

    for pi, (ptitle, field, vmax) in enumerate(panels):
        px = panel_x0[pi]
        parts.append(f'  <rect x="{px}" y="{panel_y}" width="{panel_w}" height="{panel_h}" rx="10" fill="{t["card"]}" stroke="{t["border"]}" stroke-width="1"/>')
        parts.append(f'  <text x="{px + 16}" y="{panel_y + 24}" font-family="{FONT}" font-size="13" font-weight="600" fill="{t["text"]}">{_esc(ptitle)}</text>')

        bar_x = px + 140
        bar_max_w = 166
        # Subtle vertical grid
        for frac in (0.25, 0.5, 0.75, 1.0):
            gx = bar_x + int(bar_max_w * frac)
            parts.append(f'  <line x1="{gx}" y1="{panel_y + 38}" x2="{gx}" y2="{panel_y + panel_h - 14}" stroke="{t["grid"]}" stroke-width="1"/>')

        for idx, (mkey, short_name) in enumerate(order):
            row_y = panel_y + 46 + idx * 45
            dv = float(models[mkey]["dmlx"][field])
            sv = float(models[mkey]["splash_1_9_1"][field])
            delta_pct = (dv - sv) / sv * 100.0 if sv > 0 else 0.0
            dw = max(4, int(bar_max_w * min(dv, vmax) / vmax))
            sw = max(4, int(bar_max_w * min(sv, vmax) / vmax))

            parts.append(f'  <text x="{px + 16}" y="{row_y + 15}" font-family="{FONT}" font-size="12" font-weight="600" fill="{t["text"]}">{_esc(short_name)}</text>')
            # dmlx bar
            parts.append(f'  <rect x="{bar_x}" y="{row_y}" width="{dw}" height="14" rx="4" fill="{t["bar_primary"]}"/>')
            parts.append(f'  <text x="{bar_x + dw + 6}" y="{row_y + 11}" font-family="{MONO}" font-size="11" font-weight="700" fill="{t["text"]}">{dv:.1f}</text>')
            # delta pill right-aligned
            parts.append(f'  <rect x="{px + panel_w - 58}" y="{row_y}" width="46" height="16" rx="4" fill="{t["badge_bg"]}"/>')
            parts.append(f'  <text x="{px + panel_w - 35}" y="{row_y + 12}" text-anchor="middle" font-family="{MONO}" font-size="10" font-weight="700" fill="{t["badge_fg"]}">+{delta_pct:.1f}%</text>')
            # splash bar
            parts.append(f'  <rect x="{bar_x}" y="{row_y + 18}" width="{sw}" height="11" rx="3" fill="{t["bar_base"]}" opacity="0.85"/>')
            parts.append(f'  <text x="{bar_x + sw + 6}" y="{row_y + 27}" font-family="{MONO}" font-size="10.5" fill="{t["muted"]}">{sv:.1f}</text>')

    parts.append(f'  <text x="24" y="{h - 14}" font-family="{FONT}" font-size="11" fill="{t["muted"]}">Source: benchmarks/results/h2h_v0.0.16_vs_splash191.json · Higher is better (tok/s)</text>')
    parts.append("</svg>\n")
    return "\n".join(parts)


def render_nax_prefill_svg(m6: dict, theme_name: str) -> str:
    t = THEMES[theme_name]
    w, h = 880, 354
    models = m6["models"]
    order = [
        ("qwen4_35b_a3b", "Qwen4-35B-A3B", "MoE · pure GPU NAX"),
        ("qwen38_27b", "Qwen3.8-27B", "Dense · ANE + NAX"),
        ("muse_30b", "Muse-Glimmer-30B", "Dense · ANE + NAX"),
        ("gemma4_31b", "Gemma-4-31B-IT", "Dense · ANE + NAX"),
    ]

    # Normalize each model row against its own max OR show two clean panels:
    # Left panel: Dense 30B-class 8K Cold Prefill (shared 0..420 scale);
    # Right panel: Qwen4 MoE 8K/32K + 32K Decode Retention across all 4 models.
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img">',
        f'  <rect width="{w}" height="{h}" rx="12" fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1"/>',
        f'  <text x="24" y="34" font-family="{FONT}" font-size="16" font-weight="700" fill="{t["text"]}">Apple M6 NAX + ANE Prefill &amp; 32K Scaling</text>',
        f'  <text x="24" y="54" font-family="{FONT}" font-size="12" fill="{t["muted"]}">Apple M6 (32 GB · 12-core NAX) · L1/L2 prefix cache disabled · 4-way ANE-first / NAX-overlay verified</text>',
        # Legend (right-aligned with ample gap from title)
        f'  <rect x="492" y="22" width="11" height="11" rx="3" fill="{t["bar_base"]}"/>',
        f'  <text x="508" y="32" font-family="{FONT}" font-size="11.5" fill="{t["muted"]}">Metal 3.2 GPU</text>',
        f'  <rect x="606" y="22" width="11" height="11" rx="3" fill="{t["bar_secondary"]}"/>',
        f'  <text x="622" y="32" font-family="{FONT}" font-size="11.5" fill="{t["muted"]}">ANE Baseline</text>',
        f'  <rect x="718" y="22" width="11" height="11" rx="3" fill="{t["bar_primary"]}"/>',
        f'  <text x="734" y="32" font-family="{FONT}" font-size="11.5" font-weight="600" fill="{t["text"]}">ANE + NAX (Auto)</text>',
    ]

    # Left panel: 3 Dense models 8K Prefill (3-bar ladder: gpu_mpp0 -> ane_mpp0 -> auto_default)
    lx, py, lw, ph = 24, 72, 434, 246
    parts.append(f'  <rect x="{lx}" y="{py}" width="{lw}" height="{ph}" rx="10" fill="{t["card"]}" stroke="{t["border"]}" stroke-width="1"/>')
    parts.append(f'  <text x="{lx + 16}" y="{py + 24}" font-family="{FONT}" font-size="13" font-weight="600" fill="{t["text"]}">27B–31B Dense Models · 8K Cold Prefill (tok/s)</text>')
    bar_x = lx + 138
    bar_max_w = 216
    vmax_dense = 420.0
    for frac in (0.25, 0.5, 0.75, 1.0):
        gx = bar_x + int(bar_max_w * frac)
        parts.append(f'  <line x1="{gx}" y1="{py + 38}" x2="{gx}" y2="{py + ph - 14}" stroke="{t["grid"]}" stroke-width="1"/>')

    dense_rows = [r for r in order if r[0] != "qwen4_35b_a3b"]
    for idx, (mkey, short_name, _) in enumerate(dense_rows):
        row_y = py + 48 + idx * 62
        md = models[mkey]["modes"]
        v_gpu0 = _best_target(md["gpu_mpp0"], 8192)
        v_ane0 = _best_target(md["ane_mpp0"], 8192) if "ane_mpp0" in md else 0.0
        v_auto = _best_target(md["auto_default"], 8192)
        gain_x = v_auto / v_gpu0 if v_gpu0 > 0 else 0.0

        parts.append(f'  <text x="{lx + 16}" y="{row_y + 18}" font-family="{FONT}" font-size="12" font-weight="600" fill="{t["text"]}">{_esc(short_name)}</text>')
        parts.append(f'  <text x="{lx + 16}" y="{row_y + 34}" font-family="{MONO}" font-size="10.5" fill="{t["badge_fg"]}">{gain_x:.2f}x vs M3.2</text>')

        for bi, (val, color, bh, bold) in enumerate([
            (v_auto, t["bar_primary"], 14, True),
            (v_ane0, t["bar_secondary"], 11, False),
            (v_gpu0, t["bar_base"], 10, False),
        ]):
            if val <= 0:
                continue
            by = row_y + (0 if bi == 0 else (18 if bi == 1 else 33))
            bw = max(4, int(bar_max_w * min(val, vmax_dense) / vmax_dense))
            parts.append(f'  <rect x="{bar_x}" y="{by}" width="{bw}" height="{bh}" rx="3" fill="{color}"/>')
            fw = ' font-weight="700"' if bold else ""
            fc = t["text"] if bold else t["muted"]
            parts.append(f'  <text x="{bar_x + bw + 6}" y="{by + bh - 2}" font-family="{MONO}" font-size="10.5"{fw} fill="{fc}">{val:.1f}</text>')

    # Right panel: Qwen4-35B-A3B MoE (1K / 8K / 32K) + 32K Decode Retention across all 4 models
    rx, rw = 474, 382
    parts.append(f'  <rect x="{rx}" y="{py}" width="{rw}" height="126" rx="10" fill="{t["card"]}" stroke="{t["border"]}" stroke-width="1"/>')
    parts.append(f'  <text x="{rx + 16}" y="{py + 24}" font-family="{FONT}" font-size="13" font-weight="600" fill="{t["text"]}">Qwen4-35B-A3B MoE · Cold Prefill (tok/s)</text>')
    q4m = models["qwen4_35b_a3b"]["modes"]
    q4_items = [
        ("1K Auto (NAX)", _best_target(q4m["auto_default"], 1024), t["bar_primary"], "1.0", True),
        ("8K Auto (NAX)", _best_target(q4m["auto_default"], 8192), t["bar_primary"], "0.88", True),
        ("32K Auto (NAX)", _best_target(q4m["auto_default"], 32768), t["bar_primary"], "0.68", True),
        ("8K Metal 3.2", _best_target(q4m["gpu_mpp0"], 8192), t["bar_base"], "0.9", False),
    ]
    q4_bx = rx + 114
    q4_max_w = 192
    q4_vmax = 1400.0
    for idx, (lbl, val, col, op, bold) in enumerate(q4_items):
        ry = py + 38 + idx * 20
        bw = max(4, int(q4_max_w * min(val, q4_vmax) / q4_vmax))
        parts.append(f'  <text x="{rx + 16}" y="{ry + 11}" font-family="{FONT}" font-size="11" fill="{t["text"] if bold else t["muted"]}">{_esc(lbl)}</text>')
        parts.append(f'  <rect x="{q4_bx}" y="{ry}" width="{bw}" height="13" rx="3" fill="{col}" opacity="{op}"/>')
        fw = ' font-weight="700"' if bold else ""
        parts.append(f'  <text x="{q4_bx + bw + 6}" y="{ry + 11}" font-family="{MONO}" font-size="10.5"{fw} fill="{t["text"] if bold else t["muted"]}">{val:.1f}</text>')

    # Bottom-right card: 32K Decode Retention + 4K Prefix Cache Speedup (tabular right-aligned)
    by2 = py + 138
    parts.append(f'  <rect x="{rx}" y="{by2}" width="{rw}" height="108" rx="10" fill="{t["card"]}" stroke="{t["border"]}" stroke-width="1"/>')
    parts.append(f'  <text x="{rx + 16}" y="{by2 + 22}" font-family="{FONT}" font-size="12.5" font-weight="600" fill="{t["text"]}">32K Prefill · Decode Retention · 4K Prefix Cache</text>')
    for idx, (mkey, short_name, _) in enumerate(order):
        ry = by2 + 42 + idx * 17
        ad = models[mkey]["modes"]["auto_default"]
        dc = ad.get("decode_curve") or {}
        d1 = float((dc.get("1024") or {}).get("decode_tok_s") or 0.0)
        d32 = float((dc.get("32768") or {}).get("decode_tok_s") or 0.0)
        ret = (d32 / d1 * 100.0) if (d1 > 0 and d32 > 0) else 0.0
        p32 = _best_target(ad, 32768)
        pc = ad.get("prefix_4k") or {}
        spx = float(pc.get("speedup_x") or 0.0)
        parts.append(f'  <text x="{rx + 16}" y="{ry}" font-family="{FONT}" font-size="11" font-weight="600" fill="{t["text"]}">{_esc(short_name)}</text>')
        parts.append(f'  <text x="{rx + 236}" y="{ry}" text-anchor="end" font-family="{MONO}" font-size="10.5" fill="{t["muted"]}">{p32:.0f} t/s</text>')
        parts.append(f'  <text x="{rx + 300}" y="{ry}" text-anchor="end" font-family="{MONO}" font-size="10.5" font-weight="600" fill="{t["badge_fg"]}">{ret:.0f}% dec</text>')
        parts.append(f'  <text x="{rx + 366}" y="{ry}" text-anchor="end" font-family="{MONO}" font-size="10.5" fill="{t["text"]}">{spx:.1f}x PC</text>')

    parts.append(f'  <text x="24" y="{h - 14}" font-family="{FONT}" font-size="11" fill="{t["muted"]}">Source: benchmarks/results/m6_nax_ab_20261229.json · All 4 models EXACT greedy parity &amp; 0 triage anomalies</text>')
    parts.append("</svg>\n")
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate README light/dark SVG benchmark charts.")
    ap.add_argument("--h2h", type=Path, default=Path("benchmarks/results/h2h_v0.0.16_vs_splash191.json"))
    ap.add_argument("--m6", type=Path, default=Path("benchmarks/results/m6_nax_ab_20261229.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("docs/assets"))
    args = ap.parse_args()

    h2h = json.loads(args.h2h.read_text(encoding="utf-8"))
    m6 = json.loads(args.m6.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for theme in ("light", "dark"):
        h2h_svg = render_h2h_svg(h2h, theme)
        nax_svg = render_nax_prefill_svg(m6, theme)
        ET.fromstring(h2h_svg)
        ET.fromstring(nax_svg)
        (args.out_dir / f"bench_h2h_{theme}.svg").write_text(h2h_svg, encoding="utf-8")
        (args.out_dir / f"bench_nax_prefill_{theme}.svg").write_text(nax_svg, encoding="utf-8")
    print(f"Generated 4 SVG charts in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
