#!/usr/bin/env python3
"""Self-tests for scripts/triage_benchmark.py and scripts/nax_ab_bench.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import nax_ab_bench as nab  # noqa: E402
import triage_benchmark as tb  # noqa: E402


def _make_summary(
    *,
    label: str = "gemma4_31b",
    is_moe: bool | None = False,
    num_experts: int | None = 1,
    parity_exact: bool | None = True,
    parity_similarity: float | None = 1.0,
    parity_diff: list[str] | None = None,
    c0: int = 96,
    c1: int = 96,
    nax_gain: float = 2.5,
    cached_tokens: int = 0,
    non_best_trial_cached: int = 0,
    prefix_disable_check: dict | None = ...,
    prefix_4k: dict | None = None,
) -> dict:
    if prefix_disable_check is ...:
        prefix_disable_check = {
            "passed": True,
            "first_s": 2.0,
            "second_s": 2.01,
            "second_cached_tokens": 0,
            "pair_kv_reused_tokens": 0,
            "pair_l2_hit_lines": 0,
            "total_l2_hit_lines": 0,
        }
    if prefix_4k is None:
        prefix_4k = {
            "cold_s": 10.0,
            "warm_s": 0.4,
            "speedup_x": 25.0,
            "warm_cached_tokens": 3900,
            "warm_kv_reused_tokens": 3900,
        }
    model_entry: dict = {
        "status": "PASS",
        "parity_exact_match": parity_exact,
        "parity_similarity": parity_similarity,
        "parity_diff_preview": [] if parity_diff is None else parity_diff,
        "modes": {
            "gpu_mpp0": {
                "parity_completion_tokens": c0,
                "prefill": [
                    {"target": 256, "best": {"prefill_tok_s": 80.0, "cached_tokens": 0}},
                    {"target": 1024, "best": {"prefill_tok_s": 100.0, "cached_tokens": 0}},
                    {"target": 4096, "best": {"prefill_tok_s": 95.0, "cached_tokens": 0}},
                ],
            },
            "gpu_mpp1_nax": {
                "parity_completion_tokens": c1,
                "prefill": [
                    {
                        "target": 256,
                        "trials": [
                            {"prefill_tok_s": 70.0 * nax_gain, "cached_tokens": non_best_trial_cached},
                            {"prefill_tok_s": 80.0 * nax_gain, "cached_tokens": cached_tokens},
                        ],
                        "best": {"prefill_tok_s": 80.0 * nax_gain, "cached_tokens": cached_tokens},
                    },
                    {"target": 1024, "best": {"prefill_tok_s": 100.0 * nax_gain, "cached_tokens": 0}},
                    {"target": 4096, "best": {"prefill_tok_s": 95.0 * nax_gain, "cached_tokens": 0}},
                ],
            },
            "auto_default": {
                "parity_completion_tokens": c1,
                "prefill": [
                    {"target": 256, "best": {"prefill_tok_s": 80.0 * nax_gain, "cached_tokens": 0}},
                    {"target": 1024, "best": {"prefill_tok_s": 100.0 * nax_gain, "cached_tokens": 0}},
                    {"target": 4096, "best": {"prefill_tok_s": 95.0 * nax_gain, "cached_tokens": 0}},
                ],
                "prefix_4k": prefix_4k,
                "key_log_lines": ["prefill_gemm: metal4_mpp=true nax=true"],
            },
        },
    }
    if prefix_disable_check is not None:
        model_entry["prefix_disable_check"] = prefix_disable_check
    if is_moe is not None:
        model_entry["is_moe"] = is_moe
    if num_experts is not None:
        model_entry["num_experts"] = num_experts
    return {"host": "test-m6", "timestamp": "2026-12-28", "models": {label: model_entry}}


class TriageBenchmarkTests(unittest.TestCase):
    def test_exact_passes(self) -> None:
        _, anomalies = tb.evaluate_summary(_make_summary(), expect_nax=True)
        self.assertEqual(anomalies, [])

    def test_unrelated_same_length_text_rejected_even_with_allow_tie_diff(self) -> None:
        doc = _make_summary(
            parity_exact=False,
            parity_similarity=0.18,
            parity_diff=["-def merge_intervals(a):", "+The weather in Tokyo is sunny."],
            c0=96,
            c1=95,
        )
        _, a_strict = tb.evaluate_summary(doc, expect_nax=True, allow_tie_diff=False)
        _, a_tie = tb.evaluate_summary(doc, expect_nax=True, allow_tie_diff=True)
        self.assertTrue(any(code == "PARITY_MISMATCH" for _, code, _ in a_strict))
        self.assertTrue(any(code == "PARITY_MISMATCH" for _, code, _ in a_tie))

    def test_empty_diff_preview_rejected(self) -> None:
        doc = _make_summary(parity_exact=False, parity_similarity=0.99, parity_diff=[])
        _, anomalies = tb.evaluate_summary(doc, expect_nax=True, allow_tie_diff=True)
        self.assertTrue(any(code == "PARITY_MISMATCH" for _, code, _ in anomalies))

    def test_zero_or_truncated_completion_rejected(self) -> None:
        for c1 in (0, 20):
            doc = _make_summary(
                parity_exact=False,
                parity_similarity=0.95,
                parity_diff=["-a", "+b"],
                c0=96,
                c1=c1,
            )
            _, anomalies = tb.evaluate_summary(doc, expect_nax=True, allow_tie_diff=True)
            self.assertTrue(any(code == "PARITY_MISMATCH" for _, code, _ in anomalies))

    def test_verified_high_similarity_tie_requires_explicit_opt_in(self) -> None:
        doc = _make_summary(
            parity_exact=False,
            parity_similarity=0.96,
            parity_diff=["-    return merged", "+    return result"],
            c0=96,
            c1=96,
        )
        _, a_default = tb.evaluate_summary(doc, expect_nax=True, allow_tie_diff=False)
        _, a_opt_in = tb.evaluate_summary(doc, expect_nax=True, allow_tie_diff=True)
        self.assertTrue(any(code == "PARITY_MISMATCH" for _, code, _ in a_default))
        self.assertEqual(a_opt_in, [])

    def test_moe_detected_from_metadata_not_label(self) -> None:
        doc = _make_summary(label="gemma4_26b", is_moe=True, num_experts=128, nax_gain=1.42)
        _, anomalies = tb.evaluate_summary(doc, expect_nax=True)
        self.assertEqual(anomalies, [])

    def test_cold_prefill_cached_tokens_rejected(self) -> None:
        doc = _make_summary(cached_tokens=135)
        _, anomalies = tb.evaluate_summary(doc, expect_nax=True)
        self.assertTrue(any(code == "COLD_PREFILL_CONTAMINATED" for _, code, _ in anomalies))

    def test_cold_prefill_non_best_trial_contamination_rejected(self) -> None:
        doc = _make_summary(cached_tokens=0, non_best_trial_cached=256)
        _, anomalies = tb.evaluate_summary(doc, expect_nax=True)
        self.assertTrue(any(code == "COLD_PREFILL_CONTAMINATED" for _, code, _ in anomalies))

    def test_skip_is_not_run_failed_and_fail_includes_error(self) -> None:
        doc = _make_summary()
        doc["models"]["missing_model"] = {"status": "SKIP", "reason": "missing /tmp/none"}
        doc["models"]["broken_model"] = {"status": "FAIL", "error": "RuntimeError: port busy"}
        lines, anomalies = tb.evaluate_summary(doc, expect_nax=True)
        self.assertTrue(any("missing_model | SKIP" in ln for ln in lines))
        self.assertFalse(any(m == "missing_model" for m, _, _ in anomalies))
        fail_anoms = [d for m, c, d in anomalies if m == "broken_model" and c == "RUN_FAILED"]
        self.assertEqual(len(fail_anoms), 1)
        self.assertIn("port busy", fail_anoms[0])

    def test_missing_prefix_disable_check_flags_unverified(self) -> None:
        doc = _make_summary(prefix_disable_check=None)
        _, anomalies = tb.evaluate_summary(doc, expect_nax=True)
        self.assertTrue(any(code == "PREFIX_DISABLE_UNVERIFIED" for _, code, _ in anomalies))

    def test_counter_leak_flags_prefix_disable_even_if_passed_true(self) -> None:
        doc = _make_summary(
            prefix_disable_check={
                "passed": True,
                "pair_kv_reused_tokens": 1480,
                "pair_l2_hit_lines": 0,
                "total_l2_hit_lines": 0,
            }
        )
        _, anomalies = tb.evaluate_summary(doc, expect_nax=True)
        self.assertTrue(any(code == "PREFIX_DISABLE_LEAK" for _, code, _ in anomalies))

    def test_prefix_4k_usage_missing_detected(self) -> None:
        doc = _make_summary(
            prefix_4k={
                "cold_s": 10.0,
                "warm_s": 0.4,
                "speedup_x": 25.0,
                "warm_cached_tokens": 0,
                "warm_kv_reused_tokens": 3900,
            }
        )
        _, anomalies = tb.evaluate_summary(doc, expect_nax=True)
        self.assertTrue(any(code == "PREFIX_USAGE_MISSING" for _, code, _ in anomalies))

    def test_read_kv_prefix_stats_ignores_openai_token_cache(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "srv.log"
            log.write_text(
                "\n".join([
                    "info: [openai] token prefix cache hit: reused 500/600 tokens",
                    "info: [qwen4_native] prefix cache hit: reused 1024/1100 tokens (delta=76)",
                    "info: [qwen38_native] prefix cache exact hit: reused 256/256 tokens",
                    "info: [qwen4_native] L2 NVMe prefix cache hit: reused 2048/2100 tokens (delta=52)",
                ]),
                encoding="utf-8",
            )
            kv_reused, l2_hits = nab.read_kv_prefix_stats(log)
            self.assertEqual(kv_reused, 1024 + 256 + 2048)
            self.assertEqual(l2_hits, 1)

    def test_nax_ab_main_isolates_model_exceptions_and_writes_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)

            def fake_run(_bin, label, _path, _out, _port, _targets, non_nax=False, profile="full"):
                if label == "qwen38_27b":
                    raise RuntimeError("boom on qwen38")
                return {"status": "SKIP", "reason": "missing", "prefix_disable_check": None}

            with (
                mock.patch.object(nab, "run_ab_for_model", side_effect=fake_run),
                mock.patch.object(sys, "argv", ["nax_ab_bench.py", "--out-dir", str(out_dir), "--models", "qwen38_27b,qwen4_35b_a3b"]),
            ):
                rc = nab.main()
            self.assertEqual(rc, 1)
            saved = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["models"]["qwen38_27b"]["status"], "FAIL")
            self.assertIn("boom on qwen38", saved["models"]["qwen38_27b"]["error"])
            self.assertEqual(saved["models"]["qwen4_35b_a3b"]["status"], "SKIP")

    def test_all_skip_and_auto_parity_mismatch_rejected(self) -> None:
        all_skip = {"host": "t", "timestamp": "now", "models": {"m": {"status": "SKIP", "reason": "missing"}}}
        _, a_skip = tb.evaluate_summary(all_skip)
        self.assertTrue(any(code == "NO_MODELS_RUN" for _, code, _ in a_skip))

        doc = _make_summary()
        doc["models"]["gemma4_31b"]["parity_auto_exact_match"] = False
        doc["models"]["gemma4_31b"]["parity_auto_similarity"] = 0.62
        _, a_auto = tb.evaluate_summary(doc, expect_nax=True)
        self.assertTrue(any(code == "AUTO_PARITY_MISMATCH" for _, code, _ in a_auto))

    def test_8k_prefill_and_decode_cliffs_detected(self) -> None:
        doc = _make_summary(label="qwen38_27b", nax_gain=2.5)
        doc["models"]["qwen38_27b"]["modes"]["auto_default"]["prefill"].append(
            {"target": 8192, "best": {"prefill_tok_s": 140.0, "cached_tokens": 0}}
        )
        doc["models"]["qwen38_27b"]["modes"]["auto_default"]["decode_curve"] = {
            "1024": {"decode_tok_s": 18.0},
            "8192": {"decode_tok_s": 10.0},
        }
        _, anomalies = tb.evaluate_summary(doc, expect_nax=True)
        codes = {c for _, c, _ in anomalies}
        self.assertIn("LONG_CONTEXT_CLIFF", codes)
        self.assertIn("DECODE_CONTEXT_CLIFF", codes)

        # Smooth physical decay passes cleanly.
        doc["models"]["qwen38_27b"]["modes"]["auto_default"]["prefill"][-1]["best"]["prefill_tok_s"] = 215.0
        doc["models"]["qwen38_27b"]["modes"]["auto_default"]["decode_curve"]["8192"]["decode_tok_s"] = 16.5
        _, ok_anoms = tb.evaluate_summary(doc, expect_nax=True)
        self.assertEqual(ok_anoms, [])

    def test_non_nax_mode_checks_auto_against_gpu_mpp0(self) -> None:
        doc = _make_summary(label="qwen38_27b", nax_gain=1.0)
        del doc["models"]["qwen38_27b"]["modes"]["gpu_mpp1_nax"]
        doc["models"]["qwen38_27b"]["modes"]["auto_default"]["prefill"] = [
            {"target": 256, "best": {"prefill_tok_s": 120.0, "cached_tokens": 0}},
            {"target": 1024, "best": {"prefill_tok_s": 300.0, "cached_tokens": 0}},
            {"target": 4096, "best": {"prefill_tok_s": 295.0, "cached_tokens": 0}},
        ]
        _, ok_anoms = tb.evaluate_summary(doc, expect_nax=False)
        self.assertEqual(ok_anoms, [])

        # If auto_default regresses below 0.96 * gpu_mpp0 on a non-NAX Mac, triage flags it.
        doc["models"]["qwen38_27b"]["modes"]["auto_default"]["prefill"][1]["best"]["prefill_tok_s"] = 80.0
        _, bad_anoms = tb.evaluate_summary(doc, expect_nax=False)
        self.assertTrue(any(c == "AUTO_SLOWER_THAN_GPU" for _, c, _ in bad_anoms))

    def test_auto_hardware_class_detection_in_triage_and_bench(self) -> None:
        fake_m4 = mock.Mock(stdout="  PASS  chip: Apple M4 Pro\n  PASS  Metal 4 MPP prefill GEMM: enabled (Metal 4 without NAX, 20 GPU cores)\n", stderr="")
        fake_m6 = mock.Mock(stdout="  PASS  chip: Apple M6\n  PASS  Metal 4 MPP prefill GEMM: enabled (Apple NAX active, 12 GPU cores)\n", stderr="")
        with mock.patch.object(nab.subprocess, "run", return_value=fake_m4):
            hw4 = nab.detect_hardware_profile("./dmlx")
        self.assertEqual(hw4["hardware_class"], "non_nax")
        self.assertFalse(hw4["has_nax"])
        self.assertEqual(hw4["chip"], "Apple M4 Pro")
        with mock.patch.object(nab.subprocess, "run", return_value=fake_m6):
            hw6 = nab.detect_hardware_profile("./dmlx")
        self.assertEqual(hw6["hardware_class"], "nax")
        self.assertTrue(hw6["has_nax"])

        # triage auto-enables NAX checks when summary declares hardware_class == "nax".
        doc = _make_summary(label="qwen38_27b", nax_gain=1.05)
        doc["hardware_class"] = "nax"
        _, nax_anoms = tb.evaluate_summary(doc)
        self.assertTrue(any(c == "NAX_LOW_GAIN" for _, c, _ in nax_anoms))
        doc["hardware_class"] = "non_nax"
        _, non_nax_anoms = tb.evaluate_summary(doc)
        self.assertFalse(any(c == "NAX_LOW_GAIN" for _, c, _ in non_nax_anoms))

    def test_baseline_regression_skips_prompt_length_shift_and_checks_decode_curve(self) -> None:
        base = _make_summary(label="qwen38_27b")
        base["models"]["qwen38_27b"]["modes"]["auto_default"]["prefill"][0]["best"]["delta_tokens"] = 320
        base["models"]["qwen38_27b"]["modes"]["auto_default"]["prefill"][0]["best"]["prefill_tok_s"] = 278.0
        base["models"]["qwen38_27b"]["modes"]["auto_default"]["decode_curve"] = {
            "1024": {"decode_tok_s": 10.0},
            "8192": {"decode_tok_s": 9.5},
        }
        cur = _make_summary(label="qwen38_27b")
        cur["models"]["qwen38_27b"]["modes"]["auto_default"]["prefill"][0]["best"]["delta_tokens"] = 260
        cur["models"]["qwen38_27b"]["modes"]["auto_default"]["prefill"][0]["best"]["prefill_tok_s"] = 230.0
        cur["models"]["qwen38_27b"]["modes"]["auto_default"]["decode_curve"] = {
            "1024": {"decode_tok_s": 10.0},
            "8192": {"decode_tok_s": 9.2},
        }
        # 260 vs 320 (-18.8% token count shift) should not trigger false BASELINE_REGRESSION.
        _, anoms = tb.evaluate_summary(cur, base=base)
        self.assertEqual(anoms, [])
        # Matching token counts with real slowdown must still trigger BASELINE_REGRESSION.
        cur["models"]["qwen38_27b"]["modes"]["auto_default"]["prefill"][0]["best"]["delta_tokens"] = 320
        _, anoms_reg = tb.evaluate_summary(cur, base=base)
        self.assertTrue(any(c == "BASELINE_REGRESSION" for _, c, _ in anoms_reg))
        # 8K decode regression (>10% drop) must trigger DECODE_REGRESSION.
        cur["models"]["qwen38_27b"]["modes"]["auto_default"]["prefill"][0]["best"]["delta_tokens"] = 260
        cur["models"]["qwen38_27b"]["modes"]["auto_default"]["decode_curve"]["8192"]["decode_tok_s"] = 8.0
        _, anoms_dec = tb.evaluate_summary(cur, base=base)
        self.assertTrue(any(c == "DECODE_REGRESSION" and "8192t" in d for _, c, d in anoms_dec))

    def test_fast_profile_and_32k_64k_targets(self) -> None:
        all_targets = [256, 1024, 4096, 8192, 32768, 65536]
        self.assertEqual(nab.mode_prefill_targets("gpu_mpp0", all_targets, "fast"), [1024])
        self.assertEqual(nab.mode_prefill_targets("ane_mpp0", all_targets, "fast"), [256, 1024, 4096, 8192])
        self.assertEqual(nab.mode_prefill_targets("gpu_mpp1_nax", all_targets, "fast"), [256, 1024, 4096, 8192])
        self.assertEqual(nab.mode_prefill_targets("auto_default", all_targets, "fast"), all_targets)
        self.assertEqual(nab.mode_prefill_targets("gpu_mpp0", all_targets, "full"), [256, 1024, 4096, 8192])
        self.assertEqual(nab.mode_prefill_targets("ane_mpp0", all_targets, "full"), [256, 1024, 4096, 8192])
        self.assertEqual(nab.mode_prefill_targets("auto_default", all_targets, "full"), all_targets)

        doc = _make_summary(label="gemma4_31b")
        doc["profile"] = "fast"
        doc["models"]["gemma4_31b"]["modes"]["gpu_mpp0"]["prefill"] = [
            {"target": 1024, "best": {"prefill_tok_s": 100.0, "cached_tokens": 0}},
        ]
        doc["models"]["gemma4_31b"]["modes"]["auto_default"]["prefill"].extend([
            {"target": 8192, "best": {"prefill_tok_s": 220.0, "cached_tokens": 0}},
            {"target": 32768, "best": {"prefill_tok_s": 140.0, "cached_tokens": 0}},
            {"target": 65536, "best": {"prefill_tok_s": 95.0, "cached_tokens": 0}},
        ])
        doc["models"]["gemma4_31b"]["modes"]["auto_default"]["decode_curve"] = {
            "1024": {"decode_tok_s": 10.0},
            "8192": {"decode_tok_s": 9.8},
            "32768": {"decode_tok_s": 9.2},
            "65536": {"decode_tok_s": 8.6},
        }
        lines, anoms = tb.evaluate_summary(doc)
        self.assertEqual(anoms, [])
        joined = "\n".join(lines)
        self.assertIn("profile=fast", joined)
        self.assertIn("32K tok/s", joined)
        self.assertIn("64K tok/s", joined)
        self.assertIn("64K:8.6", joined)

    def test_select_ab_modes_mirrors_ane_policy(self) -> None:
        dense_meta = {"num_experts": 1, "is_moe": False}
        moe_meta = {"num_experts": 256, "is_moe": True}
        self.assertEqual(
            [m for m, _ in nab.select_ab_modes(non_nax=False, meta=dense_meta)],
            ["gpu_mpp0", "ane_mpp0", "gpu_mpp1_nax", "auto_default"],
        )
        self.assertEqual(
            [m for m, _ in nab.select_ab_modes(non_nax=False, meta=moe_meta)],
            ["gpu_mpp0", "gpu_mpp1_nax", "auto_default"],
        )
        self.assertEqual(
            [m for m, _ in nab.select_ab_modes(non_nax=True, meta=dense_meta)],
            ["gpu_mpp0", "ane_mpp0", "auto_default"],
        )
        self.assertEqual(
            [m for m, _ in nab.select_ab_modes(non_nax=True, meta=moe_meta)],
            ["gpu_mpp0", "ane_mpp0", "auto_default"],
        )

    def test_ane_baseline_and_nax_overlay_gates(self) -> None:
        doc = _make_summary(label="qwen38_27b", nax_gain=2.5)
        entry = doc["models"]["qwen38_27b"]
        entry["parity_ane_exact_match"] = True
        entry["parity_ane_similarity"] = 1.0
        entry["modes"]["ane_mpp0"] = {
            "parity_completion_tokens": 96,
            "prefill": [
                {"target": 256, "best": {"prefill_tok_s": 80.0, "cached_tokens": 0}},
                {"target": 1024, "best": {"prefill_tok_s": 320.0, "cached_tokens": 0}},
                {"target": 4096, "best": {"prefill_tok_s": 310.0, "cached_tokens": 0}},
            ],
        }
        entry["modes"]["auto_default"]["prefill"] = [
            {"target": 256, "best": {"prefill_tok_s": 220.0, "cached_tokens": 0}},
            {"target": 1024, "best": {"prefill_tok_s": 390.0, "cached_tokens": 0}},
            {"target": 4096, "best": {"prefill_tok_s": 388.0, "cached_tokens": 0}},
        ]
        _, clean_anoms = tb.evaluate_summary(doc, expect_nax=True)
        self.assertEqual(clean_anoms, [])

        # Overlaying NAX must not regress below 0.98 * ane_mpp0 even if still above gpu_mpp1_nax (250).
        entry["modes"]["auto_default"]["prefill"][1]["best"]["prefill_tok_s"] = 305.0
        _, nax_reg = tb.evaluate_summary(doc, expect_nax=True)
        self.assertTrue(any(c == "NAX_REGRESSES_ANE" for _, c, _ in nax_reg))
        self.assertFalse(any(c == "AUTO_SLOWER_THAN_GPU" for _, c, _ in nax_reg))

        # Restore auto_default, then break ane_mpp0 below 0.96 * gpu_mpp0 (100) and ANE parity.
        entry["modes"]["auto_default"]["prefill"][1]["best"]["prefill_tok_s"] = 390.0
        entry["modes"]["ane_mpp0"]["prefill"][1]["best"]["prefill_tok_s"] = 90.0
        entry["parity_ane_exact_match"] = False
        entry["parity_ane_similarity"] = 0.72
        _, ane_bad = tb.evaluate_summary(doc, expect_nax=True)
        codes = {c for _, c, _ in ane_bad}
        self.assertIn("ANE_BASELINE_SLOWER", codes)
        self.assertIn("ANE_PARITY_MISMATCH", codes)


if __name__ == "__main__":
    unittest.main()
