#!/usr/bin/env python3
"""Self-tests for scripts/triage_benchmark.py parity and metadata invariants."""

from __future__ import annotations

import unittest

import triage_benchmark as tb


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
) -> dict:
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
                    {"target": 256, "best": {"prefill_tok_s": 80.0 * nax_gain, "cached_tokens": cached_tokens}},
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
                "prefix_4k": {"cold_s": 10.0, "warm_s": 0.4, "speedup_x": 25.0},
                "key_log_lines": ["prefill_gemm: metal4_mpp=true nax=true"],
            },
        },
    }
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
        # Gemma-4-26B-A4B has num_experts=128 -> must use MoE 1.35x threshold, not dense 1.50x.
        doc = _make_summary(label="gemma4_26b", is_moe=True, num_experts=128, nax_gain=1.42)
        _, anomalies = tb.evaluate_summary(doc, expect_nax=True)
        self.assertEqual(anomalies, [])

    def test_cold_prefill_cached_tokens_rejected(self) -> None:
        doc = _make_summary(cached_tokens=135)
        _, anomalies = tb.evaluate_summary(doc, expect_nax=True)
        self.assertTrue(any(code == "COLD_PREFILL_CONTAMINATED" for _, code, _ in anomalies))


if __name__ == "__main__":
    unittest.main()
