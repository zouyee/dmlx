#!/usr/bin/env python3
# Copyright (c) 2024-2026 dmlx contributors (https://github.com/zouyee/dmlx)
# SPDX-License-Identifier: Apache-2.0
"""Self-tests for scripts/run_agent_e2e.py gate evaluation and metric parsing."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_agent_e2e as gate  # noqa: E402


class TestRunAgentE2E(unittest.TestCase):
    def test_parse_prometheus_metrics_and_mtp_delta(self) -> None:
        before = gate.parse_prometheus_metrics(
            """
            # HELP dmlx_mtp_drafts_total Total drafts
            dmlx_mtp_drafts_total 100
            dmlx_mtp_accepted_drafts_total 40
            dmlx_mtp_rounds_total 20
            """
        )
        after = gate.parse_prometheus_metrics(
            """
            dmlx_mtp_drafts_total 20127
            dmlx_mtp_accepted_drafts_total 8627
            dmlx_mtp_rounds_total 2712
            """
        )
        delta = gate.compute_mtp_delta(before, after)
        self.assertEqual(delta["drafts_total"], 20027.0)
        self.assertEqual(delta["accepted_drafts_total"], 8587.0)
        self.assertEqual(delta["rounds_total"], 2692.0)
        self.assertAlmostEqual(delta["acceptance_rate"], 8587.0 / 20027.0, places=4)
        self.assertAlmostEqual(delta["avg_accepted_drafts"], 8587.0 / 2692.0, places=4)

    def test_count_unsupported_tool_calls_scans_stderr_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "bugfix_lru_cache.codex.stderr.txt").write_text(
                "2026-12-29 ERROR codex_core::tools::router: error=unsupported call: exec\n"
                "2026-12-29 ERROR codex_core::tools::router: error=unsupported call: exec_cmd\n",
                encoding="utf-8",
            )
            (root / "refactor_csv_pipeline.codex.stderr.txt").write_text(
                "Reading additional input from stdin.\n",
                encoding="utf-8",
            )
            self.assertEqual(gate.count_unsupported_tool_calls(root), 2)

    def test_evaluate_gate_passes_clean_run(self) -> None:
        outcomes = [
            gate.HarnessOutcome("pi", "PASS", passed=4, total=4, wall_time_s=88.2),
            gate.HarnessOutcome("codex", "PASS", passed=4, total=4, wall_time_s=96.2),
        ]
        ok, errs = gate.evaluate_gate(
            outcomes,
            {"drafts_total": 20027.0, "accepted_drafts_total": 8587.0, "acceptance_rate": 0.4288, "avg_accepted_drafts": 3.19},
            speculative_enabled=True,
            min_accept_rate=0.25,
        )
        self.assertTrue(ok)
        self.assertEqual(errs, [])

    def test_evaluate_gate_flags_tap_regression_low_acceptance(self) -> None:
        outcomes = [gate.HarnessOutcome("codex", "PASS", passed=4, total=4, wall_time_s=211.9)]
        ok, errs = gate.evaluate_gate(
            outcomes,
            {"drafts_total": 888.0, "accepted_drafts_total": 195.0, "acceptance_rate": 0.2196, "avg_accepted_drafts": 1.54},
            speculative_enabled=True,
            min_accept_rate=0.25,
        )
        self.assertFalse(ok)
        self.assertTrue(any("acceptance_rate=0.2196" in e for e in errs))

    def test_evaluate_gate_flags_unsupported_tool_calls_and_task_failures(self) -> None:
        outcomes = [
            gate.HarnessOutcome("pi", "FAIL", passed=2, total=4, detail="rc=2"),
            gate.HarnessOutcome("codex", "PASS", passed=4, total=4, unsupported_tool_calls=1),
        ]
        ok, errs = gate.evaluate_gate(
            outcomes,
            {"drafts_total": 0.0, "acceptance_rate": 0.0},
            speculative_enabled=False,
            min_accept_rate=0.25,
        )
        self.assertFalse(ok)
        self.assertTrue(any("pi: passed 2/4" in e for e in errs))
        self.assertTrue(any("1 unsupported tool-call" in e for e in errs))

    def test_evaluate_gate_rejects_all_skipped_or_required_missing(self) -> None:
        all_skip = [gate.HarnessOutcome("pi", "SKIP", detail="missing")]
        ok, errs = gate.evaluate_gate(all_skip, {}, speculative_enabled=False, min_accept_rate=0.25)
        self.assertFalse(ok)
        self.assertTrue(any("no agent harness executed" in e for e in errs))

        mixed = [
            gate.HarnessOutcome("pi", "PASS", passed=1, total=1),
            gate.HarnessOutcome("codex", "SKIP", detail="missing"),
        ]
        ok_opt, _ = gate.evaluate_gate(mixed, {}, speculative_enabled=False, min_accept_rate=0.25, require_all_harnesses=False)
        self.assertTrue(ok_opt)
        ok_req, errs_req = gate.evaluate_gate(mixed, {}, speculative_enabled=False, min_accept_rate=0.25, require_all_harnesses=True)
        self.assertFalse(ok_req)
        self.assertTrue(any("codex: skipped" in e for e in errs_req))


if __name__ == "__main__":
    unittest.main()
