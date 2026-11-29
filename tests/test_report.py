"""Tests for Stage 8: honest report."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from forgeai.report import (  # noqa: E402
    ReportError,
    generate_report,
)

FIXTURES = Path(__file__).parent / "fixtures"


class ReportGenerationTests(unittest.TestCase):
    def test_generate_report_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_id = "test_rep_1"
            run_dir = root / run_id
            run_dir.mkdir(parents=True)

            # Write mock agent.json
            (run_dir / "agent.json").write_text(json.dumps({
                "system_prompt": "You are a test agent.",
                "retrieval": {"chunk_size": 250, "overlap": 25, "top_k": 3},
                "tools": ["csv_lookup"],
                "output_contract": {"refusal_phrase": "I cannot answer.", "grounded_only": True},
            }), encoding="utf-8")

            # Write mock loop_log.json
            (run_dir / "loop_log.json").write_text(json.dumps({
                "initial_train_score": 0.8,
                "final_train_score": 0.9,
                "iterations": [
                    {
                        "iteration": 1,
                        "failure_category_addressed": "retrieval_miss",
                        "status": "accepted",
                        "score_before": 0.8,
                        "score_after": 0.9,
                        "change_description": "Increased top_k to 3.",
                    }
                ],
            }), encoding="utf-8")

            # Write mock holdout_scorecard.json with 1 failure
            (run_dir / "holdout_scorecard.json").write_text(json.dumps({
                "run_id": run_id,
                "total_cases": 10,
                "passed": 9,
                "failed": 1,
                "score": 0.9,
                "cases": [
                    {
                        "case_id": "holdout_05",
                        "type": "answerable",
                        "passed": False,
                        "failure_category": "retrieval_miss",
                        "details": "Fact not found in retrieved chunks",
                    }
                ],
            }), encoding="utf-8")

            # Write mock calls.jsonl
            (run_dir / "calls.jsonl").write_text(
                json.dumps({"prompt_tokens": 100, "completion_tokens": 50, "latency_s": 0.5}) + "\n"
            )

            report_md = generate_report(run_id, runs_dir=root, hand_labels_path=FIXTURES / "hand_labels.json")

            # Assertions
            self.assertTrue((run_dir / "report.md").exists())
            self.assertIn("## 1. Executive Summary", report_md)
            self.assertIn("## 2. Agent Definition", report_md)
            self.assertIn("## 3. Iteration History & Critic Log", report_md)
            self.assertIn("## 4. Honest Failure Analysis & What Still Fails", report_md)

            # Check that remaining failure is listed
            self.assertIn("holdout_05", report_md)
            self.assertIn("retrieval_miss", report_md)

            # Check execution metrics
            self.assertIn("**Total LLM Calls:** 1", report_md)
            self.assertIn("**Prompt Tokens:** 100", report_md)

    def test_no_unqualified_100_percent_claims(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_id = "perfect_run"
            run_dir = root / run_id
            run_dir.mkdir(parents=True)

            (run_dir / "agent.json").write_text(json.dumps({
                "system_prompt": "Agent",
                "retrieval": {"chunk_size": 200, "overlap": 20, "top_k": 2},
                "tools": [],
                "output_contract": {"refusal_phrase": "No", "grounded_only": True},
            }), encoding="utf-8")

            (run_dir / "holdout_scorecard.json").write_text(json.dumps({
                "total_cases": 10,
                "passed": 10,
                "failed": 0,
                "score": 1.0,
                "cases": [{"case_id": f"c_{i}", "passed": True} for i in range(10)],
            }), encoding="utf-8")

            report_md = generate_report(run_id, runs_dir=root)
            # Must state sample size and qualification
            self.assertIn("does not represent exhaustive coverage", report_md)
            self.assertNotIn(" 100% ", report_md)

    def test_missing_run_dir_raises_error(self):
        with self.assertRaises(ReportError):
            generate_report("nonexistent_run_dir_id", runs_dir="runs")

    def test_no_domain_terms_in_report_code(self):
        source = Path(__file__).resolve().parents[1].joinpath("forgeai", "report.py").read_text(encoding="utf-8")
        for term in ("alphaquartz", "mapleledger", "kiteviolet", "cedarprism"):
            self.assertNotIn(term, source)


if __name__ == "__main__":
    unittest.main()
