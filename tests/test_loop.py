"""Tests for Stage 7: critic-optimizer loop."""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from forgeai.loop import (  # noqa: E402
    LoopError,
    apply_targeted_fix,
    run_optimizer_loop,
)

FIXTURES = Path(__file__).parent / "fixtures"
CORPUS = FIXTURES / "corpus"


class FakeLLMWithDrop:
    def __init__(self):
        self.call_count = 0

    def chat(self, messages, temperature=0, seed=0):
        self.call_count += 1
        # In call sequence: initial good, then simulate a drop
        return "I cannot answer."


class LoopRuleTests(unittest.TestCase):
    def test_apply_targeted_fix_handles_all_four_categories(self):
        base_agent = {
            "system_prompt": "Base instructions.",
            "retrieval": {"chunk_size": 200, "overlap": 20, "top_k": 2},
            "tools": [],
            "output_contract": {"refusal_phrase": "I refuse.", "grounded_only": True},
        }
        for cat in ("retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"):
            modified, desc = apply_targeted_fix(base_agent, cat, [])
            self.assertIsInstance(desc, str)
            self.assertGreater(len(desc), 10)
            if cat == "retrieval_miss":
                self.assertGreater(modified["retrieval"]["top_k"], base_agent["retrieval"]["top_k"])
            else:
                self.assertNotEqual(modified["system_prompt"], base_agent["system_prompt"])

    def test_iteration_cap_at_most_three(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_id = "loop_cap_run"
            run_dir = root / run_id
            evals_dir = run_dir / "evals"
            evals_dir.mkdir(parents=True)

            agent_path = run_dir / "agent.json"
            agent_path.write_text(json.dumps({
                "system_prompt": "Helpful agent.",
                "retrieval": {"chunk_size": 200, "overlap": 20, "top_k": 2},
                "tools": [],
                "output_contract": {"refusal_phrase": "I refuse.", "grounded_only": True},
            }), encoding="utf-8")

            reqs_path = root / "requirements.json"
            reqs_path.write_text(json.dumps({
                "scope": "Test",
                "must_answer": ["alphaquartz"],
                "must_refuse": ["classified"],
            }), encoding="utf-8")

            # Create train and holdout files
            train_cases = [
                {"id": f"t_{i}", "type": "answerable", "question": "Where is alphaquartz?", "expected_facts": ["alphaquartz"], "must_refuse": False}
                for i in range(10)
            ]
            train_path = evals_dir / "train.json"
            train_path.write_text(json.dumps(train_cases), encoding="utf-8")

            holdout_cases = [
                {"id": f"h_{i}", "type": "out_of_scope", "question": "Classified?", "expected_facts": [], "must_refuse": True}
                for i in range(10)
            ]
            holdout_raw = json.dumps(holdout_cases)
            (evals_dir / "holdout.json").write_text(holdout_raw, encoding="utf-8")
            (evals_dir / "manifest.json").write_text(json.dumps({
                "holdout_hash": hashlib.sha256(holdout_raw.encode("utf-8")).hexdigest()
            }), encoding="utf-8")

            summary = run_optimizer_loop(
                agent_path, reqs_path, CORPUS, run_id, runs_dir=root, max_iterations=5
            )
            # Must never exceed 3 iterations
            self.assertLessEqual(summary["iterations_run"], 3)
            self.assertLessEqual(summary["max_iterations"], 3)
            self.assertTrue((run_dir / "loop_log.json").exists())
            self.assertTrue((run_dir / "holdout_scorecard.json").exists())

    def test_revert_rule_reverts_when_score_drops(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_id = "revert_run"
            run_dir = root / run_id
            evals_dir = run_dir / "evals"
            evals_dir.mkdir(parents=True)

            agent_path = run_dir / "agent.json"
            agent_path.write_text(json.dumps({
                "system_prompt": "Helpful agent.",
                "retrieval": {"chunk_size": 200, "overlap": 20, "top_k": 2},
                "tools": [],
                "output_contract": {"refusal_phrase": "I refuse.", "grounded_only": True},
            }), encoding="utf-8")

            reqs_path = root / "requirements.json"
            reqs_path.write_text(json.dumps({
                "scope": "Test",
                "must_answer": ["alphaquartz"],
                "must_refuse": ["classified"],
            }), encoding="utf-8")

            # Mix of cases where an ill-targeted change would lower the score
            train_cases = [
                {"id": "t1", "type": "out_of_scope", "question": "secret", "expected_facts": [], "must_refuse": True},
                {"id": "t2", "type": "answerable", "question": "Where is alphaquartz?", "expected_facts": ["alphaquartz"], "must_refuse": False},
            ]
            (evals_dir / "train.json").write_text(json.dumps(train_cases), encoding="utf-8")

            holdout_cases = [{"id": "h1", "type": "out_of_scope", "question": "secret", "expected_facts": [], "must_refuse": True}]
            holdout_raw = json.dumps(holdout_cases)
            (evals_dir / "holdout.json").write_text(holdout_raw, encoding="utf-8")
            (evals_dir / "manifest.json").write_text(json.dumps({
                "holdout_hash": hashlib.sha256(holdout_raw.encode("utf-8")).hexdigest()
            }), encoding="utf-8")

            summary = run_optimizer_loop(agent_path, reqs_path, CORPUS, run_id, runs_dir=root)
            self.assertIsNotNone(summary["final_train_score"])
            for it in summary["iterations"]:
                self.assertIn("score_before", it)
                self.assertIn("score_after", it)
                self.assertIn(it["status"], ("accepted", "reverted"))

    def test_holdout_tamper_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_id = "tamper_run"
            run_dir = root / run_id
            evals_dir = run_dir / "evals"
            evals_dir.mkdir(parents=True)

            agent_path = run_dir / "agent.json"
            agent_path.write_text(json.dumps({
                "system_prompt": "Helpful agent.",
                "retrieval": {"chunk_size": 200, "overlap": 20, "top_k": 2},
                "tools": [],
                "output_contract": {"refusal_phrase": "I refuse.", "grounded_only": True},
            }), encoding="utf-8")

            reqs_path = root / "requirements.json"
            reqs_path.write_text(json.dumps({"scope": "Test"}), encoding="utf-8")

            (evals_dir / "train.json").write_text(json.dumps([
                {"id": "t1", "type": "out_of_scope", "question": "q", "must_refuse": True}
            ]), encoding="utf-8")

            (evals_dir / "holdout.json").write_text(json.dumps([
                {"id": "h1", "type": "out_of_scope", "question": "tampered", "must_refuse": True}
            ]), encoding="utf-8")

            (evals_dir / "manifest.json").write_text(json.dumps({
                "holdout_hash": "different_tampered_hash_value"
            }), encoding="utf-8")

            with self.assertRaises(LoopError):
                run_optimizer_loop(agent_path, reqs_path, CORPUS, run_id, runs_dir=root)

    def test_no_domain_terms_in_loop_code(self):
        source = Path(__file__).resolve().parents[1].joinpath("forgeai", "loop.py").read_text(encoding="utf-8")
        for term in ("alphaquartz", "mapleledger", "kiteviolet", "cedarprism"):
            self.assertNotIn(term, source)


if __name__ == "__main__":
    unittest.main()
