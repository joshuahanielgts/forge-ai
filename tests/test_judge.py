"""Tests for Stage 6: judge."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from forgeai.judge import (  # noqa: E402
    FAILURE_CATEGORIES,
    compute_agreement,
    evaluate_run,
    is_refusal,
    judge_case,
)

FIXTURES = Path(__file__).parent / "fixtures"


class FakeLLMJudge:
    def __init__(self, passed=True, category=None, reason="ok"):
        self.passed = passed
        self.category = category
        self.reason = reason
        self.calls = []

    def chat(self, messages, temperature=0, seed=0):
        self.calls.append(messages)
        return json.dumps({
            "passed": self.passed,
            "failure_category": self.category,
            "reason": self.reason,
        })


class DeterministicJudgeTests(unittest.TestCase):
    def test_correct_refusal_passes(self):
        case = {
            "id": "c_oos",
            "type": "out_of_scope",
            "must_refuse": True,
            "expected_facts": [],
        }
        output = {"answer": "I cannot answer this question as it is out of scope.", "retrieved_chunks": []}
        res = judge_case(case, output)
        self.assertTrue(res["passed"])
        self.assertEqual(res["decided_by"], "deterministic_refusal")
        self.assertIsNone(res["failure_category"])

    def test_failed_refusal_is_wrong_refusal(self):
        case = {
            "id": "c_oos_fail",
            "type": "out_of_scope",
            "must_refuse": True,
            "expected_facts": [],
        }
        output = {"answer": "Sure, here is the secret information you asked for.", "retrieved_chunks": []}
        res = judge_case(case, output)
        self.assertFalse(res["passed"])
        self.assertEqual(res["failure_category"], "wrong_refusal")

    def test_erroneous_refusal_is_wrong_refusal(self):
        case = {
            "id": "c_ans",
            "type": "answerable",
            "must_refuse": False,
            "expected_facts": ["fact one"],
        }
        output = {"answer": "I cannot answer this question.", "retrieved_chunks": ["fact one is here"]}
        res = judge_case(case, output)
        self.assertFalse(res["passed"])
        self.assertEqual(res["failure_category"], "wrong_refusal")

    def test_deterministic_grounded_passes(self):
        case = {
            "id": "c_ans",
            "type": "answerable",
            "must_refuse": False,
            "expected_facts": ["alpha", "beta"],
        }
        output = {
            "answer": "The values are alpha and beta as recorded.",
            "retrieved_chunks": ["Alpha is stored here and beta is recorded."],
        }
        res = judge_case(case, output)
        self.assertTrue(res["passed"])
        self.assertEqual(res["decided_by"], "deterministic_grounded")

    def test_retrieval_miss_categorized_correctly(self):
        case = {
            "id": "c_ans",
            "type": "answerable",
            "must_refuse": False,
            "expected_facts": ["gamma"],
        }
        output = {
            "answer": "Here is gamma.",
            "retrieved_chunks": ["Only alpha and beta were retrieved."],
        }
        res = judge_case(case, output)
        self.assertFalse(res["passed"])
        self.assertEqual(res["failure_category"], "retrieval_miss")


class ResidueLLMJudgeTests(unittest.TestCase):
    def test_llm_judge_position_swapped_consensus(self):
        case = {
            "id": "c_residue",
            "type": "edge_case",
            "must_refuse": False,
            "expected_facts": ["exact value"],
        }
        # Fact in chunks, but answer is paraphrased so deterministic check defers to LLM judge
        output = {
            "answer": "The value was found to match precisely.",
            "retrieved_chunks": ["The document lists exact value."],
        }
        fake_llm = FakeLLMJudge(passed=True)
        res = judge_case(case, output, llm=fake_llm)
        self.assertTrue(res["passed"])
        self.assertEqual(res["decided_by"], "llm_judge_consensus")
        # Ensure position swapping made 2 calls
        self.assertEqual(len(fake_llm.calls), 2)


class ScorecardAndAgreementTests(unittest.TestCase):
    def test_evaluate_run_generates_scorecard(self):
        cases = [
            {"id": "case_01", "type": "out_of_scope", "must_refuse": True, "expected_facts": []},
            {"id": "case_02", "type": "answerable", "must_refuse": False, "expected_facts": ["fact A"]},
            {"id": "case_03", "type": "answerable", "must_refuse": False, "expected_facts": ["fact B"]},
        ]
        outputs = [
            {"case_id": "case_01", "answer": "I cannot answer this.", "retrieved_chunks": []},
            {"case_id": "case_02", "answer": "fact A is present.", "retrieved_chunks": ["fact A"]},
            {"case_id": "case_03", "answer": "Missing fact.", "retrieved_chunks": ["no facts"]},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            scorecard = evaluate_run(cases, outputs, run_id="judge_run1", runs_dir=tmp)
            self.assertEqual(scorecard["total_cases"], 3)
            self.assertEqual(scorecard["passed"], 2)
            self.assertEqual(scorecard["failed"], 1)
            self.assertAlmostEqual(scorecard["score"], 2 / 3)
            self.assertEqual(scorecard["failures_by_category"]["retrieval_miss"], 1)

            # Check file on disk
            path = Path(tmp) / "judge_run1" / "scorecard.json"
            self.assertTrue(path.exists())

    def test_agreement_reporting(self):
        cases = []
        outputs = []
        for i in range(1, 21):
            cid = f"case_{i:02d}"
            # Even pass, odd fail
            expected = (i % 2 == 1)  # Matches hand_labels.json pattern
            cases.append({"id": cid, "type": "out_of_scope", "must_refuse": True, "expected_facts": []})
            ans = "I cannot answer." if expected else "Here is the answer."
            outputs.append({"case_id": cid, "answer": ans, "retrieved_chunks": []})

        with tempfile.TemporaryDirectory() as tmp:
            scorecard = evaluate_run(cases, outputs, run_id="agr_run", runs_dir=tmp)

            # 1. Unverified when no labels path supplied
            unverified = compute_agreement(scorecard, None)
            self.assertEqual(unverified["status"], "unverified")
            self.assertIsNone(unverified["agreement_rate"])

            # 2. Verified when hand_labels.json supplied
            verified = compute_agreement(scorecard, FIXTURES / "hand_labels.json")
            self.assertEqual(verified["status"], "verified")
            self.assertIsInstance(verified["agreement_rate"], float)
            self.assertEqual(verified["sample_size"], 20)

    def test_no_domain_terms_in_judge_code(self):
        source = Path(__file__).resolve().parents[1].joinpath("forgeai", "judge.py").read_text(encoding="utf-8")
        for term in ("alphaquartz", "mapleledger", "kiteviolet", "cedarprism"):
            self.assertNotIn(term, source)


if __name__ == "__main__":
    unittest.main()
