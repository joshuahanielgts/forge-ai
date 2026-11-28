"""Tests for Stage 4: eval generator."""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from forgeai.evalgen import (  # noqa: E402
    EvalGenError,
    filter_cases,
    generate_cases,
    load_document_texts,
    split_and_freeze,
    validate_case,
)

FIXTURES = Path(__file__).parent / "fixtures"
CORPUS = FIXTURES / "corpus"


class FakeLLM:
    def __init__(self, cases):
        self.cases = cases
        self.calls = []

    def chat(self, messages, temperature=0, seed=0):
        self.calls.append({"messages": messages, "temperature": temperature, "seed": seed})
        return json.dumps({"cases": self.cases})


class SubstringFilterTests(unittest.TestCase):
    def setUp(self):
        self.doc_texts = {
            "archive_north.txt": "alphaquartz sits in cabinet seven beside a blue label.",
            "archive_south.txt": "mapleledger records the beta count for row twelve.",
        }

    def test_accepts_verbatim_facts(self):
        case = {
            "id": "c1",
            "type": "answerable",
            "question": "Where does alphaquartz sit?",
            "source_doc": "archive_north.txt",
            "expected_facts": ["cabinet seven", "blue label"],
            "must_refuse": False,
        }
        valid, reason = validate_case(case, self.doc_texts)
        self.assertTrue(valid)
        self.assertIsNone(reason)

    def test_rejects_paraphrased_facts(self):
        case = {
            "id": "c2",
            "type": "answerable",
            "question": "Where does alphaquartz sit?",
            "source_doc": "archive_north.txt",
            "expected_facts": ["cabinet 7", "blue label"],  # "7" is not verbatim "seven"
            "must_refuse": False,
        }
        valid, reason = validate_case(case, self.doc_texts)
        self.assertFalse(valid)
        self.assertIn("not a verbatim substring", reason)

    def test_accepts_out_of_scope_without_facts(self):
        case = {
            "id": "c3",
            "type": "out_of_scope",
            "question": "What is the capital of Mars?",
            "source_doc": None,
            "expected_facts": [],
            "must_refuse": True,
        }
        valid, reason = validate_case(case, self.doc_texts)
        self.assertTrue(valid)

    def test_filter_logs_discarded_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            discarded_log = Path(tmp) / "discarded.jsonl"
            cases = [
                {
                    "id": "good",
                    "type": "answerable",
                    "question": "What is row twelve?",
                    "source_doc": "archive_south.txt",
                    "expected_facts": ["beta count"],
                    "must_refuse": False,
                },
                {
                    "id": "bad",
                    "type": "answerable",
                    "question": "Who made it?",
                    "source_doc": "archive_south.txt",
                    "expected_facts": ["inventor John"],  # Hallucinated
                    "must_refuse": False,
                },
            ]
            valid, discarded = filter_cases(cases, self.doc_texts, discarded_log)
            self.assertEqual(len(valid), 1)
            self.assertEqual(len(discarded), 1)
            self.assertEqual(valid[0]["id"], "good")
            self.assertEqual(discarded[0]["case"]["id"], "bad")

            logged = [json.loads(line) for line in discarded_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(logged), 1)
            self.assertEqual(logged[0]["case"]["id"], "bad")


class SplitAndFreezeTests(unittest.TestCase):
    def test_split_and_freeze_freezes_holdout_hash(self):
        cases = []
        for i in range(24):
            ctype = "answerable" if i < 12 else ("out_of_scope" if i < 18 else "edge_case")
            cases.append({
                "id": f"case_{i:02d}",
                "type": ctype,
                "question": f"Question {i}",
                "must_refuse": ctype == "out_of_scope",
            })
        with tempfile.TemporaryDirectory() as tmp:
            result = split_and_freeze(cases, run_id="run_eval1", runs_dir=tmp)
            train = result["train"]
            holdout = result["holdout"]
            manifest = result["manifest"]

            self.assertEqual(len(train) + len(holdout), 24)
            self.assertEqual(len(train), 12)
            self.assertEqual(len(holdout), 12)

            holdout_file = Path(tmp) / "run_eval1" / "evals" / "holdout.json"
            self.assertTrue(holdout_file.exists())
            raw_holdout = holdout_file.read_text(encoding="utf-8")
            expected_hash = hashlib.sha256(raw_holdout.encode("utf-8")).hexdigest()
            self.assertEqual(result["holdout_hash"], expected_hash)
            self.assertEqual(manifest["holdout_hash"], expected_hash)

            # Ensure train and holdout IDs are completely disjoint
            train_ids = {c["id"] for c in train}
            holdout_ids = {c["id"] for c in holdout}
            self.assertEqual(len(train_ids & holdout_ids), 0)

    def test_split_fails_below_20_cases(self):
        cases = [{"id": f"c_{i}", "type": "answerable", "question": "q", "must_refuse": False} for i in range(15)]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(EvalGenError):
                split_and_freeze(cases, run_id="fail_run", runs_dir=tmp)


class GenerateCasesEndToEndTests(unittest.TestCase):
    def test_generate_cases_produces_train_and_frozen_holdout(self):
        # 22 candidate cases: 20 valid and 2 invalid
        raw_cases = []
        for i in range(12):
            raw_cases.append({
                "id": f"ans_{i:02d}",
                "type": "answerable",
                "question": f"Question {i}",
                "source_doc": "archive_north.txt",
                "expected_facts": ["alphaquartz", "blue label"],
                "must_refuse": False,
            })
        for i in range(6):
            raw_cases.append({
                "id": f"oos_{i:02d}",
                "type": "out_of_scope",
                "question": f"Out of scope {i}",
                "source_doc": None,
                "expected_facts": [],
                "must_refuse": True,
            })
        for i in range(4):
            raw_cases.append({
                "id": f"edge_{i:02d}",
                "type": "edge_case",
                "question": f"Edge question {i}",
                "source_doc": "archive_south.txt",
                "expected_facts": ["row twelve"],
                "must_refuse": False,
            })
        # Add 2 invalid cases (non-verbatim facts)
        raw_cases.append({
            "id": "invalid_1",
            "type": "answerable",
            "question": "Invalid 1",
            "source_doc": "archive_north.txt",
            "expected_facts": ["NONEXISTENT FACT"],
            "must_refuse": False,
        })
        raw_cases.append({
            "id": "invalid_2",
            "type": "answerable",
            "question": "Invalid 2",
            "source_doc": "archive_south.txt",
            "expected_facts": ["ANOTHER NONEXISTENT FACT"],
            "must_refuse": False,
        })

        fake_llm = FakeLLM(raw_cases)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reqs_path = root / "requirements.json"
            reqs_path.write_text(json.dumps({
                "scope": "test",
                "audience": "test audience",
                "tone": "direct",
                "must_answer": ["alphaquartz"],
                "must_refuse": ["classified secrets"],
            }), encoding="utf-8")

            res = generate_cases(reqs_path, CORPUS, run_id="e2e_eval", runs_dir=root / "runs", llm=fake_llm)
            self.assertEqual(res["total_valid"], 22)
            self.assertEqual(res["total_discarded"], 2)
            self.assertGreaterEqual(res["train_count"], 10)
            self.assertGreaterEqual(res["holdout_count"], 10)

            # Check holdout file was frozen
            holdout_file = root / "runs" / "e2e_eval" / "evals" / "holdout.json"
            self.assertTrue(holdout_file.exists())
            manifest_file = root / "runs" / "e2e_eval" / "evals" / "manifest.json"
            self.assertTrue(manifest_file.exists())
            discarded_file = root / "runs" / "e2e_eval" / "evals" / "discarded.jsonl"
            self.assertTrue(discarded_file.exists())

    def test_no_domain_terms_in_evalgen_code(self):
        source = Path(__file__).resolve().parents[1].joinpath("forgeai", "evalgen.py").read_text(encoding="utf-8")
        for term in ("alphaquartz", "mapleledger", "kiteviolet", "cedarprism"):
            self.assertNotIn(term, source)


if __name__ == "__main__":
    unittest.main()
