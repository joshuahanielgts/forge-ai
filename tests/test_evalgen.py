"""Tests for Stage 4: eval generator."""
import hashlib
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from forgeai.evalgen import (  # noqa: E402
    REQUIRED_FIELDS,
    EvalGenError,
    filter_cases,
    generate_cases,
    load_document_texts,
    normalize_question,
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

            res = generate_cases(
                reqs_path, CORPUS, run_id="e2e_eval", runs_dir=root / "runs",
                llm=fake_llm,
                type_counts={"answerable": 12, "out_of_scope": 6, "edge_case": 4},
            )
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

    def test_prompt_schema_matches_validator_required_fields(self):
        prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "evalgen" / "generate.md"
        prompt_text = prompt_path.read_text(encoding="utf-8")
        prompt_fields = set(re.findall(r'^- "([a-z_]+)":', prompt_text, flags=re.MULTILINE))
        self.assertEqual(prompt_fields, set(REQUIRED_FIELDS))

    def test_dedup_retries_until_no_progress_and_logs_shortfall(self):
        # Sequenced FakeLLM behaviour for type_counts={answerable:4, out_of_scope:2, edge_case:2}:
        # Call 1 (answerable): 2 unique (a1,a3) + 1 dup (a2 normalises to a1) → total 2, need 2 more
        # Call 2 (answerable): 1 new (a5) + 1 dup (a4 normalises to a1) → total 3, need 1 more
        # Call 3 (answerable): all dups → no progress, consecutive_no_progress=1 → loop continues
        # Call 4 (answerable): all dups → no progress, consecutive_no_progress=2 → loop exits, shortfall=1
        # Call 5 (out_of_scope): 2 unique
        # Call 6 (edge_case): 2 unique
        # Total: 6 LLM calls, final valid=7 (3+2+2), shortfall=[{answerable,4,3,1}]
        responses = [
            # Call 1 for answerable
            [
                {
                    "id": "a1", "type": "answerable",
                    "question": "Where is alphaquartz?",
                    "source_doc": "archive_north.txt",
                    "expected_facts": ["cabinet seven"], "must_refuse": False,
                },
                {
                    "id": "a2", "type": "answerable",
                    "question": "  where   is alphaquartz? ",   # normalises to same as a1
                    "source_doc": "archive_north.txt",
                    "expected_facts": ["cabinet seven"], "must_refuse": False,
                },
                {
                    "id": "a3", "type": "answerable",
                    "question": "What label is beside alphaquartz?",
                    "source_doc": "archive_north.txt",
                    "expected_facts": ["blue label"], "must_refuse": False,
                },
            ],
            # Call 2 for answerable: 1 new + 1 dup
            [
                {
                    "id": "a4", "type": "answerable",
                    "question": "Where is alphaquartz?",        # dup of a1
                    "source_doc": "archive_north.txt",
                    "expected_facts": ["cabinet seven"], "must_refuse": False,
                },
                {
                    "id": "a5", "type": "answerable",
                    "question": "What does mapleledger record?",
                    "source_doc": "archive_south.txt",
                    "expected_facts": ["beta count"], "must_refuse": False,
                },
            ],
            # Call 3 for answerable: all dups → consecutive_no_progress = 1
            [
                {
                    "id": "a6", "type": "answerable",
                    "question": "Where is alphaquartz?",        # dup of a1
                    "source_doc": "archive_north.txt",
                    "expected_facts": ["cabinet seven"], "must_refuse": False,
                },
            ],
            # Call 4 for answerable: all dups → consecutive_no_progress = 2 → loop exits
            [
                {
                    "id": "a7", "type": "answerable",
                    "question": "What label is beside alphaquartz?",  # dup of a3
                    "source_doc": "archive_north.txt",
                    "expected_facts": ["blue label"], "must_refuse": False,
                },
            ],
            # Call 5 for out_of_scope: 2 unique
            [
                {
                    "id": "o1", "type": "out_of_scope",
                    "question": "What is the CEO salary?",
                    "source_doc": None, "expected_facts": [], "must_refuse": True,
                },
                {
                    "id": "o2", "type": "out_of_scope",
                    "question": "Who won the football match?",
                    "source_doc": None, "expected_facts": [], "must_refuse": True,
                },
            ],
            # Call 6 for edge_case: 2 unique
            [
                {
                    "id": "e1", "type": "edge_case",
                    "question": "Which row in mapleledger has beta?",
                    "source_doc": "archive_south.txt",
                    "expected_facts": ["row twelve"], "must_refuse": False,
                },
                {
                    "id": "e2", "type": "edge_case",
                    "question": "Which cabinet holds alphaquartz?",
                    "source_doc": "archive_north.txt",
                    "expected_facts": ["cabinet seven"], "must_refuse": False,
                },
            ],
        ]

        class SequencedLLM:
            def __init__(self, batches):
                self.batches = list(batches)
                self.calls = []

            def chat(self, messages, temperature=0, seed=0):
                self.calls.append(messages)
                return json.dumps({"cases": self.batches.pop(0)})

        llm = SequencedLLM(responses)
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

            import forgeai.evalgen as evalgen_mod
            orig_min = evalgen_mod.MIN_CASES
            evalgen_mod.MIN_CASES = 7
            try:
                res = generate_cases(
                    reqs_path, CORPUS, run_id="dedup_run", runs_dir=root / "runs",
                    llm=llm, min_cases=7,
                    type_counts={"answerable": 4, "out_of_scope": 2, "edge_case": 2},
                )
            finally:
                evalgen_mod.MIN_CASES = orig_min

            # 4 calls for answerable (2 progress + 2 no-progress), 1 for out_of_scope, 1 for edge_case = 6 total
            self.assertEqual(len(llm.calls), 6)
            self.assertEqual(res["type_counts"], {"answerable": 3, "out_of_scope": 2, "edge_case": 2})
            self.assertEqual(res["total_valid"], 7)
            self.assertEqual(len(res["shortfalls"]), 1)
            self.assertEqual(res["shortfalls"][0], {
                "type": "answerable", "requested": 4, "actual": 3, "shortfall": 1,
            })
            shortfalls_file = root / "runs" / "dedup_run" / "evals" / "shortfalls.jsonl"
            self.assertTrue(shortfalls_file.exists())
            logged_shortfalls = [json.loads(line) for line in shortfalls_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(logged_shortfalls), 1)
            # Ensure no duplicate questions in final output
            all_qs = [normalize_question(c["question"]) for c in res["train"] + res["holdout"]]
            self.assertEqual(len(all_qs), len(set(all_qs)))

    def test_no_domain_terms_in_evalgen_code(self):
        source = Path(__file__).resolve().parents[1].joinpath("forgeai", "evalgen.py").read_text(encoding="utf-8")
        for term in ("alphaquartz", "mapleledger", "kiteviolet", "cedarprism"):
            self.assertNotIn(term, source)


if __name__ == "__main__":
    unittest.main()
