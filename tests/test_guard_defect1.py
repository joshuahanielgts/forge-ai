"""Tests for the one‑word guard fix (defect 1)."""
import unittest
from pathlib import Path

from forgeai.guard import evaluate, load_threshold

FIXTURES = Path(__file__).parent / "fixtures"
CORPUS = FIXTURES / "corpus"
THRESHOLD = load_threshold(FIXTURES / "groundability_threshold.json")

class OneWordGuardTests(unittest.TestCase):
    def test_one_word_supported(self):
        # "alphaquartz" appears in the corpus; with a low threshold it should be supported.
        report = evaluate({"must_answer": ["alphaquartz"]}, CORPUS, 0.0)
        topic = report["topics"][0]
        self.assertEqual(topic["status"], "supported")
        self.assertEqual(topic["matched_term_count"], 1)

    def test_one_word_unsupported(self):
        report = evaluate({"must_answer": ["nonexistentword"]}, CORPUS, 0.0)
        topic = report["topics"][0]
        self.assertEqual(topic["status"], "unsupported")
        self.assertEqual(topic["matched_term_count"], 0)

    def test_two_word_one_match_still_unsupported(self):
        report = evaluate({"must_answer": ["alphaquartz nonsense"]}, CORPUS, 0.0)
        topic = report["topics"][0]
        # Only one non‑stopword matches; required min(2, number_of_query_terms)=2, so still unsupported.
        self.assertEqual(topic["status"], "unsupported")
        self.assertEqual(topic["matched_term_count"], 1)

if __name__ == "__main__":
    unittest.main()
