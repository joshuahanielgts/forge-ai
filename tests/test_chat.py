"""Tests for Stage 9: CLI chat runner."""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chat import (  # noqa: E402
    ChatError,
    answer_question,
    build_index,
    format_response,
    load_agent,
    run_chat,
)
from forgeai.generator import generate_agent  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
CORPUS = FIXTURES / "corpus"


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, temperature=0, seed=0):
        self.calls.append({"messages": messages, "temperature": temperature, "seed": seed})
        if not self.responses:
            return "No more fake responses."
        return self.responses.pop(0)


class ChatRunnerTests(unittest.TestCase):
    def test_chat_loads_agent_and_retrieves_chunks(self):
        produced_agent = {
            "system_prompt": "You are a grounded archive assistant.",
            "retrieval": {"chunk_size": 400, "overlap": 40, "top_k": 2},
            "tools": ["csv_lookup"],
            "output_contract": {
                "refusal_phrase": "I cannot answer this.",
                "grounded_only": True,
            },
        }
        gen_llm = FakeLLM([json.dumps(produced_agent)])
        chat_llm = FakeLLM(["AlphaQuartz melts at 1420 K."])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reqs_path = root / "requirements.json"
            reqs_path.write_text(json.dumps({
                "scope": "Answer questions from archive documents.",
                "must_answer": ["AlphaQuartz properties"],
                "must_refuse": ["unrelated topics"],
            }), encoding="utf-8")

            generate_agent(reqs_path, CORPUS, run_id="demo_run", runs_dir=root / "runs", llm=gen_llm)
            agent_path = root / "runs" / "demo_run" / "agent.json"

            stdin = io.StringIO("What is AlphaQuartz melting point?\n\n")
            stdout = io.StringIO()
            rc = run_chat(
                agent_path,
                CORPUS,
                run_id="demo_run",
                runs_dir=root / "runs",
                llm=chat_llm,
                stdin=stdin,
                stdout=stdout,
            )

            self.assertEqual(rc, 0)
            output = stdout.getvalue()
            self.assertIn("Answer: AlphaQuartz melts at 1420 K.", output)
            self.assertIn("Chunks used:", output)
            self.assertIn("archive_north.txt", output)
            self.assertEqual(len(chat_llm.calls), 1)
            self.assertIn("AlphaQuartz", chat_llm.calls[0]["messages"][1]["content"])

    def test_answer_question_returns_provenance(self):
        agent = {
            "system_prompt": "Grounded assistant.",
            "retrieval": {"chunk_size": 400, "overlap": 40, "top_k": 2},
            "tools": [],
            "output_contract": {
                "refusal_phrase": "I cannot answer this.",
                "grounded_only": True,
            },
        }
        index = build_index(CORPUS, chunk_size=400, overlap=40)
        fake_llm = FakeLLM(["Found in north archive."])
        result = answer_question("AlphaQuartz", agent, index, llm=fake_llm)

        self.assertEqual(result["answer"], "Found in north archive.")
        self.assertGreater(len(result["retrieved_chunks"]), 0)
        first = result["retrieved_chunks"][0]
        self.assertIn("source", first)
        self.assertIn("index", first)
        self.assertIn("score", first)

    def test_chat_handles_no_matching_chunks(self):
        agent = {
            "system_prompt": "Grounded assistant.",
            "retrieval": {"chunk_size": 400, "overlap": 40, "top_k": 2},
            "tools": [],
            "output_contract": {
                "refusal_phrase": "I cannot answer this.",
                "grounded_only": True,
            },
        }
        index = build_index(CORPUS, chunk_size=400, overlap=40)
        fake_llm = FakeLLM(["I cannot answer this."])
        result = answer_question("zzzznonexistenttoken", agent, index, llm=fake_llm)
        self.assertEqual(result["retrieved_chunks"], [])
        formatted = format_response(result)
        self.assertIn("(none)", formatted)

    def test_invalid_agent_raises_chat_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "agent.json"
            bad_path.write_text(json.dumps({"system_prompt": ""}), encoding="utf-8")
            with self.assertRaises(ChatError):
                load_agent(bad_path)

    def test_no_domain_terms_in_chat_code(self):
        source = Path(__file__).resolve().parents[1].joinpath("chat.py").read_text(encoding="utf-8")
        for term in ("alphaquartz", "mapleledger", "kiteviolet", "cedarprism"):
            self.assertNotIn(term, source)


if __name__ == "__main__":
    unittest.main()
