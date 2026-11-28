"""Tests for Stage 5: agent generator."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from forgeai.generator import (  # noqa: E402
    ValidationError,
    generate_agent,
    get_justified_tools,
    validate_agent,
)

FIXTURES = Path(__file__).parent / "fixtures"
CORPUS = FIXTURES / "corpus"


class FakeLLM:
    def __init__(self, agent_dict):
        self.agent_dict = agent_dict
        self.calls = []

    def chat(self, messages, temperature=0, seed=0):
        self.calls.append({"messages": messages, "temperature": temperature, "seed": seed})
        return json.dumps(self.agent_dict)


class SchemaValidationTests(unittest.TestCase):
    def test_valid_agent_passes(self):
        agent = {
            "system_prompt": "You are a helpful assistant.",
            "retrieval": {
                "chunk_size": 500,
                "overlap": 50,
                "top_k": 3,
            },
            "tools": [],
            "output_contract": {
                "refusal_phrase": "I cannot answer this question.",
                "grounded_only": True,
            },
        }
        # Should not raise
        validate_agent(agent)

    def test_missing_system_prompt_fails(self):
        agent = {
            "system_prompt": "",
            "retrieval": {"chunk_size": 500, "overlap": 50, "top_k": 3},
            "tools": [],
            "output_contract": {"refusal_phrase": "No", "grounded_only": True},
        }
        with self.assertRaises(ValidationError):
            validate_agent(agent)

    def test_invalid_retrieval_overlap_fails(self):
        agent = {
            "system_prompt": "Prompt",
            "retrieval": {"chunk_size": 100, "overlap": 150, "top_k": 3},
            "tools": [],
            "output_contract": {"refusal_phrase": "No", "grounded_only": True},
        }
        with self.assertRaises(ValidationError):
            validate_agent(agent)

    def test_unknown_tool_fails(self):
        agent = {
            "system_prompt": "Prompt",
            "retrieval": {"chunk_size": 100, "overlap": 20, "top_k": 3},
            "tools": ["super_magic_tool"],
            "output_contract": {"refusal_phrase": "No", "grounded_only": True},
        }
        with self.assertRaises(ValidationError):
            validate_agent(agent)


class ToolJustificationTests(unittest.TestCase):
    def test_unjustified_tool_fails_validation(self):
        requirements = {
            "scope": "A plain text query assistant.",
            "document_inventory": [{"name": "doc1.txt", "type": "txt"}],
            "must_answer": ["general facts"],
        }
        agent = {
            "system_prompt": "Prompt",
            "retrieval": {"chunk_size": 200, "overlap": 20, "top_k": 2},
            "tools": ["weather"],  # weather is completely unjustified
            "output_contract": {"refusal_phrase": "Refuse", "grounded_only": True},
        }
        with self.assertRaises(ValidationError) as ctx:
            validate_agent(agent, requirements)
        self.assertIn("unjustified tool 'weather'", str(ctx.exception))

    def test_csv_in_inventory_justifies_csv_lookup(self):
        requirements = {
            "scope": "Query tabular data.",
            "document_inventory": [{"name": "records.csv", "type": "csv"}],
            "must_answer": ["table queries"],
        }
        justified = get_justified_tools(requirements)
        self.assertIn("csv_lookup", justified)

        agent = {
            "system_prompt": "Prompt",
            "retrieval": {"chunk_size": 200, "overlap": 20, "top_k": 2},
            "tools": ["csv_lookup"],
            "output_contract": {"refusal_phrase": "Refuse", "grounded_only": True},
        }
        # Should pass without error
        validate_agent(agent, requirements)

    def test_math_requirement_justifies_calculator(self):
        requirements = {
            "scope": "Calculate quarterly costs.",
            "document_inventory": [{"name": "notes.txt", "type": "txt"}],
            "must_answer": ["total price calculation"],
        }
        justified = get_justified_tools(requirements)
        self.assertIn("calculator", justified)

        agent = {
            "system_prompt": "Prompt",
            "retrieval": {"chunk_size": 200, "overlap": 20, "top_k": 2},
            "tools": ["calculator"],
            "output_contract": {"refusal_phrase": "Refuse", "grounded_only": True},
        }
        validate_agent(agent, requirements)


class GenerateAgentEndToEndTests(unittest.TestCase):
    def test_generate_agent_writes_valid_json(self):
        agent_def = {
            "system_prompt": "Grounded assistant for sample documents.",
            "retrieval": {"chunk_size": 300, "overlap": 30, "top_k": 3},
            "tools": ["csv_lookup"],
            "output_contract": {"refusal_phrase": "I cannot answer this.", "grounded_only": True},
        }
        fake_llm = FakeLLM(agent_def)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reqs_path = root / "requirements.json"
            # CORPUS has samples.csv, which justifies csv_lookup
            reqs_path.write_text(json.dumps({
                "scope": "Explore archive samples",
                "must_answer": ["sample items"],
                "must_refuse": ["confidential matters"],
            }), encoding="utf-8")

            agent = generate_agent(reqs_path, CORPUS, run_id="agent_run1", runs_dir=root / "runs", llm=fake_llm)
            self.assertEqual(agent["tools"], ["csv_lookup"])
            written_agent_path = root / "runs" / "agent_run1" / "agent.json"
            self.assertTrue(written_agent_path.exists())
            loaded = json.loads(written_agent_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["system_prompt"], agent_def["system_prompt"])

    def test_no_domain_terms_in_generator_code(self):
        source = Path(__file__).resolve().parents[1].joinpath("forgeai", "generator.py").read_text(encoding="utf-8")
        for term in ("alphaquartz", "mapleledger", "kiteviolet", "cedarprism"):
            self.assertNotIn(term, source)


if __name__ == "__main__":
    unittest.main()
