"""Agent generator for ForgeAI. Produces runs/<run-id>/agent.json with declarative agent configuration.

Tools must be a subset of tools.registry.REGISTRY and must be justified by requirements.
An agent that attaches an unjustified tool fails validation.
"""
import argparse
import json
import re
import sys
from pathlib import Path

from forgeai.intake import inspect_folder
from forgeai.llm import LLMClient
from tools.registry import REGISTRY

_PROMPTS = Path(__file__).resolve().parents[1] / "prompts" / "generator"


class GeneratorError(Exception):
    """The agent definition cannot be generated or validated."""


class ValidationError(GeneratorError):
    """The agent definition violates the schema or attaches an unjustified tool."""


def get_justified_tools(requirements: dict) -> set[str]:
    """Determine the subset of registry tools justified by the requirements and inventory."""
    justified = set()
    explicit = requirements.get("tools") or []
    for tool in explicit:
        if tool in REGISTRY:
            justified.add(tool)

    # Check document inventory for CSV
    for doc in requirements.get("document_inventory", []):
        doc_type = str(doc.get("type", "")).lower()
        name = str(doc.get("name", "")).lower()
        if doc_type == "csv" or name.endswith(".csv"):
            justified.add("csv_lookup")

    # Check textual requirements for tool triggers
    text_corpus = " ".join([
        str(requirements.get("scope", "")),
        str(requirements.get("brief", "")),
        " ".join(str(item) for item in requirements.get("must_answer", [])),
    ]).lower()

    if any(kw in text_corpus for kw in ("calculate", "calculation", "arithmetic", "math", "total", "sum", "multiply")):
        justified.add("calculator")
    if any(kw in text_corpus for kw in ("today", "current date", "current_date", "calendar", "current time")):
        justified.add("current_date")
    if any(kw in text_corpus for kw in ("weather", "temperature", "forecast", "precipitation", "climate")):
        justified.add("weather")
    if any(kw in text_corpus for kw in ("csv", "tabular", "spreadsheet")):
        justified.add("csv_lookup")

    return justified


def validate_agent(agent: dict, requirements: dict | None = None) -> None:
    """Validate an agent definition against the schema and tool justification rules."""
    if not isinstance(agent, dict):
        raise ValidationError("agent definition must be a JSON object")

    # 1. System prompt
    system_prompt = agent.get("system_prompt")
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValidationError("system_prompt must be a non-empty string")

    # 2. Retrieval configuration
    retrieval = agent.get("retrieval")
    if not isinstance(retrieval, dict):
        raise ValidationError("retrieval must be an object")
    chunk_size = retrieval.get("chunk_size")
    overlap = retrieval.get("overlap")
    top_k = retrieval.get("top_k")

    if not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValidationError("retrieval.chunk_size must be a positive integer")
    if not isinstance(overlap, int) or overlap < 0 or overlap >= chunk_size:
        raise ValidationError("retrieval.overlap must be an integer >= 0 and < chunk_size")
    if not isinstance(top_k, int) or top_k <= 0:
        raise ValidationError("retrieval.top_k must be a positive integer")

    # 3. Tools
    tools = agent.get("tools")
    if not isinstance(tools, list):
        raise ValidationError("tools must be a list of strings")

    for tool in tools:
        if not isinstance(tool, str):
            raise ValidationError(f"tool name must be a string, got {tool!r}")
        if tool not in REGISTRY:
            raise ValidationError(f"unknown tool '{tool}'; must be in registry {list(REGISTRY.keys())}")

    # Tool justification check against requirements
    if requirements is not None:
        justified = get_justified_tools(requirements)
        for tool in tools:
            if tool not in justified:
                raise ValidationError(
                    f"unjustified tool '{tool}': no requirement or document justifies this tool"
                )

    # 4. Output contract
    contract = agent.get("output_contract")
    if not isinstance(contract, dict):
        raise ValidationError("output_contract must be an object")
    if "refusal_phrase" not in contract or not isinstance(contract["refusal_phrase"], str):
        raise ValidationError("output_contract.refusal_phrase must be a string")
    if "grounded_only" not in contract or not isinstance(contract["grounded_only"], bool):
        raise ValidationError("output_contract.grounded_only must be a boolean")


def generate_agent(requirements_path, docs_dir, run_id, runs_dir="runs", llm=None) -> dict:
    """Generate and validate an agent definition, writing runs/<run-id>/agent.json."""
    _check_run_id(run_id)
    requirements = _read_json(requirements_path)
    inventory = inspect_folder(docs_dir)
    # Ensure document_inventory is in requirements for tool justification checking
    if "document_inventory" not in requirements:
        requirements["document_inventory"] = inventory

    client = llm if llm is not None else LLMClient(run_id=run_id, runs_dir=runs_dir)

    prompt_template = (_PROMPTS / "generate.md").read_text(encoding="utf-8")
    user_prompt = prompt_template.replace(
        "<<REQUIREMENTS>>", json.dumps(requirements, indent=2)
    ).replace(
        "<<INVENTORY>>", json.dumps(inventory, indent=2)
    )

    raw_response = client.chat(
        [
            {"role": "system", "content": "Return only a JSON object for agent.json. No markdown."},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        seed=0,
    )
    agent = _parse_json(raw_response)

    # Validate against schema and requirements
    validate_agent(agent, requirements)

    # Write out agent.json
    run_dir = Path(runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    agent_path = run_dir / "agent.json"
    agent_path.write_text(json.dumps(agent, indent=2) + "\n", encoding="utf-8")

    return agent


def _read_json(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GeneratorError(f"could not read requirements: {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise GeneratorError("requirements must be a JSON object")
    return data


def _parse_json(text: str) -> dict:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < start:
        raise GeneratorError("model did not return a JSON object")
    try:
        data = json.loads(stripped[start:end + 1])
    except json.JSONDecodeError as exc:
        raise GeneratorError(f"model returned invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise GeneratorError("model did not return a JSON object")
    return data


def _check_run_id(run_id: str) -> None:
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise GeneratorError("run_id must be a single path segment")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate and validate an agent definition.")
    parser.add_argument("--requirements", type=Path, required=True, help="requirements.json from intake.")
    parser.add_argument("--docs", type=Path, required=True, help="Document folder.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args(argv)
    try:
        agent = generate_agent(args.requirements, args.docs, args.run_id, runs_dir=args.runs_dir)
        print(f"Generated valid agent definition for {args.run_id}.")
        print(f"Attached tools: {agent.get('tools', [])}")
        return 0
    except GeneratorError as exc:
        print(f"generator failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
