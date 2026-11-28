"""Eval generator for ForgeAI. Generates at least 20 eval cases from requirements and documents.

Every expected key fact must be a verbatim substring of its source document.
Cases failing this are discarded and logged to runs/<run-id>/evals/discarded.jsonl.
The valid cases are split into train and holdout sets. The holdout set is frozen
to runs/<run-id>/evals/holdout.json with a SHA-256 hash recorded in manifest.json.
The optimizer must never read the holdout set.
"""
import argparse
import hashlib
import json
import logging
import re
import sys
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from forgeai.llm import LLMClient

MIN_CASES = 20
_VALID_TYPES = {"answerable", "out_of_scope", "edge_case"}
_PROMPTS = Path(__file__).resolve().parents[1] / "prompts" / "evalgen"
_LOADABLE = {".txt", ".md", ".csv", ".pdf"}


class EvalGenError(Exception):
    """Evaluation cases cannot be generated, validated, or split."""


def load_document_texts(docs_dir) -> dict[str, str]:
    """Read full text of every supported document in docs_dir. Key is file name."""
    folder = Path(docs_dir)
    if not folder.is_dir():
        raise EvalGenError(f"document folder not found: {folder}")
    doc_texts = {}
    for path in sorted(folder.iterdir(), key=lambda item: item.name.lower()):
        if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in _LOADABLE:
            suffix = path.suffix.lower()
            if suffix in (".txt", ".md"):
                doc_texts[path.name] = path.read_text(encoding="utf-8")
            elif suffix == ".csv":
                doc_texts[path.name] = path.read_text(encoding="utf-8")
            elif suffix == ".pdf":
                doc_texts[path.name] = _extract_pdf_text(path)
    if not doc_texts:
        raise EvalGenError(f"no loadable documents in {docs_dir}")
    return doc_texts


def _extract_pdf_text(path: Path) -> str:
    logger = logging.getLogger("pypdf")
    previous = logger.level
    logger.setLevel(logging.CRITICAL)
    try:
        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        return "\n\n".join(p for p in pages if p)
    except (PdfReadError, OSError) as exc:
        raise EvalGenError(f"could not read PDF {path}: {exc}") from exc
    finally:
        logger.setLevel(previous)


def validate_case(case: dict, doc_texts: dict[str, str]) -> tuple[bool, str | None]:
    """Validate a single eval case. Expected facts must be verbatim substrings."""
    if not isinstance(case, dict):
        return False, "case must be a JSON object"
    for field in ("id", "type", "question", "must_refuse"):
        if field not in case:
            return False, f"missing required field '{field}'"
    if case["type"] not in _VALID_TYPES:
        return False, f"invalid type '{case['type']}'; expected one of {_VALID_TYPES}"
    if not isinstance(case["question"], str) or not case["question"].strip():
        return False, "question must be a non-empty string"
    if not isinstance(case["must_refuse"], bool):
        return False, "must_refuse must be a boolean"

    if case["must_refuse"]:
        return True, None

    # Answerable or non-refusal edge case: must have source_doc and expected_facts
    source_doc = case.get("source_doc")
    if not isinstance(source_doc, str) or source_doc not in doc_texts:
        return False, f"source_doc '{source_doc}' not found in documents {list(doc_texts.keys())}"

    expected_facts = case.get("expected_facts")
    if not isinstance(expected_facts, list) or not expected_facts:
        return False, "expected_facts must be a non-empty list of strings for answerable cases"

    doc_content = doc_texts[source_doc]
    for fact in expected_facts:
        if not isinstance(fact, str) or not fact.strip():
            return False, "each expected_fact must be a non-empty string"
        if fact not in doc_content:
            return False, f"expected_fact {fact!r} is not a verbatim substring of source document '{source_doc}'"

    return True, None


def filter_cases(cases: list[dict], doc_texts: dict[str, str],
                 discarded_path: Path | None = None) -> tuple[list[dict], list[dict]]:
    """Filter cases by verbatim substring check. Discarded cases are logged."""
    valid_cases = []
    discarded = []
    for case in cases:
        is_valid, reason = validate_case(case, doc_texts)
        if is_valid:
            valid_cases.append(case)
        else:
            item = {"case": case, "reason": reason}
            discarded.append(item)
            if discarded_path is not None:
                discarded_path.parent.mkdir(parents=True, exist_ok=True)
                with discarded_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(item) + "\n")
    return valid_cases, discarded


def split_and_freeze(cases: list[dict], run_id: str, runs_dir="runs") -> dict:
    """Deterministically split cases into train and holdout, and freeze holdout with a hash."""
    _check_run_id(run_id)
    if len(cases) < MIN_CASES:
        raise EvalGenError(f"need at least {MIN_CASES} valid cases, got {len(cases)}")

    # Deterministic stratified split by type to ensure representative sets
    by_type = {}
    for case in cases:
        by_type.setdefault(case["type"], []).append(case)

    train = []
    holdout = []
    for case_type in sorted(by_type.keys()):
        type_cases = sorted(by_type[case_type], key=lambda c: str(c.get("id", "")))
        for idx, case in enumerate(type_cases):
            if idx % 2 == 0:
                train.append(case)
            else:
                holdout.append(case)

    evals_dir = Path(runs_dir) / run_id / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)

    train_path = evals_dir / "train.json"
    holdout_path = evals_dir / "holdout.json"
    manifest_path = evals_dir / "manifest.json"

    train_path.write_text(json.dumps(train, indent=2) + "\n", encoding="utf-8")
    holdout_raw = json.dumps(holdout, indent=2) + "\n"
    holdout_path.write_text(holdout_raw, encoding="utf-8")

    holdout_hash = hashlib.sha256(holdout_raw.encode("utf-8")).hexdigest()

    manifest = {
        "run_id": run_id,
        "total_cases": len(cases),
        "train_count": len(train),
        "holdout_count": len(holdout),
        "holdout_hash": holdout_hash,
        "train_ids": [c["id"] for c in train],
        "holdout_ids": [c["id"] for c in holdout],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "train": train,
        "holdout": holdout,
        "train_count": len(train),
        "holdout_count": len(holdout),
        "holdout_hash": holdout_hash,
        "manifest": manifest,
    }


def generate_cases(requirements_path, docs_dir, run_id, runs_dir="runs",
                   llm=None, min_cases=MIN_CASES) -> dict:
    """Generate eval cases, filter them by substring match, split, and freeze."""
    _check_run_id(run_id)
    requirements = _read_json(requirements_path)
    doc_texts = load_document_texts(docs_dir)
    client = llm if llm is not None else LLMClient(run_id=run_id, runs_dir=runs_dir)

    evals_dir = Path(runs_dir) / run_id / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)
    discarded_path = evals_dir / "discarded.jsonl"

    all_valid = []
    all_discarded = []

    # Prepare document texts summary for the prompt
    docs_summary = "\n\n".join(
        f"--- Document: {name} ---\n{content.strip()}"
        for name, content in doc_texts.items()
    )
    reqs_summary = json.dumps({
        "scope": requirements.get("scope"),
        "audience": requirements.get("audience"),
        "tone": requirements.get("tone"),
        "must_answer": requirements.get("must_answer", []),
        "must_refuse": requirements.get("must_refuse", []),
    }, indent=2)

    prompt_text = (_PROMPTS / "generate.md").read_text(encoding="utf-8")
    user_prompt = prompt_text.replace("<<REQUIREMENTS>>", reqs_summary).replace("<<DOCUMENTS>>", docs_summary)

    # Request cases from LLM
    raw_response = client.chat(
        [
            {"role": "system", "content": "Return only a JSON object with a 'cases' array. No markdown."},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        seed=0,
    )
    parsed = _parse_json(raw_response)
    raw_cases = parsed.get("cases", [])
    if not isinstance(raw_cases, list):
        raise EvalGenError("model did not return a 'cases' list")

    valid, discarded = filter_cases(raw_cases, doc_texts, discarded_path)
    all_valid.extend(valid)
    all_discarded.extend(discarded)

    if len(all_valid) < min_cases:
        raise EvalGenError(
            f"generated only {len(all_valid)} valid cases (discarded {len(all_discarded)}); "
            f"needed at least {min_cases}"
        )

    split_result = split_and_freeze(all_valid, run_id, runs_dir=runs_dir)
    return {
        "total_valid": len(all_valid),
        "total_discarded": len(all_discarded),
        **split_result,
    }


def _read_json(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvalGenError(f"could not read requirements: {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise EvalGenError("requirements must be a JSON object")
    return data


def _parse_json(text: str) -> dict:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < start:
        raise EvalGenError("model did not return a JSON object")
    try:
        data = json.loads(stripped[start:end + 1])
    except json.JSONDecodeError as exc:
        raise EvalGenError(f"model returned invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise EvalGenError("model did not return a JSON object")
    return data


def _check_run_id(run_id: str) -> None:
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise EvalGenError("run_id must be a single path segment")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate and freeze evaluation cases for a run.")
    parser.add_argument("--requirements", type=Path, required=True, help="requirements.json from intake.")
    parser.add_argument("--docs", type=Path, required=True, help="Document folder.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--min-cases", type=int, default=MIN_CASES)
    args = parser.parse_args(argv)
    try:
        result = generate_cases(
            args.requirements, args.docs, args.run_id,
            runs_dir=args.runs_dir, min_cases=args.min_cases,
        )
        print(f"Generated {result['total_valid']} valid cases ({result['train_count']} train, {result['holdout_count']} holdout).")
        print(f"Holdout hash: {result['holdout_hash']}")
        return 0
    except EvalGenError as exc:
        print(f"evalgen failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
