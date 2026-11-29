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
_VALID_TYPES = ("answerable", "out_of_scope", "edge_case")
REQUIRED_FIELDS = ("id", "type", "question", "source_doc", "expected_facts", "must_refuse")
DEFAULT_TYPE_COUNTS = {
    "answerable": 12,
    "out_of_scope": 8,
    "edge_case": 6,
}
# Request at most this many cases per individual LLM call to avoid truncation on small models.
_BATCH_SIZE = 4
# Hard cap on focused document text included in a prompt (chars), to keep prompt tokens manageable.
_DOC_CHAR_LIMIT = 3500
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


def normalize_question(question: str) -> str:
    """Normalize question text for deduplication."""
    return re.sub(r"\s+", " ", question.strip().lower())


def validate_case(case: dict, doc_texts: dict[str, str]) -> tuple[bool, str | None]:
    """Validate a single eval case. Expected facts must be verbatim substrings."""
    if not isinstance(case, dict):
        return False, "case must be a JSON object"
    for field in REQUIRED_FIELDS:
        if field not in case:
            return False, f"missing required field '{field}'"
    if case["type"] not in _VALID_TYPES:
        return False, f"invalid type '{case['type']}'; expected one of {set(_VALID_TYPES)}"
    if not isinstance(case["question"], str) or not case["question"].strip():
        return False, "question must be a non-empty string"
    if not isinstance(case["must_refuse"], bool):
        return False, "must_refuse must be a boolean"

    if case["must_refuse"]:
        if case["source_doc"] is not None:
            return False, "source_doc must be null when must_refuse is true"
        if not isinstance(case["expected_facts"], list) or case["expected_facts"]:
            return False, "expected_facts must be [] when must_refuse is true"
        return True, None

    # Answerable or non-refusal edge case: must have source_doc and expected_facts
    source_doc = case.get("source_doc")
    if not isinstance(source_doc, str) or source_doc not in doc_texts:
        return False, f"source_doc '{source_doc}' not found in documents {list(doc_texts.keys())}"

    expected_facts = case.get("expected_facts")
    if not isinstance(expected_facts, list) or not expected_facts:
        return False, "expected_facts must be a non-empty list of strings for answerable cases"

    doc_content = doc_texts[source_doc]
    norm_doc = re.sub(r"\s+", " ", doc_content)
    for fact in expected_facts:
        if not isinstance(fact, str) or not fact.strip():
            return False, "each expected_fact must be a non-empty string"
        norm_fact = re.sub(r"\s+", " ", fact.strip())
        if norm_fact not in norm_doc:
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


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _request_type_cases(
    client,
    prompt_template: str,
    case_type: str,
    count: int,
    reqs_summary: str,
    docs_summary: str,
    avoid_questions: list[str],
    seed: int = 0,
) -> list:
    avoid_block = ""
    if avoid_questions:
        listed = "\n".join(f"- {q}" for q in avoid_questions)
        avoid_block = f"Do NOT repeat or reword any of these already-generated questions:\n{listed}"
    user_prompt = (
        prompt_template
        .replace("<<CASE_TYPE>>", case_type)
        .replace("<<COUNT>>", str(count))
        .replace("<<AVOID_QUESTIONS>>", avoid_block)
        .replace("<<REQUIREMENTS>>", reqs_summary)
        .replace("<<DOCUMENTS>>", docs_summary)
    )
    raw_response = client.chat(
        [
            {"role": "system", "content": "Return only a JSON object with a 'cases' array. No markdown."},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        seed=seed,
    )
    try:
        parsed = _parse_json(raw_response)
    except EvalGenError:
        # Truncated or malformed JSON from the model — return empty so caller can retry/log
        return []
    raw_cases = parsed.get("cases", [])
    if not isinstance(raw_cases, list):
        return []
    return raw_cases


def generate_cases(requirements_path, docs_dir, run_id, runs_dir="runs",
                   llm=None, min_cases=MIN_CASES, type_counts=None) -> dict:
    """Generate eval cases per type, deduplicate, filter by substring match, split, and freeze."""
    _check_run_id(run_id)
    requirements = _read_json(requirements_path)
    doc_texts = load_document_texts(docs_dir)
    client = llm if llm is not None else LLMClient(run_id=run_id, runs_dir=runs_dir)

    evals_dir = Path(runs_dir) / run_id / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)
    discarded_path = evals_dir / "discarded.jsonl"
    shortfalls_path = evals_dir / "shortfalls.jsonl"
    for log_path in (discarded_path, shortfalls_path):
        if log_path.exists():
            log_path.unlink()

    targets = dict(type_counts) if type_counts is not None else dict(DEFAULT_TYPE_COUNTS)
    all_valid = []
    all_discarded = []
    shortfalls = []
    seen_questions: set[str] = set()
    counts_by_type: dict[str, int] = {t: 0 for t in _VALID_TYPES}

    doc_names = list(doc_texts.keys())
    focus_names = [n for n in doc_names if n.lower() != "brief.txt"] or doc_names
    full_reqs_summary = json.dumps({
        "scope": requirements.get("scope"),
        "audience": requirements.get("audience"),
        "tone": requirements.get("tone"),
        "must_answer": requirements.get("must_answer", []),
        "must_refuse": requirements.get("must_refuse", []),
    }, indent=2)
    doc_reqs_summary = json.dumps({
        "scope": requirements.get("scope"),
        "audience": requirements.get("audience"),
        "tone": requirements.get("tone"),
    }, indent=2)
    prompt_template = (_PROMPTS / "generate.md").read_text(encoding="utf-8")

    for case_type in _VALID_TYPES:
        target = targets.get(case_type, 0)
        if target <= 0:
            continue

        reqs_summary = full_reqs_summary if case_type == "out_of_scope" else doc_reqs_summary

        type_valid = []
        avoid_list: list[str] = []

        # Rotate focus across documents in batches of _BATCH_SIZE so each call stays small
        # and covers different source files. Stop once every document is tried and at most
        # 2 consecutive rounds make no progress.
        consecutive_no_progress = 0
        round_idx = 0
        while len(type_valid) < target and (round_idx < len(focus_names) or consecutive_no_progress < 2):
            focus_name = focus_names[round_idx % len(focus_names)]
            other_names = [n for n in focus_names if n != focus_name]
            docs_summary = (
                f"All available documents: {', '.join(focus_names)}\n\n"
                f"Focus on this document for this batch (other documents: {', '.join(other_names) or 'none'}):\n"
                f"--- Document: {focus_name} ---\n{doc_texts[focus_name].strip()[:_DOC_CHAR_LIMIT]}"
            )
            current_seed = round_idx
            round_idx += 1
            batch_cap = 8 if case_type == "out_of_scope" else _BATCH_SIZE
            needed = min(target - len(type_valid), batch_cap)
            try:
                raw_cases = _request_type_cases(
                    client, prompt_template, case_type, needed, reqs_summary, docs_summary, avoid_list,
                    seed=current_seed,
                )
            except EvalGenError:
                consecutive_no_progress += 1
                continue

            # Accept cases of the requested type (and any items without a type for filter_cases to log)
            batch = [
                c for c in raw_cases
                if not (isinstance(c, dict) and c.get("type") in _VALID_TYPES and c.get("type") != case_type)
            ]
            valid, discarded = filter_cases(batch, doc_texts, discarded_path)
            all_discarded.extend(discarded)

            new_this_round = 0
            for case in valid:
                norm_q = normalize_question(case["question"])
                if norm_q in seen_questions:
                    item = {"case": case, "reason": "duplicate question"}
                    all_discarded.append(item)
                    _append_jsonl(discarded_path, item)
                else:
                    seen_questions.add(norm_q)
                    avoid_list.append(case["question"])
                    type_valid.append(case)
                    new_this_round += 1
                    if len(type_valid) >= target:
                        break

            if new_this_round == 0:
                consecutive_no_progress += 1
            else:
                consecutive_no_progress = 0

        if len(type_valid) < target:
            shortfall_entry = {
                "type": case_type,
                "requested": target,
                "actual": len(type_valid),
                "shortfall": target - len(type_valid),
            }
            shortfalls.append(shortfall_entry)
            _append_jsonl(shortfalls_path, shortfall_entry)

        counts_by_type[case_type] = len(type_valid)
        all_valid.extend(type_valid)

    if len(all_valid) < min_cases:
        raise EvalGenError(
            f"generated only {len(all_valid)} valid cases (discarded {len(all_discarded)}); "
            f"needed at least {min_cases}"
        )

    split_result = split_and_freeze(all_valid, run_id, runs_dir=runs_dir)
    return {
        "total_valid": len(all_valid),
        "total_discarded": len(all_discarded),
        "type_counts": counts_by_type,
        "shortfalls": shortfalls,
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
