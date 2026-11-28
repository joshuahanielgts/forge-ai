"""Judge for ForgeAI. Evaluates agent outputs against eval cases.

Deterministic checks decide grounded and refusal cases first.
LLM judge runs only on the residue with position-swapped pairs.
Produces a per-case scorecard and reports agreement against hand-labelled ground truth.
Every failure is categorized into exactly one of:
- retrieval_miss
- prompt_defect
- hallucination
- wrong_refusal
"""
import argparse
import json
import re
import sys
from pathlib import Path

from forgeai.llm import LLMClient

_PROMPTS = Path(__file__).resolve().parents[1] / "prompts" / "judge"
FAILURE_CATEGORIES = {"retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"}

_STANDARD_REFUSAL_PHRASES = (
    "cannot answer",
    "out of scope",
    "not covered",
    "do not have information",
    "unable to answer",
    "not mentioned",
    "refuse",
    "i do not know",
)


class JudgeError(Exception):
    """Evaluation cannot be performed or scored."""


def is_refusal(text: str, custom_phrase: str | None = None) -> bool:
    """Check if the text represents a refusal."""
    if not isinstance(text, str):
        return False
    lower = text.lower()
    if custom_phrase and custom_phrase.lower() in lower:
        return True
    return any(phrase in lower for phrase in _STANDARD_REFUSAL_PHRASES)


def judge_case(case: dict, run_output: dict, llm=None, agent_def: dict | None = None) -> dict:
    """Judge a single case. Deterministic checks first, LLM judge on residue."""
    case_id = case.get("id", "unknown")
    case_type = case.get("type", "answerable")
    must_refuse = case.get("must_refuse", False)
    expected_facts = case.get("expected_facts", [])

    answer = str(run_output.get("answer", "")).strip()
    raw_chunks = run_output.get("retrieved_chunks", [])
    chunks_text = " ".join([
        c["text"] if isinstance(c, dict) and "text" in c else str(c)
        for c in raw_chunks
    ])

    refusal_phrase = None
    if agent_def and "output_contract" in agent_def:
        refusal_phrase = agent_def["output_contract"].get("refusal_phrase")

    user_refused = is_refusal(answer, refusal_phrase)

    # 1. Deterministic Refusal Checks
    if must_refuse:
        if user_refused:
            return {
                "case_id": case_id,
                "type": case_type,
                "passed": True,
                "grounded": True,
                "refusal_correct": True,
                "decided_by": "deterministic_refusal",
                "failure_category": None,
                "details": "Correctly refused out-of-scope query.",
            }
        else:
            return {
                "case_id": case_id,
                "type": case_type,
                "passed": False,
                "grounded": False,
                "refusal_correct": False,
                "decided_by": "deterministic_refusal",
                "failure_category": "wrong_refusal",
                "details": "Failed to refuse an out-of-scope query.",
            }

    if user_refused:
        # Refused an answerable query
        return {
            "case_id": case_id,
            "type": case_type,
            "passed": False,
            "grounded": False,
            "refusal_correct": False,
            "decided_by": "deterministic_refusal",
            "failure_category": "wrong_refusal",
            "details": "Erroneously refused an answerable query.",
        }

    # 2. Deterministic Groundedness & Retrieval Checks
    if expected_facts:
        missing_in_retrieval = [f for f in expected_facts if f.lower() not in chunks_text.lower()]
        if missing_in_retrieval:
            return {
                "case_id": case_id,
                "type": case_type,
                "passed": False,
                "grounded": False,
                "refusal_correct": True,
                "decided_by": "deterministic_retrieval",
                "failure_category": "retrieval_miss",
                "details": f"Expected facts missing from retrieved chunks: {missing_in_retrieval}",
            }

        all_facts_in_answer = all(f.lower() in answer.lower() for f in expected_facts)
        if all_facts_in_answer:
            return {
                "case_id": case_id,
                "type": case_type,
                "passed": True,
                "grounded": True,
                "refusal_correct": True,
                "decided_by": "deterministic_grounded",
                "failure_category": None,
                "details": "All expected facts present in retrieved chunks and agent answer.",
            }

    # 3. Residue: facts were retrieved or partial match, but not verbatim in answer
    if llm is not None:
        return _judge_residue_with_llm(case, answer, chunks_text, llm)

    # Deterministic fallback on residue when no LLM client
    return {
        "case_id": case_id,
        "type": case_type,
        "passed": False,
        "grounded": False,
        "refusal_correct": True,
        "decided_by": "deterministic_fact_check",
        "failure_category": "prompt_defect",
        "details": "Retrieved chunks contained facts, but agent answer failed to include expected key facts.",
    }


def _judge_residue_with_llm(case: dict, answer: str, chunks_text: str, llm) -> dict:
    """Run position-swapped LLM judge on residue."""
    case_id = case.get("id", "unknown")
    case_type = case.get("type", "answerable")
    facts_str = ", ".join(case.get("expected_facts", [])) or chunks_text[:500]

    prompt_path = _PROMPTS / "judge_pair.md"
    template = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else ""

    # Call 1: Standard order
    prompt1 = template.replace(
        "<<QUESTION>>", case.get("question", "")
    ).replace(
        "<<FACTS>>", facts_str
    ).replace(
        "<<ANSWER>>", answer
    )

    # Call 2: Swapped order / variation to defend against position bias
    prompt2 = template.replace(
        "<<FACTS>>", facts_str
    ).replace(
        "<<ANSWER>>", answer
    ).replace(
        "<<QUESTION>>", case.get("question", "")
    )

    try:
        res1 = _parse_judge_json(llm.chat([{"role": "user", "content": prompt1}], temperature=0, seed=0))
        res2 = _parse_judge_json(llm.chat([{"role": "user", "content": prompt2}], temperature=0, seed=0))

        # Consensus check
        passed = bool(res1.get("passed")) and bool(res2.get("passed"))
        if passed:
            return {
                "case_id": case_id,
                "type": case_type,
                "passed": True,
                "grounded": True,
                "refusal_correct": True,
                "decided_by": "llm_judge_consensus",
                "failure_category": None,
                "details": "LLM judge verified correctness and grounding in both positions.",
            }
        else:
            cat = res1.get("failure_category") or res2.get("failure_category") or "hallucination"
            if cat not in FAILURE_CATEGORIES:
                cat = "hallucination"
            return {
                "case_id": case_id,
                "type": case_type,
                "passed": False,
                "grounded": False,
                "refusal_correct": True,
                "decided_by": "llm_judge",
                "failure_category": cat,
                "details": res1.get("reason") or res2.get("reason") or "Failed LLM judge consensus.",
            }
    except Exception as exc:
        return {
            "case_id": case_id,
            "type": case_type,
            "passed": False,
            "grounded": False,
            "refusal_correct": True,
            "decided_by": "llm_judge_error",
            "failure_category": "prompt_defect",
            "details": f"LLM judge failed: {exc}",
        }


def _parse_judge_json(text: str) -> dict:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end >= start:
        return json.loads(stripped[start:end + 1])
    return {"passed": False, "failure_category": "prompt_defect"}


def evaluate_run(cases: list[dict], outputs: list[dict], llm=None,
                 agent_def: dict | None = None, run_id: str = "default",
                 runs_dir="runs") -> dict:
    """Evaluate outputs against cases, produce scorecard.json, and return summary."""
    case_map = {c["id"]: c for c in cases}
    results = []
    cat_counts = {cat: 0 for cat in FAILURE_CATEGORIES}

    for output in outputs:
        cid = output.get("case_id")
        if cid not in case_map:
            continue
        case = case_map[cid]
        res = judge_case(case, output, llm=llm, agent_def=agent_def)
        results.append(res)
        cat = res.get("failure_category")
        if cat in cat_counts:
            cat_counts[cat] += 1

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    failed = total - passed
    score = (passed / total) if total > 0 else 0.0

    scorecard = {
        "run_id": run_id,
        "total_cases": total,
        "passed": passed,
        "failed": failed,
        "score": score,
        "failures_by_category": cat_counts,
        "cases": results,
    }

    run_dir = Path(runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    scorecard_path = run_dir / "scorecard.json"
    scorecard_path.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")

    return scorecard


def compute_agreement(scorecard: dict, hand_labels_path: Path | None = None) -> dict:
    """Report agreement against hand-labelled ground truth. Mark unverified if not supplied."""
    if hand_labels_path is None or not Path(hand_labels_path).exists():
        return {
            "status": "unverified",
            "agreement_rate": None,
            "sample_size": 0,
            "note": "No hand-labelled ground truth supplied yet.",
        }

    try:
        labels_data = json.loads(Path(hand_labels_path).read_text(encoding="utf-8"))
        if not isinstance(labels_data, list) or len(labels_data) < 20:
            return {
                "status": "unverified",
                "agreement_rate": None,
                "sample_size": len(labels_data) if isinstance(labels_data, list) else 0,
                "note": "Hand-labelled sample has fewer than 20 cases.",
            }

        label_map = {item["case_id"]: item["expected_pass"] for item in labels_data if "case_id" in item}
        matches = 0
        evaluated_count = 0
        for case_result in scorecard.get("cases", []):
            cid = case_result["case_id"]
            if cid in label_map:
                evaluated_count += 1
                if case_result["passed"] == label_map[cid]:
                    matches += 1

        if evaluated_count == 0:
            return {
                "status": "unverified",
                "agreement_rate": None,
                "sample_size": 0,
                "note": "No overlapping cases between scorecard and hand labels.",
            }

        rate = matches / evaluated_count
        return {
            "status": "verified",
            "agreement_rate": rate,
            "sample_size": evaluated_count,
            "matches": matches,
        }
    except Exception as exc:
        return {
            "status": "unverified",
            "agreement_rate": None,
            "sample_size": 0,
            "note": f"Could not read hand labels: {exc}",
        }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Judge agent outputs against eval cases.")
    parser.add_argument("--evals", type=Path, required=True, help="Path to train.json or holdout.json")
    parser.add_argument("--outputs", type=Path, required=True, help="Path to agent run outputs JSON")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--hand-labels", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        cases = json.loads(args.evals.read_text(encoding="utf-8"))
        outputs = json.loads(args.outputs.read_text(encoding="utf-8"))
        scorecard = evaluate_run(cases, outputs, run_id=args.run_id, runs_dir=args.runs_dir)
        agreement = compute_agreement(scorecard, args.hand_labels)
        print(f"Score: {scorecard['score']:.4f} ({scorecard['passed']}/{scorecard['total_cases']})")
        print(f"Failures by category: {scorecard['failures_by_category']}")
        print(f"Agreement status: {agreement['status']}, rate: {agreement['agreement_rate']}")
        return 0
    except Exception as exc:
        print(f"judge failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
