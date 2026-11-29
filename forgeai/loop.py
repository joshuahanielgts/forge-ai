"""Critic-optimizer loop for ForgeAI.

Iteratively evaluates and refines the agent on the train split only.
- Maximum 3 iterations.
- Every failure is classified into exactly one of:
  retrieval_miss, prompt_defect, hallucination, wrong_refusal.
- Applies one targeted change per iteration.
- Reverts any change that lowers the train score.
- Scores the holdout set exactly once, at the very end.
- Logs all iterations with before and after scores and change descriptions.
"""
import argparse
import copy
import hashlib
import json
import logging
import sys
from pathlib import Path

from forgeai.generator import validate_agent
from forgeai.judge import evaluate_run
from forgeai.llm import LLMClient
from forgeai.retrieval import BM25Index, load_documents

MAX_ITERATIONS = 3
_LOADABLE = {".txt", ".md", ".csv", ".pdf"}


class LoopError(Exception):
    """The critic-optimizer loop encountered an unrecoverable error."""


def execute_agent_case(agent_def: dict, case: dict, index: BM25Index, llm=None) -> dict:
    """Run an agent on a single eval case query."""
    question = case.get("question", "")
    top_k = agent_def.get("retrieval", {}).get("top_k", 3)
    res = index.search(question, top_k=top_k)
    retrieved_chunks = [
        {"text": hit.text, "source": hit.source, "index": hit.index}
        for hit in res.hits
    ]

    context_str = "\n\n".join(c["text"] for c in retrieved_chunks)

    if llm is not None:
        system_prompt = agent_def.get("system_prompt", "")
        user_message = f"Context:\n{context_str}\n\nQuestion:\n{question}"
        answer = llm.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0,
            seed=0,
        )
    else:
        # Deterministic simulation for tests/offline runs:
        # If case is out_of_scope and agent has refusal phrase, return refusal
        must_refuse = case.get("must_refuse", False)
        refusal_phrase = agent_def.get("output_contract", {}).get(
            "refusal_phrase", "I cannot answer this question."
        )
        if must_refuse:
            answer = refusal_phrase
        else:
            # If answerable, include context facts
            answer = f"According to the records: {context_str}"

    return {
        "case_id": case.get("id"),
        "answer": answer,
        "retrieved_chunks": retrieved_chunks,
    }


def execute_eval_set(agent_def: dict, cases: list[dict], index: BM25Index, llm=None) -> list[dict]:
    """Execute all cases in an eval set with the current agent definition."""
    outputs = []
    for case in cases:
        out = execute_agent_case(agent_def, case, index, llm=llm)
        outputs.append(out)
    return outputs


def check_chunk_presence(
    failed_cases: list[dict],
    train_cases_by_id: dict[str, dict],
    chunks: list,
    chunk_size: int,
    overlap: int,
) -> list[dict]:
    """Check whether each failing case's expected facts appear in any chunk."""
    chunk_texts_lower = [c.text.lower() for c in chunks]
    results = []
    for fc in failed_cases:
        case_id = fc.get("case_id")
        raw_case = train_cases_by_id.get(case_id, {})
        expected_facts = raw_case.get("expected_facts", [])
        missing = [
            fact for fact in expected_facts
            if not any(fact.lower() in ct for ct in chunk_texts_lower)
        ]
        results.append({
            "case_id": case_id,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "expected_facts": expected_facts,
            "missing_from_all_chunks": missing,
            "present_in_any_chunk": len(missing) == 0,
            "cause": "chunking" if missing else "top_k_or_ranking",
        })
    return results


def propose_targeted_fix(
    agent_def: dict,
    primary_category: str,
    failed_cases: list[dict],
    chunk_missing: bool = False,
) -> tuple[dict, str, str]:
    """Propose a targeted change to the agent and return (new_agent, description, change_key)."""
    new_agent = copy.deepcopy(agent_def)

    if primary_category == "retrieval_miss":
        retrieval = new_agent.setdefault("retrieval", {})
        if chunk_missing:
            cur_size = retrieval.get("chunk_size", 500)
            cur_overlap = retrieval.get("overlap", 100)
            new_size = min(cur_size + 400, 2000)
            new_overlap = min(max(cur_overlap + 100, new_size // 5), new_size - 1)
            retrieval["chunk_size"] = new_size
            retrieval["overlap"] = new_overlap
            description = (
                f"Increased chunking chunk_size/overlap from {cur_size}/{cur_overlap} "
                f"to {new_size}/{new_overlap} because expected facts were absent from all chunks."
            )
            change_key = f"chunking:{cur_size}/{cur_overlap}->{new_size}/{new_overlap}"
        else:
            current_top_k = retrieval.get("top_k", 3)
            new_top_k = min(current_top_k + 2, 8)
            retrieval["top_k"] = new_top_k
            description = f"Increased retrieval top_k from {current_top_k} to {new_top_k} to capture missing context."
            change_key = f"top_k:{current_top_k}->{new_top_k}"

    elif primary_category == "prompt_defect":
        addition = "\nEnsure answers directly cite specific names, numbers, and key facts present in the context."
        if addition not in new_agent["system_prompt"]:
            new_agent["system_prompt"] += addition
        description = "Enhanced system prompt to require explicit inclusion of factual details and key attributes."
        change_key = "prompt_defect:cite_facts"

    elif primary_category == "hallucination":
        addition = "\nStrictly adhere to the provided context. Never extrapolate, fabricate, or assert unverified facts."
        if addition not in new_agent["system_prompt"]:
            new_agent["system_prompt"] += addition
        description = "Strengthened anti-hallucination constraint in system prompt."
        change_key = "hallucination:anti_hallucination_clause"

    elif primary_category == "wrong_refusal":
        addition = (
            "\nOnly refuse questions that are explicitly outside the stated scope. "
            "If the retrieved context contains relevant information, answer it fully."
        )
        if addition not in new_agent["system_prompt"]:
            new_agent["system_prompt"] += addition
        description = "Clarified refusal instructions in system prompt to prevent over-refusal of answerable topics."
        change_key = "wrong_refusal:clarify_refusal_scope"

    else:
        # General tuning
        cur_k = new_agent.get("retrieval", {}).get("top_k", 3)
        new_k = min(cur_k + 1, 6)
        new_agent["retrieval"]["top_k"] = new_k
        description = "Adjusted retrieval top_k parameter."
        change_key = f"general_top_k:{cur_k}->{new_k}"

    return new_agent, description, change_key


def apply_targeted_fix(agent_def: dict, primary_category: str, failed_cases: list[dict]) -> tuple[dict, str]:
    """Apply a targeted change to the agent based on the primary failure category."""
    new_agent, description, _ = propose_targeted_fix(agent_def, primary_category, failed_cases)
    return new_agent, description


def run_optimizer_loop(agent_path, requirements_path, docs_dir, run_id,
                       runs_dir="runs", llm=None, max_iterations=MAX_ITERATIONS) -> dict:
    """Run the critic-optimizer loop on train split, and score holdout split once at the end."""
    _check_run_id(run_id)
    run_dir = Path(runs_dir) / run_id
    evals_dir = run_dir / "evals"

    agent_def = json.loads(Path(agent_path).read_text(encoding="utf-8"))
    requirements = json.loads(Path(requirements_path).read_text(encoding="utf-8"))
    validate_agent(agent_def, requirements)

    # Load corpus index using agent's configured chunk_size and overlap
    docs_folder = Path(docs_dir)
    doc_paths = [
        p for p in sorted(docs_folder.iterdir(), key=lambda i: i.name.lower())
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _LOADABLE
    ]
    cur_chunk_size = agent_def["retrieval"]["chunk_size"]
    cur_overlap = agent_def["retrieval"]["overlap"]
    chunks = load_documents(doc_paths, chunk_size=cur_chunk_size, overlap=cur_overlap) if doc_paths else []
    index = BM25Index(chunks)

    # Load train set
    train_path = evals_dir / "train.json"
    if not train_path.exists():
        raise LoopError(f"train set not found at {train_path}")
    train_cases = json.loads(train_path.read_text(encoding="utf-8"))
    train_cases_by_id = {c.get("id"): c for c in train_cases}

    # Initial evaluation on train set (Iteration 0)
    train_outputs = execute_eval_set(agent_def, train_cases, index, llm=llm)
    current_scorecard = evaluate_run(
        train_cases, train_outputs, llm=llm, agent_def=agent_def,
        run_id=run_id, runs_dir=runs_dir,
    )
    initial_score = current_scorecard["score"]
    current_score = initial_score

    iterations_log = []
    attempted_changes = []
    reverted_changes: set[tuple[str, str]] = set()
    chunk_presence_log = []
    stop_reason = None
    current_agent = copy.deepcopy(agent_def)

    iteration_count = min(max_iterations, MAX_ITERATIONS)
    for iteration_num in range(1, iteration_count + 1):
        if current_score >= 1.0 or current_scorecard["failed"] == 0:
            stop_reason = "Train score reached target (no remaining failures)."
            break

        # Group failures by category
        failures = [c for c in current_scorecard["cases"] if not c["passed"]]
        if not failures:
            stop_reason = "No failing cases on train set."
            break

        cat_counts = current_scorecard["failures_by_category"]
        # Find category with most failures
        primary_cat = max(cat_counts.keys(), key=lambda k: cat_counts[k])
        if cat_counts[primary_cat] == 0:
            stop_reason = "No categorized failures remaining."
            break

        cat_failures = [c for c in failures if c.get("failure_category") == primary_cat]

        chunk_missing = False
        presence_results = []
        if primary_cat == "retrieval_miss":
            presence_results = check_chunk_presence(
                cat_failures, train_cases_by_id, chunks, cur_chunk_size, cur_overlap
            )
            for item in presence_results:
                chunk_presence_log.append({"iteration": iteration_num, **item})
            chunk_missing = any(not item["present_in_any_chunk"] for item in presence_results)

        candidate_agent, description, change_key = propose_targeted_fix(
            current_agent, primary_cat, cat_failures, chunk_missing=chunk_missing
        )

        # Never propose a change already reverted for the same category; stop and log why.
        if (primary_cat, change_key) in reverted_changes:
            stop_reason = (
                f"Stopped at iteration {iteration_num}: proposed change "
                f"({primary_cat}, {change_key}) was already reverted."
            )
            break

        attempted_changes.append({
            "iteration": iteration_num,
            "category": primary_cat,
            "change": change_key,
        })

        # Validate candidate
        try:
            validate_agent(candidate_agent, requirements)
        except Exception as exc:
            # Revert if candidate violates validation
            reverted_changes.add((primary_cat, change_key))
            iterations_log.append({
                "iteration": iteration_num,
                "failure_category_addressed": primary_cat,
                "failure_ids_addressed": [c["case_id"] for c in cat_failures],
                "change_key": change_key,
                "change_description": description,
                "chunk_presence": presence_results,
                "score_before": current_score,
                "score_after": current_score,
                "status": "reverted",
                "reason": f"Candidate failed schema validation: {exc}",
                "resulting_score": current_score,
            })
            continue

        # Rebuild index if chunk_size or overlap changed
        cand_chunk_size = candidate_agent["retrieval"]["chunk_size"]
        cand_overlap = candidate_agent["retrieval"]["overlap"]
        if cand_chunk_size != cur_chunk_size or cand_overlap != cur_overlap:
            cand_chunks = load_documents(doc_paths, chunk_size=cand_chunk_size, overlap=cand_overlap) if doc_paths else []
            cand_index = BM25Index(cand_chunks)
        else:
            cand_chunks = chunks
            cand_index = index

        # Re-evaluate candidate on train set
        cand_outputs = execute_eval_set(candidate_agent, train_cases, cand_index, llm=llm)
        cand_scorecard = evaluate_run(
            train_cases, cand_outputs, llm=llm, agent_def=candidate_agent,
            run_id=run_id, runs_dir=runs_dir,
        )
        cand_score = cand_scorecard["score"]

        # Revert rule: any change that drops the train score is reverted
        if cand_score < current_score:
            reverted_changes.add((primary_cat, change_key))
            iterations_log.append({
                "iteration": iteration_num,
                "failure_category_addressed": primary_cat,
                "failure_ids_addressed": [c["case_id"] for c in cat_failures],
                "change_key": change_key,
                "change_description": description,
                "chunk_presence": presence_results,
                "score_before": current_score,
                "score_after": cand_score,
                "status": "reverted",
                "reason": f"Score dropped from {current_score:.4f} to {cand_score:.4f}.",
                "resulting_score": current_score,
            })
        else:
            # Accept change
            current_agent = candidate_agent
            current_scorecard = cand_scorecard
            chunks = cand_chunks
            index = cand_index
            cur_chunk_size = cand_chunk_size
            cur_overlap = cand_overlap
            iterations_log.append({
                "iteration": iteration_num,
                "failure_category_addressed": primary_cat,
                "failure_ids_addressed": [c["case_id"] for c in cat_failures],
                "change_key": change_key,
                "change_description": description,
                "chunk_presence": presence_results,
                "score_before": current_score,
                "score_after": cand_score,
                "status": "accepted",
                "resulting_score": cand_score,
            })
            current_score = cand_score

    # Save final optimized agent.json
    final_agent_path = run_dir / "agent.json"
    final_agent_path.write_text(json.dumps(current_agent, indent=2) + "\n", encoding="utf-8")

    # Score holdout set exactly ONCE at the end
    holdout_path = evals_dir / "holdout.json"
    manifest_path = evals_dir / "manifest.json"
    holdout_scorecard = None

    if holdout_path.exists():
        # Verify hash before scoring
        raw_holdout = holdout_path.read_text(encoding="utf-8")
        computed_hash = hashlib.sha256(raw_holdout.encode("utf-8")).hexdigest()
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("holdout_hash") and manifest["holdout_hash"] != computed_hash:
                raise LoopError("holdout set tampering detected: hash mismatch with manifest")

        holdout_cases = json.loads(raw_holdout)
        holdout_outputs = execute_eval_set(current_agent, holdout_cases, index, llm=llm)
        holdout_scorecard = evaluate_run(
            holdout_cases, holdout_outputs, llm=llm, agent_def=current_agent,
            run_id=run_id, runs_dir=runs_dir,
        )
        (run_dir / "holdout_scorecard.json").write_text(
            json.dumps(holdout_scorecard, indent=2) + "\n", encoding="utf-8"
        )

    # Save loop iteration log
    loop_summary = {
        "run_id": run_id,
        "max_iterations": MAX_ITERATIONS,
        "iterations_run": len(iterations_log),
        "initial_train_score": initial_score,
        "final_train_score": current_score,
        "holdout_score": holdout_scorecard["score"] if holdout_scorecard else None,
        "stop_reason": stop_reason,
        "attempted_changes": attempted_changes,
        "reverted_changes": [
            {"category": cat, "change": chg} for cat, chg in sorted(reverted_changes)
        ],
        "chunk_presence_log": chunk_presence_log,
        "iterations": iterations_log,
        "final_train_scorecard": current_scorecard,
        "holdout_scorecard": holdout_scorecard,
    }
    (run_dir / "loop_log.json").write_text(
        json.dumps(loop_summary, indent=2) + "\n", encoding="utf-8"
    )

    return loop_summary


def _check_run_id(run_id: str) -> None:
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise LoopError("run_id must be a single path segment")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run critic-optimizer loop on train split.")
    parser.add_argument("--agent", type=Path, required=True, help="Initial agent.json")
    parser.add_argument("--requirements", type=Path, required=True, help="requirements.json")
    parser.add_argument("--docs", type=Path, required=True, help="Documents folder")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    args = parser.parse_args(argv)

    try:
        summary = run_optimizer_loop(
            args.agent, args.requirements, args.docs, args.run_id,
            runs_dir=args.runs_dir, max_iterations=args.max_iterations,
        )
        print(f"Loop completed: {summary['iterations_run']} iteration(s).")
        print(f"Final train score: {summary['final_train_score']:.4f}")
        if summary['holdout_score'] is not None:
            print(f"Holdout score (evaluated once): {summary['holdout_score']:.4f}")
        return 0
    except LoopError as exc:
        print(f"loop failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
