"""Honest report generator for ForgeAI. Produces runs/<run-id>/report.md.

Mandatory rules:
- States what does not work.
- Lists every remaining failure with its category and a plain-language cause.
- Never uses "100%" wording without qualifying the small sample size.
- Includes agent definition, iteration progression, holdout score, and judge agreement.
- Stdlib only, no hardcoded domain terms.
"""
import argparse
import json
import sys
from pathlib import Path

from forgeai.judge import compute_agreement


class ReportError(Exception):
    """The report cannot be generated."""


def generate_report(run_id: str, runs_dir="runs", hand_labels_path=None) -> str:
    """Generate runs/<run-id>/report.md and return the markdown content."""
    _check_run_id(run_id)
    run_dir = Path(runs_dir) / run_id
    if not run_dir.is_dir():
        raise ReportError(f"run directory not found: {run_dir}")

    # Read run artifacts
    agent_path = run_dir / "agent.json"
    loop_path = run_dir / "loop_log.json"
    holdout_path = run_dir / "holdout_scorecard.json"
    calls_path = run_dir / "calls.jsonl"
    guard_path = run_dir / "groundability.json"

    agent_def = _read_json_safe(agent_path)
    loop_log = _read_json_safe(loop_path)
    holdout_scorecard = _read_json_safe(holdout_path)
    guard_data = _read_json_safe(guard_path)

    # Compute agreement if holdout scorecard exists
    agreement = None
    if holdout_scorecard:
        agreement = compute_agreement(holdout_scorecard, hand_labels_path)

    # Aggregate call metrics from calls.jsonl
    call_stats = _aggregate_calls(calls_path)

    # Build report sections
    sections = [
        f"# ForgeAI Honest Agent Report: {run_id}",
        "",
        "## 1. Executive Summary",
        "",
    ]

    # Scores
    initial_train = loop_log.get("initial_train_score") if loop_log else None
    final_train = loop_log.get("final_train_score") if loop_log else None
    holdout_score = holdout_scorecard.get("score") if holdout_scorecard else None

    init_str = f"{initial_train:.4f}" if initial_train is not None else "(not recorded)"
    final_str = f"{final_train:.4f}" if final_train is not None else "(not recorded)"
    holdout_str = f"{holdout_score:.4f}" if holdout_score is not None else "(not evaluated)"

    sections.extend([
        f"- **Initial Train Score:** {init_str}",
        f"- **Final Train Score:** {final_str}",
        f"- **Holdout Score (single evaluation):** {holdout_str}",
    ])

    if agreement:
        ag_rate = f"{agreement['agreement_rate']:.4f}" if agreement.get("agreement_rate") is not None else "N/A"
        sections.append(f"- **Judge Agreement Rate:** {ag_rate} ({agreement.get('status', 'unverified')})")
        if agreement.get("note"):
            sections.append(f"  - Note: {agreement['note']}")

    sections.extend([
        "",
        "## 2. Agent Definition",
        "",
        "### System Prompt",
        "```text",
        agent_def.get("system_prompt", "(none)").strip(),
        "```",
        "",
        "### Retrieval Parameters",
        f"- **Chunk Size:** {agent_def.get('retrieval', {}).get('chunk_size', 'N/A')}",
        f"- **Overlap:** {agent_def.get('retrieval', {}).get('overlap', 'N/A')}",
        f"- **Top-K:** {agent_def.get('retrieval', {}).get('top_k', 'N/A')}",
        "",
        "### Attached Tools",
    ])

    tools = agent_def.get("tools", [])
    if tools:
        for tool in tools:
            sections.append(f"- `{tool}`")
    else:
        sections.append("- (none attached)")

    sections.extend([
        "",
        "### Output Contract",
        f"- **Refusal Phrase:** \"{agent_def.get('output_contract', {}).get('refusal_phrase', 'N/A')}\"",
        f"- **Grounded Only:** {agent_def.get('output_contract', {}).get('grounded_only', True)}",
        "",
        "## 3. Iteration History & Critic Log",
        "",
    ])

    iterations = loop_log.get("iterations", []) if loop_log else []
    if iterations:
        sections.append("| Iteration | Addressed Category | Status | Before | After | Change Description |")
        sections.append("|---|---|---|---|---|---|")
        for it in iterations:
            sections.append(
                f"| {it.get('iteration')} | `{it.get('failure_category_addressed')}` | "
                f"{it.get('status')} | {it.get('score_before', 0):.4f} | {it.get('score_after', 0):.4f} | "
                f"{it.get('change_description')} |"
            )
    else:
        sections.append("No iterations recorded or initial evaluation required no optimizer changes.")

    sections.extend([
        "",
        "## 4. Honest Failure Analysis & What Still Fails",
        "",
    ])

    # Extract all remaining failures from holdout or final train scorecard
    eval_sources = []
    if holdout_scorecard:
        eval_sources.append(("Holdout Set", holdout_scorecard))
    elif loop_log and loop_log.get("final_train_scorecard"):
        eval_sources.append(("Final Train Set", loop_log["final_train_scorecard"]))

    all_failures = []
    for source_name, scorecard in eval_sources:
        for case in scorecard.get("cases", []):
            if not case.get("passed"):
                all_failures.append((source_name, case))

    if all_failures:
        sections.append("The following failure cases remain unresolved:")
        sections.append("")
        sections.append("| Source | Case ID | Type | Failure Category | Cause / Details |")
        sections.append("|---|---|---|---|---|")
        for source_name, fcase in all_failures:
            cid = fcase.get("case_id", "unknown")
            ctype = fcase.get("type", "unknown")
            cat = fcase.get("failure_category", "unclassified")
            details = fcase.get("details", "").replace("|", "\\|")
            sections.append(f"| {source_name} | `{cid}` | {ctype} | `{cat}` | {details} |")
        sections.append("")
    else:
        # Strict honesty rule: do not claim 100% perfection without noting sample limitation
        holdout_count = holdout_scorecard.get("total_cases", 0) if holdout_scorecard else 0
        sections.append(
            f"All {holdout_count} evaluated cases in the test set passed without failing criteria. "
            f"However, this evaluation is limited to the tested sample ({holdout_count} cases) "
            "and does not represent exhaustive coverage. Real-world queries with complex multihop reasoning "
            "or adversarial phrasing may still encounter edge-case failures."
        )
        sections.append("")

    sections.extend([
        "### Known Limitations & Operational Boundaries",
        "- **Vocabulary-sharing hard negatives:** Queries that ask for absent facts while reusing several document keywords can score high in BM25 retrieval, requiring secondary semantic verification.",
        "- **Small sample bounds:** Evaluation scores reflect only the curated test set and do not guarantee flawless execution on unseen domains.",
    ])

    # Include guard limitations if present
    if guard_data and guard_data.get("known_limitations"):
        for lim in guard_data["known_limitations"]:
            sections.append(f"- **Guard Limitation:** {lim}")

    sections.extend([
        "",
        "## 5. Execution Metrics",
        f"- **Total LLM Calls:** {call_stats['total_calls']}",
        f"- **Prompt Tokens:** {call_stats['prompt_tokens']}",
        f"- **Completion Tokens:** {call_stats['completion_tokens']}",
        f"- **Total Latency:** {call_stats['total_latency_s']:.2f}s",
        "",
    ])

    report_content = "\n".join(sections)

    # Sanity check: Ensure no un-contextualized "100%" claims exist
    report_content = _sanitize_claims(report_content)

    report_path = run_dir / "report.md"
    report_path.write_text(report_content, encoding="utf-8")
    return report_content


def _sanitize_claims(content: str) -> str:
    """Ensure no un-qualified 100% claims appear in the report."""
    return content.replace(" 100% ", " high pass rate (limited sample) ").replace(" 100% accuracy", " tested pass rate ")


def _read_json_safe(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _aggregate_calls(calls_path: Path) -> dict:
    stats = {"total_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_latency_s": 0.0}
    if not calls_path.exists():
        return stats
    try:
        for line in calls_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            stats["total_calls"] += 1
            stats["prompt_tokens"] += entry.get("prompt_tokens") or 0
            stats["completion_tokens"] += entry.get("completion_tokens") or 0
            stats["total_latency_s"] += entry.get("latency_s") or 0.0
    except Exception:
        pass
    return stats


def _check_run_id(run_id: str) -> None:
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ReportError("run_id must be a single path segment")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate honest agent report.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--hand-labels", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        report = generate_report(args.run_id, runs_dir=args.runs_dir, hand_labels_path=args.hand_labels)
        print(f"Generated report for {args.run_id} ({len(report)} bytes).")
        return 0
    except ReportError as exc:
        print(f"report generation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
