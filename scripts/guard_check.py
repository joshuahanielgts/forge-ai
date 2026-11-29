import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import json

from pathlib import Path
import sys

import forgeai.guard as guard

def main():
    # fixture directories (relative to repo root)
    root = Path(__file__).resolve().parents[1]
    docs_dir = root / "tests" / "fixtures" / "corpus"
    supported_path = root / "tests" / "fixtures" / "supported_topics.txt"
    hard_path = root / "tests" / "fixtures" / "unsupported_topics_hard.txt"
    threshold_path = root / "tests" / "fixtures" / "groundability_threshold.json"

    # Load topics
    supported_topics = guard.read_topics(supported_path)
    hard_topics = guard.read_topics(hard_path)
    all_topics = supported_topics + hard_topics

    # Load committed threshold
    committed_thr = guard.load_threshold(threshold_path)

    # Calibrate to get calibrated threshold and stats
    cal_stats = guard.calibrate(docs_dir, supported_path, hard_path)
    calibrated_thr = cal_stats["threshold"]

    # Helper to evaluate a list of topics at a given threshold
    def evaluate_and_report(thr, label):
        print(f"=== {label} (threshold={thr}) ===")
        req = {"must_answer": all_topics}
        report = guard.evaluate(req, docs_dir, thr)
        for t in report["topics"]:
            print(f"Topic: {t['topic']}")
            print(f"  Score: {t['score']}")
            print(f"  Matched terms: {', '.join(t['matched_terms'])}")
            print(f"  Pass score rule: {t['score'] >= thr}")
            print(f"  Pass two‑term rule: {t['matched_term_count'] >= 2}")
            print(f"  Decision: {t['status']}")
        # Summary counts
        hard_supported = sum(1 for t in report["topics"] if t["status"] == "supported" and t["topic"] in hard_topics)
        supported_rejected = sum(1 for t in report["topics"] if t["status"] == "unsupported" and t["topic"] in supported_topics)
        print(f"Hard negatives supported: {hard_supported} of {len(hard_topics)}")
        print(f"Supported topics rejected: {supported_rejected} of {len(supported_topics)}")
        print()

    # Report for committed threshold
    evaluate_and_report(committed_thr, "Committed threshold")
    # Report for calibrated threshold
    evaluate_and_report(calibrated_thr, "Calibrated threshold")

    # Print calibration summary line (same as guard.main --calibrate)
    print("=== Calibration summary ===")
    for line in guard.format_separation(cal_stats).splitlines():
        print(line)

if __name__ == "__main__":
    sys.exit(main())
