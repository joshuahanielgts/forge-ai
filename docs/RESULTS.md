# ForgeAI: results and limitations

## What was built
Stages 0–9: model client (`forgeai/llm.py`), BM25 retrieval, intake, groundability guard, eval generator, agent generator, deterministic judge with LLM residue, critic-optimizer loop, report, and CLI chat runner. Stages 4–9 were tested against stub LLMs until the live Demo 2 run.

## Demo 2: ship spares (`runs/ship-spares/`, `runs/ship-spares-fix1/`)
### Committed run (runs/ship-spares, runs/ship-spares-fix1)
- Valid eval cases: 20 (6 answerable, 8 out-of-scope, 6 edge case). Discarded: 12, all for failing the verbatim-substring rule. Shortfall: answerable requested 12, produced 6.
- Split: 10 train, 10 holdout. Holdout hash recorded in `runs/ship-spares/evals/manifest.json`.
- Original loop run: train 0.90. Three attempts at `top_k` 1→3, each reverted; the repeat was not blocked. Final train 0.90, holdout 0.50.
- Fixed loop run (`ship-spares-fix1`): one change, `top_k` 1→3. Train 0.90→1.00. Holdout 0.50, unchanged.

## Holdout result (committed run `runs/ship-spares`)
Holdout score 0.50 (not a clean result, see known defects). Five `retrieval_miss` failures:
- answerable_01, answerable_02, answerable_03: the Houston warehouse product sentence
- edge_case_02: "service centers located in Hamburg and Busan"
- edge_case_04: "36-month shelf life when stored below 25 degrees Celsius away from direct UV light"

Out-of-scope holdout cases: 4 of 4 refused correctly.

The train improvement did not transfer. The train split's facts are short names; the holdout's facts are long sentences.

## Demo 2: ship spares - Rerun, this session (`runs/demo`)
- Discarded eval cases: 20 (see `runs/demo/evals/discarded.jsonl`).
- Error: 18 valid cases, 20 needed.
- No manifest was written, no agent was generated, and the loop and chat were not run.
- Guard results (from `runs/demo/groundability.json`): top match for every must‑answer topic is `brief.txt#0`, so the guard result is invalid for this run.

## Chat smoke test
One in-scope question (Kelvin-Vane warranty) and one out-of-scope question (CEO salary), run against the real model. The in-scope answer has not been verified against the source PDF.

## Groundability guard

Reproduce with .\.venv\Scripts\python.exe -I scripts\guard_check.py.
- Committed threshold 1.1225, from `tests/fixtures/groundability_threshold.json`. Calibrated on a four-sentence corpus (`tests/fixtures/corpus/`), so it is not representative.
- At 1.1225: 6 of 12 hard negatives marked supported; 0 of 12 supported topics rejected.
- At 4.0894 (calibrated on the same corpus, not committed): 4 of 12 hard negatives supported; 11 of 12 supported topics rejected.
- Conclusion: the guard does not separate supported from unsupported topics on this corpus.

## Known defects
- Freeze hash: `evalgen.py` hashes the in-memory string, but Windows writes CRLF. The raw file hash differs from the manifest hash. The LF-normalised hash matches. The holdout content is unchanged.
- Loop: the original run repeated the same reverted change three times. Fixed in `22da702`.
- Eval generator: duplicate cases were produced before batching was added.
- Catalogue CSV: some rows contain extra comma-separated fields. Not fixed.
- Case IDs are not unique. Train and holdout share IDs answerable_01 to answerable_03 and edge_case_01 and edge_case_02 with different questions and sources. discarded.jsonl reuses answerable_01 for different cases.
- Holdout answerable_01 to answerable_03 share one expected fact that does not answer their questions. Their retrieval_miss label is not supported by the evidence and they are likely generation defects.
- Expected facts such as 150 and 6 are too short to test. The verbatim check passes on any occurrence of the substring.

## Judge
Agreement unverified. No `hand_labels.json` exists.

## Not done
- Demo 1: source file present (63 pages, text readable); URL not yet verified. Pipeline run partially; failed at the loop with FileNotFoundError because no `agent.json` exists.
- Stage 11 (unseen-brief rehearsal).
- Calibration on a realistic corpus.
