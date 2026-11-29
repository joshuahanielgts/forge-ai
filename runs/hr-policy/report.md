# ForgeAI Honest Agent Report: hr-policy

## 1. Executive Summary

- **Initial Train Score:** (not recorded)
- **Final Train Score:** (not recorded)
- **Holdout Score (single evaluation):** (not evaluated)

## 2. Agent Definition

### System Prompt
```text
(none)
```

### Retrieval Parameters
- **Chunk Size:** N/A
- **Overlap:** N/A
- **Top-K:** N/A

### Attached Tools
- (none attached)

### Output Contract
- **Refusal Phrase:** "N/A"
- **Grounded Only:** True

## 3. Iteration History & Critic Log

No iterations recorded or initial evaluation required no optimizer changes.

## 4. Honest Failure Analysis & What Still Fails

All 0 evaluated cases in the test set passed without failing criteria. However, this evaluation is limited to the tested sample (0 cases) and does not represent exhaustive coverage. Real-world queries with complex multihop reasoning or adversarial phrasing may still encounter edge-case failures.

### Known Limitations & Operational Boundaries
- **Vocabulary-sharing hard negatives:** Queries that ask for absent facts while reusing several document keywords can score high in BM25 retrieval, requiring secondary semantic verification.
- **Small sample bounds:** Evaluation scores reflect only the curated test set and do not guarantee flawless execution on unseen domains.
- **Guard Limitation:** Supported topics and hard negatives overlap in BM25 score; some hard negatives may still be classified as supported.

## 5. Execution Metrics
- **Total LLM Calls:** 11
- **Prompt Tokens:** 14525
- **Completion Tokens:** 8430
- **Total Latency:** 0.00s
