# ForgeAI Honest Agent Report: ship-spares

## 1. Executive Summary

- **Initial Train Score:** 0.9000
- **Final Train Score:** 0.9000
- **Holdout Score (single evaluation):** 0.5000
- **Judge Agreement Rate:** N/A (unverified)
  - Note: No hand-labelled ground truth supplied yet.

## 2. Agent Definition

### System Prompt
```text
Build a ship spares procurement assistant for marine fleet buyers and technical superintendents. The assistant must answer questions about spare part numbers, unit prices, lead times, minimum order quantities, and supplier commercial terms (warranties, payment terms, dispatch hubs, certifications, core exchange, and storage rules) using only the spare parts catalogue CSV and the three supplier specification PDFs (NordSea Marine Supply, Kelvin-Vane Propulsion, and HarborWorks Valve & Seal). It must support arithmetic calculations for order totals and discounts, and must refuse out-of-scope requests such as competitor pricing not in the documents, personal crew HR records, or unverified vessel repair advice.
```

### Retrieval Parameters
- **Chunk Size:** 500
- **Overlap:** 100
- **Top-K:** 1

### Attached Tools
- `csv_lookup`
- `calculator`

### Output Contract
- **Refusal Phrase:** "I'm sorry, but that information is not available in the documents and specifications provided."
- **Grounded Only:** True

## 3. Iteration History & Critic Log

| Iteration | Addressed Category | Status | Before | After | Change Description |
|---|---|---|---|---|---|
| 1 | `retrieval_miss` | reverted | 0.9000 | 0.8000 | Increased retrieval top_k from 1 to 3 to capture missing context. |
| 2 | `retrieval_miss` | reverted | 0.9000 | 0.8000 | Increased retrieval top_k from 1 to 3 to capture missing context. |
| 3 | `retrieval_miss` | reverted | 0.9000 | 0.8000 | Increased retrieval top_k from 1 to 3 to capture missing context. |

## 4. Honest Failure Analysis & What Still Fails

The following failure cases remain unresolved:

| Source | Case ID | Type | Failure Category | Cause / Details |
|---|---|---|---|---|
| Holdout Set | `answerable_01` | answerable | `retrieval_miss` | Expected facts missing from retrieved chunks: ['The Houston warehouse is equipped to handle a wide range of products, including bronze bilge check valves, auxiliary cooling pump mechanical seals, and plate heat exchanger nitrile gaskets.'] |
| Holdout Set | `answerable_02` | answerable | `retrieval_miss` | Expected facts missing from retrieved chunks: ['The Houston warehouse is equipped to handle a wide range of products, including bronze bilge check valves, auxiliary cooling pump mechanical seals, and plate heat exchanger nitrile gaskets.'] |
| Holdout Set | `answerable_03` | answerable | `retrieval_miss` | Expected facts missing from retrieved chunks: ['The Houston warehouse is equipped to handle a wide range of products, including bronze bilge check valves, auxiliary cooling pump mechanical seals, and plate heat exchanger nitrile gaskets.'] |
| Holdout Set | `edge_case_02` | edge_case | `retrieval_miss` | Expected facts missing from retrieved chunks: ['service centers located in Hamburg and Busan'] |
| Holdout Set | `edge_case_04` | edge_case | `retrieval_miss` | Expected facts missing from retrieved chunks: ['36-month shelf life when stored below 25 degrees Celsius away from direct UV light'] |

### Known Limitations & Operational Boundaries
- **Vocabulary-sharing hard negatives:** Queries that ask for absent facts while reusing several document keywords can score high in BM25 retrieval, requiring secondary semantic verification.
- **Small sample bounds:** Evaluation scores reflect only the curated test set and do not guarantee flawless execution on unseen domains.
- **Guard Limitation:** Supported topics and hard negatives overlap in BM25 score; some hard negatives may still be classified as supported.

## 5. Execution Metrics
- **Total LLM Calls:** 91
- **Prompt Tokens:** 151159
- **Completion Tokens:** 33359
- **Total Latency:** 0.00s
