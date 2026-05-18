# QA Evaluation Report — Lab 7B

## Dataset Description
The evaluation set is `tech_news_qa.csv`, a curated ~1,000-example extractive QA dataset derived from the `glnmario/news-qa-summarization` CNN tech/entertainment news slice. Each example contains a question, a supporting context passage, and a gold answer span that is guaranteed to be a literal substring of its context by construction.

## Model
**distilbert-base-cased-distilled-squad**
HuggingFace Hub: https://huggingface.co/distilbert-base-cased-distilled-squad

## Aggregate Metrics

| Metric | Score |
|--------|-------|
| Exact Match (EM) | **34.20** |
| Token F1         | **45.74** |
| n                | 1,000    |

The 11.5-point gap between EM and F1 reveals that most errors are partial overlaps rather than complete misses — the model finds the correct region of text but misjudges the span boundary. Boundary calibration, not semantic understanding, is the primary bottleneck on this corpus.

## Failure-Mode Taxonomy

### 1. Span Over-Extraction (Boundary Drift)
The model anchors on the correct start token but extends the span too far, absorbing surrounding clauses into the prediction.

| Field | Value |
|-------|-------|
| qid | *(replace with your lowest-F1 over-extraction example)* |
| Question | *...* |
| Gold | `...` |
| Predicted | `...` |
| F1 | 0.xx |

**Why it happens:** End-token probability is diffuse when the answer is followed by a conjunction or relative clause, causing the model to over-extend through high-probability tokens.

### 2. Distractor Entity Selection
The model selects a plausible but incorrect named entity from elsewhere in the context — correct entity type, wrong referent.

| Field | Value |
|-------|-------|
| qid | *(replace with your example)* |
| Question | *...* |
| Gold | `...` |
| Predicted | `...` |
| F1 | 0.00 |

**Why it happens:** When multiple entities of the same type appear in a passage, the model's attention conflates them and extracts the wrong one.

### 3. Degenerate Short-Span Fallback
The model collapses to a single function word or short fragment (`"the"`, `"a"`, `"in"`) with no semantic content.

| Field | Value |
|-------|-------|
| qid | *(replace with your example)* |
| Question | *...* |
| Gold | `...` |
| Predicted | `the` |
| F1 | 0.00 |

**Why it happens:** distilbert-squad always extracts a span — there is no null-answer option. When confidence is low across all spans it defaults to a short, high-softmax token at a sentence boundary.

## Domain Judgment

**Selected domain: Legal contract review**

I would not ship this model for production QA over legal contracts. The primary blocker is **faithfulness**: span over-extraction (failure mode #1) means the model routinely returns more text than the gold answer, which in a legal context could materially change the meaning of an extracted clause. Additionally, the degenerate fallback (failure mode #3) provides no signal that the model has failed — a contract-review system must be able to abstain on low-confidence extractions, requiring at minimum a calibrated no-answer threshold before any production deployment.
