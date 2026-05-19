# Adversarial QA Probe — Analysis Memo

## 1. Hypothesis

State your targeted failure mode operationally:
- **Input pattern:** The context contains multiple entities of the same type as the gold answer (e.g., three companies when the question asks for a specific one).
- **Output pattern:** The model selects a plausible but incorrect entity of the same type instead of the gold answer.
- **Why you hypothesize this:** The model's attention mechanism may prioritize entity type over contextual relevance, especially when multiple entities of the same type appear in the passage.

## 2. Set Design

- Total examples: 30
- Tags used: same-type-distractor (27), control (3)
- Why these tags: same-type-distractor tests the hypothesized failure mode; control examples confirm the model can handle the pattern when distractors are less prominent.
- Control examples: 3 easy examples where the model should get the answer right; they isolate that the failure is due to the distractor pattern, not raw difficulty.

## 3. Results

- Aggregate EM: 0.9333; Aggregate F1: 0.9481
- Lab 7B baseline (from your `qa_metrics.json`): EM 0.3420; F1 0.4574
- Per-pattern_tag breakdown:

| Pattern | n | EM | F1 | vs. baseline |
|---|---|---|---|---|
| same-type-distractor | 27 | 0.9259 | 0.9424 | +0.5839 EM, +0.4850 F1 |
| control | 3 | 1.0 | 1.0 | +0.6580 EM, +0.5426 F1 |

Cite at least 3 specific (qid, question, gold, predicted) tuples that illustrate the patterns:

- **(ADV_004)** Who won the 2023 Nobel Prize in Physics? → gold: Anne L’Huillier, Pierre Agostini, and Ferenc Krausz, predicted: Ferenc Krausz. The model only extracted one of the three winners, missing the full answer.
- **(ADV_011)** Which company released the iPhone? → gold: Apple, predicted: Samsung. Here the model incorrectly chose Samsung, a distractor entity of the same type (company).
- **(ADV_028)** Who was the first female Prime Minister of the United Kingdom? → gold: Margaret Thatcher, predicted: Margaret Thatcher. Control example where the model got it right, even with distractors.

## 4. Production Defense

Pick **one** specific engineering action that follows from your findings.

Retraining with adversarial data added to the fine-tuning set. This defense follows because our results show the model sometimes confuses same-type entities (e.g., ADV_011 choosing Samsung instead of Apple). By adding similar adversarial examples to the fine-tuning data, we can teach the model to better distinguish between entities of the same type based on contextual clues.
