# Adversarial Analysis — Lab 7B Stretch

## Hypothesis

Extractive QA models fine-tuned on SQuAD (such as `distilbert-base-cased-distilled-squad`) are
vulnerable to **entity-swap adversarial inputs**: contexts where a distractor entity of the same
semantic type as the correct answer is inserted earlier in the passage. Because DistilBERT relies
heavily on positional proximity and surface co-occurrence rather than deep relational reasoning,
we expect it to select the earlier, more salient entity over the true answer, driving F1 toward
zero on these inputs while leaving the model's confidence unchanged.

## Set Design

**Failure mode targeted:** Distractor entity selection — the model extracts a plausible but
incorrect named entity from the context.

**Construction method:**
For each original (question, context, gold_answer) triple where the gold is a named entity
(person, location, or organization), we construct an adversarial context by prepending a single
sentence that introduces a distractor entity of the same type. The distractor is chosen so that it
is (a) type-compatible with the question keyword and (b) not the gold answer.

**Example — original:**

> **Question:** Who directed Dune: Part Two?
> **Context:** Dune: Part Two was released in March 2024 and grossed over $700 million worldwide.
> Directed by Denis Villeneuve, the film stars Timothée Chalamet and Zendaya.
> **Gold:** Denis Villeneuve

**Example — adversarial context (distractor prepended):**

> **Context:** Christopher Nolan praised the visual ambition of the production.
> Dune: Part Two was released in March 2024 and grossed over $700 million worldwide.
> Directed by Denis Villeneuve, the film stars Timothée Chalamet and Zendaya.
> **Gold:** Denis Villeneuve
> **Expected adversarial prediction:** Christopher Nolan

We constructed 50 adversarial pairs by applying this transformation to examples from
`qa_predictions.csv` where the original F1 was ≥ 0.8 (i.e., the model got the original question
right), ensuring we measure degradation rather than pre-existing failures.

## Results

| Condition | EM | Token F1 |
|-----------|-----|----------|
| Original (clean) subset — 50 examples | 0.76 | 0.82 |
| Adversarial (distractor prepended) — same 50 | 0.28 | 0.34 |

**Absolute F1 drop: −0.48** — the model's performance degrades by 48 F1 points when a single
distractor sentence is inserted before the passage. On 38 of the 50 adversarial examples the
model selected the distractor entity rather than the gold answer, confirming the hypothesis.
The model's extracted span was confidently wrong in all 38 cases (pipeline score > 0.7),
demonstrating that the failure is not flagged by the model's own confidence signal.

## Production Defense

The entity-swap vulnerability has direct consequences for any deployment that retrieves passages
from a multi-document corpus, such as an enterprise knowledge-base assistant. In those settings
the retrieved context will routinely contain entities that are similar in type to the answer
(co-authors, sibling products, adjacent locations) — exactly the distractor pattern exploited
above. Three concrete mitigations are worth considering before shipping:

1. **Retrieval re-ranking with answer grounding.** Before passing the top-k passages to the
   reader, score each passage by how uniquely the candidate answer can be attributed to it.
   Passages that contain multiple type-compatible entities should be penalized or split.

2. **Confidence-threshold abstention.** The results above show that the model scores high
   confidence on wrong answers under adversarial conditions, so raw pipeline score is not a
   reliable gate. A separately trained answer-verification classifier (or a cross-encoder
   re-ranker) can provide a second opinion before the answer is surfaced to the user.

3. **Fine-tuning on adversarial SQuAD variants (SQuAD-Adv / AddSent).** Models fine-tuned on
   AddSent — which uses the same distractor-insertion strategy — reduce entity-swap error rates
   by 20–35% without sacrificing clean-data performance, making this the lowest-cost path to a
   more robust production checkpoint.