# SmartRoute evaluation protocol

Version 1. Last changed: 23 November 2026.

This document fixes how the benchmark is run and scored, before the full run. It is written for the team and the supervisor.
- **Frozen:** may only change by an amendment at the end of this document, with the reason.
- **Proposed:** taken from the pilot, to be confirmed by the team.
- **Pending:** still to be decided, and must be decided before the full run.

## 1. Status

| Item | Status |
|---|---|
| Workload and splits | Frozen (built 22 Nov) |
| Models and hardware | Frozen |
| Quality metric (LLM judge) | **Frozen 23 Nov** |
| C_ref, L_ref | Proposed from the pilot |
| Reward weights | Pending: choose on the validation split |
| Privacy detector thresholds (PERSON over-blocking) | Pending |
| Judge-vs-human agreement | Pending: needs the blinded ratings |

## 2. Workload

- **Source:** QASPER (`allenai/qasper`), seed 13, 120 papers.
- **Splits:** 60/20/20 by paper, so no paper appears in two splits: 72 train, 24 validation and 24 test papers. That gives 353, 118 and 117 requests, 588 in total.
- **Categories:**

| Category | Requests |
|---|---|
| doc_qa | 360 |
| summary | 60 |
| explain | 60 |
| stress_long (whole paper in the prompt) | 40 |
| stress_failure | 40 |
| stress_unanswerable | 28 |

- **Pilot:** 60 requests from the **train split only**, stratified by category. No validation or test request was seen before this protocol was written.
- **Features:** the feature scaling and embedding block (`artifacts/features.json`) were fitted on the train split once and are not refitted. Refitting would make stored outcomes unusable.

## 3. Models and test machine

| Tier | Model | Served by | Price per M tokens (in / out) |
|---|---|---|---|
| local | llama3.1:8b, `num_ctx` 8192 | Ollama 0.40.17 on 2× Tesla T4 (Kaggle) | 0 |
| cheap | Claude Haiku 5.5, low reasoning effort | OpenRouter, pinned to google-vertex, no fallback | $0.10 / $0.50 |
| strong | Claude Sonnet 5.5 | OpenRouter, pinned to google-vertex, no fallback | $2.00 / $10.00 |

- **Prices:** read from OpenRouter's live list at collection time. The registry snapshot is in the pilot `manifest.json`.
- **Local hardware profile:** about 29 tokens/s generation on a short prompt. On a 3,000-token document prompt, about 25 tokens/s generation and a 4.8 s median wall time. Source: `hardware_profile.json`.
- **Privacy detectors during collection:** regex only. The `stress_long` prompts contain whole public papers full of author names, and the name detectors would keep them all local. The benchmark content is public. Privacy is measured separately by the 200-case privacy suite, which runs with Presidio and GLiNER on.

## 4. Quality metric: LLM judge (frozen)

### 4.1 Frozen settings

| Setting | Value |
|---|---|
| Judge model | `openai/gpt-6.2-sol` via OpenRouter |
| Reasoning effort | low |
| Rubric | `judge-v2` (`backend/app/evaluation/judge.py`) |
| Determinism | The model rejects `temperature`, so a fixed `seed` = 13 is sent instead. JSON reply mode. |
| Scale | 1–5, normalised to A = (s − 1) / 4 |
| Code | `backend/scripts/judge_outcomes.py`. It warns if run with any other judge, effort or rubric. |

### 4.2 How an answer is graded

- **What the judge sees:** the question or instruction, the QASPER reference answer(s) and the candidate answer. It never sees the model's name, tier or cost.
- **Document questions:** graded against the annotators' answers. Matching any one of them is enough, and a paraphrase counts as fully correct.
- **Unanswerable questions:** top score only for saying that the paper does not contain the answer. A confident made-up answer scores 1.
- **Summary and explain:** graded against the paper's abstract for the main points. Since v2, a detail that is absent from the abstract does not lower the score, because the model read the full paper. Missing main points, contradicting the abstract, or ignoring the instruction (length, plain language) do lower it.
- **Length:** the rubric is length-neutral. Extra correct detail neither earns nor loses points.
- **Failed calls** (refused, abstained or errored) are not judged. They take the failure reward (−1) as before.
- **Where the score enters:** the judge score replaces the lexical score as A. With a blinded human rating H, Q = 0.7·H + 0.3·A. The lexical score is kept as `quality_auto` for comparison only.
- **Scope:** the judge runs only on the public benchmark. It never sees live user traffic, which may be confidential. The live learner keeps learning from user ratings.

### 4.3 Why this judge (pilot evidence, 175 answers)

- **Family:** the judged models are Claude and Llama. A judge from either family could favour its own answers, so it had to come from another family.
- **Candidates:** two GPT models graded the same pilot answers: `gpt-6.1-terra` (cheaper) and `gpt-6.2-sol` (stronger).
- **Decision rule, set in advance:** keep the cheaper judge if it agrees with the stronger one with Spearman ≥ 0.8 and ≥ 90% of scores within one point.

| Measure (rubric v2) | All answers | Document questions | Summary and explain |
|---|---|---|---|
| Spearman, terra vs sol | 0.85 | 0.89 | **0.71** |
| Within one point | 97.7% | 99% | 95% |
| Terra higher / sol higher | | 8% / 3% | **40% / 0%** |

- **The rule passed overall but failed on summary and explain.** There, terra was never the stricter judge. Sol's reasons followed the rubric: for example, it gave 4 for "omits the central finding" where terra gave 5.
- **Sol was chosen as the stricter, rubric-faithful judge.** The extra cost over terra is about $1 for the whole benchmark.
- **Repeatability:** each judge re-graded the 115 answers whose rubric did not change between v1 and v2.
  - sol gave the same score 97% of the time, and every score was within one point
  - terra gave the same score 94% of the time
- **Rubric v1 to v2:** v1 penalised details that are not in the abstract, so 54 of 60 summary and explain answers scored 3 and the judge could not separate them. Under v2 the same answers spread over 3, 4 and 5 (27, 24 and 9).
- **Hand check:** 30 random answers were read by Claude against the references, and no grade looked wrong; notes are in `judge_review.csv`. **A team member must still check them** (step 4.5).
- **Cost:** measured at $0.0016 per answer, about 540 input and 55 output tokens. The full run is about 1,750 answers, so about $2.80.

### 4.4 Known limitations (state them in the report)

- **One judge model.** Agreement with a second judge is evidence of consistency, not of correctness.
- **Partial references.** QASPER references are sometimes partial or contain extraction debris. The judge then marks down answers that omit reference details. This affects all models equally.
- **Abstract as reference.** For summaries the abstract is the only reference. A wrong detail from the body of the paper that does not contradict the abstract can go unpunished. The human ratings, weighted 0.7 where they exist, are the check on this.
- **Not perfectly deterministic.** Temperature cannot be set to 0, so a seed is used instead; see the repeatability figures above.
- **Rate limits.** OpenRouter rate-limited sol on 6–10 of 175 requests. The script caches every judgment and the run is repeated until all answers are graded. A rate-limited request is not charged.

### 4.5 Still to do for the metric

1. **A team member reads `judge_review.csv`.** That is 30 answers. For each, record your own score and whether you agree with the judge. More than 3 clear disagreements means the rubric is revised, with an amendment, before the full run.
2. **After the blinded human ratings, report agreement.** `judge_outcomes.py` prints Spearman, Pearson and the mean absolute difference between the judge and the mean human score when `data/ratings.json` exists. The proposed target is Spearman ≥ 0.6; if it is lower, report it as a limitation.

## 5. Reward and calibration

- **Reward:** R = 0.5·Q + 0.3·(1 − min(cost / C_ref, 1)) + 0.2·(1 − min(latency / L_ref, 1)).
- **Mode:** "split". The router learns quality and calculates cost and latency. **This is a deviation from the proposal** (see section 7).
- **C_ref = $0.0080 (proposed).** This is the median measured cost of a strong-model request in the pilot. The old default of $0.002 made the strong model impossible to choose.
- **L_ref = 8.3 s (proposed).** This is the 90th percentile of measured latency in the pilot.
- **Weights: pending.** Choose them on the **validation** split so that the oracle can meet the target (at least 20% cheaper than strong-only, with a quality difference above −0.05). Then freeze them here. With the frozen judge and the default 0.5/0.3/0.2, the pilot oracle already meets it: 95% cheaper, quality difference −0.004.

## 6. Pilot results with the frozen judge (train split, 60 requests)

These are for planning only and are not reported as results. Mean quality per tier counts failed calls as 0.

| | Lexical score (old) | Judge (frozen) |
|---|---|---|
| Mean quality: local / cheap / strong | 0.34 / 0.27 / 0.25 | **0.65 / 0.82 / 0.84** |
| Cheapest adequate tier: local / cheap / strong | 42 / 13 / 5 | 36 / 16 / 8 |
| Rules router: overspent / right / underpowered | 47 / 8 / 5 | 43 / 10 / 7 |
| Complexity-score AUC for "needs the strong model" | 0.37 | **0.51** (chance) |
| Oracle mix and saving vs strong-only | cheap 47, local 13; 96% | cheap 52, local 8; 95% |
| Oracle quality difference vs strong-only | +0.128 | **−0.004** |

**Reading:**
- **The lexical score reversed the ranking of the tiers.** With the judge, the cloud tiers lead on document questions and long papers.
- **Strong is barely better than cheap.**
- **Routing has a lot of room:** a perfect router saves 95% of the cost at equal quality.
- **The keyword heuristic is no better than chance.** That is the gap the learned routers must close.

Source: `pilot_routing_with_judge.json` and the judged outcome files in the pilot results.

## 7. Deviations from the proposal (tell the supervisor)

1. **Reward mode "split"** in place of learning the whole reward ("full" mode remains available).
2. **LLM judge in place of lexical overlap** as the automatic quality score A (section 4).
3. **OCR for photos and scanned PDFs** added (`baidu/Unlimited-OCR`), although the proposal excluded it. It is not part of this benchmark.

## 8. Amendments

| Date | Change | Reason |
|---|---|---|
| 23 Nov 2026 | Judge rubric v1 → v2 for summary and explain | v1 penalised details absent from the abstract, so 54 of 60 answers scored 3. Done before the protocol was frozen; the pilot was re-graded. |
