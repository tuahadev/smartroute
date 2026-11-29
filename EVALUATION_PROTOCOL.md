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
| C_ref, L_ref | **Frozen 29 Nov:** $0.007456 and 6.3873 s, measured on the full train split (section 5.2) |
| Reward weights | **Frozen 29 Nov:** 0.5/0.3/0.2, chosen on the validation split by the rule in section 5.1 |
| Privacy detectors (over-blocking fix) | **Fixed and measured 24 Nov.** Suite: 0 leaks, 0 over-blocked, precision and recall 1.00. Held-out: 10/10 sensitive, 9/10 benign. The privacy-suite numbers for the report come from this run. |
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

### 2.1 Data sources and licences (checked 23 November 2026)

| Dataset | Use | Licence | Notes |
|---|---|---|---|
| QASPER (`allenai/qasper`) | Primary benchmark | CC BY 4.0 | Attribute in the report. Paper text is not redistributed; only ids are stored in `workload_manifest.json`. |
| LLMRouterBench (`NPULH/LLMRouterBench`) | Secondary, exploratory benchmark (section 9): offline replay of precomputed outcomes, no API cost | MIT, covering code and the benchmark data. Its source datasets keep their own licences. | The Hugging Face card states no licence; the MIT scope is in the GitHub LICENSE. |
| GSM8K (`openai/gsm8k`) | Candidate extra slice (reasoning) | MIT | |
| HotpotQA (`hotpotqa/hotpot_qa`) | Candidate extra slice (multi-hop) | CC BY-SA 4.0 | Share-alike applies to derived data we publish. |
| SQuAD 2.0 (`rajpurkar/squad_v2`) | Candidate extra slice (easy and unanswerable) | CC BY-SA 4.0 | Share-alike applies. |

Not used:
- **RouterBench:** no data licence is stated, and the data ships as Python pickle files. Loading a pickle can run arbitrary code.
- **LongBench and QuALITY:** no data licence is stated.
- **The Routing Plateau data:** no download location is published.
- **RouteLLM preference data:** Apache-2.0, but it has only strong-vs-weak pairs.
- **TwinRouterBench:** it is about per-step agent routing.

Any extra dataset is added only by an amendment (section 8), before validation or test results are looked at.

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
- **Hand check:** 30 random answers were read by Claude against the references, and no grade looked wrong. A team member then scored them on 25 Nov: within one point of the judge on **30/30**, with 0 clear disagreements and Spearman 0.91 (step 4.5).
- **Cost:** measured at $0.0016 per answer, about 540 input and 55 output tokens. The full run is about 1,750 answers, so about $2.80.

### 4.4 Known limitations (state them in the report)

- **One judge model.** Agreement with a second judge is evidence of consistency, not of correctness.
- **Partial references.** QASPER references are sometimes partial or contain extraction debris. The judge then marks down answers that omit reference details. This affects all models equally.
- **Abstract as reference.** For summaries the abstract is the only reference. A wrong detail from the body of the paper that does not contradict the abstract can go unpunished. The human ratings, weighted 0.7 where they exist, are the check on this.
- **Not perfectly deterministic.** Temperature cannot be set to 0, so a seed is used instead; see the repeatability figures above.
- **Rate limits.** OpenRouter rate-limited sol on 6–10 of 175 requests. The script caches every judgment and the run is repeated until all answers are graded. A rate-limited request is not charged.

### 4.5 Still to do for the metric

1. ~~A team member reads `judge_review.csv`~~ **Done 25 Nov: the judge passed.**
   - **Who:** one team member scored the same 30 answers.
   - **Agreement:** the same score on 24/30, within one point on **30/30**, and **0** answers 2+ points apart (the limit was 3). Spearman 0.91.
   - **Direction:** the human was slightly stricter, by −0.13 points on average.
   - **Other judge:** the reviewer's only "disagree" marks were against the unused second judge (terra), not the frozen judge.
   - **Files:** `judge_review_human.xlsx` and `judge_review_human_scores.json` in the pilot results.
   - **Limits:** this is a single reviewer on the train split. It is a sanity check, not the formal blinded rating of step 2.
2. **After the blinded human ratings, report agreement.** `judge_outcomes.py` prints Spearman, Pearson and the mean absolute difference between the judge and the mean human score when `data/ratings.json` exists. The proposed target is Spearman ≥ 0.6; if it is lower, report it as a limitation.

## 5. Reward and calibration

- **Reward:** R = 0.5·Q + 0.3·(1 − min(cost / C_ref, 1)) + 0.2·(1 − min(latency / L_ref, 1)).
- **Mode:** "split". The router learns quality and calculates cost and latency. **This is a deviation from the proposal** (see section 7).
- **C_ref = $0.007456 (frozen 29 Nov; the pilot proposed $0.0080).** This is the median measured cost of a completed strong-model request on the full train split. The old default of $0.002 made the strong model impossible to choose.
- **L_ref = 6.3873 s (frozen 29 Nov; the pilot proposed 8.3 s).** This is the 90th percentile of the latency of completed calls on the full train split.
- **Weights: 0.5/0.3/0.2 (frozen 29 Nov, section 5.2).** They were chosen on the **validation** split so that the oracle can meet the target (at least 20% cheaper than strong-only, with a quality difference above −0.05). With the frozen judge and the default 0.5/0.3/0.2, the pilot oracle already meets it: 95% cheaper, quality difference −0.004.

### 5.1 Selection rule for step 5 (written 29 Nov 2026, before any validation result was computed)

The full run's validation and test splits had not been summarised when this rule was written. Only train-split summaries had been printed.

1. **Confirm C_ref and L_ref on the full train split (353 requests),** using the same definitions as the pilot:
   - C_ref is the median cost of a strong-model call.
   - L_ref is the 90th percentile of latency over all calls.
   - Both are measured on the train split only. These values replace the pilot's proposed values, because the definition is unchanged and there is six times more data.
2. **Candidate weights,** in this order: 0.5/0.3/0.2 (default), 0.6/0.3/0.1, 0.7/0.2/0.1, 0.8/0.1/0.1. The quality weight rises step by step, and no candidate lowers it below the default.
3. **For each candidate, on the validation split (118 requests):** compute the oracle's cost saving against strong-only and the quality difference with its document-clustered 95% CI. Also train the frozen ridge router on train and report the same numbers for it, for information only.
4. **Choice:** take the **first** candidate in that order whose **oracle** meets the target (saving ≥ 20% and the lower CI bound of the quality difference > −0.05). The frozen router's validation result does not affect the choice; it is only reported. If no candidate meets the target, keep 0.5/0.3/0.2 and report that the target is not reachable.
5. **Freeze** the chosen weights, C_ref and L_ref here, and commit, before `evaluate.py` is run on the test split.

Script: `scripts/choose_weights.py` (reads only the train and validation rows).

### 5.2 Result of step 5 (29 Nov 2026), frozen

Validation split: 118 requests, baseline strong-only (claude-sonnet). The rule was committed (`427c68a`) and the script (`3204951`) before this was run. Test results have not been computed.

| Weights | Oracle saving | Oracle ΔQ [95% CI] | Oracle meets target | Frozen ridge saving | Frozen ridge ΔQ [95% CI] | Frozen ridge mix local/cheap/strong |
|---|---|---|---|---|---|---|
| **0.5/0.3/0.2** | 95.1% | +0.044 [+0.017, +0.077] | **yes → chosen** | 94.9% | −0.019 [−0.039, +0.000] | 1% / 99% / 0% |
| 0.6/0.3/0.1 | 95.4% | +0.044 [+0.017, +0.077] | yes | 94.9% | −0.019 [−0.039, +0.000] | 1% / 98% / 1% |
| 0.7/0.2/0.1 | 92.4% | +0.057 [+0.034, +0.085] | yes | 94.9% | −0.019 [−0.039, +0.000] | 1% / 98% / 1% |
| 0.8/0.1/0.1 | 88.7% | +0.066 [+0.042, +0.094] | yes | 94.9% | −0.019 [−0.039, +0.000] | 1% / 98% / 1% |

- **Frozen settings:** weights 0.5/0.3/0.2, C_ref $0.007456, L_ref 6.3873 s, reward mode "split". They are saved as `evaluation/policy_frozen.json`; pass that file to `evaluate.py --policy-json` for the test-split evaluation.
- **Reading, for information only:**
  - The oracle meets the target with every candidate, so the default weights stand.
  - The frozen router also meets the target on validation, but it sends almost everything to the cheap model. The oracle sends about a quarter of requests to the local model at higher quality. That gap is what the learned routers have to close on test.
- The full numbers are in `evaluation/weights_choice_validation.json`.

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
| 23 Nov 2026 | LLMRouterBench added as a **secondary, exploratory** benchmark (section 9) | It gives a free, independent check of the routers on 3,184 questions. Its test split was looked at while the converter was built, so these runs are exploratory, not confirmatory. |
| 29 Nov 2026 | C_ref and L_ref re-measured on the full train split ($0.0080 → $0.007456; 8.3 s → 6.3873 s); weights frozen at 0.5/0.3/0.2 (section 5.2) | The definitions are unchanged, and the full train split has six times the pilot's data. The rule was written and committed before any validation result was computed, and no test result was looked at. |

## 9. Secondary benchmark: LLMRouterBench (exploratory)

**What it is.** Precomputed answers, scores and costs, converted by `backend/scripts/convert_llmrouterbench.py`. The data is in `D:\fyp\external\llmrouterbench` and is not in git.
- Six test sets: AIME, GPQA, LiveCodeBench, LiveMathBench, MMLU-Pro and ArenaHard.
- In these sets SmartRoute's own local model, Llama-3.1-8B-Instruct, answered exactly the same prompts as the API models. The script checks that the ground truth and question text match.
- 3,184 questions; split 60/20/20 per question, stratified by test set, seed 13.

**What is ours, not the benchmark's (declare in the report):**
- Local cost is set to 0.
- Latency is **estimated** from token counts with the pilot's measured throughputs.
- Features are the gateway's own heuristics, without embeddings.
- C_ref and L_ref are calibrated on its train split.

**Tiers.** Matched by price to SmartRoute's tiers:
- local: Llama-3.1-8B-Instruct
- cheap: Qwen3-235B-A22B-2507, $0.09 / $0.60 per million tokens (Haiku 5.5 costs $0.10 / $0.50)
- strong: Claude Sonnet 4, $3 / $15 (the Sonnet family)
- sensitivity run: GPT-5 as strong

**Exploratory results (test split, 635 questions):**

| | Strong = Claude Sonnet 4 | Strong = GPT-5 |
|---|---|---|
| Quality: local / cheap / strong only | 0.22 / 0.71 / 0.64 | 0.22 / 0.71 / 0.85 |
| Frozen ridge and LinUCB | Same picks as cheap-only: 93% cheaper than strong, ΔQ +0.067 (target met) | Same picks as cheap-only: 97% cheaper, ΔQ −0.13 (target not met) |
| Rules router | ΔQ +0.022, 90% cheaper | ΔQ −0.17, 95% cheaper |
| Oracle | ΔQ +0.134, 88% cheaper | ΔQ +0.027, 70% cheaper |
| Random at the same cost | quality 0.25 | quality 0.24 |
| Frozen ridge with weights 0.8/0.1/0.1 | — | 34% cheaper, ΔQ −0.040, strong share 45% |

**Reading:**
1. **The learned routers converge to the best single model.** That is the cheap model here. The oracle shows real head-room: +0.067 quality when Sonnet 4 is the strong tier; with GPT-5, quality matching the strong model at 70% lower cost. The routers do not capture it. This matches LLMRouterBench's own finding and "The Routing Plateau" (2026): routers rarely beat the best single model.
2. **The likely cause is the features.** Without embeddings, the context vector hardly differs between questions: every request is "chat", there is no document, and only the complexity heuristic varies. So the router learns only which model is best on average.
3. **Which tier wins depends on the weights.** With 0.5/0.3/0.2 the strong model is almost never worth its price. A quality weight of 0.8 brings it to 45% of requests.
4. **Rules lose to learned routing.** The keyword rules are worse than always using the cheap model in both runs.

**Pre-specified next analysis (confirmatory):**
- **What:** the same conversion, splits, tiers and C_ref/L_ref, with the 16-dimensional MiniLM embedding block fitted on the train split (`fit_features.py` equivalent).
- **Question:** do embeddings let the frozen ridge or LinUCB beat the best single model? Count yes if the mean reward on test is higher, with a 95% bootstrap CI that excludes 0.
- **Where it runs:** where `sentence-transformers` is installed, for example the Kaggle notebook.
