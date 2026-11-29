# SmartRoute: work on the `llm-judge` branch (22–29 November 2026)

This page explains, in plain words, what was added on this branch, which data was used, how the evaluation works, and what the results are so far. It is for the team. The detailed rules are in [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md).

**Where to find it:** branch `llm-judge` of `github.com/tuahadev/smartroute`. It branched from Maarij's `main` at commit `b17f968` (18 Nov) and **is not merged into `main`**. Section 7 lists where it overlaps with the work that was added to `main` since then.

---

## 1. In one minute

- **The goal of SmartRoute:** for each request, pick one of three AI models.
  - a free **local** model, private because data stays on our machine
  - a **cheap** cloud model
  - a **strong**, expensive cloud model
- **The aim:** spend much less than "always use the strong model" without losing answer quality, and never send private data to the cloud.
- **What this branch adds:**
  1. A fair way to **score answer quality**: an AI judge, checked against human marks.
  2. A **fix for the privacy filter**, which was blocking harmless requests.
  3. A full benchmark run with **real cloud models**: 588 requests × 3 models, $8.32.
  4. A written **evaluation rulebook**, and reward weights chosen fairly on validation data.
  5. A second, free test dataset (**LLMRouterBench**).
  6. **Kaggle notebooks**, so all the heavy work runs on free GPUs.
- **Status:** steps 1–5 of 9 are done. Next is training the router (step 6) and the final test (step 7).

---

## 2. The data we used

### 2.1 QASPER: the main dataset
- **What it is:** questions that people asked about real AI research papers, with answers written by experts.
- **Source:** `allenai/qasper`, licence CC BY 4.0. We must credit it in the report.
- **What we built from it:** 588 requests over 120 papers (random seed 13).

| Type of request | How many | Example |
|---|---|---|
| Question about a paper (doc_qa) | 360 | "Which datasets did the authors use?" |
| Summary | 60 | "Summarise this paper" (the paper's abstract is the reference answer) |
| Explain | 60 | "Explain the method in simple terms" |
| Long input (stress_long) | 40 | The whole paper is put in the prompt |
| Hard / tricky (stress_failure) | 40 | The search step finds the wrong part of the paper |
| No answer in the paper (stress_unanswerable) | 28 | The right reply is "the paper doesn't say" |

- **Splits,** by paper, so no paper appears in two groups:

| Split | Papers | Requests | Used for |
|---|---|---|---|
| Train | 72 | 353 | teaching the routers |
| Validation | 24 | 118 | choosing settings (the reward weights) |
| Test | 24 | 117 | the final result only, looked at once at the end |

- **The pilot:** 60 train requests were run first (22 Nov) to check costs and set up the judge.

### 2.2 LLMRouterBench: a free second check
- **What it is:** 3,184 questions from maths, science, coding and general-knowledge tests. Each one already has answers from a small, a medium and a large model.
- **Source:** `NPULH/LLMRouterBench`, MIT licence.
- **Why it's useful:** our routers can be **replayed** on it at **no API cost**.
- **How it's labelled:** exploratory, a side check, not the main result.

### 2.3 Privacy test cases
- **The suite:** 200 made-up cases. In 150, the request must stay local (for example a CNIC number, a phone number or a patient name). In 50, cloud use is allowed.
- **Held-out check:** 20 extra cases written afterwards (10 private, 10 harmless) to check the fix on examples it had never seen.

### 2.4 Datasets we checked and did not use

| Dataset | Why not |
|---|---|
| RouterBench | no data licence, and its files could run hidden code |
| LongBench, QuALITY | no licence stated |
| RouteLLM data | only compares two models |
| GSM8K, HotpotQA, SQuAD 2.0 | licences are fine; kept as possible extras |

---

## 3. The models

| Role | Model | Where it runs | Price per million tokens (in / out) |
|---|---|---|---|
| Local (free, private) | Llama 3.1 8B | Ollama on Kaggle's 2× Tesla T4 GPU | free |
| Cheap | Claude Haiku 5.5 | OpenRouter (cloud) | $0.10 / $0.50 |
| Strong | Claude Sonnet 5.5 | OpenRouter (cloud) | $2.00 / $10.00 |
| **Judge** (marks answers) | GPT `gpt-6.2-sol`, low reasoning effort | OpenRouter (cloud) | about $0.0015 per answer |

The judge is from a different company than the models it marks, so it has no reason to favour its own family.

---

## 4. What was built, and how each part works

### 4.1 The AI judge: scoring answer quality
- **Problem:** the old score counted shared words with the reference answer. A correct answer in different words got 0.24 out of 1.
- **How the judge works:**
  1. It gets the question, the expert's reference answer and the model's answer.
  2. It marks the answer from 1 to 5 using written rules. There are separate rules for normal questions, "no answer in the paper" questions, and summaries.
  3. It never sees which model wrote the answer, and is told not to reward length.
  4. It replies in a fixed format. The mark becomes a score from 0 to 1.
- **How it was chosen and checked:**
  - Two GPT judges were compared on the pilot. `gpt-6.2-sol` was stricter and more consistent.
  - The summary rules were fixed once (version 2), because version 1 gave almost every summary a 3.
  - **Human check:** a team member marked 30 answers by hand. **30/30 were within 1 point of the judge**, 24/30 were exactly equal, and the agreement score (Spearman) was 0.91.
  - The judge was then **frozen**, so nothing about it may change.
- **Files:** `backend/app/evaluation/judge.py`, `backend/scripts/judge_outcomes.py`, `backend/scripts/compare_judges.py`.

### 4.2 Privacy fix: harmless requests were being blocked
- **Problem:** the name detector (GLiNER) read the word "SmartRoute" in our own instructions as a person's name. So every request looked private, and **all 40 harmless test requests were wrongly kept off the cloud**.
- **Fix:**
  1. **Our own instructions are no longer scanned.** The user's text still is.
  2. **A common-sense check on what the AI detectors find:**
     - a number counts as an ID only if a word like "CNIC" or "account" is nearby
     - a date counts as a birth date only if "born" or "DOB" is nearby
     - a short all-capitals word like "NASA" is not treated as a person
- **Result:** checked on Kaggle with all detectors on (24 Nov); see section 5.3.
- **Files:** `backend/app/core/privacy/gate.py`, `backend/app/core/privacy/scanner.py`, and `backend/scripts/diagnose_scanner.py`, which shows what each detector found.

### 4.3 The evaluation rulebook
- **File:** [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md).
- **What it does:** it fixes every choice **before** results are seen, so nobody can tune things to look good. That covers the data, splits, models, judge, reward, the target, the deviations from the proposal, and a log of every change.
- **How it works:** each item is "frozen", "proposed" or "pending". A frozen item can only change through a dated amendment that gives the reason.

### 4.4 Collecting answers safely (paid runs)
- **What happens:** every request goes to all three models. Each answer is saved with its cost and time.
- **If a call breaks** (no credit, server error): it's put aside and retried on the next run.
- **If one model fails 5 times in a row:** the run **stops** with a clear message instead of saving broken results.
- **Spending limit:** a run stops at a set amount, and running it again continues where it stopped.
- **File:** `backend/scripts/collect_outcomes.py`.

### 4.5 Choosing the reward weights fairly
- **The router's score for each option:** **50% quality + 30% cheapness + 20% speed**.
  - "Cheapness" and "speed" are measured against two yardsticks set from the train data:
    - **C_ref = $0.0075:** the typical cost of one strong-model request
    - **L_ref = 6.4 s:** a slow response time
  - Anything that costs C_ref or more, or takes L_ref or longer, gets zero for that part.
- **How the weights were chosen:**
  1. The rule was written in the rulebook and saved **before** any numbers were computed.
  2. Four settings were tried in order (0.5/0.3/0.2, 0.6/0.3/0.1, 0.7/0.2/0.1, 0.8/0.1/0.1), on **validation data only**.
  3. The first one that passed was kept: the default **0.5 / 0.3 / 0.2**.
- **File:** `backend/scripts/choose_weights.py`. It deletes the test rows when it reads the data, so it can't see them.
- **Frozen settings:** `evaluation/policy_frozen.json`.

### 4.6 LLMRouterBench converter
- **What it does:** turns the public dataset into our format, so our routers can be replayed on it.
- **Details:**
  - The tiers are a small model (Llama-3.1-8B), a medium model (Qwen3-235B) and a large model (Claude Sonnet 4, or GPT-5).
  - Response times are estimated with a speed formula measured on our own pilot.
  - Prices come from the dataset's token counts.
- **File:** `backend/scripts/convert_llmrouterbench.py`.

### 4.7 Kaggle notebooks (free GPUs)

| Notebook | What it does |
|---|---|
| `kaggle/smartroute_pilot.ipynb` | the 60-request pilot (22 Nov) |
| `kaggle/smartroute_judge.ipynb` | compares the two candidate judges |
| `kaggle/smartroute_privacy.ipynb` | privacy suite with all detectors on |
| `kaggle/smartroute_full_run.ipynb` | the full run: 588 × 3 answers, judging, and the LLMRouterBench test |

- **Getting the code there:** `kaggle/upload_code_to_kaggle.sh` uploads the committed code to Kaggle as a private dataset.
- **The API key:** it is kept in Kaggle's Secrets box and deleted before the results are saved.

### 4.8 Tests
- About 30 new automatic tests. The whole project now has **159 tests, all passing**.

---

## 5. How the evaluation works

1. **Collect:** every request is answered by all three models, so we know what *each* model would have done.
2. **Score:** the judge marks every answer, and cost and time are measured.
3. **Train:** routers learn from the **train** split.
4. **Tune:** settings are chosen on **validation**.
5. **Test once:** all routers are compared on the **test** split.

**What success means (the target):** at least **20% cheaper** than always using the strong model, **and** a quality loss smaller than **0.05**. The loss must stay small even at the pessimistic end of the 95% confidence interval.

**The routers being compared:**

| Router | How it decides |
|---|---|
| Rules | Fixed if-then rules, for example "long or hard-looking → strong" |
| Frozen ridge | Learns once: predicts each model's mark from 27 numbers describing the request (length, task type, "looks hard" score, and 16 numbers for the meaning of the text) |
| ε-greedy bandit | Starts from the frozen router and keeps learning; sometimes tries another model to check |
| LinUCB | Keeps learning, tries the models it is least sure about, slowly forgets old data, and has a spending limit |
| kNN | Copies the best model of the 10 most similar past requests |
| Always local / cheap / strong | For comparison |
| Random at the same cost | Shows whether a router is better than luck |
| **Oracle** | Not a real router: it **looks at the answers first** and picks the best model each time. It shows the best score possible. |

Privacy comes first. Before any router chooses, models that are not allowed (for example cloud models for private data) are removed.

---

## 6. Results so far

### 6.1 Pilot (22 Nov, 60 train requests)
- **Average marks:** local 0.65, cheap 0.82, strong 0.84.
- **Oracle:** 95% cheaper than always-strong, with almost no quality loss (−0.004).
- **The old "looks hard" keyword score** predicts no better than a coin toss (0.51), so a learned router is needed.

### 6.2 Judge check (25 Nov)
- 30/30 human marks within 1 point of the judge, so the judge is accepted.

### 6.3 Privacy (24 Nov, Kaggle, all detectors on)

| | Result |
|---|---|
| Private requests sent to the cloud without permission | **0 of 150** |
| Leaks caused by a missed detection | **0** |
| Harmless requests wrongly blocked | **0 of 50** (before the fix: all 40 of the 40 tested) |
| Detector precision / recall | 1.00 / 1.00 |
| Held-out new examples | 10/10 private caught, 9/10 harmless passed. The miss: "model" was read as a name, which is the safe direction. |

### 6.4 Full run (28 Nov, Kaggle GPU)
- **Size:** 1,764 answers with **0 broken calls**, and 1,746 judged with 0 errors.
- **Cost:** **$8.32** ($5.64 for answers, $2.68 for judging).
- **Time:** about 2 hours of running, after 6 hours waiting for a free GPU.
- **Average marks on the train split** (0–1; test is not looked at yet):

| Request type | Local (free) | Cheap | Strong |
|---|---|---|---|
| Question about a paper | 0.62 | 0.70 | 0.70 |
| Summary | 0.62 | 0.73 | 0.73 |
| Explain | 0.57 | 0.68 | 0.70 |
| Long input | 0.69 | 0.94 | 0.95 |
| No answer in the paper | 0.82 | 0.97 | 1.00 |
| Hard / tricky | 0.48 | 0.58 | 0.65 |

- **What this means:**
  - **The cheap model is almost as good as the strong one, at about 1/20 of the price.** The strong model clearly wins only on the hard, tricky requests.
  - The free local model is weaker, but it is the private option.
  - The old word-count score barely agrees with the judge (0.29), which confirms that changing the quality score was necessary.

### 6.5 Validation (29 Nov, step 5)

| Router | Cheaper than always-strong | Quality vs always-strong | Where requests go (local / cheap / strong) |
|---|---|---|---|
| Oracle (best possible) | 95% | +0.044 | 24% / 75% / 1% |
| Frozen ridge (our trained router) | 95% | −0.019 | 1% / 99% / 0% |

- **Both meet the target.** But our router sends almost everything to the cheap model.
- **The oracle shows there is room to do better:** about a quarter of requests could go to the free local model, *with better quality*.
- **Step 7 will test** whether the learning routers (bandit, LinUCB, kNN) find those requests.

### 6.6 LLMRouterBench (exploratory)
- **With Claude Sonnet 4 as the large model:** the medium model is *better* than the large one, so the routers learn "always medium" and meet the target (93% cheaper).
- **With GPT-5 as the large model:** the routers still pick "always medium" and miss the target (quality −0.13). The oracle shows 70% savings are possible with no quality loss.
- **What this means:** the request description doesn't yet tell the routers *when* the large model is needed.

---

## 7. Overlap with `main` (since 22 Nov)

Since this branch started, `main` has gained a GPU-server run with all-local models, its own correctness judge (`gemma4:26b`), a trained baseline router, and Router v2.

| | This branch | `main` |
|---|---|---|
| Models | **Real cloud models** (Claude Haiku / Sonnet) with **real prices and speeds**, plus Llama 3.1 8B | Local models on the server, with **simulated** cloud prices and speeds |
| Judge | GPT `gpt-6.2-sol`, checked against 30 human marks | `gemma4:26b` |
| Privacy fix | system prompt skipped, plausibility filters | greeting / form-of-address filter and other fixes |

Four files were changed separately on both sides and will need a decision when merging:
- `judge.py`
- `judge_outcomes.py`
- `scanner.py`
- `gate.py`

What this branch adds that `main` does not have:
- measured **real** cloud cost and latency
- a judge checked against human marks
- a privacy fix measured at **0 over-blocking**
- the LLMRouterBench check

---

## 8. Steps and what is next

| # | Step | Status |
|---|---|---|
| 1 | Check the privacy fix | ✅ 24 Nov |
| 2 | Check the judge against human marks | ✅ 25 Nov |
| 3 | Prepare the full-run notebook | ✅ 25 Nov |
| 4 | Full run on Kaggle | ✅ 28 Nov, $8.32 |
| 5 | Choose the reward weights on validation | ✅ 29 Nov: 0.5 / 0.3 / 0.2 |
| 6 | Train the routers on train | next (free, laptop) |
| 7 | Final test on the test split | after 6 |
| 8 | Two teammates rate 120 answers blind | to do |
| 9 | Tell the supervisor about the changes from the proposal: the "split" reward mode, the LLM judge, and OCR being added | to do |

**Total API spend so far:** about **$9.90** (pilot $0.70, judge tests $0.87, full run $8.32).

## 9. Where the files are

| What | Where |
|---|---|
| Rulebook | [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) |
| Full-run summaries: log (train-only QASPER summary), code version, hardware, LLMRouterBench reports, privacy report | [results/2026-11-28_cloud_full_run/](results/2026-11-28_cloud_full_run/) |
| Frozen reward settings and the validation numbers | [evaluation/](evaluation/) |
| Raw answers and judge marks | not in git, because they contain paper text. They are in the Kaggle output of `k230713/smartroute-full-run` (`smartroute_full_results.zip`). |
| Day-by-day notes | [PROGRESS.md](PROGRESS.md), [CLAUDE.md](CLAUDE.md) |
