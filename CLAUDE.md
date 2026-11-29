# SmartRoute: context for Claude Code

Read this first. It summarises the build sessions held on the development laptop (9–17 November 2026), so work can continue on the GPU server without the original chat. Details live in [PROGRESS.md](PROGRESS.md) (what was built, verified and still open) and [SETUP.md](SETUP.md) (server steps and every download link).

## The project

- **What:** SmartRoute, a final-year project (FAST NUCES Karachi, FYP-I). It is a gateway that routes each request to a local model, a cheap cloud model or a strong cloud model, using a contextual bandit. Privacy is a hard rule: confidential content does not leave the server unless the superadmin allows it for that user and the user consents for that message.
- **Team:** Aman Malik, Muhammad Maarij, Syed Tuaha Ahmed. Supervisor: Dr. Farrukh Salim Sheikh.
- **Source documents** (repo root):
  - `FYP Proposal.pdf`
  - `SmartRoute_LLM_Routing_Research_Guide.pdf`, which the build follows

## Where we are now (last session: 29 November 2026)

**Current state (29 Nov):**
- Steps 1–4 of the agreed plan are done. **Step 4 (the full QASPER run) finished on 28 Nov.** Its results are in `D:\fyp\full_results` (`extracted/data/outcomes_judged.jsonl` is the training table; `run_log.txt` is the readable log).
- Step 5 is done: the weights are frozen (protocol 5.2, `evaluation/policy_frozen.json`). Next is **step 6**: train the frozen router on train. Always pass `--policy-json evaluation/policy_frozen.json`.
- No router is trained yet.

- **Laptop phase (9–17 Nov):** all code was written on a laptop that ran no models.
- **Experiments run on Kaggle, not on a GPU server yet.** The laptop drives Kaggle with the Kaggle CLI (see "Infrastructure" below).
- **Kaggle pilot (22 Nov):** `kaggle/smartroute_pilot.ipynb` ran:
  - Ollama llama3.1:8b on 2× T4
  - Claude Haiku 5.5 and Sonnet 5.5 through OpenRouter
  - the QASPER pilot (60 prompts)
  - Presidio and GLiNER
- **Session of 23 Nov** (all on branch `llm-judge`, which is not yet merged into `main`):
  1. **LLM judge built, compared and frozen:** `gpt-6.2-sol`, rubric `judge-v2`. The pilot was re-graded for $0.87 in total.
  2. **[EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) created:** frozen, proposed and pending items, the dataset licences, and amendments.
  3. **LLMRouterBench added as a secondary, exploratory benchmark:** 3,184 questions with local, cheap and strong answers, replayed at no API cost. The learned routers converged to "always cheap". The pre-specified next test is the same run with embeddings.
  4. **Privacy over-blocking fixed** (commit `a07cd73`): our own system prompt is no longer scanned, because GLiNER read "SmartRoute" as a PERSON, and implausible ML findings are filtered. **Verified on 24 Nov** with Presidio and GLiNER on (Kaggle CPU run):
     - privacy suite: 0 leaks, 0 over-blocked, precision and recall 1.00
     - held-out: 10/10 sensitive detected, 9/10 benign clean
     - one false alarm: GLiNER tagged "model" as a PERSON. This is the safe direction, and it is not tuned away.
- **Full run, train split only (28 Nov, judge score 0–1):**
  - Cheap ≈ strong almost everywhere: doc_qa 0.70 vs 0.70, summary 0.73 vs 0.73, explain 0.68 vs 0.70, long 0.94 vs 0.95, unanswerable 0.97 vs 1.00. The only real gap is stress_failure, 0.58 vs 0.65.
  - Strong costs about 17–20× more than cheap; local is free at 0.48–0.82 and slower on long inputs.
  - Judge vs lexical Spearman is only 0.29, which confirms the lexical score was a poor quality measure.
  - The 14 unsuccessful calls are real outcomes (privacy or context-window abstentions, 1 truncated). There were no broken calls.
- **LLMRouterBench with embeddings (exploratory, run 28 Nov):**
  - With claude-sonnet-4 as strong: the cheap model beats strong, so the routers pick "always cheap" (saving 93%, ΔQ +0.067, target met).
  - With gpt-5 as strong: the routers still collapse to cheap and miss the target (ΔQ −0.134). The oracle shows 70% saving with ΔQ +0.027 is possible, so the features do not capture when strong is needed.
  - Higher quality weights move the routing toward strong (at 0.8/0.1/0.1: 47.5% strong, ΔQ −0.031).
- **Kaggle GPU accelerators:** this account is offered only None, GPU T4 x2 and TPU v5e-8 (P100 is retired). GPU quota is 30 h/week.
- **Kaggle GPU queue (observed waits):** 28 Nov (Saturday) about 6 h, 16:00 → 22:05 PKT; 22 Nov afternoon started at once; 23 Nov and 24 Nov evening (19:22) waited 15–20+ min and were cancelled; 25 Nov 21:24 started at once. The wait is unpredictable; record each one. CPU runs start immediately. Schedule GPU runs (the full benchmark) for morning or early afternoon Pakistan time.
- **Never run so far:** the OCR model, Docker and PostgreSQL.

### Is the router trained? Not yet (as of 24 Nov)

- **No trained router exists.** `scripts/train_frozen.py` is ready, but the real training data only comes from the full QASPER run (step 4 below). The pilot (60 prompts) was only for calibration and choosing the judge. The routers trained during the LLMRouterBench test were in memory only and thrown away. The live app uses the rules router until then.
- **Routers that will be tested:**
  - **Learned:** the frozen ridge router (trained once), the ε-greedy bandit, LinUCB (forgetting plus budget pacer) and kNN.
  - **Baselines:** the rules router; always local, always cheap and always strong; random at matched cost; the oracle as the upper bound.
- **Experiments** (`scripts/evaluate.py`):
  - the static test split (saving vs always-strong, ΔQ with a clustered bootstrap CI)
  - stream scenarios: task shift, latency drift and quality drop, where the bandits should adapt
  - weight sensitivity
  - the IPS check
- **Privacy comes first:** ineligible models are removed before any router chooses.

### The agreed plan (agreed with the user on 24 Nov; follow it in this order)

| # | Step | Who | Cost | Status |
|---|---|---|---|---|
| 1 | Check the privacy fix with all detectors on | Claude | free | ✅ **Done 24 Nov:** 0 leaks, 0 over-blocked, held-out 10/10 and 9/10 |
| 2 | Review `judge_review.csv` (30 answers) | the user and team | free | ✅ **Done 25 Nov:** 30/30 within one point, 24/30 the same, 0 clear disagreements, Spearman 0.91. The judge is accepted. The scored copy is `D:\fyp\pilot_results\data\judge_review_human.xlsx` (the user worked in an xlsx in Downloads). |
| 3 | Prepare the full-run notebook | Claude | free | ✅ **Done 25 Nov:** `kaggle/smartroute_full_run.ipynb` (commit `447a7a3`), code uploaded to Kaggle. Created on Kaggle by a setup push at 21:24 PKT; version 1 stopped at the secrets cell as intended, spending $0. |
| 4 | Full QASPER benchmark on Kaggle (GPU) | the user attaches the `OPENROUTER_API_KEY` secret and clicks Save & Run All | about $10 (caps: $12 collection, $6 judge) | ✅ **Done 28 Nov** (version 3, code `5c85c3b`): 1,764 calls with 0 broken ones, 1,746 answers graded with 0 judge errors. Measured spend: **$5.64 collection + $2.68 judge = $8.32** (key usage went from $1.59 to $9.90). GPU queue wait about **6 hours** (Saturday: clicked about 16:00 PKT, started 22:05 PKT); 108 min collection. 353 train / 118 validation / 117 test requests have all 3 models. |
| 5 | Choose the reward weights on the **validation** split and freeze them in the protocol | Claude | free | ✅ **Done 29 Nov:** the rule was pre-registered in protocol 5.1 (`427c68a`); `scripts/choose_weights.py` ran it. Frozen: **0.5/0.3/0.2, C_ref $0.007456, L_ref 6.3873 s**, saved in `evaluation/policy_frozen.json`. On validation the oracle saves 95% with ΔQ +0.044; the frozen ridge saves 95% with ΔQ −0.019 but sends 99% to cheap. |
| 6 | Train the frozen router on the **train** split and warm-start the bandits | Claude | free | after 5 |
| 7 | Final evaluation on the **test** split: all routers vs baselines, streams, sensitivity, IPS | Claude | free | after 6 |
| 8 | Blinded human ratings: 2 raters × 120 answers; report judge-vs-human agreement | two teammates | free | after 4 |
| 9 | Tell the supervisor about the deviations: split reward mode, LLM judge and OCR | the team | — | any time |

**Details per step:**

- **Step 1:** to re-run, `cd /d/fyp/tools/kaggle-kernels && ../kaggle/Scripts/kaggle.exe kernels push -p smartroute-privacy`. It runs on CPU (about 45 min). Fetch the results with `kernels output … --file-pattern '.*\.(json|jsonl|log)$'`; without the pattern it downloads the whole code copy. The results are in `D:\fyp\pilot_results\data\privacy_v4`.
- **Step 2:** the file is `D:\fyp\pilot_results\data\judge_review.csv`. The user fills in "YOUR score (1-5)" and "agree with judge? (y/n)", where "y" means the same score or one point apart, and saves it as CSV.
  - **When the user says it is ready:** count the "n" rows.
  - **3 or fewer:** the judge is accepted.
  - **More than 3:** review those rows with the user, revise the rubric with a protocol amendment, and re-grade the pilot (about $0.30).
  - The "old lexical" column is only for comparison; it was explained to the user as word-overlap scoring.
- **Step 3 (done):** `kaggle/smartroute_full_run.ipynb` does the following:
  - loads the code from the `smartroute-code` dataset
  - rebuilds the workload and **stops unless it is byte-identical to the pilot's** (`workload.jsonl` from `smartroute-pilot-results`), and reuses the pilot's `features.json`
  - collects all 588 × 3 with `COLLECT_BUDGET_USD = 12` (the pilot measured $0.70 for 60 requests, so expect about $7)
  - grades with `FROZEN_JUDGE` (`JUDGE_BUDGET_USD = 6`, up to 3 passes for rate limits)
  - prints **train-only** summaries (`judge_outcomes.py --report-splits train`)
  - runs the LLMRouterBench embedding test (`convert_llmrouterbench.py --embeddings`, both strong configurations)
  - deletes the key and saves `smartroute_full_results.zip`
  - **Kernel folder:** `D:\fyp\tools\kaggle-kernels\smartroute-full-run` (GPU, internet, both datasets attached).
  - **Ask the user before every push:** a pushed kernel runs at once. The auto-mode safety check enforces this; it blocked a push when the user had not yet agreed. The user OK'd the one setup push on 25 Nov.
- **Step 4: the user starts it in the Kaggle editor** (the notebook already exists):
  1. Open https://www.kaggle.com/code/k230713/smartroute-full-run → **Edit**.
  2. **Add-ons → Secrets:** tick `OPENROUTER_API_KEY`.
  3. **Session options:** **GPU T4 x2**, Internet on.
  4. **Input:** check that `smartroute-code` and `smartroute-pilot-results` are listed.
  5. **Save Version → Save & Run All → Save.** It takes about 2–3 hours.
  - **Expected cost:** about $7 collection and $3 judge (caps $12 and $6). A re-run skips finished work.
  - **When the user says it has started:** watch it with `kernels status k230713/smartroute-full-run`. When it is COMPLETE, download the outputs only with `cd /d/fyp/tools && kaggle/Scripts/kaggle.exe kernels output k230713/smartroute-full-run -p kaggle-out/full-run --file-pattern '.*\.(zip|json|jsonl|log)$'`, then unzip `smartroute_full_results.zip` into `D:\fyp\full_results`.
  - **Then:** summarise the **train split only** for the user in plain language, record the measured spend and the GPU wait, and go on to step 5.
  - **If it stops early:** the budget cap or the judge rate limit means the user simply runs it again. A failed smoke test or a workload hash mismatch means stop and investigate before re-running.
- **Steps 5–7:** pick the weights so the oracle can meet the target (≥ 20% saving, ΔQ above −0.05) **using validation only**. Freeze them in EVALUATION_PROTOCOL.md **before** looking at test results.
- **Step 8:** use `scripts/ratings.py export` and then `import`. `judge_outcomes.py --ratings` prints the agreement; the target is Spearman ≥ 0.6.
- **Step 9:** all deviations are listed in EVALUATION_PROTOCOL.md, section 7.

## Infrastructure (set up 23 Nov)

- **Git remotes:**
  - `origin` is Maarij's `github.com/maarijimran/smartroute`. Account `tuahadev` has **no push access** yet.
  - `mine` is the private copy `github.com/tuahadev/smartroute`. Push `llm-judge` there.
- **Kaggle account k230713:**
  - **CLI:** `D:\fyp\tools\kaggle\Scripts\kaggle.exe`. Its token is in `~/.kaggle/access_token`; never print it.
  - **Windows quirk:** the CLI fails on `-p` paths that contain `/`, so `cd` into the parent folder first.
  - **Private datasets:**
    - `k230713/smartroute-code`: the committed code with `COMMIT.txt`. Update it with `bash kaggle/upload_code_to_kaggle.sh "msg"` after committing.
    - `k230713/smartroute-pilot-results`: the pilot outputs.
  - **Notebooks:** they load the code from the attached `smartroute-code` dataset, falling back to a git clone. A pushed kernel runs at once.
  - **Secrets:** Kaggle Secrets (`OPENROUTER_API_KEY`) must be attached by hand in the notebook editor.
  - **Cancelling a run:** there is no CLI command. Use the notebook's Version history → ⋯ → Cancel on kaggle.com.
- **OpenRouter key for local scripts:** in `backend/.env` as `OPENROUTER_API_KEY`. The file is git-ignored, and the settings ignore extra variables.
- **Data outside the repository:**
  - `D:\fyp\pilot_results` holds the pilot outputs, judge grades and `judge_review.csv`.
  - `D:\fyp\external\llmrouterbench` holds LLMRouterBench (6.6 GB, MIT). Its converted tables are in the `smartroute/` and `smartroute_gpt5/` folders.
- **`backend/requirements-ml.txt` is not installed on the laptop** (team rule). Anything that needs Presidio, GLiNER or embeddings runs on Kaggle.

## Requirements the user set (keep them)

1. **Two phases:**
   - a chat interface
   - an OpenAI-compatible router API (`/v1/chat/completions`) that developers call from their own backends after storing their own paid cloud keys
2. **RBAC with three roles (superadmin, admin, user) in a single organisation.** Only the superadmin decides whether a user may send confidential queries to cloud models: an organisation default plus a per-user allow/deny/inherit. A cloud master switch overrides everything.
3. **Confidential queries are audited.** The audit row holds metadata, the detected entity types, a SHA-256 hash and a masked preview. The raw query text is never stored.
4. **Cloud providers:** Anthropic Claude, Google Gemini, Azure OpenAI and OpenAI-compatible endpoints. Ollama serves the local model.
5. **Industry-grade and self-hosted** on our server (Docker Compose: postgres, ollama, ocr, backend, frontend).
6. **OCR for photos and scanned PDFs** with `baidu/Unlimited-OCR`, served by vLLM on the server. This was added after the proposal, which excluded OCR: tell the supervisor.

## Privacy invariants (do not break)

- **Order of the gate:** detection (`core/privacy/scanner.py`, `PayloadGate.assess`) is separate from enforcement (`decide_cloud`). Ineligible models are removed *before* any routing policy runs, so exploration and retries only choose from what is left.
- **Final outbound check:** a second check runs on the exact payload just before any cloud call.
- **Fail closed:**
  - a detector error blocks the cloud
  - if no permitted model can answer, the request is refused with a reason (the API returns HTTP 403 `privacy_policy_block`)
  - there is never a silent cloud fallback
- **Derived content stays confidential:** turns that are summarised or dropped from history are still scanned. Only a local model may write conversation summaries.
- **OCR stays local:** the backend refuses a non-local OCR endpoint, and the mock OCR is refused in production. Images are re-encoded, which strips EXIF/GPS, before OCR.
- **Run the privacy suite** (`scripts/run_privacy_suite.py`) after any detector change. Regex alone misses person names; Presidio and GLiNER must be enabled on the server.
- **What is scanned:**
  - The gateway's own fixed system prompt (`KIND_SYSTEM`) is **not** scanned: it carries no user data, and GLiNER flags "SmartRoute" as a PERSON.
  - An API caller's system prompt is `KIND_CONVERSATION` and **is** scanned.
- **ML findings are filtered by `scanner.plausible()`:**
  - number-shaped types need a cue word nearby
  - a date of birth needs a birth cue
  - a number followed by a count noun is a quantity
  - an all-caps token of up to six characters is not a PERSON
  - Validated regex findings are kept. Do not loosen these filters without re-running the suite and the held-out check in `scripts/diagnose_scanner.py`.

## Layout

```
backend/app/
  config.py                 settings, env prefix SMARTROUTE_ (OCR, DB, retention ...)
  core/pipeline.py          one pipeline for chat, the API and the benchmark
  core/privacy/             scanner (regex + optional Presidio/GLiNER), gate
  core/routing/             rules, frozen ridge, epsilon-greedy, LinUCB + budget pacer
  core/providers/           ollama, openai-compatible, azure, anthropic, mock
  core/context.py           follow-up detection, history window, rolling local summary
  core/ocr.py, documents.py OCR client (vLLM), PDF/TXT/image extraction, BM25
  api/                      auth, chat, documents, registry, policy, analytics, openai_compat
  evaluation/, scripts/     workload, outcomes, frozen training, ratings, evaluation, privacy suite
  evaluation/judge.py       LLM judge (rubric, OpenRouter client); scripts/judge_outcomes.py, compare_judges.py
  scripts/convert_llmrouterbench.py   secondary benchmark converter
  scripts/diagnose_scanner.py         per-detector findings + held-out privacy check
backend/tests/              150 tests (pytest); conftest forces SQLite + OCR off
kaggle/                     pilot, judge and privacy notebooks; upload_code_to_kaggle.sh
EVALUATION_PROTOCOL.md      frozen / proposed / pending evaluation decisions and amendments
frontend/                   Next.js 15 + Tailwind; app/(app)/chat, app/(app)/settings/*
FYP Prototypes/             offline jury prototype (HTML), deck (pptx), screenshots, presenter README
```

## Commands

```bash
# backend
cd backend && python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt     # + requirements-ml.txt on the server
python -m pytest -q                                          # expect 150 passed
uvicorn app.main:app --host 0.0.0.0 --port 8000

# frontend
cd frontend && npm ci && npm run dev        # http://localhost:3000 ; npm run typecheck ; npm run build

# full stack on the server
cp .env.example .env    # fill in secrets first, see SETUP.md
docker compose up -d --build
```

Development login is set by `SMARTROUTE_BOOTSTRAP_ADMIN_EMAIL` and `SMARTROUTE_BOOTSTRAP_ADMIN_PASSWORD`; the laptop used `admin@smartroute.local`. Set a strong password on the server. `SMARTROUTE_SEED_MOCK_MODELS=true` and `SMARTROUTE_OCR_BACKEND=mock` exist for development only.

## Web interface conventions (the user asked for these)

- **Layout:** a chat-first layout in the style of the Claude chat app.
  - **Sidebar:** collapsible, holding only New chat, Recents and the account menu (Settings, Light/Dark/System, Sign out).
  - **Composer:** chat controls live in the message box: "+" for files, an options menu (Local only, Confidential, Consent, Keep history) and a model picker.
  - **Settings:** everything else is under `/settings` (General, Files, API, Analytics; for admins Users, Audit, Policy, Models). Old paths redirect (`next.config.mjs`).
- **Colours:** CSS variables in `frontend/app/globals.css`, mapped in `tailwind.config.ts`.
  - **Light:** ivory `#faf9f5`, text `#141413`.
  - **Dark:** charcoal `#262624`, sidebar `#1f1e1d`, cards `#30302e`.
  - **Accent:** terracotta `#c96442` / `#d97757`.
  - **Fonts:** serif for answers and headings.
- **Branding:** keep the SmartRoute name and its own route-mark logo. Do not use Anthropic's name or logo.
- **Wording:** short labels, one or two words. No "AI" wording in the interface. The mock model answers `Demo response (<model>).`
- **New chat flow:** the first message creates the session and updates the URL with `window.history.replaceState` (`/chat?c=<id>`) so the stream is not interrupted. Pages that use `useSearchParams` are wrapped in `<Suspense>`.
- **Prototype:** `FYP Prototypes/SmartRoute_Prototype.html` mirrors the app and must stay a single offline file. Its URL parameters are `?step=N&panel=0&theme=dark|light&menu=acct|plus&sidebar=0`. It keeps the "Demo" tag and the SPECIMEN marks on the fake CNIC card.

## Research settings to remember

- **Reward:** R = 0.5·Q + 0.3·cost term + 0.2·latency term. In "split" mode the router learns quality and calculates cost and latency. This differs from the proposal, so declare it in the protocol.
- **Calibration:** `C_ref` must be set near the strong model's typical request cost from pilot data. The default 0.002 makes the strong model unpickable. Also set `L_ref` from the pilot.
- **Evaluation:**
  - QASPER workload with a 60/20/20 split by paper
  - clustered bootstrap intervals and an IPS check
  - a 200-case privacy suite
  - blinded human ratings
  - benchmark budget about USD 55 of the USD 100 platform budget
- **Quality score A = LLM judge** (decided 23 November, replaces the lexical score):
  - `scripts/judge_outcomes.py` grades `outcomes.jsonl` and writes `outcomes_judged.jsonl`, which training and evaluation read; the lexical score stays as `quality_auto`.
  - Reference-guided, 1–5, blind to the model name, temperature 0 where the model supports it (else a fixed seed; GPT reasoning models reject temperature), length-neutral rubric (`app/evaluation/judge.py`, `RUBRIC_VERSION`).
  - The judge must come from another family than the judged models (not Claude, not Llama); the script refuses otherwise.
  - **Frozen judge:** `openai/gpt-6.2-sol`, reasoning effort low, rubric `judge-v2` (`FROZEN_JUDGE` in `judge.py`). Changing it needs an amendment in [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) and a re-grade of every outcome.
  - Benchmark only: never run the judge on live user traffic (it may be confidential). Report judge-vs-human agreement on the blinded ratings.
- **[EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md)** records what is frozen, proposed (C_ref $0.0080, L_ref 8.3 s) and pending (reward weights, measuring the privacy fix, judge-vs-human agreement). Read it before any benchmark run. Any new dataset or metric change goes in as an amendment **before** validation or test results are seen.
- **Pilot with the frozen judge:**
  - mean quality local 0.65, cheap 0.82, strong 0.84
  - the oracle is 95% cheaper than strong-only at equal quality
  - complexity-heuristic AUC 0.51 (chance), and the rules router overspends on 43 of 60 prompts
- **Local model context:** the local model needs `{"options":{"num_ctx":8192}}` in its registry params, matching its context window, or Ollama truncates silently.

## Working with this user

- They want to be asked when something is genuinely unclear, and they want suggestions with a short explanation of why while building.
- They care that it looks and feels professional. Keep the interface terse.
- Keep secrets out of git: `.env` files are ignored, and cloud keys are entered in Settings → API and stored encrypted.
- They want **plain-language explanations**: what was done, why, and what it means, with tables and examples. Avoid jargon. When they ask "what does this say", interpret the results instead of repeating the numbers.
- Give one clear recommendation with the reason, then the next steps in order. They decide on spending; quote measured costs, not estimates, once they exist.
- They prefer doing things for them end to end: running scripts, browser setup and Kaggle runs. Still ask before pushing to a shared or new remote, and never type secrets into web forms. Instead, save a token straight from the clipboard to a file without printing it, or let them paste it.
- Update PROGRESS.md when something significant is finished or verified.
