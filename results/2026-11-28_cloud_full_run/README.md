# Full run with real cloud models (28 November 2026)

The plain-language explanation is in [WORK_SUMMARY.md](../../WORK_SUMMARY.md); the rules are in [EVALUATION_PROTOCOL.md](../../EVALUATION_PROTOCOL.md).

| Item | Value |
|---|---|
| Code | `5c85c3b` on branch `llm-judge` |
| Where | Kaggle notebook `k230713/smartroute-full-run`, version 3, 2× Tesla T4. The session started 28 Nov, 17:05 UTC. |
| Models | local `llama3.1:8b` (Ollama); cheap `anthropic/claude-haiku-5.5` and strong `anthropic/claude-sonnet-5.5` (OpenRouter, pinned to google-vertex) |
| Judge | `openai/gpt-6.2-sol`, reasoning effort low, rubric `judge-v2` (frozen) |
| Workload | QASPER, 588 requests over 120 papers; byte-identical to the pilot (sha `809322521df4da44`) |
| Answers | 1,764 calls, 0 broken; 1,746 judged, 0 judge errors |
| Spend | $5.64 collection + $2.68 judge = **$8.32** |

## Files

| File | What it is |
|---|---|
| `run_log.txt` | The notebook log. Its QASPER summaries are for the **train split only**. Its LLMRouterBench part is exploratory. |
| `manifest.json` | code version, model registry, prices, workload fingerprint |
| `workload_manifest.json` | the QASPER paper ids and splits (no paper text) |
| `hardware_profile_full.json` | GPU and local-model speed measured in this session |
| `lrb_embeddings_*/` | LLMRouterBench reports with embedding features, for the two choices of strong model |
| `privacy_report_kaggle_2026-11-24.json` | the 200-case privacy suite with all detectors on, after the over-blocking fix |

The per-request answers and judge marks are not stored here, because they contain paper text. They are in the Kaggle output (`smartroute_full_results.zip`).
