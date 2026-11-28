"""Step 3 (server): collect full-information outcomes. THIS STEP SPENDS API MONEY.

    python scripts/collect_outcomes.py --models local-default claude-haiku claude-opus --budget-usd 55

Every workload request is answered by every listed model (pinned), scored
automatically, and appended to data/outcomes.jsonl. The run is resumable: pairs
already in the output file are skipped. It stops when measured spend reaches
--budget-usd.

Only calls that BROKE (status "failed": credit exhausted, rate limit, server error,
timeout) are retried on the next run. They are moved to <out>.failed_attempts.jsonl
for the record, and their cost still counts toward the budget. Real outcomes are kept:
"ok", "abstained" (privacy or context window), and "empty"/"truncated"/"refused"
(the model's own behaviour). If one model fails RETRY_STOP_AFTER times in a row the
run stops with exit code 3 instead of filling the table with failures; fix the cause
(for example add OpenRouter credit) and run again.

Run it with the feature artifact already fitted (scripts/fit_features.py), because
the context vector of each request is stored with its outcome.

Requests go through the normal pipeline, so the privacy gate, context filter and
cost ledger all apply. Benchmark events are tagged source="eval" and never train
the live learner.
"""

import argparse
import json
import os
import sys

import _common  # noqa: F401
from sqlalchemy import select

from app.bootstrap import bootstrap
from app.core import pipeline
from app.db import SessionLocal, create_all
from app.evaluation.scoring import score_answer
from app.evaluation.workload import append_jsonl, ensure_documents, ensure_eval_user, load_jsonl, request_for
from app.models import ModelEntry


RETRYABLE = {"failed"}
RETRY_STOP_AFTER = 5


def resume_state(out_path: str) -> tuple[set, float, int]:
    """Reads earlier output. Returns (pairs already done, money spent, failed rows moved).
    Failed rows are moved to the side file so they are retried, and the main file is
    rewritten without them."""
    done, spent, moved = set(), 0.0, 0
    side = out_path + ".failed_attempts.jsonl"
    if os.path.exists(side):
        spent += sum(r.get("cost_usd", 0.0) for r in load_jsonl(side))
    if not os.path.exists(out_path):
        return done, spent, moved
    keep, failed = [], []
    for row in load_jsonl(out_path):
        (failed if row["status"] in RETRYABLE else keep).append(row)
    spent += sum(r.get("cost_usd", 0.0) for r in keep + failed)
    if failed:
        for row in failed:
            append_jsonl(side, row)
        with open(out_path, "w", encoding="utf-8") as fh:
            for row in keep:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        moved = len(failed)
    done = {(r["item_id"], r["model"]) for r in keep}
    return done, spent, moved


class FailureBreaker:
    """Trips when one model fails `limit` times in a row (a broken provider or no credit)."""

    def __init__(self, limit: int = RETRY_STOP_AFTER):
        self.limit, self.streak, self.last_error = limit, {}, {}

    def record(self, model: str, status: str, error: str | None) -> bool:
        if status in RETRYABLE:
            self.streak[model] = self.streak.get(model, 0) + 1
            self.last_error[model] = (error or "")[:200]
        else:
            self.streak[model] = 0
        return self.streak[model] >= self.limit


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workload", default=_common.data_path("workload.jsonl"))
    parser.add_argument("--docs-dir", default=os.path.dirname(_common.data_path("docs", "x")))
    parser.add_argument("--out", default=_common.data_path("outcomes.jsonl"))
    parser.add_argument("--models", nargs="+", required=True, help="registry names, e.g. local-default claude-haiku")
    parser.add_argument("--budget-usd", type=float, required=True, help="stop when measured spend reaches this")
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    parser.add_argument("--limit", type=int, default=None, help="only the first N requests (pilot runs)")
    args = parser.parse_args()

    items = [i for i in load_jsonl(args.workload) if i["split"] in args.splits][: args.limit]
    done, spent, moved = resume_state(args.out)
    if moved:
        print(f"{moved} failed calls from an earlier run will be retried (kept in {args.out}.failed_attempts.jsonl)")
    breaker = FailureBreaker()

    create_all()
    with SessionLocal() as db:
        bootstrap(db)
        user = ensure_eval_user(db)
        registry = {m.name: m for m in db.execute(select(ModelEntry)).scalars()}
        missing = [m for m in args.models if m not in registry or not registry[m].enabled]
        if missing:
            return sys.exit(f"Not registered or not enabled: {missing}")
        doc_map = ensure_documents(db, user, {i["doc_id"] for i in items}, args.docs_dir)
        total = len(items) * len(args.models)
        n = len(done)
        print(f"{total} model calls planned, {n} already done, ${spent:.4f} spent so far")
        for item in items:
            for model in args.models:
                if (item["item_id"], model) in done:
                    continue
                if spent >= args.budget_usd:
                    print(f"Budget of ${args.budget_usd:.2f} reached after {n} calls. Re-run to resume.")
                    return 2
                plan = pipeline.prepare(db, request_for(item, user, doc_map, args.docs_dir, pinned_model=model))
                outcome = pipeline.run_to_completion(plan)
                ok = outcome.status == "ok"
                auto = score_answer(outcome.text, item["golds"], item["unanswerable"], item["task"]) if ok else 0.0
                route = plan.routes.get(model)
                append_jsonl(args.out, {
                    "item_id": item["item_id"], "doc_id": item["doc_id"], "split": item["split"],
                    "category": item["category"], "task": item["task"], "model": model,
                    "tier": registry[model].tier, "is_local": registry[model].is_local,
                    "status": outcome.status, "quality": auto, "quality_source": "auto",
                    "cost_usd": outcome.cost_usd, "est_cost_usd": route.est_cost_usd if route else 0.0,
                    "latency_ms": outcome.latency_ms, "ttft_ms": outcome.ttft_ms,
                    "in_tokens": outcome.in_tokens, "out_tokens": outcome.out_tokens,
                    "features": plan.x,
                    "info": {"in_tokens": plan.est_in_tokens, "complexity": plan.info.complexity,
                             "has_document": plan.info.has_document},
                    "event_id": outcome.event_id, "error": outcome.error or plan.abstain_reason,
                    "prompt": item["prompt"], "answer": outcome.text,
                })
                spent += outcome.cost_usd
                n += 1
                if n % 25 == 0:
                    print(f"  {n}/{total} calls, ${spent:.4f} spent")
                if breaker.record(model, outcome.status, outcome.error):
                    print(f"STOPPED: {model} failed {breaker.limit} times in a row. Last error: "
                          f"{breaker.last_error[model]!r}\n"
                          "Fix the cause (for example OpenRouter credit or key limit) and run again: "
                          "failed calls are retried, finished ones are skipped.")
                    return 3
    print(f"Finished: {n} calls, ${spent:.4f} measured API spend. Output: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
