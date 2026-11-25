"""Step 3b: grade collected answers with an LLM judge. THIS STEP SPENDS API MONEY (little).

    export OPENROUTER_API_KEY=...
    python scripts/judge_outcomes.py --judge-model <openrouter id> --budget-usd 3 \
        --outcomes data/outcomes.jsonl --out data/outcomes_judged.jsonl

Reads the outcomes written by collect_outcomes.py, asks the judge to grade every
successful answer against the QASPER reference (see app/evaluation/judge.py), and
writes a copy of the outcome file in which `quality` is the judge score in [0, 1]
and `quality_source` is "judge". The lexical score is kept as `quality_auto`.
Every later step (train_frozen.py, evaluate.py, ratings.py, the pilot report) reads
the judged file unchanged.

Failed calls (status not "ok") are not judged and keep quality 0, as before.

Judgments are cached in --cache, keyed by judge model, rubric version, item, model and
answer text, so the run resumes after a stop and never pays twice. The judged file is
written only when every successful answer has a judgment; otherwise the script exits
with code 2 and can be re-run.

The judge must not come from the family of a judged model (Claude, Llama), because
LLM judges favour their own family. --allow-same-family overrides this for tests only.
"""

import argparse
import json
import os
import sys
import threading
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import _common
import numpy as np

from app.evaluation.judge import (
    FROZEN_JUDGE,
    OPENROUTER_URL,
    RUBRIC_VERSION,
    JudgeError,
    OpenRouterJudge,
    is_same_family,
    judgment_key,
    rankdata,
)


# Local copies of the workload helpers: importing app.evaluation.workload would load the
# whole gateway (database, settings, privacy), which the judge does not need.
def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def append_jsonl(path: str, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def catalogue_entry(model_id: str) -> dict:
    with urllib.request.urlopen(f"{OPENROUTER_URL}/models", timeout=30) as r:
        catalogue = {m["id"]: m for m in json.load(r)["data"]}
    if model_id not in catalogue:
        close = sorted(i for i in catalogue if model_id.split("/")[0] in i)[:40]
        sys.exit(f"{model_id!r} is not on OpenRouter. Models from the same vendor:\n  " + "\n  ".join(close))
    return catalogue[model_id]


def spearman(a, b) -> float:
    if len(a) < 3 or len(set(a)) < 2 or len(set(b)) < 2:
        return float("nan")  # undefined when one side is constant
    return float(np.corrcoef(rankdata(list(a)), rankdata(list(b)))[0, 1])


def report(rows: list[dict], ratings_path: str | None, splits: list[str] | None = None) -> None:
    ok = [r for r in rows if r["status"] == "ok" and (not splits or r.get("split") in splits)]
    if splits:
        print(f"\nReport limited to split(s) {splits}: {len(ok)} answers (other splits are graded but not summarised).")
    print("\nMean quality by category and tier (judge | lexical):")
    cells = defaultdict(lambda: ([], []))
    for r in ok:
        j, a = cells[(r["category"], r["tier"])]
        j.append(r["quality"])
        a.append(r["quality_auto"])
    tiers = ["local", "cheap", "strong"]
    for cat in sorted({c for c, _ in cells}):
        parts = []
        for t in tiers:
            if (cat, t) in cells:
                j, a = cells[(cat, t)]
                parts.append(f"{t} {np.mean(j):.2f} | {np.mean(a):.2f}")
        print(f"  {cat:20s} " + "   ".join(parts))
    print(f"\nJudge vs lexical score, Spearman over {len(ok)} answers: "
          f"{spearman([r['quality'] for r in ok], [r['quality_auto'] for r in ok]):.3f}")
    dist = np.bincount([r["judge"]["score"] for r in ok], minlength=6)[1:]
    print("Judge score distribution 1..5: " + "  ".join(f"{s}:{n}" for s, n in zip(range(1, 6), dist)))
    if ratings_path and os.path.exists(ratings_path):
        with open(ratings_path, encoding="utf-8") as fh:
            human = json.load(fh)  # "item|model" -> H in [0, 1], from scripts/ratings.py import
        pairs = [(human[f"{r['item_id']}|{r['model']}"], r["quality"]) for r in ok
                 if f"{r['item_id']}|{r['model']}" in human]
        if pairs:
            h, j = zip(*pairs)
            print(f"\nJudge vs blinded human rating on {len(pairs)} answers: "
                  f"Spearman {spearman(h, j):.3f}, Pearson {np.corrcoef(h, j)[0, 1]:.3f}, "
                  f"mean |difference| {np.mean(np.abs(np.array(h) - np.array(j))):.3f}")
            print("Report this agreement in the protocol: it is the evidence that the judge can stand in for people.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outcomes", default=_common.data_path("outcomes.jsonl"))
    parser.add_argument("--workload", default=_common.data_path("workload.jsonl"), help="for the reference answers")
    parser.add_argument("--out", default=None, help="judged copy; default <outcomes>_judged.jsonl")
    parser.add_argument("--cache", default=_common.data_path("judgments.jsonl"))
    parser.add_argument("--judge-model", required=True, help="OpenRouter model id, from another family than the judged models")
    parser.add_argument("--budget-usd", type=float, required=True, help="stop when judge spend reaches this")
    parser.add_argument("--reasoning-effort", default=None, choices=["minimal", "low", "medium", "high"],
                        help="only for reasoning models; leave unset otherwise")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None,
                        help="grade only N new answers (smoke test); the judged file is then not written")
    parser.add_argument("--report-splits", nargs="+", default=None,
                        help="summarise only these splits (e.g. train) so validation/test results are not seen early")
    parser.add_argument("--ratings", default=_common.data_path("ratings.json"),
                        help="human ratings from scripts/ratings.py import, for the agreement check")
    parser.add_argument("--allow-same-family", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if is_same_family(args.judge_model) and not args.allow_same_family:
        sys.exit(f"{args.judge_model} is from the same family as a judged model (Claude or Llama). "
                 "Pick a judge from another family to avoid self-preference bias.")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit("Set OPENROUTER_API_KEY in the environment.")
    out_path = args.out or os.path.splitext(args.outcomes)[0] + "_judged.jsonl"

    items = {i["item_id"]: i for i in load_jsonl(args.workload)}
    rows = load_jsonl(args.outcomes)
    missing = sorted({r["item_id"] for r in rows} - set(items))
    if missing:
        sys.exit(f"{len(missing)} outcome items are not in {args.workload}, e.g. {missing[:3]}")

    cache: dict[str, dict] = {}
    spent = 0.0
    if os.path.exists(args.cache):
        for c in load_jsonl(args.cache):
            spent += c.get("cost_usd", 0.0)
            if "score" in c:
                cache[c["key"]] = c

    info = catalogue_entry(args.judge_model)
    judge = OpenRouterJudge(
        api_key, args.judge_model,
        price_in_per_tok=float(info["pricing"]["prompt"]), price_out_per_tok=float(info["pricing"]["completion"]),
        reasoning_effort=args.reasoning_effort,
        supported_parameters=set(info.get("supported_parameters") or []) or None,
    )
    print("Judge settings: " + json.dumps(judge.settings))
    used = {"model": args.judge_model, "reasoning_effort": args.reasoning_effort, "rubric": RUBRIC_VERSION}
    if used != FROZEN_JUDGE:
        diff = {k: f"{used[k]} (frozen: {FROZEN_JUDGE[k]})" for k in used if used[k] != FROZEN_JUDGE[k]}
        print(f"WARNING: not the frozen judge of EVALUATION_PROTOCOL.md: {diff}. "
              "Scores from this run must not be mixed with benchmark results.")

    todo = []
    for r in rows:
        if r["status"] != "ok":
            continue
        key = judgment_key(args.judge_model, r["item_id"], r["model"], r.get("answer") or "")
        if key not in cache:
            todo.append((key, r))
    n_ok = sum(r["status"] == "ok" for r in rows)
    pending = len(todo)
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f"Judge {args.judge_model} ({RUBRIC_VERSION}): {n_ok} answers to grade, {n_ok - pending} cached, "
          f"${spent:.4f} spent so far")

    lock = threading.Lock()
    state = {"spent": spent, "done": 0, "errors": 0}

    def grade(key: str, r: dict) -> None:
        with lock:
            if state["spent"] >= args.budget_usd:
                return
        try:
            j = judge.judge(items[r["item_id"]], r.get("answer") or "")
            entry = {"key": key, "judge_model": args.judge_model, "rubric": RUBRIC_VERSION,
                     "item_id": r["item_id"], "model": r["model"], "score": j.score, "reason": j.reason,
                     "in_tokens": j.in_tokens, "out_tokens": j.out_tokens, "cost_usd": j.cost_usd}
        except JudgeError as exc:
            entry = {"key": key, "judge_model": args.judge_model, "item_id": r["item_id"], "model": r["model"],
                     "error": str(exc)[:300], "cost_usd": getattr(exc, "cost_usd", 0.0)}
        with lock:
            append_jsonl(args.cache, entry)
            state["spent"] += entry["cost_usd"]
            if "score" in entry:
                cache[key] = entry
                state["done"] += 1
            else:
                state["errors"] += 1
                print(f"  judge failed on {r['item_id']} / {r['model']}: {entry['error'][:120]}")
            if state["done"] and state["done"] % 50 == 0:
                print(f"  {state['done']}/{len(todo)} graded, ${state['spent']:.4f} spent")

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for f in as_completed([pool.submit(grade, k, r) for k, r in todo]):
            f.result()

    left = sum(1 for k, _ in todo if k not in cache) + (pending - len(todo))
    print(f"Graded {state['done']} answers this run, {state['errors']} judge errors, ${state['spent']:.4f} total judge spend")
    if state["done"]:
        per = (state["spent"] - spent) / max(state["done"] + state["errors"], 1)
        print(f"Measured cost per answer ${per:.5f}; all {n_ok} answers would cost about ${per * n_ok:.2f}")
    if left:
        if pending > len(todo):
            why = f"--limit {args.limit}"
        else:
            why = "budget reached" if state["spent"] >= args.budget_usd else "judge errors"
        print(f"{left} answers still ungraded ({why}). Re-run to resume; the judged file was not written.")
        return 2

    judged = []
    for r in rows:
        r = dict(r)
        r["quality_auto"] = r.get("quality", 0.0)
        if r["status"] == "ok":
            c = cache[judgment_key(args.judge_model, r["item_id"], r["model"], r.get("answer") or "")]
            r["quality"] = (c["score"] - 1) / 4
            r["quality_source"] = "judge"
            r["judge"] = {"model": args.judge_model, "rubric": RUBRIC_VERSION, "score": c["score"], "reason": c["reason"]}
        judged.append(r)
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in judged:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {out_path}")
    report(judged, args.ratings, args.report_splits)
    return 0


if __name__ == "__main__":
    sys.exit(main())
