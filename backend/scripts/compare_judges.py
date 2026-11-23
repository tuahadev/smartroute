"""Compare two LLM judges on the same answers (choosing the judge before freezing the protocol).

    python scripts/compare_judges.py data/outcomes_pilot_judged_a.jsonl data/outcomes_pilot_judged_b.jsonl \
        --sample-out data/judge_sample.jsonl --json-out data/judge_comparison.json

Both inputs are judged outcome files written by judge_outcomes.py. Reports agreement
(Spearman, quadratic kappa, exact and within-one-point), mean quality by category and
tier for each judge next to the lexical score, and the answers where the judges differ
by two points or more, with both reasons. --sample-out writes 30 random answers with
both judgments for reading by hand. Spends nothing.

Rule of thumb used in the protocol: if the cheaper judge agrees with the stronger one
(Spearman >= 0.8 and >= 90% within one point), keep the cheaper one.
"""

import argparse
import json
import random
from collections import defaultdict

import _common  # noqa: F401
import numpy as np

from app.evaluation.judge import rankdata


def load(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return {(r["item_id"], r["model"]): r for r in rows if r["status"] == "ok" and "judge" in r}


def spearman(a, b) -> float:
    if len(set(a)) < 2 or len(set(b)) < 2:
        return float("nan")  # undefined when one side is constant
    return float(np.corrcoef(rankdata(list(a)), rankdata(list(b)))[0, 1])


def qkappa(a, b, levels: int = 5) -> float:
    obs = np.zeros((levels, levels))
    for x, y in zip(a, b):
        obs[x - 1, y - 1] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    idx = np.arange(levels)
    w = (idx[:, None] - idx[None, :]) ** 2 / (levels - 1) ** 2
    den = (w * exp).sum()
    return float(1 - (w * obs).sum() / den) if den > 0 else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("judged_a")
    parser.add_argument("judged_b")
    parser.add_argument("--sample-out", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    A, B = load(args.judged_a), load(args.judged_b)
    keys = sorted(set(A) & set(B))
    if not keys:
        raise SystemExit("No answer was graded by both judges.")
    sa = np.array([A[k]["judge"]["score"] for k in keys])
    sb = np.array([B[k]["judge"]["score"] for k in keys])
    lexical = np.array([A[k]["quality_auto"] for k in keys])
    name_a, name_b = A[keys[0]]["judge"]["model"], B[keys[0]]["judge"]["model"]

    summary = {
        "judge_a": name_a, "judge_b": name_b, "answers": len(keys),
        "spearman": spearman(sa, sb), "quadratic_kappa": qkappa(sa, sb),
        "exact_agreement": float(np.mean(sa == sb)), "within_one_point": float(np.mean(np.abs(sa - sb) <= 1)),
        "mean_score_a": float(sa.mean()), "mean_score_b": float(sb.mean()),
        "spearman_a_vs_lexical": spearman(sa, lexical), "spearman_b_vs_lexical": spearman(sb, lexical),
    }
    print(f"A = {name_a}\nB = {name_b}\n{len(keys)} answers graded by both\n")
    print(f"Spearman A vs B          {summary['spearman']:.3f}")
    print(f"Quadratic kappa A vs B   {summary['quadratic_kappa']:.3f}")
    print(f"Exact agreement          {summary['exact_agreement']:.1%}")
    print(f"Within one point         {summary['within_one_point']:.1%}")
    print(f"Mean score (1-5) A / B   {summary['mean_score_a']:.2f} / {summary['mean_score_b']:.2f}")
    print(f"Spearman vs lexical      A {summary['spearman_a_vs_lexical']:.3f}   B {summary['spearman_b_vs_lexical']:.3f}")
    agree = summary["spearman"] >= 0.8 and summary["within_one_point"] >= 0.9
    print(f"\nRule of thumb (Spearman >= 0.8 and >= 90% within one point): "
          f"{'met: the cheaper judge is good enough' if agree else 'NOT met: prefer the stronger judge'}")
    summary["rule_of_thumb_met"] = agree

    print("\nMean quality (0-1) by category and tier:   A | B | lexical")
    cells = defaultdict(list)
    for k, x, y, z in zip(keys, sa, sb, lexical):
        cells[(A[k]["category"], A[k]["tier"])].append(((x - 1) / 4, (y - 1) / 4, z))
    summary["per_cell"] = []
    for cat in sorted({c for c, _ in cells}):
        parts = []
        for tier in ("local", "cheap", "strong"):
            if (cat, tier) in cells:
                m = np.mean(cells[(cat, tier)], axis=0)
                parts.append(f"{tier} {m[0]:.2f}|{m[1]:.2f}|{m[2]:.2f}")
                summary["per_cell"].append({"category": cat, "tier": tier, "judge_a": m[0], "judge_b": m[1],
                                            "lexical": m[2], "n": len(cells[(cat, tier)])})
        print(f"  {cat:20s} " + "   ".join(parts))

    big = [k for k, x, y in zip(keys, sa, sb) if abs(x - y) >= 2]
    summary["disagreements_2plus"] = len(big)
    print(f"\n{len(big)} answers where the judges differ by 2+ points:")
    for k in big[:15]:
        print(f"\n  {k[0]} / {k[1]}: A={A[k]['judge']['score']} B={B[k]['judge']['score']} "
              f"lexical={A[k]['quality_auto']:.2f}")
        print(f"    Q: {A[k]['prompt'][:160]}")
        print(f"    A: {A[k]['judge']['reason'][:240]}")
        print(f"    B: {B[k]['judge']['reason'][:240]}")

    if args.sample_out:
        rng = random.Random(7)
        with open(args.sample_out, "w", encoding="utf-8") as fh:
            for k in rng.sample(keys, min(30, len(keys))):
                fh.write(json.dumps({
                    "item_id": k[0], "model": k[1], "question": A[k]["prompt"], "answer": A[k]["answer"],
                    "lexical": round(A[k]["quality_auto"], 3),
                    "judge_a": {"score": A[k]["judge"]["score"], "reason": A[k]["judge"]["reason"]},
                    "judge_b": {"score": B[k]["judge"]["score"], "reason": B[k]["judge"]["reason"]},
                }, ensure_ascii=False) + "\n")
        print(f"\nWrote 30 random answers with both judgments for reading by hand: {args.sample_out}")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, default=float)
        print(f"Saved {args.json_out}")


if __name__ == "__main__":
    main()
