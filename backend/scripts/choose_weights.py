"""Step 5: choose the reward weights on the VALIDATION split (EVALUATION_PROTOCOL.md 5.1).

    python scripts/choose_weights.py --outcomes D:/fyp/full_results/extracted/data/outcomes_judged.jsonl

Costs nothing. Test rows are removed when the file is read, so this script cannot
see or print any test result.

1. C_ref and L_ref are re-measured on the train split with the pilot's definitions:
   C_ref = median cost of a completed strong-model call,
   L_ref = 90th percentile of latency over all completed calls.
2. For each candidate weight setting, in the pre-specified order, the oracle and the
   frozen ridge router (trained on train) are compared with strong-only on validation.
3. The first candidate whose ORACLE meets the target is chosen. The frozen router's
   numbers are reported for information only and do not affect the choice.
The chosen settings are written as a policy JSON for evaluate.py --policy-json.
"""

import argparse
import json
import os
import tempfile

import numpy as np

import _common
from app.core.policy_config import PolicyConfig, RewardWeights
from app.evaluation import analysis as an

TARGET_SAVING, QUALITY_MARGIN = 0.20, -0.05
CANDIDATES = [(0.5, 0.3, 0.2), (0.6, 0.3, 0.1), (0.7, 0.2, 0.1), (0.8, 0.1, 0.1)]
DEFAULT = CANDIDATES[0]


def read_without_test(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return [r for r in rows if r["split"] in ("train", "validation")]


def calibrate(rows: list[dict]) -> tuple[float, float]:
    train_ok = [r for r in rows if r["split"] == "train" and r["status"] == "ok"]
    c_ref = float(np.median([r["cost_usd"] for r in train_ok if r["tier"] == "strong"]))
    l_ref = float(np.percentile([r["latency_ms"] / 1000 for r in train_ok], 90))
    return c_ref, l_ref


def load_table(rows: list[dict]) -> an.OutcomeTable:
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp = fh.name
    try:
        return an.load_outcomes(tmp)
    finally:
        os.remove(tmp)


def meets(cmp: dict) -> bool:
    return bool(cmp["cost_saving"] >= TARGET_SAVING and cmp["quality_diff_ci"][0] > QUALITY_MARGIN)


def evaluate_candidates(table: an.OutcomeTable, base: PolicyConfig, n_boot: int) -> list[dict]:
    train, val = table.split("train"), table.split("validation")
    assert "test" not in set(table.splits), "test rows must never reach this script"
    strong = val.tier_model("strong")
    lat = an.mean_latency(train)
    results = []
    for q, c, l in CANDIDATES:
        cfg = base.model_copy(update={"weights": RewardWeights(quality=q, cost=c, latency=l)})
        row = {"weights": f"{q}/{c}/{l}"}
        for name, choices in (
            ("oracle", an.choose_oracle(val, cfg)),
            ("frozen-ridge", an.choose_frozen(val, an.fit_arms(train, cfg), cfg, lat)),
        ):
            cmp = an.compare_to_baseline(val, choices, strong, n_boot)
            summ = an.summarise(val, choices, cfg)
            row[name] = {
                "cost_saving": cmp["cost_saving"], "quality_diff": cmp["quality_diff"],
                "quality_diff_ci": cmp["quality_diff_ci"], "meets_target": meets(cmp),
                "share": summ["share"], "quality": summ["quality"], "cost_usd": summ["cost_usd"],
            }
        results.append(row)
    return results


def choose(results: list[dict]) -> tuple[str, bool]:
    for row in results:
        if row["oracle"]["meets_target"]:
            return row["weights"], True
    return "/".join(str(w) for w in DEFAULT), False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outcomes", default=_common.data_path("outcomes_judged.jsonl"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--out", default=_common.data_path("weights_choice.json"))
    parser.add_argument("--policy-out", default=_common.data_path("policy_frozen.json"))
    args = parser.parse_args()

    rows = read_without_test(args.outcomes)
    c_ref, l_ref = calibrate(rows)
    base = PolicyConfig(c_ref_usd=c_ref, l_ref_s=l_ref)
    table = load_table(rows)
    train, val = table.split("train"), table.split("validation")
    print(f"Read train {len(train)} and validation {len(val)} complete requests (test rows dropped on reading).")
    print(f"Calibrated on train: C_ref ${c_ref:.4f} (pilot proposed $0.0080), L_ref {l_ref:.1f}s (pilot proposed 8.3s)")

    results = evaluate_candidates(table, base, args.bootstrap)
    strong = val.tier_model("strong")
    print(f"\nVALIDATION split, baseline = {strong}. Target: saving >= {TARGET_SAVING:.0%}, lower CI of dQ > {QUALITY_MARGIN}")
    print(f"{'weights':12s} {'policy':13s} {'saving':>7s} {'dQ [95% CI]':>24s}  target   share local/cheap/strong")
    for row in results:
        for name in ("oracle", "frozen-ridge"):
            r = row[name]
            lo, hi = r["quality_diff_ci"]
            share = "/".join(f"{100 * v:.0f}%" for v in r["share"].values())
            print(f"{row['weights']:12s} {name:13s} {100 * r['cost_saving']:6.1f}% {r['quality_diff']:+.3f} "
                  f"[{lo:+.3f}, {hi:+.3f}]  {'MET    ' if r['meets_target'] else 'not met'}  {share}")

    chosen, reachable = choose(results)
    q, c, l = (float(x) for x in chosen.split("/"))
    policy = base.model_copy(update={"weights": RewardWeights(quality=q, cost=c, latency=l)})
    print(f"\nChosen by the rule: weights {chosen}" + ("" if reachable else " (target not reachable; default kept)"))
    with open(args.policy_out, "w", encoding="utf-8") as fh:
        json.dump(policy.model_dump(), fh, indent=2)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"c_ref_usd": c_ref, "l_ref_s": l_ref, "candidates": results, "chosen": chosen,
                   "target_reachable": reachable, "n_train": len(train), "n_validation": len(val)}, fh, indent=2)
    print(f"Wrote {args.out} and {args.policy_out}")


if __name__ == "__main__":
    main()
