"""Secondary benchmark: turn LLMRouterBench's precomputed outcomes into a SmartRoute outcome table.

    python scripts/convert_llmrouterbench.py --root D:/fyp/external/llmrouterbench/bench-release \
        --out data/lrb/outcomes_lrb.jsonl
    python scripts/evaluate.py --outcomes data/lrb/outcomes_lrb.jsonl \
        --policy-json data/lrb/policy_lrb.json --out data/lrb/evaluation_lrb.json

LLMRouterBench (Li et al., 2026; MIT; https://github.com/ynulihao/LLMRouterBench) published
every model's answer, score and cost for thousands of questions. In six of its test sets
our local model, Llama-3.1-8B-Instruct, answered exactly the same prompts as the API
models (same data fingerprint or same question, ground truth and prompt text; this script
re-checks it). That gives a full-information table with a real local / cheap / strong
structure, so every SmartRoute router can be replayed on it at no API cost.

What is taken from LLMRouterBench: the prompt, each model's score (binary accuracy or
pass@1; an LLM-judged win rate in [0, 1] for ArenaHard), token counts and cost.

What is NOT in LLMRouterBench and is set here (declare in the report):
- Local cost is 0, as in SmartRoute (the benchmark priced the 8B model like an API).
- Latency per answer is ESTIMATED from token counts with the throughputs measured in
  the SmartRoute pilot (Kaggle 2x T4 for local; OpenRouter Haiku/Sonnet 5.5 for cloud).
- The router's pre-dispatch view is built exactly as the gateway builds it: task and
  complexity heuristics on the prompt, the estimated output length (half the chat output
  cap) and list-price cost estimates. Embeddings are off (default feature scaling).
- Splits: 60/20/20 per question, stratified by test set, seed 13. Questions are
  independent, so each question is its own bootstrap cluster.

Tier models (default, chosen by price to mirror SmartRoute's tiers, see EVALUATION_PROTOCOL.md):
local  Llama-3.1-8B-Instruct                               (SmartRoute's local model)
cheap  qwen3-235b-a22b-2507   $0.09 / $0.60 per M tokens   (Haiku 5.5: $0.10 / $0.50)
strong claude-sonnet-4        $3.00 / $15.00 per M tokens  (Sonnet 5.5: $2 / $10, same family)
"""

import argparse
import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict

import _common  # noqa: F401
import numpy as np

from app.core.analysis import classify_task, estimate_complexity
from app.core.features import FeatureExtractor
from app.core.policy_config import PolicyConfig

# test set folder -> label. ArenaHard's coding / creative / math folders are subsets of
# "arenahard" and are not used, so no question is counted twice.
TEST_SETS = {
    "aime/hybrid": "aime",
    "gpqa/test": "gpqa",
    "livecodebench/test": "livecodebench",
    "livemathbench/test": "livemathbench",
    "mmlupro/test_1000": "mmlupro",
    "arenahard": "arenahard",
}

# Latency model fitted on the SmartRoute pilot (60 prompts per tier, 22 Nov 2026):
# seconds = base + per_1k_input * in_tokens / 1000 + out_tokens / tok_per_s
LATENCY = {
    "local": {"base": 0.30, "per_1k_input": 1.306, "tok_per_s": 23.2},   # R^2 0.97, intercept clamped at 0.3 s
    "cheap": {"base": 0.91, "per_1k_input": 0.035, "tok_per_s": 228.3},  # R^2 0.64
    "strong": {"base": 0.78, "per_1k_input": 0.0, "tok_per_s": 137.1},   # R^2 0.94
}
CHAT_OUTPUT_CAP = PolicyConfig().output_caps["chat"]
SEED = 13


def latency_s(tier: str, in_tokens: int, out_tokens: int) -> float:
    p = LATENCY[tier]
    return p["base"] + p["per_1k_input"] * in_tokens / 1000 + out_tokens / p["tok_per_s"]


def load_model(root: str, folder: str, model: str) -> dict:
    files = sorted(glob.glob(os.path.join(root, folder, model, "*.json")))
    if not files:
        raise SystemExit(f"No results for {model} in {folder}")
    with open(files[-1], encoding="utf-8") as fh:  # latest run
        data = json.load(fh)
    return data


def fit_prices(records: list[dict]) -> tuple[float, float]:
    """Per-M-token input/output price that reproduces the benchmark's per-answer cost."""
    a = np.array([[float(r["prompt_tokens"]), float(r["completion_tokens"])] for r in records])
    y = np.array([float(r["cost"]) for r in records])
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    return float(max(coef[0], 0) * 1e6), float(max(coef[1], 0) * 1e6)


def add_embedding_block(rows: list[dict], prompts: dict[str, str], pca_dim: int, encoder=None) -> dict:
    """Appends the PCA-projected sentence embedding of each prompt to its feature vector,
    exactly as the gateway's FeatureExtractor does (normalised embedding, PCA fitted on the
    TRAIN split only, as scripts/fit_features.py does)."""
    from app.config import get_settings

    model_name = get_settings().embedding_model
    if encoder is None:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(model_name)
    ids = sorted(prompts)
    emb = np.asarray(encoder.encode([prompts[i] for i in ids], normalize_embeddings=True, batch_size=64))
    split_of = {r["item_id"]: r["split"] for r in rows}
    train = emb[[k for k, i in enumerate(ids) if split_of[i] == "train"]]
    k = min(pca_dim, train.shape[0] - 1, train.shape[1])
    center = train.mean(axis=0)
    _, singular, vt = np.linalg.svd(train - center, full_matrices=False)
    projected = {i: (vt[:k] @ (emb[n] - center)).tolist() for n, i in enumerate(ids)}
    for r in rows:
        r["features"] = r["features"] + projected[r["item_id"]]
    return {"model": model_name, "dim": k,
            "fitted_on_train_questions": int(train.shape[0]),
            "explained_variance": float((singular[:k] ** 2).sum() / (singular**2).sum())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="extracted bench-release folder")
    parser.add_argument("--out", default=_common.data_path("lrb", "outcomes_lrb.jsonl"))
    parser.add_argument("--local", default="Llama-3.1-8B-Instruct")
    parser.add_argument("--cheap", default="qwen3-235b-a22b-2507")
    parser.add_argument("--strong", default="claude-sonnet-4")
    parser.add_argument("--embeddings", action="store_true",
                        help="add the MiniLM embedding block, PCA fitted on the TRAIN split only "
                             "(the pre-specified confirmatory run; needs sentence-transformers)")
    parser.add_argument("--pca-dim", type=int, default=16)
    args = parser.parse_args()

    tiers = {"local": args.local, "cheap": args.cheap, "strong": args.strong}
    names = {"local": "local-llama-8b", "cheap": f"cheap-{args.cheap}", "strong": f"strong-{args.strong}"}
    extractor = FeatureExtractor()  # default scaling, no embeddings: what a fresh gateway sees
    rng = random.Random(SEED)
    rows: list[dict] = []
    prices: dict[str, tuple[float, float]] = {}
    per_set = {}
    prompts: dict[str, str] = {}

    for folder, label in TEST_SETS.items():
        data = {tier: load_model(args.root, folder, m) for tier, m in tiers.items()}
        recs = {tier: {r["index"]: r for r in d["records"]} for tier, d in data.items()}
        common = sorted(set.intersection(*(set(r) for r in recs.values())), key=lambda i: (len(str(i)), str(i)))
        aligned = [
            i for i in common
            if len({str(recs[t][i]["ground_truth"]) for t in tiers}) == 1
            and len({" ".join(recs[t][i]["origin_query"].split()) for t in tiers}) == 1
        ]
        per_set[label] = {"questions": len(aligned), "dropped_misaligned": len(common) - len(aligned),
                          "fingerprints": len({d.get("data_fingerprint") for d in data.values()})}
        for tier in ("cheap", "strong"):
            p = fit_prices(list(recs[tier].values()))
            prices.setdefault(tier, p)

        # 60/20/20 per question within each test set
        order = aligned[:]
        rng.shuffle(order)
        n = len(order)
        split_of = {i: ("train" if k < 0.6 * n else "validation" if k < 0.8 * n else "test") for k, i in enumerate(order)}

        for i in aligned:
            base = recs["local"][i]
            prompt = base["prompt"]
            in_tokens = int(float(base["prompt_tokens"]))
            est_out = max(CHAT_OUTPUT_CAP // 2, 1)
            task = classify_task(prompt, has_document=False)
            complexity = estimate_complexity(prompt, in_tokens)
            x = extractor.extract(prompt=prompt, in_tokens=in_tokens, est_out_tokens=est_out, has_document=False,
                                  complexity=complexity, task=task, local_load=0.0)
            item_id = f"{label}-{i}"
            prompts[item_id] = prompt
            for tier, model in tiers.items():
                r = recs[tier][i]
                n_in, n_out = int(float(r["prompt_tokens"])), int(float(r["completion_tokens"]))
                if tier == "local":
                    cost = est_cost = 0.0
                else:
                    p_in, p_out = prices[tier]
                    cost = float(r["cost"])
                    est_cost = (in_tokens * p_in + est_out * p_out) / 1e6
                rows.append({
                    "item_id": item_id, "doc_id": item_id, "split": split_of[i], "category": label, "task": task,
                    "model": names[tier], "tier": tier, "is_local": tier == "local", "status": "ok",
                    "quality": float(r["score"]), "quality_source": "llmrouterbench",
                    "cost_usd": cost, "est_cost_usd": est_cost,
                    "latency_ms": 1000 * latency_s(tier, n_in, n_out), "latency_source": "estimated",
                    "in_tokens": n_in, "out_tokens": n_out, "features": [float(v) for v in x],
                    "info": {"in_tokens": in_tokens, "complexity": complexity, "has_document": False},
                    "source": "llmrouterbench", "source_model": model,
                })

    pca_info = None
    if args.embeddings:
        pca_info = add_embedding_block(rows, prompts, args.pca_dim)
        print(f"Embedding block: {pca_info['model']}, {pca_info['dim']} PCA dimensions fitted on "
              f"{pca_info['fitted_on_train_questions']} train questions keep {pca_info['explained_variance']:.1%} "
              "of the variance")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Calibration on the TRAIN split only, the same rule as the pilot.
    train = [r for r in rows if r["split"] == "train"]
    c_ref = float(np.median([r["cost_usd"] for r in train if r["tier"] == "strong"]))
    l_ref = float(np.percentile([r["latency_ms"] / 1000 for r in train], 90))
    cfg = PolicyConfig(c_ref_usd=c_ref, l_ref_s=l_ref)
    policy_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "policy_lrb.json")
    with open(policy_path, "w", encoding="utf-8") as fh:
        json.dump(cfg.model_dump(), fh, indent=2)

    n_items = len(rows) // 3
    print(f"Tiers: " + ", ".join(f"{t} = {m}" for t, m in tiers.items()))
    print(f"Fitted prices per M tokens (in/out): " + ", ".join(f"{t} ${p[0]:.2f}/${p[1]:.2f}" for t, p in prices.items()))
    print(f"{n_items} questions x 3 tiers written to {args.out}")
    print("Splits: " + ", ".join(f"{k} {v // 3}" for k, v in sorted(Counter(r['split'] for r in rows).items())))
    print("\nPer test set (questions, misaligned dropped, data fingerprints):")
    for label, s in per_set.items():
        print(f"  {label:15s} {s['questions']:5d}  dropped {s['dropped_misaligned']}  fingerprints {s['fingerprints']}")
    print("\nMean quality / cost per question / estimated latency by test set and tier:")
    agg = defaultdict(list)
    for r in rows:
        agg[(r["category"], r["tier"])].append(r)
    for label in per_set:
        parts = []
        for tier in ("local", "cheap", "strong"):
            g = agg[(label, tier)]
            parts.append(f"{tier} {np.mean([r['quality'] for r in g]):.2f} ${np.mean([r['cost_usd'] for r in g]):.4f} "
                         f"{np.median([r['latency_ms'] for r in g]) / 1000:.1f}s")
        print(f"  {label:15s} " + "   ".join(parts))
    print(f"\nCalibrated on train: C_ref ${c_ref:.4f}, L_ref {l_ref:.1f}s -> {policy_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
