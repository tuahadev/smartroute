"""LLMRouterBench converter on a tiny fake benchmark folder (no download needed)."""

import json
import os
import sys

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts")
MODELS = {"Llama-3.1-8B-Instruct": 0.2, "qwen3-235b-a22b-2507": 0.7, "claude-sonnet-4": 0.8}


def _fake_bench(root, n=10):
    for folder in ("aime/hybrid", "gpqa/test", "livecodebench/test", "livemathbench/test", "mmlupro/test_1000", "arenahard"):
        for model, acc in MODELS.items():
            os.makedirs(os.path.join(root, folder, model), exist_ok=True)
            records = []
            for i in range(n):
                records.append({
                    "index": str(i), "origin_query": f"Question {i} of {folder}?",
                    "prompt": f"Answer this: question {i} of {folder}?", "prompt_tokens": "100",
                    "completion_tokens": str(200 + i), "cost": str((100 * 1 + (200 + i) * 5) / 1e6),
                    "score": "1.0" if i < acc * n else "0.0", "prediction": "x",
                    "ground_truth": f"gt{i}" if not (folder == "gpqa/test" and i == 0 and model == "claude-sonnet-4") else "other",
                    "raw_output": "x",
                })
            with open(os.path.join(root, folder, model, "run-1.json"), "w", encoding="utf-8") as fh:
                json.dump({"data_fingerprint": "f", "records": records}, fh)


def test_converter_builds_aligned_three_tier_table(tmp_path, monkeypatch, capsys):
    root = tmp_path / "bench"
    _fake_bench(str(root))
    out = tmp_path / "lrb" / "outcomes.jsonl"
    sys.path.insert(0, SCRIPTS)
    try:
        import convert_llmrouterbench as conv
    finally:
        sys.path.remove(SCRIPTS)
    monkeypatch.setattr(sys, "argv", ["convert", "--root", str(root), "--out", str(out)])
    assert conv.main() == 0
    rows = [json.loads(line) for line in open(out, encoding="utf-8")]
    items = {r["item_id"] for r in rows}
    assert len(items) == 6 * 10 - 1  # the question whose ground truth differs between tiers is dropped
    assert "gpqa-0" not in items
    assert len(rows) == 3 * len(items)
    local = [r for r in rows if r["tier"] == "local"]
    assert all(r["cost_usd"] == 0 and r["est_cost_usd"] == 0 and r["is_local"] for r in local)
    strong = [r for r in rows if r["tier"] == "strong"]
    assert all(r["cost_usd"] > 0 and r["est_cost_usd"] > 0 for r in strong)
    assert all(r["latency_source"] == "estimated" for r in rows)
    assert {r["split"] for r in rows} == {"train", "validation", "test"}
    # every tier of one question shares the split and the router's view
    by_item = {}
    for r in rows:
        by_item.setdefault(r["item_id"], []).append(r)
    for group in by_item.values():
        assert len({g["split"] for g in group}) == 1 and len({tuple(g["features"]) for g in group}) == 1
    policy = json.load(open(tmp_path / "lrb" / "policy_lrb.json", encoding="utf-8"))
    assert policy["c_ref_usd"] > 0 and policy["l_ref_s"] > 0
    # the table loads into the evaluation code unchanged
    from app.evaluation.analysis import load_outcomes
    table = load_outcomes(str(out))
    assert len(table) == len(items) and table.tier_model("local") == "local-llama-8b"


def test_embedding_block_is_fitted_on_train_only(tmp_path, monkeypatch):
    import numpy as np

    sys.path.insert(0, SCRIPTS)
    try:
        import convert_llmrouterbench as conv
    finally:
        sys.path.remove(SCRIPTS)

    class FakeEncoder:
        def encode(self, texts, normalize_embeddings=True, batch_size=64):
            out = np.array([[len(t), t.count("1"), t.count("2"), 1.0] for t in texts], dtype=float)
            return out / np.linalg.norm(out, axis=1, keepdims=True)

    rows = [{"item_id": f"q{i}", "split": "train" if i < 6 else "test", "features": [1.0, 2.0]} for i in range(8)]
    prompts = {f"q{i}": f"question {i} " * (i + 1) for i in range(8)}
    info = conv.add_embedding_block(rows, prompts, pca_dim=3, encoder=FakeEncoder())
    assert info["dim"] == 3 and info["fitted_on_train_questions"] == 6
    assert all(len(r["features"]) == 2 + 3 for r in rows)
    # PCA is centred on the TRAIN embeddings: their projections average to zero.
    train = np.array([r["features"][2:] for r in rows if r["split"] == "train"])
    assert np.allclose(train.mean(axis=0), 0, atol=1e-9)
