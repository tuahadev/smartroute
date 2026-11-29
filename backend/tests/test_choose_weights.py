"""choose_weights.py: test rows are never read, calibration uses train only, and the rule picks the first oracle pass."""

import json
import os
import sys

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts")


def _script():
    sys.path.insert(0, SCRIPTS)
    try:
        import choose_weights
    finally:
        sys.path.remove(SCRIPTS)
    return choose_weights


def _row(split, tier, cost, latency_ms, status="ok"):
    return {"split": split, "tier": tier, "cost_usd": cost, "latency_ms": latency_ms, "status": status}


def test_test_rows_are_dropped_on_reading(tmp_path):
    cw = _script()
    path = tmp_path / "o.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [
        _row("train", "strong", 0.01, 1000), _row("validation", "cheap", 0.001, 500), _row("test", "strong", 9.0, 9e6),
    ]) + "\n", encoding="utf-8")
    rows = cw.read_without_test(str(path))
    assert [r["split"] for r in rows] == ["train", "validation"]


def test_calibration_uses_completed_train_calls_only():
    cw = _script()
    rows = [
        _row("train", "strong", 0.010, 2000), _row("train", "strong", 0.020, 4000), _row("train", "strong", 0.030, 6000),
        _row("train", "strong", 0.0, 0, status="abstained"),  # not a completed call
        _row("train", "cheap", 0.001, 1000),
        _row("validation", "strong", 5.0, 100000),  # validation must not move the references
    ]
    c_ref, l_ref = cw.calibrate(rows)
    assert c_ref == 0.020
    assert abs(l_ref - 5.4) < 1e-9  # 90th percentile of 1, 2, 4, 6 s (linear)


def test_rule_takes_first_candidate_whose_oracle_meets_target():
    cw = _script()
    results = [
        {"weights": "0.5/0.3/0.2", "oracle": {"meets_target": False}},
        {"weights": "0.6/0.3/0.1", "oracle": {"meets_target": True}},
        {"weights": "0.7/0.2/0.1", "oracle": {"meets_target": True}},
    ]
    assert cw.choose(results) == ("0.6/0.3/0.1", True)
    assert cw.choose([{"weights": "x", "oracle": {"meets_target": False}}]) == ("0.5/0.3/0.2", False)
