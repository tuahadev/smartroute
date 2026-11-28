"""collect_outcomes.py resume rules: only broken calls are retried, and a failing provider stops the run."""

import json
import os
import sys

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts")


def _script():
    sys.path.insert(0, SCRIPTS)
    try:
        import collect_outcomes
    finally:
        sys.path.remove(SCRIPTS)
    return collect_outcomes


def _write(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_resume_retries_only_broken_calls(tmp_path):
    co = _script()
    out = tmp_path / "outcomes.jsonl"
    _write(out, [
        {"item_id": "a", "model": "local-default", "status": "ok", "cost_usd": 0.0},
        {"item_id": "a", "model": "claude-haiku", "status": "failed", "cost_usd": 0.0001, "error": "HTTP 402"},
        {"item_id": "b", "model": "local-default", "status": "abstained", "cost_usd": 0.0},  # context window: real
        {"item_id": "b", "model": "claude-haiku", "status": "truncated", "cost_usd": 0.002},  # model behaviour: real
        {"item_id": "b", "model": "claude-sonnet", "status": "failed", "cost_usd": 0.0, "error": "timeout"},
    ])
    done, spent, moved = co.resume_state(str(out))
    assert moved == 2
    assert done == {("a", "local-default"), ("b", "local-default"), ("b", "claude-haiku")}
    assert abs(spent - 0.0021) < 1e-12  # failed calls still count toward the budget
    assert [r["status"] for r in _read(out)] == ["ok", "abstained", "truncated"]
    side = _read(str(out) + ".failed_attempts.jsonl")
    assert [r["error"] for r in side] == ["HTTP 402", "timeout"]

    # A second resume does not move anything again, and still counts the side file's spend.
    done2, spent2, moved2 = co.resume_state(str(out))
    assert moved2 == 0 and done2 == done and abs(spent2 - spent) < 1e-12


def test_resume_with_no_earlier_output(tmp_path):
    co = _script()
    assert co.resume_state(str(tmp_path / "none.jsonl")) == (set(), 0.0, 0)


def test_breaker_trips_on_consecutive_failures_of_one_model():
    co = _script()
    breaker = co.FailureBreaker(limit=3)
    assert not breaker.record("claude-haiku", "failed", "HTTP 402 insufficient credits")
    assert not breaker.record("local-default", "ok", None)  # other models do not reset or trip it
    assert not breaker.record("claude-haiku", "failed", "HTTP 402 insufficient credits")
    assert breaker.record("claude-haiku", "failed", "HTTP 402 insufficient credits")
    assert "402" in breaker.last_error["claude-haiku"]


def test_breaker_resets_on_success_and_ignores_real_outcomes():
    co = _script()
    breaker = co.FailureBreaker(limit=2)
    assert not breaker.record("m", "failed", "x")
    assert not breaker.record("m", "ok", None)
    assert not breaker.record("m", "failed", "x")
    for status in ("abstained", "truncated", "empty", "refused"):
        assert not breaker.record("m", status, None)  # not provider breakage
    assert not breaker.record("m", "failed", "x")
