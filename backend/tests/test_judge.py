"""LLM judge: prompt, parsing, client and the judging script. No network: a fake transport answers."""

import json
import os
import sys

import httpx
import pytest

from app.evaluation import judge as J

QA = {"item_id": "doc_qa-1", "task": "doc_qa", "prompt": "Which datasets are used?",
      "golds": ["SQuAD and NewsQA", "SQuAD"], "unanswerable": False}
UNANSWERABLE = {"item_id": "doc_qa-2", "task": "doc_qa", "prompt": "Do they test on Urdu?", "golds": [],
                "unanswerable": True}
SUMMARY = {"item_id": "summary-1", "task": "summary", "prompt": "Summarise this paper.",
           "golds": ["We propose a parser that ..."], "unanswerable": False}


def test_prompt_has_references_and_rubric_but_no_model_name():
    msgs = J.build_messages(QA, "They use SQuAD and NewsQA.")
    user = msgs[1]["content"]
    assert "- SQuAD and NewsQA" in user and "- SQuAD" in user
    assert "matching any one of them is enough" in user
    assert "They use SQuAD and NewsQA." in user
    for name in ("claude", "haiku", "sonnet", "llama", "local-default"):
        assert name not in json.dumps(msgs).lower()


def test_prompt_variants_for_unanswerable_and_summary():
    assert "NOT answerable" in J.build_messages(UNANSWERABLE, "x")[1]["content"]
    summary = J.build_messages(SUMMARY, "x")[1]["content"]
    assert "Paper abstract:" in summary and "We propose a parser" in summary


def test_long_answer_is_truncated():
    user = J.build_messages(QA, "a" * (J.MAX_ANSWER_CHARS + 500))[1]["content"]
    assert "[...truncated]" in user


@pytest.mark.parametrize("reply, score", [
    ('{"reason": "matches the reference", "score": 5}', 5),
    ('```json\n{"reason": "partly", "score": 3}\n```', 3),
    ('Thinking... {"reason": "wrong", "score": "1"} done', 1),
    ('"score": 4', 4),
])
def test_parse_judgment(reply, score):
    assert J.parse_judgment(reply)[0] == score


@pytest.mark.parametrize("reply", ["", "no idea", '{"score": 9}', '{"score": 0}'])
def test_parse_judgment_rejects(reply):
    with pytest.raises(J.JudgeError):
        J.parse_judgment(reply)


def test_same_family_and_cache_key():
    assert J.is_same_family("anthropic/claude-opus-5.5") and J.is_same_family("meta-llama/llama-3.1-70b")
    assert not J.is_same_family("google/some-model")
    k = J.judgment_key("g/m", "i", "local-default", "answer")
    assert k == J.judgment_key("g/m", "i", "local-default", "answer")
    assert k != J.judgment_key("g/m", "i", "local-default", "other answer")
    assert k != J.judgment_key("g/other", "i", "local-default", "answer")


def test_rankdata_ties():
    assert J.rankdata([3, 1, 3, 2]) == [3.5, 1.0, 3.5, 2.0]


def _client(replies, seen=None, status=200):
    replies = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if seen is not None:
            seen.append(body)
        content = replies.pop(0)
        return httpx.Response(status, json={
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 400, "completion_tokens": 30, "cost": 0.0002},
        })

    return httpx.Client(base_url="https://test", transport=httpx.MockTransport(handler))


def test_client_sends_deterministic_request_and_reads_cost():
    seen = []
    judge = J.OpenRouterJudge("k", "google/x", client=_client(['{"reason": "ok", "score": 4}'], seen))
    j = judge.judge(QA, "SQuAD")
    assert (j.score, j.normalized, j.cost_usd) == (4, 0.75, 0.0002)
    assert seen[0]["temperature"] == 0 and seen[0]["model"] == "google/x" and "reasoning" not in seen[0]


def test_client_sends_only_supported_parameters():
    seen = []
    judge = J.OpenRouterJudge("k", "openai/x", client=_client(['{"reason": "ok", "score": 3}'], seen),
                              reasoning_effort="low", supported_parameters={"seed", "reasoning", "max_tokens"})
    judge.judge(QA, "SQuAD")
    body = seen[0]
    assert "temperature" not in body and "response_format" not in body
    assert body["seed"] == J.JUDGE_SEED and body["reasoning"] == {"effort": "low"}
    assert judge.settings["temperature"].startswith("not supported")


def test_client_reasks_once_on_unparseable_reply():
    judge = J.OpenRouterJudge("k", "google/x", client=_client(["???", '{"reason": "", "score": 2}']))
    j = judge.judge(QA, "SQuAD")
    assert j.score == 2 and j.cost_usd == pytest.approx(0.0004)
    judge = J.OpenRouterJudge("k", "google/x", client=_client(["???", "still ???"]))
    with pytest.raises(J.JudgeError):
        judge.judge(QA, "SQuAD")


def test_client_does_not_retry_client_errors():
    judge = J.OpenRouterJudge("k", "google/x", client=_client(["x"], status=400))
    with pytest.raises(J.JudgeError, match="HTTP 400"):
        judge.judge(QA, "SQuAD")


# ------------------------------------------------------------------ the script

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts")


class FakeJudge:
    calls = 0
    settings = {"model": "fake"}

    def __init__(self, *args, **kwargs):
        pass

    def judge(self, item, answer):
        FakeJudge.calls += 1
        return J.Judgment(score=5 if "SQuAD" in answer else 1, reason="fake", cost_usd=0.001)


def _write(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _run(monkeypatch, argv):
    sys.path.insert(0, SCRIPTS)
    try:
        import judge_outcomes
    finally:
        sys.path.remove(SCRIPTS)
    monkeypatch.setattr(judge_outcomes, "OpenRouterJudge", FakeJudge)
    monkeypatch.setattr(judge_outcomes, "catalogue_entry", lambda m: {"pricing": {"prompt": "0", "completion": "0"}})
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(sys, "argv", ["judge_outcomes.py", *argv])
    return judge_outcomes.main()


def test_script_writes_judged_copy_and_resumes_from_cache(tmp_path, monkeypatch):
    workload, outcomes = tmp_path / "workload.jsonl", tmp_path / "outcomes.jsonl"
    _write(workload, [QA])
    base = {"item_id": "doc_qa-1", "doc_id": "d", "split": "train", "category": "doc_qa", "task": "doc_qa",
            "tier": "local", "is_local": True, "quality_source": "auto", "cost_usd": 0.0, "latency_ms": 1}
    _write(outcomes, [
        {**base, "model": "local-default", "status": "ok", "quality": 0.24, "answer": "They used SQuAD."},
        {**base, "model": "claude-haiku", "tier": "cheap", "status": "ok", "quality": 0.9, "answer": "Wikipedia."},
        {**base, "model": "claude-sonnet", "tier": "strong", "status": "error", "quality": 0.0, "answer": ""},
    ])
    args = ["--judge-model", "google/x", "--budget-usd", "1", "--outcomes", str(outcomes),
            "--workload", str(workload), "--cache", str(tmp_path / "cache.jsonl"), "--ratings", str(tmp_path / "none")]
    FakeJudge.calls = 0
    assert _run(monkeypatch, args) == 0
    judged = {r["model"]: r for r in map(json.loads, open(tmp_path / "outcomes_judged.jsonl", encoding="utf-8"))}
    assert judged["local-default"]["quality"] == 1.0 and judged["local-default"]["quality_auto"] == 0.24
    assert judged["claude-haiku"]["quality"] == 0.0 and judged["claude-haiku"]["quality_source"] == "judge"
    assert judged["claude-sonnet"]["quality"] == 0.0 and "judge" not in judged["claude-sonnet"]  # failures not judged
    assert FakeJudge.calls == 2
    assert _run(monkeypatch, args) == 0 and FakeJudge.calls == 2  # second run: all cached


def test_script_refuses_same_family_judge(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="same family"):
        _run(monkeypatch, ["--judge-model", "anthropic/claude-opus-5.5", "--budget-usd", "1"])


def test_script_stops_at_budget_without_writing(tmp_path, monkeypatch):
    workload, outcomes = tmp_path / "workload.jsonl", tmp_path / "outcomes.jsonl"
    _write(workload, [QA])
    _write(outcomes, [{"item_id": "doc_qa-1", "model": m, "status": "ok", "quality": 0.0, "answer": "x",
                       "category": "doc_qa", "tier": "local"} for m in ("a", "b", "c")])
    _write(tmp_path / "cache.jsonl", [{"key": "old", "cost_usd": 5.0, "score": 3}])  # earlier spend
    code = _run(monkeypatch, ["--judge-model", "google/x", "--budget-usd", "1", "--outcomes", str(outcomes),
                              "--workload", str(workload), "--cache", str(tmp_path / "cache.jsonl")])
    assert code == 2 and not (tmp_path / "outcomes_judged.jsonl").exists()


def test_script_limit_is_a_smoke_test_that_the_full_run_resumes(tmp_path, monkeypatch):
    workload, outcomes = tmp_path / "workload.jsonl", tmp_path / "outcomes.jsonl"
    _write(workload, [QA])
    _write(outcomes, [{"item_id": "doc_qa-1", "model": m, "status": "ok", "quality": 0.0, "answer": "SQuAD",
                       "category": "doc_qa", "tier": "local"} for m in ("a", "b", "c")])
    args = ["--judge-model", "google/x", "--budget-usd", "1", "--outcomes", str(outcomes), "--workload", str(workload),
            "--cache", str(tmp_path / "cache.jsonl"), "--ratings", str(tmp_path / "none")]
    FakeJudge.calls = 0
    assert _run(monkeypatch, [*args, "--limit", "1"]) == 2 and FakeJudge.calls == 1
    assert not (tmp_path / "outcomes_judged.jsonl").exists()
    assert _run(monkeypatch, args) == 0 and FakeJudge.calls == 3


def test_compare_judges(tmp_path, monkeypatch, capsys):
    base = {"doc_id": "d", "split": "train", "category": "doc_qa", "task": "doc_qa", "status": "ok",
            "prompt": "q", "answer": "a", "quality_auto": 0.2}
    a_rows, b_rows = [], []
    for n, (x, y) in enumerate([(5, 5), (4, 5), (1, 1), (2, 5), (3, 3)]):
        row = {**base, "item_id": f"i{n}", "model": "m", "tier": "local"}
        a_rows.append({**row, "judge": {"model": "g/a", "score": x, "reason": "ra"}})
        b_rows.append({**row, "judge": {"model": "g/b", "score": y, "reason": "rb"}})
    _write(tmp_path / "a.jsonl", a_rows)
    _write(tmp_path / "b.jsonl", b_rows)
    sys.path.insert(0, SCRIPTS)
    try:
        import compare_judges
    finally:
        sys.path.remove(SCRIPTS)
    monkeypatch.setattr(sys, "argv", ["compare_judges.py", str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl"),
                                      "--json-out", str(tmp_path / "c.json"), "--sample-out", str(tmp_path / "s.jsonl")])
    compare_judges.main()
    summary = json.load(open(tmp_path / "c.json", encoding="utf-8"))
    assert summary["answers"] == 5 and summary["exact_agreement"] == 0.6 and summary["within_one_point"] == 0.8
    assert summary["disagreements_2plus"] == 1 and summary["rule_of_thumb_met"] is False
    assert len(open(tmp_path / "s.jsonl", encoding="utf-8").readlines()) == 5


def test_script_warns_unless_frozen_judge(tmp_path, monkeypatch, capsys):
    workload, outcomes = tmp_path / "workload.jsonl", tmp_path / "outcomes.jsonl"
    _write(workload, [QA])
    _write(outcomes, [{"item_id": "doc_qa-1", "model": "a", "status": "ok", "quality": 0.0, "answer": "SQuAD",
                       "category": "doc_qa", "tier": "local"}])
    common = ["--budget-usd", "1", "--outcomes", str(outcomes), "--workload", str(workload),
              "--ratings", str(tmp_path / "none")]
    _run(monkeypatch, ["--judge-model", "google/x", "--cache", str(tmp_path / "c1.jsonl"), *common])
    assert "WARNING: not the frozen judge" in capsys.readouterr().out
    frozen = J.FROZEN_JUDGE
    _run(monkeypatch, ["--judge-model", frozen["model"], "--reasoning-effort", frozen["reasoning_effort"],
                       "--cache", str(tmp_path / "c2.jsonl"), *common])
    assert "WARNING" not in capsys.readouterr().out


def test_script_report_can_be_limited_to_train(tmp_path, monkeypatch, capsys):
    workload, outcomes = tmp_path / "workload.jsonl", tmp_path / "outcomes.jsonl"
    _write(workload, [QA])
    base = {"item_id": "doc_qa-1", "status": "ok", "quality": 0.0, "answer": "SQuAD", "category": "doc_qa"}
    _write(outcomes, [{**base, "model": "a", "tier": "local", "split": "train"},
                      {**base, "model": "b", "tier": "cheap", "split": "test"}])
    assert _run(monkeypatch, ["--judge-model", "google/x", "--budget-usd", "1", "--outcomes", str(outcomes),
                              "--workload", str(workload), "--cache", str(tmp_path / "c.jsonl"),
                              "--ratings", str(tmp_path / "none"), "--report-splits", "train"]) == 0
    out = capsys.readouterr().out
    assert "limited to split(s) ['train']: 1 answers" in out
    assert "cheap" not in out.split("Mean quality by category and tier")[1].split("Judge vs lexical")[0]
