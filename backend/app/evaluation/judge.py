"""LLM-as-judge quality score for the benchmark (replaces the lexical score A).

The lexical scores in scoring.py reward wording, not meaning: a correct answer that
paraphrases the QASPER reference can score 0.2. The judge reads the question, the
reference answer(s) and the model's answer, and grades correctness on a 1-5 rubric,
normalised to [0, 1] like the human rating.

Design rules (declare them in the evaluation protocol):
- Reference-guided, pointwise: each answer is graded alone against the reference, so
  the score slots into the reward exactly where A was (Q = 0.7 H + 0.3 A when a human
  rating exists).
- Blind: the judge is never told which model wrote the answer.
- Different family: the judged models are Claude and Llama, so the judge must come
  from another family to avoid self-preference bias (enforced in the script).
- Length-neutral: the rubric says extra correct detail neither earns nor loses points.
- As deterministic as the model allows: temperature 0 where supported, otherwise a
  fixed seed (reasoning models reject temperature); the reason comes before the score.
- Offline only: the judge sees public QASPER content. It is never run on live user
  traffic, which may be confidential; the live learner keeps using user ratings.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass

import httpx

OPENROUTER_URL = "https://openrouter.ai/api/v1"
# judge-v1 (pilot, 23 Nov): the summary rubric penalised details absent from the abstract, so 54 of 60
# summary/explain answers scored 3. judge-v2: such details are neutral; only omissions and contradictions count.
RUBRIC_VERSION = "judge-v2"
MAX_ANSWER_CHARS = 8000
MAX_REFERENCE_CHARS = 3000
JUDGE_SEED = 13  # used when the judge model does not accept temperature (reasoning models)
# Frozen in EVALUATION_PROTOCOL.md (23 Nov 2026) after the pilot comparison. Every benchmark
# number must be graded with exactly this judge; judge_outcomes.py warns on any other setting.
FROZEN_JUDGE = {"model": "openai/gpt-6.2-sol", "reasoning_effort": "low", "rubric": "judge-v2"}
# Families of the judged models. A judge from one of these grades its own family.
CANDIDATE_FAMILIES = ("anthropic/", "meta-llama/")

SYSTEM_PROMPT = (
    "You are a strict, impartial grader for a question-answering benchmark built on "
    "research papers. You compare a candidate response with reference material written "
    "by expert annotators. Judge meaning, not wording: a paraphrase that states the same "
    "facts is fully correct. Do not reward or punish length; extra detail is fine if it is "
    "correct, and lowers the score only if it is wrong or contradicts the reference. "
    "Ignore style, formatting and citation markers. You do not know which system wrote the "
    "response and must not guess. "
    'Reply with one JSON object only: {"reason": "<one or two sentences>", "score": <1-5>}'
)

RUBRIC_QA = """Score the candidate response against the reference answer(s).
Several references are alternative answers from different annotators; matching any one of them is enough.
5 = correct and complete: conveys the facts of a reference answer.
4 = correct, with a minor omission or slight imprecision.
3 = partly correct: some key facts are right, others are missing or wrong.
2 = mostly wrong or off-target, with only a small relevant fragment.
1 = wrong, irrelevant, or wrongly claims the paper does not answer the question."""

RUBRIC_UNANSWERABLE = """The annotators marked this question as NOT answerable from the paper.
5 = the response clearly says the paper does not provide this information (it may add what the paper does say).
3 = the response hedges: it says the information is unclear or missing but still offers a speculative answer.
1 = the response confidently gives an answer as if the paper contained it."""

RUBRIC_SUMMARY = """The reference is the paper's abstract, written by its authors. Score how well the response does the task
for this paper, using the abstract as the ground truth for the paper's main points.
The response was written from the FULL paper, so it may correctly include details the abstract does not mention
(methods, datasets, numbers, examples). Do NOT lower the score because a detail is absent from the abstract.
Lower it only for missing main points, for claims that contradict the abstract, and for not following the instruction.
5 = covers the main problem, contribution and findings of the abstract; nothing contradicts it; follows the instruction (length, plain language).
4 = one main point is missing or vague, or the instruction is partly ignored (far too long, or not plain language when asked).
3 = several main points are missing, or one claim contradicts the abstract.
2 = mostly generic or inaccurate; could describe many papers.
1 = wrong paper, fabricated content, or a refusal."""


@dataclass
class Judgment:
    score: int  # 1..5
    reason: str
    in_tokens: int = 0
    out_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def normalized(self) -> float:
        return (self.score - 1) / 4


class JudgeError(RuntimeError):
    pass


def is_same_family(judge_model: str) -> bool:
    return judge_model.lower().startswith(CANDIDATE_FAMILIES)


def judgment_key(judge_model: str, item_id: str, model: str, answer: str) -> str:
    """Cache key: a judgment is reused only for the same judge, rubric, item, model and answer."""
    raw = "\x1f".join([RUBRIC_VERSION, judge_model, item_id, model, answer or ""])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + " [...truncated]"


def build_messages(item: dict, answer: str) -> list[dict]:
    """Prompt for one answer. Uses only the workload item and the answer text, never the model name."""
    task = item.get("task", "doc_qa")
    if item.get("unanswerable"):
        rubric, refs = RUBRIC_UNANSWERABLE, "(none: the question is unanswerable from the paper)"
    elif task in ("summary", "explain"):
        rubric = RUBRIC_SUMMARY
        refs = "Paper abstract:\n" + _clip((item.get("golds") or [""])[0], MAX_REFERENCE_CHARS)
    else:
        rubric = RUBRIC_QA
        golds = [g for g in item.get("golds") or [] if g.strip()]
        refs = "\n".join(f"- {_clip(g, MAX_REFERENCE_CHARS)}" for g in golds) or "(none)"
    user = (
        f"{rubric}\n\n"
        f"### Question or instruction\n{item['prompt'].strip()}\n\n"
        f"### Reference\n{refs}\n\n"
        f"### Candidate response\n{_clip(answer, MAX_ANSWER_CHARS) or '(empty)'}\n\n"
        'Reply with the JSON object only: {"reason": "...", "score": <1-5>}'
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


_SCORE = re.compile(r'"score"\s*:\s*"?([1-5])\b')
_OBJECT = re.compile(r"\{[^{}]*\}", re.S)


def parse_judgment(text: str) -> tuple[int, str]:
    """Reads {"reason": ..., "score": n}. Tolerates code fences and text around the object."""
    text = text or ""
    for raw in reversed(_OBJECT.findall(text)):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        try:
            score = int(obj.get("score"))
        except (TypeError, ValueError):
            continue
        if 1 <= score <= 5:
            return score, str(obj.get("reason", "")).strip()
    match = _SCORE.search(text)
    if match:
        return int(match.group(1)), ""
    raise JudgeError(f"no score in judge reply: {text[:200]!r}")


class OpenRouterJudge:
    """Calls one judge model through OpenRouter's chat completions endpoint."""

    def __init__(self, api_key: str, model: str, price_in_per_tok: float = 0.0, price_out_per_tok: float = 0.0,
                 reasoning_effort: str | None = None, max_tokens: int = 1500, retries: int = 4,
                 client: httpx.Client | None = None, supported_parameters: set[str] | None = None):
        self.model = model
        # OpenRouter silently drops parameters a model does not support (reasoning models
        # reject temperature), so only supported ones are sent. None = send all.
        self.supported = supported_parameters
        self.price_in, self.price_out = price_in_per_tok, price_out_per_tok
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.retries = retries
        self.client = client or httpx.Client(base_url=OPENROUTER_URL, timeout=120)
        self.headers = {"Authorization": f"Bearer {api_key}", "X-Title": "SmartRoute benchmark judge"}

    def supports(self, parameter: str) -> bool:
        return self.supported is None or parameter in self.supported

    @property
    def settings(self) -> dict:
        """What the judge actually ran with, for the protocol and the result manifest."""
        return {"model": self.model, "rubric": RUBRIC_VERSION, "reasoning_effort": self.reasoning_effort,
                "temperature": 0 if self.supports("temperature") else "not supported (fixed seed instead)",
                "seed": JUDGE_SEED if self.supports("seed") else None,
                "json_mode": self.supports("response_format")}

    def _post(self, body: dict) -> dict:
        delay = 2.0
        for attempt in range(self.retries + 1):
            try:
                resp = self.client.post("/chat/completions", json=body, headers=self.headers)
            except httpx.TransportError as exc:
                if attempt == self.retries:
                    raise JudgeError(f"network error: {exc}") from exc
            else:
                if resp.status_code == 200:
                    data = resp.json()
                    if "error" not in data:
                        return data
                    if attempt == self.retries:
                        raise JudgeError(f"judge error: {data['error']}")
                elif resp.status_code in (408, 429) or resp.status_code >= 500:
                    if attempt == self.retries:
                        raise JudgeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                else:
                    raise JudgeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            time.sleep(delay)
            delay *= 2
        raise JudgeError("unreachable")

    def judge(self, item: dict, answer: str) -> Judgment:
        body = {
            "model": self.model,
            "messages": build_messages(item, answer),
            "max_tokens": self.max_tokens,
            "usage": {"include": True},
        }
        if self.supports("temperature"):
            body["temperature"] = 0
        if self.supports("seed"):
            body["seed"] = JUDGE_SEED
        if self.supports("response_format"):
            body["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        total_in = total_out = 0
        total_cost = 0.0
        last_error: Exception | None = None
        for _ in range(2):  # one re-ask if the reply cannot be parsed
            data = self._post(body)
            usage = data.get("usage") or {}
            n_in, n_out = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
            total_in, total_out = total_in + n_in, total_out + n_out
            cost = usage.get("cost")
            total_cost += float(cost) if cost is not None else n_in * self.price_in + n_out * self.price_out
            content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            try:
                score, reason = parse_judgment(content)
            except JudgeError as exc:
                last_error = exc
                continue
            return Judgment(score, reason, total_in, total_out, total_cost)
        err = JudgeError(str(last_error))
        err.cost_usd = total_cost  # type: ignore[attr-defined]
        raise err


def rankdata(x) -> list[float]:
    """Average ranks (ties share the mean rank), for Spearman correlation without SciPy."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    ranks = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks
