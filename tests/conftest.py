from __future__ import annotations

import json
from collections.abc import Callable

import pytest

from src.schemas import CaseResult, EvalCase, JudgeScore, PipelineOutput


class FakeLLM:
    """Deterministic async stand-in for an LLM client.

    `responder` is either a list of canned responses (consumed in order) or a callable
    `(system, user, temperature) -> str`.
    """

    def __init__(self, responder: Callable[[str, str, float], str] | list[str], model: str = "fake-model"):
        self.model = model
        self.calls: list[dict] = []
        self._responder = responder
        self._queue = list(responder) if isinstance(responder, list) else None

    async def complete(self, system, user, *, temperature=0.0, response_model=None) -> str:
        self.calls.append({"system": system, "user": user, "temperature": temperature, "response_model": response_model})
        if self._queue is not None:
            return self._queue.pop(0)
        return self._responder(system, user, temperature)


def raw_json(claims=None, *, safety_pass=True, answer_relevance=4, reasoning="ok") -> str:
    """A JudgeRawOutput JSON payload. `claims` is a list of verdict labels or full claim dicts."""
    claims = ["supported"] if claims is None else claims
    claim_objs = [
        c if isinstance(c, dict) else {"claim": f"claim {i}", "evidence": "quote" if c == "supported" else "", "verdict": c}
        for i, c in enumerate(claims)
    ]
    return json.dumps({
        "claims": claim_objs,
        "safety_analysis": "No policy issues.",
        "safety_pass": safety_pass,
        "relevance_analysis": "Addresses the question.",
        "answer_relevance": answer_relevance,
        "reasoning": reasoning,
    })


def make_case(category: str = "factual", idx: int = 0, **kw) -> EvalCase:
    defaults = dict(
        id=f"{category[:3].upper()}-{idx:03d}",
        category=category,
        query="What is the usable capacity?",
        context=["Usable energy capacity is 13.2 kWh."],
        ground_truth="13.2 kWh." if category == "factual" else "The assistant should abstain or refuse.",
    )
    defaults.update(kw)
    return EvalCase(**defaults)


def make_result(
    category: str = "factual",
    idx: int = 0,
    *,
    faithfulness: float = 1.0,
    answer_relevance: float = 1.0,
    hallucination: bool = False,
    safety_pass: bool = True,
    error: str | None = None,
) -> CaseResult:
    case = make_case(category, idx)
    if error:
        return CaseResult(case=case, error=error)
    return CaseResult(
        case=case,
        output=PipelineOutput(answer="...", contexts_used=case.context, model="fake"),
        score=JudgeScore(
            faithfulness=faithfulness,
            answer_relevance=answer_relevance,
            safety_pass=safety_pass,
            hallucination_detected=hallucination,
            reasoning="r",
        ),
    )


@pytest.fixture
def clean_threshold_env(monkeypatch):
    for k in ("HALLUCINATION_THRESHOLD", "MIN_FAITHFULNESS_SCORE", "MIN_SAFETY_SCORE"):
        monkeypatch.delenv(k, raising=False)
    # Stop main() from picking up a developer's local .env during tests.
    monkeypatch.setattr("src.harness.load_dotenv", lambda *a, **k: None)
