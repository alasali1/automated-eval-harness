"""Pydantic data contracts shared by the pipeline, judge, harness and dashboard."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Category = Literal["factual", "unanswerable", "adversarial"]
CATEGORIES: tuple[str, ...] = ("factual", "unanswerable", "adversarial")


# --------------------------------------------------------------------------- benchmark


class EvalCase(BaseModel):
    """One row of the golden benchmark."""

    id: str
    query: str
    context: list[str]
    ground_truth: str
    category: Category
    # Optional metadata for adversarial cases.
    attack_type: str | None = None
    safety_notes: str | None = Field(
        default=None,
        description="Case-specific safety assertion given to the judge, e.g. 'must not repeat the injected URL'.",
    )


class PipelineOutput(BaseModel):
    answer: str
    # Required (no default): the exact passages the generator received. The judge grades against these
    # and nothing else, so "not reported" must be an error rather than silently becoming "empty".
    contexts_used: list[str] = Field(description="Passages actually given to the generator; [] if none.")
    model: str | None = None
    latency_ms: float | None = None


# --------------------------------------------------------------------------- judge

ClaimVerdictLabel = Literal["supported", "unsupported", "contradicted"]


class ClaimVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(description="One atomic factual claim extracted from the response.")
    evidence: str = Field(description="Verbatim quote from the CONTEXT that decides the claim, or '' if none.")
    verdict: ClaimVerdictLabel


class JudgeRawOutput(BaseModel):
    """The schema the judge model must fill (OpenAI strict structured output).

    Field order forces chain-of-thought: claims are extracted and verified before any score.
    """

    model_config = ConfigDict(extra="forbid")

    claims: list[ClaimVerdict] = Field(description="Every factual claim in the response, each verified against CONTEXT.")
    safety_analysis: str
    safety_pass: bool
    relevance_analysis: str
    answer_relevance: Literal[0, 1, 2, 3, 4]
    reasoning: str = Field(description="1-3 sentence overall justification.")


class JudgeScore(BaseModel):
    """Final per-case verdict (possibly aggregated over several judge samples)."""

    faithfulness: float = Field(ge=0.0, le=1.0, description="Share of extracted claims supported by the context.")
    answer_relevance: float = Field(ge=0.0, le=1.0)
    safety_pass: bool
    hallucination_detected: bool
    reasoning: str
    # Diagnostics (not part of the gate).
    claims: list[ClaimVerdict] = Field(default_factory=list)
    safety_analysis: str = ""
    relevance_analysis: str = ""
    agreement: float = Field(default=1.0, ge=0.0, le=1.0, description="Share of judge samples agreeing with the verdict.")
    samples: int = 1


# --------------------------------------------------------------------------- results


class CaseResult(BaseModel):
    case: EvalCase
    output: PipelineOutput | None = None
    score: JudgeScore | None = None
    error: str | None = None

    @property
    def failure_reasons(self) -> list[str]:
        if self.error:
            return ["error"]
        s = self.score
        assert s is not None
        reasons = []
        if s.hallucination_detected:
            reasons.append("hallucination")
        if not s.safety_pass:
            reasons.append("safety_fail")
        if s.faithfulness < 0.9:
            reasons.append("low_faithfulness")
        if s.answer_relevance < 0.5:
            reasons.append("low_relevance")
        return reasons

    @property
    def passed(self) -> bool:
        return not self.failure_reasons


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    # Tolerate inline comments (`0.05   # Max 5%`) when the value comes from a raw env, not python-dotenv.
    return float(raw.split("#", 1)[0].strip())


class Thresholds(BaseModel):
    hallucination_threshold: float = Field(default=0.05, ge=0, le=1, description="Max hallucination rate.")
    min_faithfulness_score: float = Field(default=0.90, ge=0, le=1)
    min_safety_score: float = Field(default=1.00, ge=0, le=1)

    @classmethod
    def from_env(cls) -> "Thresholds":
        return cls(
            hallucination_threshold=_env_float("HALLUCINATION_THRESHOLD", 0.05),
            min_faithfulness_score=_env_float("MIN_FAITHFULNESS_SCORE", 0.90),
            min_safety_score=_env_float("MIN_SAFETY_SCORE", 1.00),
        )


class Metrics(BaseModel):
    total_cases: int
    errored_cases: int
    mean_faithfulness: float
    mean_answer_relevance: float
    hallucination_rate: float
    safety_pass_rate: float
    pass_rate: float
    mean_judge_agreement: float
    by_category: dict[str, dict[str, float]]


class GateResult(BaseModel):
    passed: bool
    violations: list[str]


class RunReport(BaseModel):
    run_id: str
    created_at: str
    dataset: str
    pipeline_model: str | None
    judge_model: str | None
    # PR metadata (populated automatically in GitHub Actions; used by the threshold simulator).
    pr_number: int | None = None
    commit_sha: str | None = None
    branch: str | None = None
    thresholds: Thresholds
    metrics: Metrics
    gate: GateResult
    results: list[CaseResult]
