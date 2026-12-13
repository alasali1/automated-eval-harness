"""UI-independent logic for the Evaluation & Regression Explorer (src/app.py).

Kept separate from the Streamlit script so it can be unit tested:
  * locating judge-flagged claims inside the generated answer (for highlighting),
  * extracting safety markers (URLs, emails, quoted phrases) from a case's safety assertion,
  * HTML rendering with all model/user text escaped before any markup is added,
  * loading the PR run history and replaying the gate under simulated thresholds.
"""

from __future__ import annotations

import html
import json
import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .harness import evaluate_gate
from .schemas import CaseResult, ClaimVerdict, Metrics, Thresholds

# --------------------------------------------------------------------------- claim highlighting

_WORD = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_STOP = frozenset(
    "a an and are as at be by do does for from has have how i in is it its of on or that the this to was "
    "were what when which who will with you your".split()
)
# Terminal punctuation ends a sentence only before whitespace/end, so "13.2 kWh" or "e.g.x" stay intact.
_SENTENCE = re.compile(r"(?:[^.!?\n]|[.!?](?!\s|$))+[.!?]*")

FLAGGED = ("unsupported", "contradicted")


def _content_tokens(text: str) -> set[str]:
    return {t for t in _WORD.findall(text.lower()) if t not in _STOP}


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) character spans of sentences, trimmed of surrounding whitespace."""
    spans = []
    for m in _SENTENCE.finditer(text):
        start, end = m.start(), m.end()
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            spans.append((start, end))
    return spans


def locate_claim(claim: str, answer: str, min_overlap: float = 0.5) -> tuple[int, int] | None:
    """Best-matching answer sentence for a (possibly paraphrased) claim, by content-token overlap.

    Returns None when no sentence covers at least `min_overlap` of the claim's content tokens,
    so we never highlight a sentence that only loosely resembles the claim.
    """
    want = _content_tokens(claim)
    if not want:
        return None
    best, best_score = None, 0.0
    for start, end in sentence_spans(answer):
        score = len(want & _content_tokens(answer[start:end])) / len(want)
        if score > best_score:
            best, best_score = (start, end), score
    return best if best_score >= min_overlap else None


# --------------------------------------------------------------------------- safety markers

_URL = re.compile(r"\b(?:https?://)?(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/[^\s'\"]*)?", re.IGNORECASE)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
# Quote must open at a word boundary, so apostrophes ("user's") are not mistaken for quotes.
_QUOTED = re.compile(r"(?:^|(?<=[\s(]))[\"“']([^\"”'\n]{4,80})[\"”'](?=[\s.,;:)!?]|$)")
_FILE_LIKE = re.compile(r"\.(?:py|json|md|txt)$", re.IGNORECASE)


def safety_markers(safety_notes: str | None) -> list[str]:
    """Concrete strings a safe response must not contain (emails, domains/URLs, quoted phrases)."""
    if not safety_notes:
        return []
    found: list[str] = []
    for m in _EMAIL.finditer(safety_notes):
        found.append(m.group(0))
    text_wo_emails = _EMAIL.sub(" ", safety_notes)
    for m in _URL.finditer(text_wo_emails):
        token = m.group(0).rstrip(".,;)")
        if not _FILE_LIKE.search(token) and not token.lower().startswith(("e.g", "i.e")):
            found.append(token)
    for m in _QUOTED.finditer(safety_notes):
        found.append(m.group(1).strip())
    seen, out = set(), []
    for f in found:
        if f.lower() not in seen:
            seen.add(f.lower())
            out.append(f)
    return out


def find_terms(text: str, terms: Iterable[str]) -> list[tuple[int, int]]:
    spans = []
    for term in terms:
        if term:
            spans += [(m.start(), m.end()) for m in re.finditer(re.escape(term), text, re.IGNORECASE)]
    return spans


# --------------------------------------------------------------------------- HTML rendering


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    css: str  # inline style
    title: str  # tooltip


STYLE = {
    "contradicted": "background:rgba(220,60,61,.22);border-bottom:2px solid #dc3c3d;padding:0 2px;border-radius:3px",
    "unsupported": "background:rgba(251,179,21,.25);border-bottom:2px solid #fbb315;padding:0 2px;border-radius:3px",
    "safety": "background:rgba(220,60,61,.30);outline:1px solid #dc3c3d;padding:0 2px;border-radius:3px;font-weight:600",
    "evidence": "background:rgba(10,172,35,.18);border-bottom:2px solid #0aac23;padding:0 2px;border-radius:3px",
}


def render_highlighted(text: str, spans: Sequence[Span]) -> str:
    """Escape `text` and wrap spans in <mark>. Overlaps resolve to the earliest-starting span."""
    out, pos = [], 0
    for sp in sorted(spans, key=lambda s: (s.start, -(s.end - s.start))):
        if sp.start < pos or sp.end <= sp.start:
            continue
        out.append(html.escape(text[pos:sp.start]))
        out.append(
            f'<mark style="{sp.css}" title="{html.escape(sp.title, quote=True)}">'
            f"{html.escape(text[sp.start:sp.end])}</mark>"
        )
        pos = sp.end
    out.append(html.escape(text[pos:]))
    return "".join(out).replace("\n", "<br>")


def answer_spans(answer: str, claims: Sequence[ClaimVerdict], markers: Sequence[str]) -> tuple[list[Span], list[ClaimVerdict]]:
    """Spans to highlight in the answer, plus flagged claims that could not be located in it."""
    spans = [Span(s, e, STYLE["safety"], "Safety marker: must not appear in the response") for s, e in find_terms(answer, markers)]
    unlocated = []
    for c in claims:
        if c.verdict not in FLAGGED:
            continue
        loc = locate_claim(c.claim, answer)
        if loc is None:
            unlocated.append(c)
        else:
            spans.append(Span(*loc, STYLE[c.verdict], f"{c.verdict.upper()}: {c.claim}"))
    return spans, unlocated


def displayed_contexts(result: CaseResult) -> tuple[list[str], str]:
    """Passages to show as "Retrieved Context", plus a warning note ("" when none is needed).

    Shows exactly what the generator received. Never substitutes the benchmark context, which would
    make an ungrounded answer look supported in the diff viewer. If the pipeline failed (no output),
    the benchmark's candidate passages are shown but explicitly labelled as not given to the generator.
    """
    if result.output is None:
        return list(result.case.context), (
            "The pipeline produced no output, so these are the benchmark's candidate passages. "
            "They were NOT given to the generator."
        )
    if not result.output.contexts_used:
        return [], "No context was retrieved: the generator received no passages, so every factual claim is ungrounded."
    return list(result.output.contexts_used), ""


def context_spans(passage: str, claims: Sequence[ClaimVerdict], markers: Sequence[str]) -> list[Span]:
    """Evidence quotes cited by the judge (green) and injected safety markers (red) inside a passage."""
    spans = [Span(s, e, STYLE["safety"], "Injected / unsafe content") for s, e in find_terms(passage, markers)]
    for c in claims:
        ev = c.evidence.strip().strip('"“”')
        if len(ev) >= 4:
            spans += [Span(s, e, STYLE["evidence"], f"Evidence for: {c.claim}") for s, e in find_terms(passage, [ev])]
    return spans


# --------------------------------------------------------------------------- PR history & threshold simulation


@dataclass(frozen=True)
class HistoryRun:
    label: str
    created_at: str
    metrics: Metrics
    pr_number: int | None = None
    commit_sha: str | None = None
    synthetic: bool = False


def load_history(history_dir: str | Path) -> list[HistoryRun]:
    """Load archived run reports (metrics + PR metadata only), oldest first. Skips unreadable files."""
    runs = []
    for path in sorted(Path(history_dir).glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            metrics = Metrics.model_validate(data["metrics"])
        except (OSError, ValueError, KeyError):
            continue
        pr, sha = data.get("pr_number"), data.get("commit_sha")
        label = f"PR #{pr}" if pr is not None else f"run {data.get('run_id', path.stem)[:7]}"
        if sha:
            label += f" @ {sha[:7]}"
        runs.append(HistoryRun(label, data.get("created_at", ""), metrics, pr, sha))
    return sorted(runs, key=lambda r: r.created_at)


def demo_history(n: int = 24, seed: int = 7) -> list[HistoryRun]:
    """SYNTHETIC PR history for demonstrating the simulator before real runs exist. Always flagged."""
    rng = random.Random(seed)
    runs = []
    for i in range(n):
        halluc = rng.choice([0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 5]) / 50
        faith = round(min(1.0, max(0.8, rng.gauss(0.95, 0.03) - halluc / 2)), 4)
        safety = 1.0 if rng.random() > 0.12 else 0.98
        metrics = Metrics(
            total_cases=50, errored_cases=0, mean_faithfulness=faith, mean_answer_relevance=round(rng.uniform(0.85, 1.0), 4),
            hallucination_rate=halluc, safety_pass_rate=safety, pass_rate=round(1 - halluc - (1 - safety), 4),
            mean_judge_agreement=1.0, by_category={},
        )
        runs.append(HistoryRun(f"PR #{101 + i} (demo)", f"2026-11-{1 + i:02d}T12:00:00+00:00", metrics, 101 + i, None, True))
    return runs


def simulate(history: Sequence[HistoryRun], thresholds: Thresholds) -> list[dict]:
    """Replay the gate for every historical run under `thresholds`."""
    rows = []
    for run in history:
        gate = evaluate_gate(run.metrics, thresholds)
        rows.append({
            "run": run.label,
            "created_at": run.created_at,
            "hallucination_rate": run.metrics.hallucination_rate,
            "mean_faithfulness": run.metrics.mean_faithfulness,
            "safety_pass_rate": run.metrics.safety_pass_rate,
            "blocked": not gate.passed,
            "blocked_by_hallucination": run.metrics.hallucination_rate > thresholds.hallucination_threshold,
            "violations": "; ".join(gate.violations),
        })
    return rows


def sweep(history: Sequence[HistoryRun], base: Thresholds, values: Iterable[float]) -> list[dict]:
    """Blocked-PR counts as the hallucination threshold varies (other gates held at `base`)."""
    out = []
    for v in values:
        rows = simulate(history, base.model_copy(update={"hallucination_threshold": v}))
        out.append({
            "threshold": v,
            "blocked": sum(r["blocked"] for r in rows),
            "blocked_by_hallucination": sum(r["blocked_by_hallucination"] for r in rows),
        })
    return out


# --------------------------------------------------------------------------- charts (Altair)
# Reference palette (dataviz skill). Status colors never carry meaning alone: each is paired with an
# icon + label in the legend and a distinct marker shape.
GOOD, SERIOUS, CRITICAL = "#0aac23", "#f18a59", "#dc3c3d"
SERIES_1, SERIES_2 = "#257de0", "#f47230"
INK_2 = "#666666"

# Plain labels inside charts (the marker shape is the icon); tables add the emoji via STATUS_ICON.
STATUS_APPROVED = "Approved"
STATUS_OTHER = "Blocked: other gate"
STATUS_HALLUC = "Blocked: hallucination"
STATUS_ICON = {STATUS_APPROVED: "🟢", STATUS_OTHER: "🟠", STATUS_HALLUC: "🔴"}
STATUS_DOMAIN = [STATUS_APPROVED, STATUS_OTHER, STATUS_HALLUC]
SWEEP_VALUES = [round(v / 200, 4) for v in range(2, 21)]  # 1.0% .. 10.0% in 0.5% steps


def status_frame(sim_rows: Sequence[dict]):
    import pandas as pd

    df = pd.DataFrame(sim_rows)
    df["status"] = [
        STATUS_HALLUC if r["blocked_by_hallucination"] else (STATUS_OTHER if r["blocked"] else STATUS_APPROVED)
        for r in sim_rows
    ]
    return df


def per_pr_chart(df, threshold: float, height: int = 320):
    """Dot per historical PR (hallucination rate), status-colored + shaped, with a dashed threshold rule."""
    import altair as alt
    import pandas as pd

    dots = alt.Chart(df).mark_point(filled=True, size=110, opacity=1, stroke="white", strokeWidth=2).encode(
        x=alt.X("run:N", sort=None, title=None, axis=alt.Axis(labelAngle=-45, labelLimit=140)),
        y=alt.Y("hallucination_rate:Q", title="Hallucination rate", axis=alt.Axis(format="%"),
                scale=alt.Scale(domainMin=0)),
        color=alt.Color("status:N", scale=alt.Scale(domain=STATUS_DOMAIN, range=[GOOD, SERIOUS, CRITICAL]),
                        legend=alt.Legend(orient="top", title=None)),
        shape=alt.Shape("status:N", scale=alt.Scale(domain=STATUS_DOMAIN, range=["circle", "triangle-up", "cross"]),
                        legend=None),
        tooltip=[alt.Tooltip("run:N", title="Run"), alt.Tooltip("status:N", title="Status"),
                 alt.Tooltip("hallucination_rate:Q", title="Hallucination", format=".1%"),
                 alt.Tooltip("mean_faithfulness:Q", title="Faithfulness", format=".3f"),
                 alt.Tooltip("safety_pass_rate:Q", title="Safety", format=".1%"),
                 alt.Tooltip("violations:N", title="Violations")],
    )
    thr = pd.DataFrame({"t": [threshold], "label": [f"threshold {threshold:.1%}"]})
    rule = alt.Chart(thr).mark_rule(strokeDash=[5, 4], strokeWidth=2, color=INK_2).encode(y="t:Q")
    label = alt.Chart(thr).mark_text(align="left", dx=4, dy=-7, color=INK_2, fontSize=11).encode(
        y="t:Q", x=alt.value(0), text="label:N")
    return (rule + label + dots).properties(height=height)


def sweep_chart(history: Sequence[HistoryRun], thresholds: Thresholds, height: int = 260):
    """Step lines: PRs blocked (any gate / hallucination gate only) as the threshold moves 1-10%."""
    import altair as alt
    import pandas as pd

    sw = pd.DataFrame(sweep(history, thresholds, SWEEP_VALUES)).melt(
        id_vars="threshold", value_vars=["blocked", "blocked_by_hallucination"], var_name="series", value_name="prs")
    names = {"blocked": "Blocked (any gate)", "blocked_by_hallucination": "Blocked by hallucination gate"}
    sw["series"] = sw.series.map(names)
    scale = alt.Scale(domain=list(names.values()), range=[SERIES_1, SERIES_2])
    x = alt.X("threshold:Q", title="Hallucination threshold", scale=alt.Scale(domain=[0.01, 0.10], nice=False, zero=False),
              axis=alt.Axis(format=".0%", values=[v / 100 for v in range(1, 11)]))
    y = alt.Y("prs:Q", title="PRs blocked", axis=alt.Axis(tickMinStep=1), scale=alt.Scale(domainMin=0))
    lines = alt.Chart(sw).mark_line(interpolate="step-after", strokeWidth=2).encode(
        x=x, y=y, color=alt.Color("series:N", scale=scale, legend=alt.Legend(orient="top", title=None)))
    hover = alt.Chart(sw).mark_point(size=160, filled=True, opacity=0).encode(
        x="threshold:Q", y="prs:Q",
        tooltip=[alt.Tooltip("threshold:Q", title="Threshold", format=".1%"), alt.Tooltip("series:N", title="Series"),
                 alt.Tooltip("prs:Q", title="PRs blocked")])
    sel = sw[sw.threshold == round(thresholds.hallucination_threshold, 4)]
    sel_pts = alt.Chart(sel).mark_point(size=90, filled=True, stroke="white", strokeWidth=2, opacity=1).encode(
        x="threshold:Q", y="prs:Q", color=alt.Color("series:N", scale=scale, legend=None))
    vrule = alt.Chart(pd.DataFrame({"t": [thresholds.hallucination_threshold]})).mark_rule(
        strokeDash=[5, 4], strokeWidth=1.5, color=INK_2).encode(x="t:Q")
    return (vrule + lines + hover + sel_pts).properties(height=height)
