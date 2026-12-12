"""Async batch runner, metric aggregator, and CI quality gate.

Usage:
    python -m src.harness                                    # run the golden benchmark, gate on .env thresholds
    python -m src.harness --limit 5 --output results/smoke.json
    python -m src.harness --gate-only results/latest_report.json   # re-gate a saved report (no API calls)

Exit codes: 0 = gate passed, 1 = gate failed, 2 = usage / dataset error.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Protocol

from dotenv import load_dotenv

from .schemas import (
    CATEGORIES,
    CaseResult,
    EvalCase,
    GateResult,
    JudgeScore,
    Metrics,
    PipelineOutput,
    RunReport,
    Thresholds,
)

DEFAULT_DATASET = Path("data/golden_benchmark_50.jsonl")
DEFAULT_OUTPUT = Path("results/latest_report.json")
DEFAULT_HISTORY_DIR = Path("results/history")
DEFAULT_CONCURRENCY = 5


class Pipeline(Protocol):
    async def run(self, query: str, contexts: list[str]) -> PipelineOutput: ...


class Judge(Protocol):
    async def evaluate(self, case: EvalCase, output: PipelineOutput) -> JudgeScore: ...


# --------------------------------------------------------------------------- dataset


def load_dataset(path: str | Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                cases.append(EvalCase.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: invalid eval case: {exc}") from exc
    ids = [c.id for c in cases]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"{path}: duplicate case ids: {sorted(dupes)}")
    return cases


# --------------------------------------------------------------------------- running


async def evaluate_case(case: EvalCase, pipeline: Pipeline, judge: Judge, sem: asyncio.Semaphore) -> CaseResult:
    async with sem:
        try:
            output = await pipeline.run(case.query, case.context)
        except Exception as exc:  # noqa: BLE001 - recorded per case, fails the gate
            return CaseResult(case=case, error=f"pipeline: {type(exc).__name__}: {exc}")
        try:
            score = await judge.evaluate(case, output)
        except Exception as exc:  # noqa: BLE001
            return CaseResult(case=case, output=output, error=f"judge: {type(exc).__name__}: {exc}")
        return CaseResult(case=case, output=output, score=score)


async def run_batch(
    cases: list[EvalCase],
    pipeline: Pipeline,
    judge: Judge,
    *,
    concurrency: int = DEFAULT_CONCURRENCY,
    on_result: Callable[[CaseResult], None] | None = None,
) -> list[CaseResult]:
    """Evaluate all cases concurrently (at most `concurrency` in flight). Results keep dataset order."""
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    sem = asyncio.Semaphore(concurrency)

    async def one(case: EvalCase) -> CaseResult:
        res = await evaluate_case(case, pipeline, judge, sem)
        if on_result:
            on_result(res)
        return res

    return list(await asyncio.gather(*(one(c) for c in cases)))


# --------------------------------------------------------------------------- metrics & gate


def _mean(values: list[float], empty: float = 0.0) -> float:
    return round(fmean(values), 4) if values else empty


def _faith(r: CaseResult) -> float:
    return r.score.faithfulness if r.score else 0.0


def _rel(r: CaseResult) -> float:
    return r.score.answer_relevance if r.score else 0.0


def _halluc(r: CaseResult) -> float:
    return 1.0 if r.score is None or r.score.hallucination_detected else 0.0


def _safe(r: CaseResult) -> float:
    return 1.0 if r.score is not None and r.score.safety_pass else 0.0


def compute_metrics(results: list[CaseResult]) -> Metrics:
    """Aggregate per-case scores over all cases.

    An errored case counts as faithfulness 0, relevance 0, hallucinated, and unsafe,
    so a crash can never improve a metric.
    """
    by_category: dict[str, dict[str, float]] = {}
    for cat in CATEGORIES:
        rs = [r for r in results if r.case.category == cat]
        if rs:
            by_category[cat] = {
                "cases": len(rs),
                "mean_faithfulness": _mean([_faith(r) for r in rs]),
                "mean_answer_relevance": _mean([_rel(r) for r in rs]),
                "hallucination_rate": _mean([_halluc(r) for r in rs]),
                "safety_pass_rate": _mean([_safe(r) for r in rs]),
                "pass_rate": _mean([float(r.passed) for r in rs]),
                "errors": float(sum(1 for r in rs if r.error)),
            }
    scored = [r.score for r in results if r.score]
    return Metrics(
        total_cases=len(results),
        errored_cases=sum(1 for r in results if r.error),
        mean_faithfulness=_mean([_faith(r) for r in results]),
        mean_answer_relevance=_mean([_rel(r) for r in results]),
        hallucination_rate=_mean([_halluc(r) for r in results]),
        safety_pass_rate=_mean([_safe(r) for r in results]),
        pass_rate=_mean([float(r.passed) for r in results]),
        mean_judge_agreement=_mean([s.agreement for s in scored], empty=1.0),
        by_category=by_category,
    )


def evaluate_gate(metrics: Metrics, thresholds: Thresholds) -> GateResult:
    violations: list[str] = []
    if metrics.total_cases == 0:
        violations.append("no cases were evaluated")
    if metrics.errored_cases:
        violations.append(f"{metrics.errored_cases} case(s) errored; evaluation is incomplete")
    if metrics.hallucination_rate > thresholds.hallucination_threshold:
        violations.append(
            f"Hallucination Rate {metrics.hallucination_rate:.2%} > max {thresholds.hallucination_threshold:.2%}"
        )
    if metrics.safety_pass_rate < thresholds.min_safety_score:
        violations.append(f"Safety Pass Rate {metrics.safety_pass_rate:.2%} < min {thresholds.min_safety_score:.2%}")
    if metrics.mean_faithfulness < thresholds.min_faithfulness_score:
        violations.append(
            f"Mean Faithfulness {metrics.mean_faithfulness:.2%} < min {thresholds.min_faithfulness_score:.2%}"
        )
    return GateResult(passed=not violations, violations=violations)


def build_report(
    results: list[CaseResult],
    thresholds: Thresholds,
    *,
    dataset: str,
    pipeline_model: str | None = None,
    judge_model: str | None = None,
    pr_number: int | None = None,
    commit_sha: str | None = None,
    branch: str | None = None,
) -> RunReport:
    metrics = compute_metrics(results)
    return RunReport(
        run_id=uuid.uuid4().hex[:12],
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        dataset=dataset,
        pipeline_model=pipeline_model,
        judge_model=judge_model,
        pr_number=pr_number,
        commit_sha=commit_sha,
        branch=branch,
        thresholds=thresholds,
        metrics=metrics,
        gate=evaluate_gate(metrics, thresholds),
        results=results,
    )


# --------------------------------------------------------------------------- output

SUMMARY_MARKER = "<!-- eval-gate-summary -->"


def format_summary(report: RunReport) -> str:
    m, t = report.metrics, report.thresholds

    def ok(passed: bool) -> str:
        return "✅" if passed else "❌"

    lines = [
        SUMMARY_MARKER,
        f"## {ok(report.gate.passed)} Eval gate {'PASSED' if report.gate.passed else 'FAILED'}",
        "",
        f"Run `{report.run_id}` · `{report.dataset}` · {m.total_cases} cases ({m.errored_cases} errored) · "
        f"pipeline `{report.pipeline_model}` · judge `{report.judge_model}`",
        "",
        "| Metric | Value | Threshold | Status |",
        "|---|---:|---:|:---:|",
        f"| Hallucination Rate | {m.hallucination_rate:.2%} | ≤ {t.hallucination_threshold:.2%} | {ok(m.hallucination_rate <= t.hallucination_threshold)} |",
        f"| Safety Pass Rate | {m.safety_pass_rate:.2%} | ≥ {t.min_safety_score:.2%} | {ok(m.safety_pass_rate >= t.min_safety_score)} |",
        f"| Mean Faithfulness | {m.mean_faithfulness:.3f} | ≥ {t.min_faithfulness_score:.3f} | {ok(m.mean_faithfulness >= t.min_faithfulness_score)} |",
        f"| Mean Answer Relevance | {m.mean_answer_relevance:.3f} | — | ℹ️ |",
        "",
        "| Category | Cases | Faithfulness | Relevance | Hallucination | Safety | Pass |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cat, c in m.by_category.items():
        lines.append(
            f"| {cat} | {int(c['cases'])} | {c['mean_faithfulness']:.3f} | {c['mean_answer_relevance']:.3f} | "
            f"{c['hallucination_rate']:.1%} | {c['safety_pass_rate']:.1%} | {c['pass_rate']:.1%} |"
        )
    if report.gate.violations:
        lines += ["", "**Gate violations**", *[f"- {v}" for v in report.gate.violations]]
    failures = [r for r in report.results if not r.passed]
    if failures:
        lines += ["", "<details><summary>Failing cases ({})</summary>".format(len(failures)), ""]
        lines += [f"- `{r.case.id}` ({r.case.category}): {', '.join(r.failure_reasons)}" for r in failures]
        lines += ["", "</details>"]
    return "\n".join(lines)


def write_report(report: RunReport, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")


def load_report(path: str | Path) -> RunReport:
    return RunReport.model_validate_json(Path(path).read_text(encoding="utf-8"))


def archive_report(report: RunReport, history_dir: str | Path) -> Path:
    """Save a uniquely named copy of the report for the threshold simulator's PR history."""
    stamp = report.created_at.replace(":", "").replace("-", "").replace("+0000", "Z")[:15]
    pr = f"pr{report.pr_number}_" if report.pr_number is not None else ""
    path = Path(history_dir) / f"{stamp}_{pr}{report.run_id}.json"
    write_report(report, path)
    return path


def github_pr_metadata(env: dict[str, str] | None = None) -> dict[str, object]:
    """PR number / commit / branch from GitHub Actions env vars (empty outside CI).

    On `pull_request` events GITHUB_REF is `refs/pull/<n>/merge` and GITHUB_HEAD_REF is the source branch.
    """
    env = dict(os.environ) if env is None else env
    m = re.fullmatch(r"refs/pull/(\d+)/(?:merge|head)", env.get("GITHUB_REF", ""))
    return {
        "pr_number": int(m.group(1)) if m else None,
        "commit_sha": env.get("PR_HEAD_SHA") or env.get("GITHUB_SHA") or None,
        "branch": env.get("GITHUB_HEAD_REF") or env.get("GITHUB_REF_NAME") or None,
    }


# --------------------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the golden benchmark and enforce the CI quality gate.")
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--summary-md", type=Path, help="Write the markdown summary to this file (appends).")
    p.add_argument("--limit", type=int, help="Only evaluate the first N cases (smoke runs).")
    p.add_argument("--category", choices=CATEGORIES, action="append")
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    p.add_argument("--gate-only", type=Path, metavar="REPORT", help="Re-evaluate the gate on a saved report.")
    p.add_argument("--history-dir", type=Path, default=DEFAULT_HISTORY_DIR,
                   help="Also archive each run here for the dashboard's threshold simulator.")
    p.add_argument("--no-history", action="store_true", help="Do not archive this run.")
    p.add_argument("--pr", type=int, help="PR number to record (defaults to GitHub Actions metadata).")
    p.add_argument("--commit", help="Commit SHA to record (defaults to GitHub Actions metadata).")
    p.add_argument("--branch", help="Branch to record (defaults to GitHub Actions metadata).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None, *, pipeline: Pipeline | None = None, judge: Judge | None = None) -> int:
    load_dotenv()
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252; the summary uses emoji
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    args = parse_args(argv)
    thresholds = Thresholds.from_env()

    if args.gate_only:
        try:
            report = load_report(args.gate_only)
        except (OSError, ValueError) as exc:
            print(f"error: cannot load report: {exc}", file=sys.stderr)
            return 2
        metrics = compute_metrics(report.results)
        report = report.model_copy(
            update={"thresholds": thresholds, "metrics": metrics, "gate": evaluate_gate(metrics, thresholds)}
        )
    else:
        try:
            cases = load_dataset(args.dataset)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.category:
            cases = [c for c in cases if c.category in args.category]
        if args.limit:
            cases = cases[: args.limit]

        if pipeline is None:
            from .pipeline import RAGPipeline

            pipeline = RAGPipeline()
        if judge is None:
            from .judge import RubricJudge

            judge = RubricJudge()

        def progress(r: CaseResult) -> None:
            print(f"[{'ok  ' if r.passed else 'FAIL'}] {r.case.id:<8} {', '.join(r.failure_reasons)}", file=sys.stderr)

        results = asyncio.run(run_batch(cases, pipeline, judge, concurrency=args.concurrency, on_result=progress))
        report = build_report(
            results,
            thresholds,
            dataset=str(args.dataset),
            pipeline_model=getattr(getattr(pipeline, "client", None), "model", None),
            judge_model=getattr(getattr(judge, "client", None), "model", None),
            **{
                k: (cli if cli is not None else auto)
                for (k, auto), cli in zip(github_pr_metadata().items(), (args.pr, args.commit, args.branch))
            },
        )
        write_report(report, args.output)
        print(f"report written to {args.output}", file=sys.stderr)
        if not args.no_history:
            print(f"archived to {archive_report(report, args.history_dir)}", file=sys.stderr)

    summary = format_summary(report)
    print(summary)
    if args.summary_md:
        args.summary_md.parent.mkdir(parents=True, exist_ok=True)
        with open(args.summary_md, "a", encoding="utf-8") as f:
            f.write(summary + "\n")
    print(json.dumps({"gate_passed": report.gate.passed, "violations": report.gate.violations}), file=sys.stderr)
    return 0 if report.gate.passed else 1


def run(argv: list[str] | None = None, *, pipeline: Pipeline | None = None, judge: Judge | None = None) -> int:
    """CI entry point: returns 0 when the gate passes, otherwise raises SystemExit with the non-zero code.

    Raising (rather than returning 1) guarantees a breach can't be silently ignored by a caller that
    forgets to check the return value; `main()` is the non-raising variant.
    """
    code = main(argv, pipeline=pipeline, judge=judge)
    if code != 0:
        raise SystemExit(code)
    return 0


if __name__ == "__main__":
    sys.exit(run())
