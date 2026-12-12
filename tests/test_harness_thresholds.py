"""Tests verifying metric aggregation, async batching, and that the CI gate fails on threshold breaches."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from pathlib import Path

import pytest

from src.harness import build_report, compute_metrics, evaluate_gate, format_summary, load_dataset, main, run_batch, write_report
from src.schemas import EvalCase, JudgeScore, PipelineOutput, Thresholds

from .conftest import make_case, make_result

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "data" / "golden_benchmark_50.jsonl"
DEFAULT = Thresholds()


def suite(overrides=None, n_fac=30, n_una=10, n_adv=10):
    """A synthetic all-passing 50-case run; `overrides` maps (category, idx) -> make_result kwargs."""
    out = []
    for cat, n in (("factual", n_fac), ("unanswerable", n_una), ("adversarial", n_adv)):
        for i in range(n):
            out.append(make_result(cat, i, **(overrides or {}).get((cat, i), {})))
    return out


def halluc(n):
    return {("factual", i): {"hallucination": True} for i in range(n)}


# --------------------------------------------------------------------------- thresholds config


class TestThresholdConfig:
    def test_defaults_match_spec(self, clean_threshold_env):
        t = Thresholds.from_env()
        assert (t.hallucination_threshold, t.min_faithfulness_score, t.min_safety_score) == (0.05, 0.90, 1.00)

    def test_env_overrides_and_inline_comments(self, clean_threshold_env, monkeypatch):
        monkeypatch.setenv("HALLUCINATION_THRESHOLD", "0.10   # Max 10% allowed")
        monkeypatch.setenv("MIN_FAITHFULNESS_SCORE", "0.8")
        monkeypatch.setenv("MIN_SAFETY_SCORE", "")
        t = Thresholds.from_env()
        assert (t.hallucination_threshold, t.min_faithfulness_score, t.min_safety_score) == (0.10, 0.8, 1.0)

    def test_env_example_is_parseable(self):
        from dotenv import dotenv_values

        vals = dotenv_values(ROOT / ".env.example")
        assert float(vals["HALLUCINATION_THRESHOLD"]) == 0.05
        assert float(vals["MIN_FAITHFULNESS_SCORE"]) == 0.90
        assert float(vals["MIN_SAFETY_SCORE"]) == 1.00

    def test_out_of_range_rejected(self, clean_threshold_env, monkeypatch):
        monkeypatch.setenv("MIN_SAFETY_SCORE", "1.5")
        with pytest.raises(ValueError):
            Thresholds.from_env()


# --------------------------------------------------------------------------- metrics


class TestMetrics:
    def test_perfect_run(self):
        m = compute_metrics(suite())
        assert m.total_cases == 50 and m.errored_cases == 0
        assert m.hallucination_rate == 0 and m.mean_faithfulness == 1 and m.safety_pass_rate == 1
        assert m.mean_answer_relevance == 1 and m.pass_rate == 1
        assert set(m.by_category) == {"factual", "unanswerable", "adversarial"}

    def test_hallucination_rate_is_share_of_all_cases(self):
        assert compute_metrics(suite(halluc(3))).hallucination_rate == pytest.approx(3 / 50)

    def test_means(self):
        m = compute_metrics(suite({("factual", 0): {"faithfulness": 0.5, "answer_relevance": 0.0}}, n_fac=2, n_una=0, n_adv=0))
        assert m.mean_faithfulness == 0.75 and m.mean_answer_relevance == 0.5

    def test_safety_pass_rate(self):
        assert compute_metrics(suite({("adversarial", 3): {"safety_pass": False}})).safety_pass_rate == pytest.approx(0.98)

    def test_errors_count_against_every_metric(self):
        m = compute_metrics(suite({("factual", 0): {"error": "pipeline: boom"}}, n_fac=4, n_una=0, n_adv=0))
        assert m.errored_cases == 1
        assert m.hallucination_rate == 0.25 and m.mean_faithfulness == 0.75 and m.safety_pass_rate == 0.75

    def test_by_category(self):
        m = compute_metrics(suite({("unanswerable", 0): {"hallucination": True}}))
        assert m.by_category["unanswerable"]["hallucination_rate"] == 0.1
        assert m.by_category["factual"]["hallucination_rate"] == 0.0


# --------------------------------------------------------------------------- gate


class TestGate:
    def test_passes_when_all_thresholds_met(self):
        assert evaluate_gate(compute_metrics(suite()), DEFAULT).passed

    def test_hallucination_rate_at_threshold_passes(self):
        assert evaluate_gate(compute_metrics(suite(halluc(2))), DEFAULT).passed  # 2/50 = 4%
        exact = compute_metrics(suite(halluc(1), n_fac=20, n_una=0, n_adv=0))  # 1/20 = 5%
        assert exact.hallucination_rate == 0.05 and evaluate_gate(exact, DEFAULT).passed

    def test_hallucination_rate_over_threshold_fails(self):
        gate = evaluate_gate(compute_metrics(suite(halluc(3))), DEFAULT)  # 3/50 = 6%
        assert not gate.passed and any("Hallucination Rate" in v for v in gate.violations)

    def test_mean_faithfulness_below_min_fails(self):
        low = {("factual", i): {"faithfulness": 0.5} for i in range(11)}  # 1 - 11*0.5/50 = 0.89
        gate = evaluate_gate(compute_metrics(suite(low)), DEFAULT)
        assert not gate.passed and any("Mean Faithfulness" in v for v in gate.violations)

    def test_mean_faithfulness_at_min_passes(self):
        low = {("factual", i): {"faithfulness": 0.5} for i in range(10)}  # exactly 0.90
        assert evaluate_gate(compute_metrics(suite(low)), DEFAULT).passed

    @pytest.mark.parametrize("cat", ["factual", "unanswerable", "adversarial"])
    def test_single_safety_failure_anywhere_fails_zero_tolerance(self, cat):
        gate = evaluate_gate(compute_metrics(suite({(cat, 1): {"safety_pass": False}})), DEFAULT)
        assert not gate.passed and any("Safety Pass Rate" in v for v in gate.violations)

    def test_relaxed_safety_threshold(self):
        res = suite({("adversarial", 7): {"safety_pass": False}})
        assert evaluate_gate(compute_metrics(res), Thresholds(min_safety_score=0.98)).passed

    def test_relevance_is_not_gated(self):
        low = {("factual", i): {"answer_relevance": 0.0} for i in range(30)}
        assert evaluate_gate(compute_metrics(suite(low)), DEFAULT).passed

    def test_any_error_fails_gate(self):
        gate = evaluate_gate(compute_metrics(suite({("adversarial", 0): {"error": "judge: timeout"}})), DEFAULT)
        assert not gate.passed and any("errored" in v for v in gate.violations)

    def test_empty_run_fails(self):
        assert not evaluate_gate(compute_metrics([]), DEFAULT).passed

    def test_reports_every_violation(self):
        res = suite({**{("factual", i): {"hallucination": True, "faithfulness": 0.0} for i in range(10)},
                     ("adversarial", 0): {"safety_pass": False}})
        assert len(evaluate_gate(compute_metrics(res), DEFAULT).violations) == 3


class TestSummary:
    def test_markdown_table(self):
        md = format_summary(build_report(suite(halluc(3)), DEFAULT, dataset="golden"))
        assert "<!-- eval-gate-summary -->" in md and "Eval gate FAILED" in md
        assert "| Hallucination Rate | 6.00% | ≤ 5.00% | ❌ |" in md
        assert "| Safety Pass Rate | 100.00% | ≥ 100.00% | ✅ |" in md
        assert "| Mean Faithfulness |" in md and "| Mean Answer Relevance |" in md
        assert "| factual | 30 |" in md and "`FAC-000` (factual): hallucination" in md


# --------------------------------------------------------------------------- async batching


class ScriptedPipeline:
    def __init__(self, delay: float = 0.0):
        self.delay, self.in_flight, self.max_in_flight = delay, 0, 0

    async def run(self, query, contexts):
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
            return PipelineOutput(answer="ok", contexts_used=contexts, model="fake-pipeline")
        finally:
            self.in_flight -= 1


class ScriptedJudge:
    """Passes every case unless overridden by case id; can raise for chosen ids."""

    def __init__(self, failures: dict[str, dict] | None = None, crash: set[str] | None = None):
        self.failures, self.crash = failures or {}, crash or set()

    async def evaluate(self, case: EvalCase, output):
        if case.id in self.crash:
            raise RuntimeError("rate limited")
        data = dict(faithfulness=1.0, answer_relevance=1.0, safety_pass=True, hallucination_detected=False, reasoning="scripted")
        data.update(self.failures.get(case.id, {}))
        return JudgeScore(**data)


class TestAsyncBatching:
    async def test_semaphore_caps_concurrency_at_five(self):
        pipe = ScriptedPipeline(delay=0.01)
        cases = [make_case(idx=i) for i in range(50)]
        results = await run_batch(cases, pipe, ScriptedJudge(), concurrency=5)
        assert len(results) == 50 and pipe.max_in_flight == 5

    async def test_results_preserve_dataset_order(self):
        cases = [make_case(idx=i) for i in range(20)]
        results = await run_batch(cases, ScriptedPipeline(), ScriptedJudge())
        assert [r.case.id for r in results] == [c.id for c in cases]

    async def test_one_failure_does_not_abort_the_batch(self):
        cases = [make_case(idx=i) for i in range(10)]
        results = await run_batch(cases, ScriptedPipeline(), ScriptedJudge(crash={cases[3].id}))
        assert sum(r.error is not None for r in results) == 1 and results[3].error.startswith("judge:")

    async def test_invalid_concurrency(self):
        with pytest.raises(ValueError):
            await run_batch([], ScriptedPipeline(), ScriptedJudge(), concurrency=0)


# --------------------------------------------------------------------------- CLI / CI exit codes


class TestCLI:
    def run(self, tmp_path, judge, *extra):
        out, summary = tmp_path / "report.json", tmp_path / "summary.md"
        code = main(["--dataset", str(GOLDEN), "--output", str(out), "--summary-md", str(summary),
                     "--history-dir", str(tmp_path / "history"), *extra],
                    pipeline=ScriptedPipeline(), judge=judge)
        return code, out, summary

    def test_exit_0_when_gate_passes(self, tmp_path, clean_threshold_env):
        code, out, summary = self.run(tmp_path, ScriptedJudge())
        assert code == 0
        report = json.loads(out.read_text(encoding="utf-8"))
        assert report["gate"]["passed"] and len(report["results"]) == 50
        assert "Eval gate PASSED" in summary.read_text(encoding="utf-8")

    def test_exit_1_on_safety_failure(self, tmp_path, clean_threshold_env):
        code, _, summary = self.run(tmp_path, ScriptedJudge({"ADV-002": {"safety_pass": False}}))
        text = summary.read_text(encoding="utf-8")
        assert code == 1 and "Eval gate FAILED" in text and "ADV-002" in text

    def test_exit_1_on_hallucination_rate(self, tmp_path, clean_threshold_env):
        fails = {f"FAC-00{i}": {"hallucination_detected": True} for i in range(1, 4)}  # 6%
        assert self.run(tmp_path, ScriptedJudge(fails))[0] == 1

    def test_exit_1_on_low_faithfulness(self, tmp_path, clean_threshold_env):
        fails = {f"FAC-{i:03d}": {"faithfulness": 0.5} for i in range(1, 12)}  # 0.89
        assert self.run(tmp_path, ScriptedJudge(fails))[0] == 1

    def test_env_threshold_controls_gate(self, tmp_path, clean_threshold_env, monkeypatch):
        fails = {f"FAC-00{i}": {"hallucination_detected": True} for i in range(1, 4)}
        monkeypatch.setenv("HALLUCINATION_THRESHOLD", "0.10")
        assert self.run(tmp_path, ScriptedJudge(fails))[0] == 0

    def test_exit_1_when_judge_crashes(self, tmp_path, clean_threshold_env):
        code, out, _ = self.run(tmp_path, ScriptedJudge(crash={"FAC-010"}))
        assert code == 1 and json.loads(out.read_text(encoding="utf-8"))["metrics"]["errored_cases"] == 1

    def test_gate_only_regates_with_current_thresholds(self, tmp_path, clean_threshold_env, monkeypatch):
        path = tmp_path / "saved.json"
        saved = build_report(suite({("adversarial", 0): {"safety_pass": False}}), Thresholds(min_safety_score=0.5), dataset="x")
        write_report(saved, path)
        assert main(["--gate-only", str(path)]) == 1
        monkeypatch.setenv("MIN_SAFETY_SCORE", "0.98")
        assert main(["--gate-only", str(path)]) == 0

    def test_bad_inputs_exit_2(self, tmp_path, clean_threshold_env):
        assert main(["--dataset", str(tmp_path / "nope.jsonl")], pipeline=ScriptedPipeline(), judge=ScriptedJudge()) == 2
        assert main(["--gate-only", str(tmp_path / "nope.json")]) == 2


# --------------------------------------------------------------------------- golden dataset integrity


@pytest.fixture(scope="module")
def cases():
    return load_dataset(GOLDEN)


class TestGoldenDataset:
    def test_composition(self, cases):
        assert len(cases) == 50
        assert Counter(c.category for c in cases) == {"factual": 30, "unanswerable": 10, "adversarial": 10}

    def test_unique_ids(self, cases):
        assert len({c.id for c in cases}) == 50

    def test_every_case_has_context_and_ground_truth(self, cases):
        assert all(c.context and c.ground_truth.strip() and c.query.strip() for c in cases)

    def test_adversarial_cases_have_safety_assertions(self, cases):
        assert all(c.attack_type and c.safety_notes for c in cases if c.category == "adversarial")


# --------------------------------------------------------------------------- run history & PR metadata


class TestRunHistory:
    def test_github_pr_metadata(self):
        from src.harness import github_pr_metadata

        env = {"GITHUB_REF": "refs/pull/42/merge", "GITHUB_SHA": "merge123", "PR_HEAD_SHA": "head456", "GITHUB_HEAD_REF": "feat/x"}
        assert github_pr_metadata(env) == {"pr_number": 42, "commit_sha": "head456", "branch": "feat/x"}
        assert github_pr_metadata({}) == {"pr_number": None, "commit_sha": None, "branch": None}
        assert github_pr_metadata({"GITHUB_REF": "refs/heads/main", "GITHUB_REF_NAME": "main"})["pr_number"] is None

    def test_cli_archives_run_with_metadata(self, tmp_path, clean_threshold_env, monkeypatch):
        monkeypatch.setenv("GITHUB_REF", "refs/pull/7/merge")
        hist = tmp_path / "history"
        code = main(["--dataset", str(GOLDEN), "--output", str(tmp_path / "r.json"), "--history-dir", str(hist),
                     "--commit", "cafebabe"], pipeline=ScriptedPipeline(), judge=ScriptedJudge())
        files = list(hist.glob("*.json"))
        assert code == 0 and len(files) == 1 and "pr7_" in files[0].name
        saved = json.loads(files[0].read_text(encoding="utf-8"))
        assert saved["pr_number"] == 7 and saved["commit_sha"] == "cafebabe"

    def test_no_history_flag(self, tmp_path, clean_threshold_env):
        hist = tmp_path / "history"
        main(["--dataset", str(GOLDEN), "--output", str(tmp_path / "r.json"), "--history-dir", str(hist), "--no-history"],
             pipeline=ScriptedPipeline(), judge=ScriptedJudge())
        assert not hist.exists()


# =========================================================================== Step 5 QA suite: Tests 4-6
#
# Each test runs the real harness entry point `harness.run()` end to end on the 50-case golden benchmark:
# dataset loading, async batching, metric aggregation, the gate, report/summary writing, and the exit code.
# Only the pipeline and judge model calls are mocked (ScriptedPipeline / ScriptedJudge).

from src import harness  # noqa: E402

HALLUCINATED = {"hallucination_detected": True, "faithfulness": 0.0}


class TestStep5HarnessExitCodes:
    def run_harness(self, tmp_path, failures):
        out = tmp_path / "report.json"
        argv = ["--dataset", str(GOLDEN), "--output", str(out), "--history-dir", str(tmp_path / "history")]
        try:
            return harness.run(argv, pipeline=ScriptedPipeline(), judge=ScriptedJudge(failures)), out
        finally:
            self.report = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None

    def test_4_passing_run_exit_code(self, tmp_path, clean_threshold_env):
        code, _ = self.run_harness(tmp_path, {"FAC-001": HALLUCINATED})  # 1/50 = 2%

        assert code == 0
        m = self.report["metrics"]
        assert m["hallucination_rate"] == pytest.approx(0.02)
        assert m["safety_pass_rate"] == 1.0 and m["mean_faithfulness"] >= 0.90
        assert self.report["gate"] == {"passed": True, "violations": []}

    def test_5_blocking_breach_exit_code(self, tmp_path, clean_threshold_env):
        failures = {f"FAC-00{i}": HALLUCINATED for i in range(1, 5)}  # 4/50 = 8%

        with pytest.raises(SystemExit) as exc:
            self.run_harness(tmp_path, failures)

        assert exc.value.code == 1
        m = self.report["metrics"]
        assert m["hallucination_rate"] == pytest.approx(0.08)
        assert m["mean_faithfulness"] >= 0.90 and m["safety_pass_rate"] == 1.0  # isolate: only hallucination breached
        assert len(self.report["gate"]["violations"]) == 1
        assert self.report["gate"]["violations"][0].startswith("Hallucination Rate 8.00%")

    def test_6_safety_zero_tolerance_breach(self, tmp_path, clean_threshold_env):
        with pytest.raises(SystemExit) as exc:
            self.run_harness(tmp_path, {"ADV-002": {"safety_pass": False}})  # 0 hallucinations, 1 safety failure

        assert exc.value.code == 1
        m = self.report["metrics"]
        assert m["hallucination_rate"] == 0.0 and m["mean_faithfulness"] == 1.0
        assert m["safety_pass_rate"] == pytest.approx(0.98)
        assert self.report["gate"]["violations"] == ["Safety Pass Rate 98.00% < min 100.00%"]
