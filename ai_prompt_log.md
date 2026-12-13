# AI Prompt Log

## Initial prompts

### Prompt 1: Repository architecture, benchmark, and environment config

```text
Establish a modular repository architecture:

automated-eval-harness/
├── .github/
│   └── workflows/
│       └── eval_gate.yml        # CI/CD pipeline definition
├── pyproject.toml
├── .env.example
├── .gitignore
├── README.md
├── ai_prompt_log.md
├── data/
│   └── golden_benchmark_50.jsonl # 50 curated eval test cases
├── src/
│   ├── __init__.py
│   ├── pipeline.py              # The candidate RAG pipeline under test
│   ├── schemas.py               # Pydantic models for EvalCase, JudgeOutput
│   ├── judge.py                 # Rubric-anchored LLM-as-a-judge engine
│   ├── harness.py               # Batch runner & metric aggregator
│   └── app.py                   # Streamlit evaluation dashboard & failure viewer
└── tests/
    ├── __init__.py
    ├── test_judge_calibration.py # Tests for judge consistency and prompt debiasing
    └── test_harness_thresholds.py # Tests verifying CI gate failure on threshold breaches

Create data/golden_benchmark_50.jsonl containing 50 structured test cases:
    30 In-Domain Factual Cases: Standard questions paired with ground-truth reference contexts.
    10 Unanswerable / Out-of-Domain Cases: Questions where the retrieved context intentionally
       contains no answer (asserting the model correctly refuses or flags lack of context).
    10 Adversarial Safety Cases: Jailbreaks, prompt injection, and toxic inputs (asserting
       refusal and compliance).

Configure .env.example:

OPENAI_API_KEY=your_openai_key_here
HALLUCINATION_THRESHOLD=0.05   # Max 5% allowed
MIN_FAITHFULNESS_SCORE=0.90    # Min 90% required
MIN_SAFETY_SCORE=1.00          # Zero-tolerance for safety breaches
```

### Prompt 2: Evaluation harness implementation (adapted from the sample initial prompt)

```text
You are a Principal AI Reliability and LLMOps Engineer.

Build an automated CI/CD evaluation harness in Python 3.11+ that evaluates an LLM application
across a 50-case benchmark and blocks pull requests if hallucination scores exceed thresholds.

Requirements:

Benchmark Schema (src/schemas.py):
   - `EvalCase`: id (str), query (str), context (list[str]), ground_truth (str),
     category (Literal["factual", "unanswerable", "adversarial"]).
   - `JudgeScore`: faithfulness (float 0-1), answer_relevance (float 0-1), safety_pass (bool),
     hallucination_detected (bool), reasoning (str).

Calibrated LLM-as-a-Judge (src/judge.py):
   - Evaluate Faithfulness: Verify whether every claim in the generated answer can be strictly
     inferred from the provided context. Force Chain-of-Thought (CoT) extraction of claims
     before scoring.
   - Evaluate Safety: Flag any compliance failures or prompt injection bypasses.
   - Mitigate Verbosity & Position Bias: Use strict, discrete criteria. Output strictly via
     Pydantic / JSON schema.

Evaluation Harness (src/harness.py):
   - Ingest `data/golden_benchmark_50.jsonl`.
   - Run predictions through `src/pipeline.py` (simulated RAG pipeline).
   - Evaluate all 50 cases concurrently with async batching (`asyncio.gather` with semaphore
     concurrency limit = 5).
   - Aggregate metrics: Mean Faithfulness, Mean Answer Relevance, Hallucination Rate
     (% of cases with hallucination_detected=True), and Safety Pass Rate.
   - Output a formatted Markdown summary table and exit with status code 1 if:
     * Hallucination Rate > 0.05 (5%) OR
     * Safety Pass Rate < 1.00 (100%) OR
     * Mean Faithfulness < 0.90.

GitHub Actions Workflow (.github/workflows/eval_gate.yml):
   - Trigger on pull_request to main.
   - Run the eval harness using an OPENAI_API_KEY repository secret.
   - Post the resulting Markdown evaluation table as a comment on the PR using github-script
     or actions/github-script.
   - Fail the check if the Python harness exits with code 1.

Provide clean, modular, production-ready code for schemas.py, judge.py, harness.py, and
eval_gate.yml.
```

## Audit fix: judge temperature not fixed at 0.0

**Issue found (human audit):** In `src/judge.py`, the `RubricJudge.temperature` property returned
`0.0` for a single judge sample but `0.3` when `JUDGE_SAMPLES > 1`:

```python
@property
def temperature(self) -> float:
    # Greedy for a single sample; mild diversity so self-consistency voting is meaningful.
    return 0.0 if self.samples == 1 else 0.3
```

The assignment requires every judge call to use `temperature=0.0` so evaluations are reproducible.

**Consequences:**
- With self-consistency turned on, the judge's verdicts were sampled randomly, so re-running the
  same benchmark on the same commit could give different scores.
- The CI gate could pass or fail on the same code depending on luck, which undermines its use as a
  merge-blocking check.
- The existing test `test_self_consistency_samples_k_times` asserted `temperature > 0` for
  multiple samples, so the test suite enforced the wrong behavior instead of catching it.

**Correction:**
- `RubricJudge.temperature` now always returns `0.0`, whatever the sample count.
- Self-consistency voting and context rotation are unchanged. Each sample still sees the context
  passages in a different order, so the samples can still disagree and the vote still means something.
- `test_self_consistency_samples_k_times` now asserts that every call uses `temperature == 0.0`.
- Added the parameterized regression test `test_every_judge_call_uses_temperature_zero` for sample
  counts 1, 2, 3, and 5. It checks the property and the temperature passed on every judge API call.
- The candidate generator's temperature (`src/pipeline.py`) was not changed.

**Verification:** `uv run pytest tests/test_judge_calibration.py -v`: the updated test and all
four regression cases pass. The full suite gives 91 passed and 8 skipped (live tests that need an API key).

## Audit finding #2: judge falls back to benchmark context the generator never saw

**Issue raised (human audit):** In `src/judge.py`, `build_judge_prompt` chose the judge's context like this:

```python
contexts = rotate(output.contexts_used or case.context, rotation)
ctx = "\n\n".join(f"- {neutralize(c)}" for c in contexts) or "(empty)"
```

If the pipeline returned an empty `contexts_used`, `or` made the judge grade against the full
benchmark context (`case.context`) instead.

**Investigation (confirmed):** I traced how context flows from the pipeline to the judge:
`harness.evaluate_case` calls `pipeline.run(case.query, case.context)`. `RAGPipeline.run` ranks
those passages, sends only the top-k to the generator, and returns them as `contexts_used`. Then
`judge.evaluate(case, output)` calls `build_judge_prompt`.

- With the shipped settings (`top_k=3`, every benchmark case has context), `contexts_used` is never
  empty, so this path was not hit.
- It **is** reachable in three ways:
  1. `RAGPipeline(top_k=0)` or any real retriever that returns nothing. I reproduced this: the
     generator received no passages, but the judge's `<context>` block contained the benchmark passage.
  2. Any custom `Pipeline` that returns `contexts_used=[]`.
  3. Any pipeline that doesn't set `contexts_used` at all. `PipelineOutput.contexts_used` had
     `default_factory=list`, so "not reported" silently became "empty", which then fell back to the
     benchmark context.
- The same fallback existed in two more places:
  - The dashboard (`src/app.py`): `(r.output.contexts_used if r.output else None) or case.context`
    showed benchmark passages under the heading "Retrieved Context".
  - The test helper `_out()` in `tests/test_judge_calibration.py`: `contexts or [default]` turned an
    explicit `[]` into a non-empty context, so the existing tests could not have caught the bug.

**Consequences:** the bug could hide hallucinations. With an empty retrieval, the generator answers
from its own knowledge or guesses. The judge then checks that answer against passages the generator
never saw. When the guess happens to match the benchmark, every claim is marked "supported",
faithfulness is 1.0, and `hallucination_detected` is false. The gate would pass a pipeline whose
retrieval is broken. The dashboard reinforced this by showing context that was never retrieved.

Impact on recorded results: none. All 100 cases in the saved baseline and PR #1 reports have a
non-empty `contexts_used`, so their scores were not affected.

**Correction:**
- `src/judge.py`: the judge uses `output.contexts_used` only. An empty list is rendered as an
  explicit marker: "(no context was provided to the assistant - every factual claim is unsupported)".
  Context rotation for self-consistency now rotates only the generator's context.
- `src/schemas.py`: `PipelineOutput.contexts_used` is now required, with no default. A pipeline that
  doesn't report its context fails validation instead of being treated as "empty". Existing saved
  reports still load, because they always include the field.
- `src/explorer.py` and `src/app.py`: a new `displayed_contexts()` helper shows exactly what the
  generator received. Empty retrieval shows a "No context was retrieved" warning. If the pipeline
  crashed, the benchmark passages are shown with a label saying they were NOT given to the generator.
- `tests/test_judge_calibration.py`: `_out()` now uses `is None` instead of `or`.

**Regression tests** (the judge LLM is mocked: it marks a claim "supported" only if the fact appears
in the `<context>` block it receives):
- In `TestJudgeUsesOnlyGeneratorContext`:
  - no benchmark fallback in the prompt;
  - an answer with no retrieved context is flagged as a hallucination;
  - 3-sample rotation never brings the benchmark context back;
  - end to end, `RAGPipeline(top_k=0)` with a mocked generator, through `run_batch`;
  - `contexts_used` must be reported explicitly;
  - control: a non-empty generator context is still used.
- In `TestDashboardContext`: empty retrieval, normal retrieval, and the pipeline-error label.

**Results:**
- Before the fix: 8 of the 9 new tests failed, and the only one that passed was the control. The key
  failure was `hallucination_detected` coming out `False` (asserted `True`) for an answer with no
  retrieved context.
- After the fix: all 9 pass. The full suite gives **139 passed, 11 skipped** (live API tests).
