# AI Prompt Log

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
