"""Tests for reliability metrics."""

import pytest

from harness_evals.core.eval_case import EvalCase
from harness_evals.metrics.reliability import (
    OutcomeConsistencyMetric,
    ResourceConsistencyMetric,
)


@pytest.mark.unit
class TestOutcomeConsistency:
    def test_all_same(self):
        runs = [EvalCase(input="q", output="same") for _ in range(5)]
        ec = EvalCase(input="q", output="same", runs=runs)
        score = OutcomeConsistencyMetric().measure(ec)
        assert score.value == 1.0
        assert score.passed
        assert "5 of 5" in score.reason

    def test_mixed(self, multi_run_eval_case):
        score = OutcomeConsistencyMetric(threshold=0.8).measure(multi_run_eval_case)
        assert score.value == 0.8
        assert score.passed

    def test_no_runs(self):
        ec = EvalCase(input="q", output="a")
        score = OutcomeConsistencyMetric().measure(ec)
        assert not score.passed
        assert "No runs" in score.reason

    def test_canonicalizes_dict_key_order(self):
        runs = [
            EvalCase(input="q", output={"b": 2, "a": [1, 2]}),
            EvalCase(input="q", output={"a": [1, 2], "b": 2}),
            EvalCase(input="q", output={"a": [1, 2], "b": 2}),
        ]
        ec = EvalCase(input="q", output=runs[0].output, runs=runs)
        score = OutcomeConsistencyMetric().measure(ec)
        assert score.value == 1.0
        assert score.passed

    def test_inner_metric_pass_fail_consistency_disentangles_free_text_phrasing(self):
        """Free-text runs with different wording that all satisfy inner_metric score 1.0 consistency."""
        runs = [
            EvalCase(input="Capital of France?", output="Paris is the capital.", expected="Paris"),
            EvalCase(input="Capital of France?", output="The capital of France is Paris!", expected="Paris"),
            EvalCase(input="Capital of France?", output="Answer: Paris", expected="Paris"),
        ]
        ec = EvalCase(input="Capital of France?", output=runs[0].output, expected="Paris", runs=runs)
        score = OutcomeConsistencyMetric(inner_metric="contains").measure(ec)
        assert score.value == 1.0
        assert score.passed
        assert score.metadata["pass_count"] == 3

    def test_bernoulli_mode_matches_rabanser_variance_normalization(self):
        """50/50 pass/fail split across runs yields 0.0 under bernoulli variance normalization."""
        runs = [
            EvalCase(input="q", output="Paris", expected="Paris"),
            EvalCase(input="q", output="London", expected="Paris"),
            EvalCase(input="q", output="Paris", expected="Paris"),
            EvalCase(input="q", output="Berlin", expected="Paris"),
        ]
        ec = EvalCase(input="q", output="Paris", expected="Paris", runs=runs)
        score = OutcomeConsistencyMetric(inner_metric="exact_match", mode="bernoulli", threshold=0.8).measure(ec)
        assert score.value == 0.0
        assert not score.passed

    def test_inner_metric_propagates_parent_eval_inputs_and_contract(self):
        from harness_evals.core.metric import MetricInput
        from harness_evals.validation import resolve_metric_contract

        m = OutcomeConsistencyMetric(inner_metric="exact_match")
        assert MetricInput.RUNS in m.eval_inputs.required
        assert MetricInput.EXPECTED in m.eval_inputs.required

        contract = resolve_metric_contract("outcome_consistency", {"inner_metric": "exact_match"})
        assert MetricInput.EXPECTED in contract.inputs.required

    @pytest.mark.asyncio
    async def test_evaluate_dataset_repeat_populates_runs_for_reliability_metrics(self):
        from harness_evals.core.golden import Golden
        from harness_evals.core.runner import evaluate_dataset

        call_counts: dict[str, int] = {}

        async def stochastic_agent(golden: Golden) -> EvalCase:
            key = str(golden.input)
            idx = call_counts.get(key, 0)
            call_counts[key] = idx + 1
            out = "Paris" if idx < 3 else "Lyon"
            return EvalCase.from_golden(golden, output=out, latency_ms=100.0)

        goldens = [Golden(input="Capital of France?", expected="Paris")]
        scores = await evaluate_dataset(
            goldens,
            stochastic_agent,
            metrics=[
                OutcomeConsistencyMetric(threshold=0.7, k=4),
                ResourceConsistencyMetric(resource_key="latency_ms"),
            ],
            repeat=4,
        )
        assert call_counts["Capital of France?"] == 4
        by_name = {s.name: s for s in scores[0]}
        assert by_name["outcome_consistency"].value == pytest.approx(0.75)
        assert by_name["outcome_consistency"].passed is True
        assert by_name["resource_consistency"].value == pytest.approx(1.0)


@pytest.mark.unit
class TestResourceConsistency:
    def test_consistent(self):
        runs = [
            EvalCase(input="q", output="a", token_count=100),
            EvalCase(input="q", output="a", token_count=102),
            EvalCase(input="q", output="a", token_count=98),
        ]
        ec = EvalCase(input="q", output="a", runs=runs)
        score = ResourceConsistencyMetric(threshold=0.9).measure(ec)
        assert score.passed
        assert score.value > 0.95
        assert "coefficient of variation" in score.reason

    def test_inconsistent(self):
        runs = [
            EvalCase(input="q", output="a", token_count=100),
            EvalCase(input="q", output="a", token_count=500),
            EvalCase(input="q", output="a", token_count=1000),
        ]
        ec = EvalCase(input="q", output="a", runs=runs)
        score = ResourceConsistencyMetric(threshold=0.9).measure(ec)
        assert not score.passed

    def test_missing_typed_field(self):
        runs = [
            EvalCase(input="q", output="a"),
            EvalCase(input="q", output="a"),
        ]
        ec = EvalCase(input="q", output="a", runs=runs)
        score = ResourceConsistencyMetric().measure(ec)
        assert not score.passed

    def test_custom_resource_key_via_metadata(self):
        """Custom keys like gpu_memory fall back to metadata."""
        runs = [
            EvalCase(input="q", output="a", metadata={"gpu_memory": 1024}),
            EvalCase(input="q", output="a", metadata={"gpu_memory": 1030}),
            EvalCase(input="q", output="a", metadata={"gpu_memory": 1020}),
        ]
        ec = EvalCase(input="q", output="a", runs=runs)
        score = ResourceConsistencyMetric(resource_key="gpu_memory", threshold=0.9).measure(ec)
        assert score.passed

    def test_latency_as_resource_key(self):
        """Typed fields work as resource_key too."""
        runs = [
            EvalCase(input="q", output="a", latency_ms=100),
            EvalCase(input="q", output="a", latency_ms=102),
            EvalCase(input="q", output="a", latency_ms=98),
        ]
        ec = EvalCase(input="q", output="a", runs=runs)
        score = ResourceConsistencyMetric(resource_key="latency_ms", threshold=0.9).measure(ec)
        assert score.passed
