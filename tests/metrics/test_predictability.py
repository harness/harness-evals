"""Tests for predictability metrics (Calibration, Discrimination)."""

import pytest

from harness_evals import EvalCase
from harness_evals.metrics.reliability.calibration import CalibrationMetric
from harness_evals.metrics.reliability.discrimination import DiscriminationMetric


@pytest.mark.unit
class TestCalibrationMetric:
    def test_single_case_returns_zero(self):
        metric = CalibrationMetric()
        ec = EvalCase(input="q", output="a", confidence=0.9)
        score = metric.measure(ec)
        assert score.value == 0.0
        assert "measure_dataset" in score.reason

    def test_perfect_calibration(self):
        """When confidence exactly matches accuracy in each bin."""
        metric = CalibrationMetric(n_bins=2, threshold=0.5)
        # Low confidence bin (0.0-0.5): all fail -> conf~0.3, acc=0.0
        # High confidence bin (0.5-1.0): all pass -> conf~0.9, acc=1.0
        cases = [
            EvalCase(input="q", output="a", confidence=0.0),
            EvalCase(input="q", output="a", confidence=0.0),
            EvalCase(input="q", output="a", confidence=1.0),
            EvalCase(input="q", output="a", confidence=1.0),
        ]
        outcomes = [False, False, True, True]
        score = metric.measure_dataset(cases, outcomes)
        # ECE should be 0.0 for perfect calibration
        assert score.value == 1.0

    def test_poor_calibration(self):
        """High confidence but all failures -> high ECE."""
        metric = CalibrationMetric(n_bins=5, threshold=0.5)
        cases = [EvalCase(input="q", output="a", confidence=0.95) for _ in range(10)]
        outcomes = [False] * 10
        score = metric.measure_dataset(cases, outcomes)
        # ECE should be ~0.95, so value ~0.05
        assert score.value < 0.2

    def test_mismatched_lengths(self):
        metric = CalibrationMetric()
        cases = [EvalCase(input="q", output="a", confidence=0.5)]
        outcomes = [True, False]
        score = metric.measure_dataset(cases, outcomes)
        assert score.value == 0.0

    def test_insufficient_confidence(self):
        metric = CalibrationMetric()
        cases = [EvalCase(input="q", output="a")]  # no confidence
        outcomes = [True]
        score = metric.measure_dataset(cases, outcomes)
        assert score.value == 0.0
        assert "at least 2" in score.reason

    def test_metadata_contains_ece(self):
        metric = CalibrationMetric(n_bins=5)
        cases = [
            EvalCase(input="q", output="a", confidence=0.8),
            EvalCase(input="q", output="a", confidence=0.2),
        ]
        outcomes = [True, False]
        score = metric.measure_dataset(cases, outcomes)
        assert "ece" in score.metadata


@pytest.mark.unit
class TestDiscriminationMetric:
    def test_single_case_returns_zero(self):
        metric = DiscriminationMetric()
        ec = EvalCase(input="q", output="a", confidence=0.9)
        score = metric.measure(ec)
        assert score.value == 0.0

    def test_perfect_discrimination(self):
        """All successes have higher confidence than all failures."""
        metric = DiscriminationMetric(threshold=0.5)
        cases = [
            EvalCase(input="q", output="a", confidence=0.9),
            EvalCase(input="q", output="a", confidence=0.8),
            EvalCase(input="q", output="a", confidence=0.3),
            EvalCase(input="q", output="a", confidence=0.1),
        ]
        outcomes = [True, True, False, False]
        score = metric.measure_dataset(cases, outcomes)
        assert score.value == 1.0

    def test_no_discrimination(self):
        """Confidence is random relative to outcome -> AUC ~0.5."""
        metric = DiscriminationMetric(threshold=0.9)
        cases = [
            EvalCase(input="q", output="a", confidence=0.9),
            EvalCase(input="q", output="a", confidence=0.1),
            EvalCase(input="q", output="a", confidence=0.8),
            EvalCase(input="q", output="a", confidence=0.2),
        ]
        # Alternate: high conf fail, low conf pass
        outcomes = [False, True, False, True]
        score = metric.measure_dataset(cases, outcomes)
        # AUC should be close to 0.0 (inverted)
        assert score.value < 0.5

    def test_tied_confidences_are_order_independent(self):
        """All-equal confidence has zero discriminative power -> AUC 0.5 regardless of order."""
        metric = DiscriminationMetric()
        for outcomes in ([True, False, True, False], [False, False, True, True]):
            cases = [EvalCase(input="q", output="a", confidence=0.5) for _ in outcomes]
            score = metric.measure_dataset(cases, outcomes)
            assert score.value == pytest.approx(0.5), outcomes

    def test_all_same_outcome(self):
        metric = DiscriminationMetric()
        cases = [
            EvalCase(input="q", output="a", confidence=0.9),
            EvalCase(input="q", output="a", confidence=0.5),
        ]
        outcomes = [True, True]
        score = metric.measure_dataset(cases, outcomes)
        assert score.value == 0.0
        assert "both successes and failures" in score.reason

    def test_mismatched_lengths(self):
        metric = DiscriminationMetric()
        cases = [EvalCase(input="q", output="a", confidence=0.5)]
        outcomes = [True, False]
        score = metric.measure_dataset(cases, outcomes)
        assert score.value == 0.0

    def test_metadata_contains_counts(self):
        metric = DiscriminationMetric()
        cases = [
            EvalCase(input="q", output="a", confidence=0.9),
            EvalCase(input="q", output="a", confidence=0.1),
        ]
        outcomes = [True, False]
        score = metric.measure_dataset(cases, outcomes)
        assert score.metadata["n_positive"] == 1
        assert score.metadata["n_negative"] == 1

    @pytest.mark.asyncio
    async def test_evaluate_dataset_dispatches_dataset_level_metrics_once(self):
        from harness_evals import summarize
        from harness_evals.core.golden import Golden
        from harness_evals.core.runner import evaluate_dataset
        from harness_evals.metrics.deterministic.exact_match import ExactMatchMetric

        goldens = [
            Golden(input="correct-1", expected="ok"),
            Golden(input="correct-2", expected="ok"),
            Golden(input="wrong-1", expected="ok"),
            Golden(input="wrong-2", expected="ok"),
        ]

        async def confident_when_right_agent(golden: Golden) -> EvalCase:
            is_right = str(golden.input).startswith("correct")
            return EvalCase.from_golden(
                golden,
                output="ok" if is_right else "bad",
                confidence=1.0 if is_right else 0.0,
            )

        all_scores = await evaluate_dataset(
            goldens,
            confident_when_right_agent,
            metrics=[
                ExactMatchMetric(),
                CalibrationMetric(n_bins=2, threshold=0.8),
                DiscriminationMetric(threshold=0.8),
            ],
        )
        summary = summarize(all_scores)
        assert summary.by_metric["exact_match"].count == 4
        assert summary.by_metric["exact_match"].pass_rate == 0.5
        assert summary.by_metric["calibration"].count == 1
        assert summary.by_metric["calibration"].mean == pytest.approx(1.0)
        assert summary.by_metric["discrimination"].count == 1
        assert summary.by_metric["discrimination"].mean == pytest.approx(1.0)
