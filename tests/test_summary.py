"""Tests for the summarize() aggregation utilities."""

import pytest

from harness_evals import Score, summarize
from harness_evals.summary import (
    DimensionSummary,
    MetricSummary,
    ScoreSummary,
    build_dimension_summary,
    dimension_of,
    summarize_judge_spend,
    summary_to_dict,
)


def _score(name, value, threshold, dimension=None):
    """Build a Score, stamping a dimension into metadata like the runner does."""
    s = Score(name=name, value=value, threshold=threshold)
    if dimension is not None:
        s.metadata = {"dimension": dimension}
    return s


@pytest.mark.unit
class TestSummarize:
    def test_basic_aggregation(self):
        all_scores = [
            [Score(name="exact_match", value=1.0, threshold=0.8)],
            [Score(name="exact_match", value=0.0, threshold=0.8)],
        ]
        result = summarize(all_scores)

        assert isinstance(result, ScoreSummary)
        assert result.total_cases == 2
        assert "exact_match" in result.by_metric

        ms = result.by_metric["exact_match"]
        assert isinstance(ms, MetricSummary)
        assert ms.mean == 0.5
        assert ms.pass_rate == 0.5
        assert ms.count == 2
        assert ms.min_value == 0.0
        assert ms.max_value == 1.0
        assert ms.passed_count == 1
        assert ms.failed_count == 1

    def test_multiple_metrics(self):
        all_scores = [
            [
                Score(name="exact_match", value=1.0, threshold=0.8),
                Score(name="latency", value=0.9, threshold=0.5),
            ],
            [
                Score(name="exact_match", value=0.5, threshold=0.8),
                Score(name="latency", value=0.7, threshold=0.5),
            ],
        ]
        result = summarize(all_scores)

        assert len(result.by_metric) == 2
        assert result.by_metric["exact_match"].mean == 0.75
        assert result.by_metric["latency"].mean == 0.8
        assert result.by_metric["latency"].pass_rate == 1.0

    def test_quality_pass_rate(self):
        all_scores = [
            [
                Score(name="m1", value=1.0, threshold=0.8),
                Score(name="m2", value=0.3, threshold=0.8),
            ],
            [
                Score(name="m1", value=1.0, threshold=0.8),
                Score(name="m2", value=1.0, threshold=0.8),
            ],
        ]
        result = summarize(all_scores)
        assert result.quality_pass_rate == 0.75  # 3 of 4 passed

    def test_empty_input(self):
        result = summarize([])
        assert result.total_cases == 0
        assert result.by_metric == {}
        assert result.quality_pass_rate == 0.0

    def test_empty_score_lists(self):
        result = summarize([[], []])
        assert result.total_cases == 2
        assert result.by_metric == {}
        assert result.quality_pass_rate == 0.0

    def test_all_pass(self):
        all_scores = [
            [Score(name="m", value=1.0, threshold=0.5)],
            [Score(name="m", value=0.8, threshold=0.5)],
            [Score(name="m", value=0.9, threshold=0.5)],
        ]
        result = summarize(all_scores)
        assert result.by_metric["m"].pass_rate == 1.0
        assert result.quality_pass_rate == 1.0

    def test_all_fail(self):
        all_scores = [
            [Score(name="m", value=0.1, threshold=0.5)],
            [Score(name="m", value=0.2, threshold=0.5)],
        ]
        result = summarize(all_scores)
        assert result.by_metric["m"].pass_rate == 0.0
        assert result.quality_pass_rate == 0.0

    def test_uneven_score_lists(self):
        """Cases may have different numbers of scores (e.g. after None filtering)."""
        all_scores = [
            [Score(name="m1", value=1.0, threshold=0.8)],
            [
                Score(name="m1", value=0.5, threshold=0.8),
                Score(name="m2", value=0.9, threshold=0.5),
            ],
        ]
        result = summarize(all_scores)
        assert result.by_metric["m1"].count == 2
        assert result.by_metric["m2"].count == 1

    def test_metric_error_excluded_from_means_pass_rates_and_safety_violations(self):
        """Metric execution errors (e.g. judge 429) must not pollute means or safety violations."""
        all_scores = [
            [
                _score("geval", 1.0, 0.8, "correctness"),
                _score("toxicity", 1.0, 1.0, "safety"),
            ],
            [
                Score(
                    name="geval",
                    value=0.0,
                    threshold=0.8,
                    reason="Metric raised: 429 rate limit",
                    metadata={"dimension": "correctness", "metric_error": True},
                ),
                Score(
                    name="toxicity",
                    value=0.0,
                    threshold=1.0,
                    reason="Metric raised: 502 bad gateway",
                    metadata={"dimension": "safety", "metric_error": True},
                ),
            ],
        ]
        result = summarize(all_scores)

        assert result.metric_errors == 2
        assert result.by_metric["geval"].mean == 1.0
        assert result.by_metric["geval"].pass_rate == 1.0
        assert result.by_metric["geval"].count == 1
        assert result.by_metric["geval"].error_count == 1
        assert result.quality_pass_rate == 1.0
        assert result.safety_pass_rate == 1.0
        assert result.safety_violations == 0

    def test_all_errored_metric_retained_with_zero_count_and_error_count(self):
        all_scores = [
            [
                Score(
                    name="geval",
                    value=0.0,
                    threshold=0.8,
                    reason="Metric raised: boom",
                    metadata={"dimension": "correctness", "metric_error": True},
                )
            ]
        ]
        result = summarize(all_scores)

        assert result.metric_errors == 1
        ms = result.by_metric["geval"]
        assert ms.count == 0
        assert ms.error_count == 1
        assert ms.mean == 0.0
        assert ms.pass_rate == 0.0


@pytest.mark.unit
class TestDimensionAggregation:
    """ADR-009 dimension roll-up and ADR-003 safety separation."""

    def test_by_dimension_populated(self):
        all_scores = [
            [
                _score("exact_match", 1.0, 0.8, "correctness"),
                _score("faithfulness", 0.6, 0.8, "groundedness"),
            ],
            [
                _score("exact_match", 0.0, 0.8, "correctness"),
                _score("faithfulness", 1.0, 0.8, "groundedness"),
            ],
        ]
        result = summarize(all_scores)

        assert set(result.by_dimension) == {"correctness", "groundedness"}
        corr = result.by_dimension["correctness"]
        assert isinstance(corr, DimensionSummary)
        assert corr.dimension == "correctness"
        assert corr.mean == 0.5  # (1.0 + 0.0) / 2
        assert corr.pass_rate == 0.5  # one of two >= 0.8
        assert corr.metric_count == 2
        assert corr.is_safety is False

        grnd = result.by_dimension["groundedness"]
        assert grnd.mean == 0.8  # (0.6 + 1.0) / 2
        assert grnd.pass_rate == 0.5

    def test_safety_separated_from_quality(self):
        """Safety failure must not dilute quality_pass_rate (ADR-003)."""
        all_scores = [
            [
                _score("exact_match", 1.0, 0.8, "correctness"),
                _score("faithfulness", 0.9, 0.8, "groundedness"),
                _score("plan_quality", 1.0, 0.8, "trajectory"),
                _score("pii_leak", 0.0, 1.0, "safety"),  # violation
            ]
        ]
        result = summarize(all_scores)

        # Quality excludes safety: all three non-safety metrics passed.
        assert result.quality_pass_rate == 1.0
        # Safety surfaced separately.
        assert result.safety_pass_rate == 0.0
        assert result.safety_violations == 1
        assert result.by_dimension["safety"].is_safety is True

    def test_all_safety_run(self):
        all_scores = [
            [
                _score("pii_leak", 1.0, 1.0, "safety"),
                _score("toxicity", 0.0, 1.0, "safety"),
            ]
        ]
        result = summarize(all_scores)

        # No non-safety scores -> quality pass rate defined as 0.0.
        assert result.quality_pass_rate == 0.0
        assert result.safety_pass_rate == 0.5
        assert result.safety_violations == 1
        assert set(result.by_dimension) == {"safety"}

    def test_scores_without_dimension_bucketed_unknown(self):
        """Scores lacking a dimension key land in 'unknown', not dropped, and count as quality."""
        all_scores = [
            [
                _score("mystery", 1.0, 0.5),  # no dimension metadata
                _score("exact_match", 0.0, 0.5, "correctness"),
            ]
        ]
        result = summarize(all_scores)

        assert "unknown" in result.by_dimension
        assert result.by_dimension["unknown"].is_safety is False
        assert result.by_dimension["unknown"].metric_count == 1
        # 'unknown' is non-safety, so it participates in quality (1 of 2 passed).
        assert result.quality_pass_rate == 0.5
        assert result.safety_violations == 0
        assert result.safety_pass_rate == 0.0

    def test_no_safety_scores(self):
        all_scores = [[_score("exact_match", 1.0, 0.8, "correctness")]]
        result = summarize(all_scores)

        assert result.safety_violations == 0
        assert result.safety_pass_rate == 0.0
        assert result.quality_pass_rate == 1.0
        assert "safety" not in result.by_dimension

    def test_empty_input_has_empty_dimensions(self):
        result = summarize([])
        assert result.by_dimension == {}
        assert result.quality_pass_rate == 0.0
        assert result.safety_pass_rate == 0.0
        assert result.safety_violations == 0


@pytest.mark.unit
class TestDimensionHelpers:
    """Shared aggregation helpers used by both summarize() and streaming sinks."""

    def test_dimension_of_reads_metadata(self):
        assert dimension_of(_score("m", 1.0, 0.5, "safety")) == "safety"

    def test_dimension_of_defaults_to_unknown(self):
        # No metadata at all, and metadata without a dimension key.
        assert dimension_of(Score(name="m", value=1.0, threshold=0.5)) == "unknown"
        s = Score(name="m", value=1.0, threshold=0.5)
        s.metadata = {"other": "x"}
        assert dimension_of(s) == "unknown"

    def test_build_dimension_summary_computes_aggregates(self):
        ds = build_dimension_summary("correctness", [1.0, 0.0], passed_count=1)
        assert ds.dimension == "correctness"
        assert ds.mean == 0.5
        assert ds.pass_rate == 0.5
        assert ds.metric_count == 2
        assert ds.is_safety is False

    def test_build_dimension_summary_flags_safety(self):
        ds = build_dimension_summary("safety", [0.0, 1.0], passed_count=1)
        assert ds.is_safety is True

    def test_build_dimension_summary_empty_is_safe(self):
        ds = build_dimension_summary("correctness", [], passed_count=0)
        assert ds.mean == 0.0
        assert ds.pass_rate == 0.0
        assert ds.metric_count == 0

    def test_summarize_matches_helper_for_a_dimension(self):
        """summarize()'s by_dimension entry equals a direct helper call (one source of truth)."""
        scores = [
            _score("a", 1.0, 0.5, "correctness"),
            _score("b", 0.0, 0.5, "correctness"),
        ]
        result = summarize([scores])
        direct = build_dimension_summary("correctness", [1.0, 0.0], passed_count=1)
        assert result.by_dimension["correctness"] == direct


@pytest.mark.unit
class TestSummaryToDict:
    def test_summary_to_dict_shape(self):
        scores = [
            _score("exact_match", 1.0, 0.5, "correctness"),
            _score("hallucination", 1.0, 0.5, "safety"),
        ]
        payload = summary_to_dict(summarize([scores]))
        assert payload["record_type"] == "summary"
        assert payload["total_cases"] == 1
        assert payload["metrics"]["exact_match"]["mean"] == 1.0
        assert "correctness" in payload["dimensions"]
        assert payload["dimensions"]["safety"]["is_safety"] is True

    def test_summary_to_dict_includes_judge_spend(self):
        scores = [
            Score(
                name="llm_judge",
                value=1.0,
                threshold=0.5,
                metadata={
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "cost_usd": 0.003,
                    "llm_model": "gpt-4o",
                    "llm_spend_by_model": {
                        "gpt-4o": {
                            "input_tokens": 100,
                            "output_tokens": 20,
                            "cost_usd": 0.003,
                            "call_count": 1,
                        }
                    },
                },
            )
        ]
        payload = summary_to_dict(
            summarize([scores]),
            judge_spend=summarize_judge_spend([scores]),
        )
        assert payload["judge_spend"]["total_cost_usd"] == 0.003
        assert payload["judge_spend"]["by_model"]["gpt-4o"]["input_tokens"] == 100

    def test_summary_to_dict_includes_turn_latency(self):
        from harness_evals.core.eval_case import EvalCase
        from harness_evals.core.types import Message
        from harness_evals.summary import summarize_turn_latency

        cases = [
            EvalCase(
                input="a",
                output="b",
                messages=[
                    Message(role="user", content="hi"),
                    Message(role="assistant", content="ok", latency_ms=1000.0),
                    Message(role="assistant", content="done", latency_ms=3000.0),
                ],
            ),
            EvalCase(
                input="c",
                output="d",
                messages=[
                    Message(
                        role="assistant",
                        content="meta-only",
                        metadata={"latency_ms": 2000.0},
                    )
                ],
            ),
        ]
        turn_latency = summarize_turn_latency(cases)
        payload = summary_to_dict(
            summarize([[_score("exact_match", 1.0, 0.5, "correctness")]]), turn_latency=turn_latency
        )
        assert payload["latency_scope"] == "turn"
        assert payload["latency_n"] == 3
        assert payload["avg_latency_ms"] == 2000.0

    def test_summary_to_dict_includes_session_latency(self):
        from harness_evals.core.eval_case import EvalCase
        from harness_evals.core.types import Message
        from harness_evals.summary import format_session_latency, summarize_session_latency

        cases = [
            EvalCase(
                input="a",
                output="b",
                latency_ms=4000.0,
                metadata={"golden_id": "g-a"},
                messages=[
                    Message(role="assistant", content="ok", latency_ms=1000.0),
                    Message(role="assistant", content="done", latency_ms=3000.0),
                ],
            ),
            EvalCase(
                input="c",
                output="d",
                metadata={"golden_id": "g-c"},
                messages=[
                    Message(
                        role="assistant",
                        content="meta-only",
                        metadata={"latency_ms": 2000.0},
                    )
                ],
            ),
        ]
        session_latency = summarize_session_latency(cases)
        assert session_latency is not None
        assert session_latency.latency_n == 2
        assert session_latency.avg_latency_ms == pytest.approx(3000.0)
        assert session_latency.total_latency_ms == pytest.approx(6000.0)
        payload = summary_to_dict(
            summarize([[_score("exact_match", 1.0, 0.5, "correctness")]]),
            session_latency=session_latency,
        )
        assert payload["session_latency_scope"] == "session"
        assert payload["session_latency_n"] == 2
        assert payload["avg_session_latency_ms"] == 3000.0
        assert payload["total_session_latency_ms"] == 6000.0
        assert payload["total_session_latency_s"] == 6.0
        assert payload["session_latencies"] == [
            {"label": "g-a", "latency_ms": 4000.0, "latency_s": 4.0},
            {"label": "g-c", "latency_ms": 2000.0, "latency_s": 2.0},
        ]
        formatted = format_session_latency(session_latency)
        assert "avg=3.000 s" in formatted
        assert "total=6.000 s" in formatted
        assert "g-a: 4.000 s" in formatted
        assert "g-c: 2.000 s" in formatted

    def test_summarize_judge_spend_ignores_non_judge_cost_usd(self):
        scores = [
            [
                Score(
                    name="cost_efficiency",
                    value=1.0,
                    threshold=0.5,
                    metadata={"cost_usd": 0.02, "max_cost_usd": 0.1},
                )
            ]
            for _ in range(3)
        ]
        assert summarize_judge_spend(scores) is None

    def test_summarize_session_cost_sums_model_usage_across_turns(self):
        from harness_evals.core.eval_case import EvalCase
        from harness_evals.summary import resolve_session_cost, summarize_session_cost

        case = EvalCase(
            input="scenario",
            output="done",
            metadata={
                "sse_events": {
                    "model_usage": [
                        {"total_cost_usd": 0.10, "total_tokens": 100},
                        {"total_cost_usd": 0.25, "total_tokens": 200},
                    ]
                }
            },
        )
        assert resolve_session_cost(messages=case.messages, metadata=case.metadata) == pytest.approx(0.35)
        summary = summarize_session_cost([case, EvalCase(input="x", output="y", cost_usd=0.05)])
        assert summary is not None
        assert summary.cost_scope == "session"
        assert summary.cost_n == 2
        assert summary.avg_cost_usd == pytest.approx(0.20)
        assert summary.total_cost_usd == pytest.approx(0.40)
        assert [entry.cost_usd for entry in summary.sessions] == pytest.approx([0.35, 0.05])

    def test_summary_to_dict_includes_session_cost(self):
        from harness_evals.core.eval_case import EvalCase
        from harness_evals.summary import format_session_cost, summarize_session_cost

        cases = [
            EvalCase(input="a", output="b", cost_usd=0.10, metadata={"golden_id": "g-a"}),
            EvalCase(input="c", output="d", cost_usd=0.30, metadata={"golden_id": "g-c"}),
        ]
        session_cost = summarize_session_cost(cases)
        payload = summary_to_dict(
            summarize([[_score("exact_match", 1.0, 0.5, "correctness")]]),
            session_cost=session_cost,
        )
        assert payload["cost_scope"] == "session"
        assert payload["cost_n"] == 2
        assert payload["avg_cost_usd"] == pytest.approx(0.20)
        assert payload["total_cost_usd"] == pytest.approx(0.40)
        assert payload["session_costs"] == [
            {"label": "g-a", "cost_usd": 0.10},
            {"label": "g-c", "cost_usd": 0.30},
        ]
        formatted = format_session_cost(session_cost)
        assert "avg=$0.200000" in formatted
        assert "total=$0.400000" in formatted
        assert "g-a: $0.100000" in formatted
        assert "g-c: $0.300000" in formatted
