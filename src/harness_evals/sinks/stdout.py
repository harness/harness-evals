from __future__ import annotations

from harness_evals.core.eval_case import EvalCase
from harness_evals.core.score import Score
from harness_evals.core.sink import BaseSink
from harness_evals.summary import (
    UNKNOWN_DIMENSION,
    format_judge_spend,
    format_session_cost,
    format_session_latency,
    format_turn_latency,
    is_metric_error,
    order_dimensions,
    session_cost_from_case,
    session_latency_from_case,
    summarize,
    summarize_judge_spend,
    summarize_session_cost,
    summarize_session_latency,
    summarize_turn_latency,
)


def _bar(value: float, width: int = 10) -> str:
    """A fixed-width unicode progress bar for a 0–1 value."""
    filled = round(max(0.0, min(1.0, value)) * width)
    return "█" * filled + "░" * (width - filled)


class StdoutSink(BaseSink):
    """Print scores to stdout in a human-readable format.

    When ``summary=True`` (the default), ``finalize()`` prints aggregate
    statistics (mean, pass rate) per metric after all cases are processed.
    """

    def __init__(self, *, summary: bool = True, label: str | None = None) -> None:
        self._summary = summary
        self._label = label
        self._all_scores: list[list[Score]] = []
        self._eval_cases: list[EvalCase] = []

    def write(self, scores: list[Score], eval_case: EvalCase) -> None:
        print(f"--- Eval: input={str(eval_case.input)[:60]!r} ---")
        session_latency = session_latency_from_case(eval_case)
        if session_latency is not None:
            print(f"  Session time: {session_latency / 1000.0:.3f} s")
        session_cost = session_cost_from_case(eval_case)
        if session_cost is not None:
            print(f"  Session cost: ${session_cost:.6f}")
        for score in scores:
            status = "ERROR" if is_metric_error(score) else ("PASS" if score.passed else "FAIL")
            line = f"  [{status}] {score.name}: {score.value:.2f} (threshold={score.threshold})"
            if score.reason:
                line += f" — {score.reason}"
            print(line)
        if self._summary:
            self._all_scores.append(list(scores))
            self._eval_cases.append(eval_case)

    def finalize(self) -> None:
        if not self._summary or not self._all_scores:
            return

        result = summarize(self._all_scores)
        header = f"\n=== Summary: {self._label} ===" if self._label else "\n=== Summary ==="
        print(header)
        for ms in result.by_metric.values():
            err_suffix = f", errors={ms.error_count}" if ms.error_count else ""
            print(
                f"  {ms.name}: mean={ms.mean:.4f}, pass_rate={ms.pass_rate:.1%} ({ms.passed_count}/{ms.count}){err_suffix}"
            )
        print(f"  Quality pass rate: {result.quality_pass_rate:.1%}")
        if result.metric_errors:
            print(f"  Metric errors: {result.metric_errors} (excluded from pass rates and means)")

        # Safety is a hard constraint (ADR-003): surfaced separately, never
        # folded into the quality pass rate.
        has_safety = any(ds.is_safety for ds in result.by_dimension.values())
        if has_safety:
            print(f"  Safety: {result.safety_violations} violation(s), pass rate {result.safety_pass_rate:.1%}")

        # Per-dimension breakdown (ADR-009): where the target is strong/weak.
        # Canonical dimension order (shared with the HTML radar) so a run renders
        # dimensions consistently across outputs. The "unknown" bucket is excluded
        # from the block and noted in a footnote instead.
        ordered = [d for d in order_dimensions(list(result.by_dimension)) if d != UNKNOWN_DIMENSION]
        if ordered:
            print("  Dimensions:")
            for dim in ordered:
                ds = result.by_dimension[dim]
                status = f"{result.safety_violations} violation(s)" if ds.is_safety else f"pass_rate={ds.pass_rate:.0%}"
                print(f"    {ds.dimension:<13} {_bar(ds.mean)} {ds.mean:.2f}  {status}  (n={ds.metric_count})")
            # Footnote only makes sense alongside the block it annotates.
            unknown = result.by_dimension.get(UNKNOWN_DIMENSION)
            if unknown is not None:
                print(
                    f"  ({unknown.metric_count} metric(s) with no declared dimension, shown as '{UNKNOWN_DIMENSION}')"
                )
        turn_latency = summarize_turn_latency(self._eval_cases)
        if turn_latency is not None:
            print(format_turn_latency(turn_latency))
        session_latency = summarize_session_latency(self._eval_cases)
        if session_latency is not None:
            print(format_session_latency(session_latency))
        session_cost = summarize_session_cost(self._eval_cases)
        if session_cost is not None:
            print(format_session_cost(session_cost))
        judge_spend = summarize_judge_spend(self._all_scores)
        if judge_spend is not None:
            print(format_judge_spend(judge_spend))
        self._all_scores.clear()
        self._eval_cases.clear()
