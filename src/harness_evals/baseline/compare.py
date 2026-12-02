"""Baseline comparison — detect metric-level and per-golden regressions and improvements."""

from __future__ import annotations

from dataclasses import dataclass, field

from harness_evals.core.score import Score
from harness_evals.summary import is_metric_error


@dataclass
class MetricDelta:
    """One metric's change between baseline and current runs."""

    metric: str
    baseline_value: float
    current_value: float
    delta: float


@dataclass
class CaseFlip:
    """A per-golden pass/fail status flip between baseline and current runs."""

    metric: str
    golden_id: str
    baseline_value: float
    current_value: float
    baseline_passed: bool
    current_passed: bool


@dataclass
class BaselineResult:
    """Result of comparing current scores against a baseline.

    ``tolerance`` is the minimum absolute delta to be considered an aggregate change.
    ``case_regressions`` and ``case_improvements`` track per-golden ``PASS <-> FAIL``
    flips when scores carry ``metadata["golden_id"]``.
    """

    tolerance: float
    regressions: list[MetricDelta] = field(default_factory=list)
    improvements: list[MetricDelta] = field(default_factory=list)
    unchanged: list[MetricDelta] = field(default_factory=list)
    case_regressions: list[CaseFlip] = field(default_factory=list)
    case_improvements: list[CaseFlip] = field(default_factory=list)
    errored_metrics: list[str] = field(default_factory=list)
    gate_case_regressions: bool = True

    @property
    def has_regressions(self) -> bool:
        if self.regressions:
            return True
        return bool(self.gate_case_regressions and self.case_regressions)

    def summary(self) -> str:
        parts: list[str] = []
        if self.errored_metrics:
            parts.append(f"Metric errors ({len(self.errored_metrics)}): {', '.join(self.errored_metrics)}")
        if self.regressions:
            items = ", ".join(f"{r.metric} {r.delta:+.4f}" for r in self.regressions)
            parts.append(f"Regressions ({len(self.regressions)}): {items}")
        if self.case_regressions:
            shown = ", ".join(
                f"{c.metric}[{c.golden_id}] {c.baseline_value:.2f}->{c.current_value:.2f}"
                for c in self.case_regressions[:10]
            )
            extra = f" (+{len(self.case_regressions) - 10} more)" if len(self.case_regressions) > 10 else ""
            parts.append(f"Case regressions ({len(self.case_regressions)}): {shown}{extra}")
        if self.improvements:
            items = ", ".join(f"{i.metric} {i.delta:+.4f}" for i in self.improvements)
            parts.append(f"Improvements ({len(self.improvements)}): {items}")
        if self.case_improvements:
            parts.append(f"Case fixes ({len(self.case_improvements)})")
        if self.unchanged:
            parts.append(f"Unchanged ({len(self.unchanged)})")
        return "; ".join(parts) if parts else "No metrics to compare"

    def to_markdown(self, title: str = "Eval Baseline Comparison") -> str:
        """Format this comparison as GitHub-flavored Markdown suitable for PR comments."""
        status = "Regression Detected" if self.has_regressions else "Passed"
        lines = [
            f"### {title} — {status}",
            "",
            f"Tolerance: `±{self.tolerance:.4f}`",
            "",
            "| Metric | Baseline | Current | Delta | Status |",
            "|---|---:|---:|---:|---|",
        ]
        rows: list[tuple[MetricDelta, str]] = [
            *((d, "Regressed") for d in self.regressions),
            *((d, "Improved") for d in self.improvements),
            *((d, "Unchanged") for d in self.unchanged),
        ]
        rows.sort(key=lambda item: item[0].metric)
        for d, row_status in rows:
            lines.append(
                f"| `{d.metric}` | {d.baseline_value:.4f} | {d.current_value:.4f} | {d.delta:+.4f} | {row_status} |"
            )

        if self.case_regressions:
            lines.extend(["", "#### Per-Golden Regressions (`PASS -> FAIL`)", ""])
            for flip in self.case_regressions:
                lines.append(
                    f"- `{flip.golden_id}` on `{flip.metric}`: "
                    f"`{flip.baseline_value:.2f}` -> `{flip.current_value:.2f}`"
                )

        if self.case_improvements:
            lines.extend(["", "#### Per-Golden Fixes (`FAIL -> PASS`)", ""])
            for flip in self.case_improvements:
                lines.append(
                    f"- `{flip.golden_id}` on `{flip.metric}`: "
                    f"`{flip.baseline_value:.2f}` -> `{flip.current_value:.2f}`"
                )

        return "\n".join(lines)


def _mean_value(scores: list[Score]) -> float:
    """Average score value across a list of Scores."""
    if not scores:
        return 0.0
    return sum(s.value for s in scores) / len(scores)


def _index_by_golden_id(scores: list[Score]) -> dict[str, Score]:
    """Index unique golden_id -> Score. Duplicate golden_ids are excluded as ambiguous."""
    by_id: dict[str, Score] = {}
    duplicates: set[str] = set()
    for s in scores:
        gid = (s.metadata or {}).get("golden_id")
        if not isinstance(gid, str) or not gid or gid in duplicates:
            continue
        if gid in by_id:
            del by_id[gid]
            duplicates.add(gid)
        else:
            by_id[gid] = s
    return by_id


def compare_to_baseline(
    current: dict[str, list[Score]],
    baseline: dict[str, list[Score]],
    tolerance: float = 0.05,
    *,
    gate_case_regressions: bool = True,
) -> BaselineResult:
    """Compare current metric scores against a saved baseline.

    For each metric present in *both* current and baseline, the average
    score value is compared. A decrease strictly exceeding ``tolerance``
    (i.e. ``delta < -tolerance``) is a regression; an increase strictly
    exceeding ``tolerance`` is an improvement; deltas equal to or within
    the tolerance are classified as unchanged.

    When scores carry ``metadata["golden_id"]``, matching goldens are also
    checked for individual ``PASS <-> FAIL`` status flips so offsetting flips
    cannot mask regressions behind an unchanged mean.
    """
    result = BaselineResult(tolerance=tolerance, gate_case_regressions=gate_case_regressions)
    common_metrics = sorted(set(current) & set(baseline))

    for metric in common_metrics:
        cur_valid = [s for s in current[metric] if not is_metric_error(s)]
        base_valid = [s for s in baseline[metric] if not is_metric_error(s)]
        if not cur_valid and current[metric] and base_valid:
            result.errored_metrics.append(metric)
            continue
        if not cur_valid or not base_valid:
            continue
        cur_avg = _mean_value(cur_valid)
        base_avg = _mean_value(base_valid)
        delta = round(cur_avg - base_avg, 10)
        detail = MetricDelta(
            metric=metric,
            baseline_value=base_avg,
            current_value=cur_avg,
            delta=delta,
        )

        if delta < -tolerance:
            result.regressions.append(detail)
        elif delta > tolerance:
            result.improvements.append(detail)
        else:
            result.unchanged.append(detail)

        cur_by_id = _index_by_golden_id(cur_valid)
        base_by_id = _index_by_golden_id(base_valid)
        for gid in sorted(set(cur_by_id) & set(base_by_id)):
            cur_s = cur_by_id[gid]
            base_s = base_by_id[gid]
            if base_s.passed and not cur_s.passed:
                result.case_regressions.append(
                    CaseFlip(
                        metric=metric,
                        golden_id=gid,
                        baseline_value=base_s.value,
                        current_value=cur_s.value,
                        baseline_passed=True,
                        current_passed=False,
                    )
                )
            elif not base_s.passed and cur_s.passed:
                result.case_improvements.append(
                    CaseFlip(
                        metric=metric,
                        golden_id=gid,
                        baseline_value=base_s.value,
                        current_value=cur_s.value,
                        baseline_passed=False,
                        current_passed=True,
                    )
                )

    return result
