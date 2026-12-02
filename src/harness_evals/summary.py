"""Score aggregation utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from harness_evals.core.score import Score

# The dimension whose scores are hard constraints (ADR-003): reported
# separately and never averaged into the quality pass rate.
SAFETY_DIMENSION = "safety"
# Bucket for scores whose metric did not declare a dimension.
UNKNOWN_DIMENSION = "unknown"
# The five canonical evaluation dimensions in ADR-009 display order.
CANONICAL_DIMENSIONS = ("correctness", "groundedness", "safety", "trajectory", "performance")


def order_dimensions(dimensions: list[str]) -> list[str]:
    """Order dimensions for display: canonical five first (ADR-009 order),
    then any extras sorted alphabetically. Shared by every output surface
    (HTML radar, stdout) so a given run renders dimensions in one order.
    """
    present = set(dimensions)
    ordered = [d for d in CANONICAL_DIMENSIONS if d in present]
    extras = sorted(d for d in present if d not in CANONICAL_DIMENSIONS)
    return ordered + extras


def is_metric_error(score: Score) -> bool:
    """Return True if *score* represents a metric execution exception rather than a model judgment."""
    return bool((score.metadata or {}).get("metric_error") is True)


@dataclass
class MetricSummary:
    """Aggregate statistics for a single metric across multiple eval cases."""

    name: str
    mean: float
    pass_rate: float
    count: int
    min_value: float
    max_value: float
    passed_count: int
    failed_count: int
    error_count: int = 0


@dataclass
class DimensionSummary:
    """Aggregate statistics for a single evaluation dimension (ADR-009).

    A dimension groups every score whose metric declared that dimension
    (via ``score.metadata["dimension"]``). ``is_safety`` marks the Safety
    dimension, whose scores are hard constraints per ADR-003.
    """

    dimension: str
    mean: float
    pass_rate: float
    metric_count: int
    is_safety: bool


@dataclass
class ScoreSummary:
    """Aggregate statistics across all metrics and eval cases.

    ``quality_pass_rate`` covers non-safety scores only; ``safety_pass_rate``
    and ``safety_violations`` keep safety as a separate hard constraint per
    ADR-003. There is deliberately no blended "overall" pass rate — averaging
    safety into quality would dilute a hard-constraint failure.
    """

    by_metric: dict[str, MetricSummary] = field(default_factory=dict)
    by_dimension: dict[str, DimensionSummary] = field(default_factory=dict)
    total_cases: int = 0
    quality_pass_rate: float = 0.0
    safety_pass_rate: float = 0.0
    safety_violations: int = 0
    metric_errors: int = 0


def dimension_of(score: Score) -> str:
    """The dimension a score belongs to, or ``UNKNOWN_DIMENSION`` if undeclared.

    Single source of truth for how a score is mapped to a dimension bucket,
    shared by ``summarize()`` and streaming sinks (e.g. ``OtlpSink``).
    """
    return (score.metadata or {}).get("dimension") or UNKNOWN_DIMENSION


def build_dimension_summary(dimension: str, values: list[float], passed_count: int) -> DimensionSummary:
    """Build a :class:`DimensionSummary` from pre-aggregated values + passed count.

    Keeps the per-dimension aggregation (mean, pass rate, safety flag) in one
    place. ``summarize()`` calls this after bucketing ``Score`` objects;
    streaming sinks that already hold running aggregates call it directly,
    without buffering every score in memory.
    """
    count = len(values)
    return DimensionSummary(
        dimension=dimension,
        mean=sum(values) / count if count else 0.0,
        pass_rate=passed_count / count if count else 0.0,
        metric_count=count,
        is_safety=dimension == SAFETY_DIMENSION,
    )


def summarize(all_scores: list[list[Score]]) -> ScoreSummary:
    """Aggregate a batch of per-case score lists into summary statistics.

    ``all_scores`` is the return value of ``evaluate_cases()`` — a list
    of score lists, one per eval case.  ``None`` entries (from skipped
    metrics) are excluded automatically.
    """
    buckets: dict[str, list[Score]] = {}
    error_buckets: dict[str, int] = {}
    dim_buckets: dict[str, list[Score]] = {}
    total_errors = 0
    for case_scores in all_scores:
        for score in case_scores:
            if score is None:
                continue
            buckets.setdefault(score.name, [])
            if is_metric_error(score):
                error_buckets[score.name] = error_buckets.get(score.name, 0) + 1
                total_errors += 1
                continue
            buckets[score.name].append(score)
            dim_buckets.setdefault(dimension_of(score), []).append(score)

    by_metric: dict[str, MetricSummary] = {}
    for name, scores in buckets.items():
        err_count = error_buckets.get(name, 0)
        if not scores:
            by_metric[name] = MetricSummary(
                name=name,
                mean=0.0,
                pass_rate=0.0,
                count=0,
                min_value=0.0,
                max_value=0.0,
                passed_count=0,
                failed_count=0,
                error_count=err_count,
            )
            continue
        values = [s.value for s in scores]
        passed = sum(1 for s in scores if s.passed)
        by_metric[name] = MetricSummary(
            name=name,
            mean=sum(values) / len(values),
            pass_rate=passed / len(values),
            count=len(values),
            min_value=min(values),
            max_value=max(values),
            passed_count=passed,
            failed_count=len(values) - passed,
            error_count=err_count,
        )

    by_dimension: dict[str, DimensionSummary] = {}
    for dimension, scores in dim_buckets.items():
        values = [s.value for s in scores]
        passed = sum(1 for s in scores if s.passed)
        by_dimension[dimension] = build_dimension_summary(dimension, values, passed)

    total_cases = len(all_scores)
    total_scores = sum(ms.count for ms in by_metric.values())
    total_passed = sum(ms.passed_count for ms in by_metric.values())

    # Safety scores are hard constraints (ADR-003): reported separately and
    # excluded from the quality pass rate so a safety failure is never diluted.
    safety_scores = dim_buckets.get(SAFETY_DIMENSION, [])
    safety_passed = sum(1 for s in safety_scores if s.passed)
    safety_pass_rate = safety_passed / len(safety_scores) if safety_scores else 0.0
    safety_violations = len(safety_scores) - safety_passed

    quality_total = total_scores - len(safety_scores)
    quality_passed = total_passed - safety_passed
    quality_pass_rate = quality_passed / quality_total if quality_total > 0 else 0.0

    return ScoreSummary(
        by_metric=by_metric,
        by_dimension=by_dimension,
        total_cases=total_cases,
        quality_pass_rate=quality_pass_rate,
        safety_pass_rate=safety_pass_rate,
        safety_violations=safety_violations,
        metric_errors=total_errors,
    )


@dataclass
class ModelSpendSummary:
    """Aggregate judge LLM spend for one model across an eval run."""

    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    metric_count: int


@dataclass
class JudgeSpendSummary:
    """Aggregate LLM judge spend across all scored metrics in a run."""

    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float | None
    cost_available: bool
    by_model: dict[str, ModelSpendSummary] = field(default_factory=dict)
    by_metric: dict[str, float] = field(default_factory=dict)


@dataclass
class TurnLatencySummary:
    """Mean assistant-turn latency across eval cases (target SUT, not judges)."""

    avg_latency_ms: float
    latency_n: int
    latency_scope: str = "turn"


def turn_latencies_from_messages(messages: object) -> list[float]:
    """Per-assistant-turn latencies (ms) from a message list.

    Prefers ``Message.latency_ms``; falls back to ``Message.metadata["latency_ms"]``
    for older conversational targets that only stamped metadata.
    """
    out: list[float] = []
    for msg in messages or []:
        if getattr(msg, "role", None) != "assistant":
            continue
        raw = getattr(msg, "latency_ms", None)
        if raw is None:
            meta = getattr(msg, "metadata", None) or {}
            if isinstance(meta, dict):
                raw = meta.get("latency_ms")
        if raw is None:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if value >= 0:
            out.append(value)
    return out


def turn_latencies_from_case(eval_case: object) -> list[float]:
    """Per-assistant-turn latencies (ms) from an EvalCase."""
    return turn_latencies_from_messages(getattr(eval_case, "messages", None))


def summarize_turn_latency(eval_cases: list[object]) -> TurnLatencySummary | None:
    """Mean assistant-turn latency across cases. ``None`` when no turn data."""
    latencies: list[float] = []
    for case in eval_cases:
        latencies.extend(turn_latencies_from_case(case))
    if not latencies:
        return None
    return TurnLatencySummary(
        avg_latency_ms=sum(latencies) / len(latencies),
        latency_n=len(latencies),
        latency_scope="turn",
    )


def turn_latency_to_dict(summary: TurnLatencySummary) -> dict[str, object]:
    return {
        "avg_latency_ms": round(summary.avg_latency_ms, 1),
        "avg_latency_s": round(summary.avg_latency_ms / 1000.0, 3),
        "latency_n": summary.latency_n,
        "latency_scope": summary.latency_scope,
    }


def format_turn_latency(summary: TurnLatencySummary) -> str:
    avg_s = summary.avg_latency_ms / 1000.0
    return f"  Avg turn latency: {avg_s:.3f} s ({summary.avg_latency_ms:.1f} ms, n={summary.latency_n} turns)"


@dataclass
class SessionLatencyEntry:
    """One eval case's SUT session duration (sum of assistant-turn latencies)."""

    latency_ms: float
    label: str


@dataclass
class SessionLatencySummary:
    """Aggregate SUT session duration across eval cases (target agent, not judges)."""

    avg_latency_ms: float
    total_latency_ms: float
    latency_n: int
    sessions: list[SessionLatencyEntry] = field(default_factory=list)
    latency_scope: str = "session"


def resolve_session_latency(
    *,
    latency_ms: float | None = None,
    messages: object = None,
) -> float | None:
    """Resolve SUT duration for one eval session (one golden / conversation case).

    Precedence:
    1. Explicit ``latency_ms`` already stamped on the case (sum of turns)
    2. Sum of assistant ``Message.latency_ms`` (per-turn stamps)
    """
    direct = _coerce_nonneg_float(latency_ms)
    if direct is not None:
        return direct
    turns = turn_latencies_from_messages(messages)
    if not turns:
        return None
    return sum(turns)


def session_latency_from_case(eval_case: object) -> float | None:
    """Session duration (ms) for one EvalCase."""
    return resolve_session_latency(
        latency_ms=getattr(eval_case, "latency_ms", None),
        messages=getattr(eval_case, "messages", None),
    )


def _session_label(eval_case: object, index: int) -> str:
    """Human label for one session row (golden_id when present, else 1-based index)."""
    metadata = getattr(eval_case, "metadata", None) or {}
    if isinstance(metadata, dict):
        for key in ("golden_id", "id", "conversation_id", "session_id"):
            value = metadata.get(key)
            if value is not None and str(value).strip():
                return str(value)
    tags = getattr(eval_case, "tags", None) or {}
    if isinstance(tags, dict):
        for key in ("golden_id", "id", "name"):
            value = tags.get(key)
            if value is not None and str(value).strip():
                return str(value)
    return str(index)


def summarize_session_latency(eval_cases: list[object]) -> SessionLatencySummary | None:
    """Aggregate session duration across cases. ``None`` when no case has latency data."""
    sessions: list[SessionLatencyEntry] = []
    for index, case in enumerate(eval_cases, start=1):
        latency = session_latency_from_case(case)
        if latency is not None:
            sessions.append(SessionLatencyEntry(latency_ms=latency, label=_session_label(case, index)))
    if not sessions:
        return None
    total = sum(entry.latency_ms for entry in sessions)
    return SessionLatencySummary(
        avg_latency_ms=total / len(sessions),
        total_latency_ms=total,
        latency_n=len(sessions),
        sessions=sessions,
        latency_scope="session",
    )


def session_latency_to_dict(summary: SessionLatencySummary) -> dict[str, object]:
    return {
        "avg_session_latency_ms": round(summary.avg_latency_ms, 1),
        "avg_session_latency_s": round(summary.avg_latency_ms / 1000.0, 3),
        "total_session_latency_ms": round(summary.total_latency_ms, 1),
        "total_session_latency_s": round(summary.total_latency_ms / 1000.0, 3),
        "session_latency_n": summary.latency_n,
        "session_latency_scope": summary.latency_scope,
        "session_latencies": [
            {
                "label": entry.label,
                "latency_ms": round(entry.latency_ms, 1),
                "latency_s": round(entry.latency_ms / 1000.0, 3),
            }
            for entry in summary.sessions
        ],
    }


def format_session_latency(summary: SessionLatencySummary) -> str:
    avg_s = summary.avg_latency_ms / 1000.0
    total_s = summary.total_latency_ms / 1000.0
    lines = [
        f"  Session time: avg={avg_s:.3f} s total={total_s:.3f} s (n={summary.latency_n} sessions)",
    ]
    if summary.sessions:
        lines.append("    per session:")
        for entry in summary.sessions:
            lines.append(f"      {entry.label}: {entry.latency_ms / 1000.0:.3f} s")
    return "\n".join(lines)


@dataclass
class SessionCostEntry:
    """One eval case's SUT session cost (target agent, not judge LLM spend)."""

    cost_usd: float
    label: str


@dataclass
class SessionCostSummary:
    """Aggregate SUT session cost across eval cases (target agent, not judge)."""

    avg_cost_usd: float
    total_cost_usd: float
    cost_n: int
    sessions: list[SessionCostEntry] = field(default_factory=list)
    cost_scope: str = "session"


def _coerce_nonneg_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed < 0:
        return None
    return parsed


def _parse_usage_payload(payload: object) -> dict[str, object] | None:
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, str):
        try:
            parsed = json.loads(payload)
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _model_usage_payloads(metadata: object) -> list[dict[str, object]]:
    """Collect ``model_usage`` payloads from aggregated SSE metadata."""
    if not isinstance(metadata, dict):
        return []
    out: list[dict[str, object]] = []
    events = metadata.get("sse_events")
    if isinstance(events, dict):
        for payload in events.get("model_usage") or []:
            parsed = _parse_usage_payload(payload)
            if parsed is not None:
                out.append(parsed)
    if out:
        return out
    timeline = metadata.get("sse_timeline")
    if isinstance(timeline, list):
        for entry in timeline:
            if not isinstance(entry, dict) or entry.get("event") != "model_usage":
                continue
            parsed = _parse_usage_payload(entry.get("payload"))
            if parsed is not None:
                out.append(parsed)
    return out


def _sum_model_usage_costs(metadata: object) -> float | None:
    """Sum per-turn ``model_usage.total_cost_usd`` across a conversation session."""
    total = 0.0
    saw = False
    for usage in _model_usage_payloads(metadata):
        cost = _coerce_nonneg_float(usage.get("total_cost_usd"))
        if cost is None:
            continue
        total += cost
        saw = True
    return total if saw else None


def resolve_session_cost(
    *,
    cost_usd: float | None = None,
    messages: object = None,
    metadata: object = None,
) -> float | None:
    """Resolve SUT cost for one eval session (one golden / conversation case).

    Precedence:
    1. Explicit ``cost_usd`` already stamped on the case (e.g. Langfuse session)
    2. Sum of ``model_usage.total_cost_usd`` SSE payloads across all turns
    3. ``metadata["total_cost_usd"]``
    4. Sum of assistant ``Message.cost_usd`` (per-turn stamps)
    """
    direct = _coerce_nonneg_float(cost_usd)
    if direct is not None:
        return direct

    usage_cost = _sum_model_usage_costs(metadata)
    if usage_cost is not None:
        return usage_cost

    if isinstance(metadata, dict):
        meta_cost = _coerce_nonneg_float(metadata.get("total_cost_usd"))
        if meta_cost is not None:
            return meta_cost

    total = 0.0
    saw = False
    for msg in messages or []:
        if getattr(msg, "role", None) != "assistant":
            continue
        raw = getattr(msg, "cost_usd", None)
        if raw is None:
            meta = getattr(msg, "metadata", None) or {}
            if isinstance(meta, dict):
                raw = meta.get("cost_usd")
                if raw is None:
                    usage = meta.get("model_usage")
                    if isinstance(usage, dict):
                        raw = usage.get("total_cost_usd")
        cost = _coerce_nonneg_float(raw)
        if cost is None:
            continue
        total += cost
        saw = True
    return total if saw else None


def session_cost_from_case(eval_case: object) -> float | None:
    """Session cost for one EvalCase."""
    return resolve_session_cost(
        cost_usd=getattr(eval_case, "cost_usd", None),
        messages=getattr(eval_case, "messages", None),
        metadata=getattr(eval_case, "metadata", None),
    )


def summarize_session_cost(eval_cases: list[object]) -> SessionCostSummary | None:
    """Aggregate session cost across cases. ``None`` when no case has cost data."""
    sessions: list[SessionCostEntry] = []
    for index, case in enumerate(eval_cases, start=1):
        cost = session_cost_from_case(case)
        if cost is not None:
            sessions.append(SessionCostEntry(cost_usd=cost, label=_session_label(case, index)))
    if not sessions:
        return None
    total = sum(entry.cost_usd for entry in sessions)
    return SessionCostSummary(
        avg_cost_usd=total / len(sessions),
        total_cost_usd=total,
        cost_n=len(sessions),
        sessions=sessions,
        cost_scope="session",
    )


def session_cost_to_dict(summary: SessionCostSummary) -> dict[str, object]:
    return {
        "avg_cost_usd": round(summary.avg_cost_usd, 6),
        "total_cost_usd": round(summary.total_cost_usd, 6),
        "cost_n": summary.cost_n,
        "cost_scope": summary.cost_scope,
        "session_costs": [{"label": entry.label, "cost_usd": round(entry.cost_usd, 6)} for entry in summary.sessions],
    }


def format_session_cost(summary: SessionCostSummary) -> str:
    lines = [
        f"  Session cost: avg=${summary.avg_cost_usd:.6f} "
        f"total=${summary.total_cost_usd:.6f} (n={summary.cost_n} sessions)",
    ]
    if summary.sessions:
        lines.append("    per session:")
        for entry in summary.sessions:
            lines.append(f"      {entry.label}: ${entry.cost_usd:.6f}")
    return "\n".join(lines)


def summarize_judge_spend(all_scores: list[list[Score]]) -> JudgeSpendSummary | None:
    """Aggregate judge token/cost metadata attached to metric scores.

    Returns ``None`` when no score reported LLM usage (heuristic-only run).
    """
    total_input = 0
    total_output = 0
    total_cost = 0.0
    saw_cost = False
    by_model: dict[str, ModelSpendSummary] = {}
    by_metric: dict[str, float] = {}
    saw_tokens = False

    for case_scores in all_scores:
        for score in case_scores:
            if score is None or not score.metadata:
                continue
            meta = score.metadata
            input_tokens = meta.get("input_tokens")
            output_tokens = meta.get("output_tokens")
            if input_tokens is not None or output_tokens is not None:
                saw_tokens = True
                total_input += int(input_tokens or 0)
                total_output += int(output_tokens or 0)

            metric_cost = meta.get("cost_usd")
            has_llm_spend = bool(meta.get("llm_spend_by_model")) or bool(meta.get("llm_model"))
            metric_cost = metric_cost if has_llm_spend else None
            if metric_cost is not None:
                saw_cost = True
                total_cost += float(metric_cost)
                by_metric[score.name] = by_metric.get(score.name, 0.0) + float(metric_cost)

            spend_by_model = meta.get("llm_spend_by_model")
            if isinstance(spend_by_model, dict):
                for model, details in spend_by_model.items():
                    if not isinstance(details, dict):
                        continue
                    bucket = by_model.setdefault(
                        str(model),
                        ModelSpendSummary(
                            model=str(model),
                            input_tokens=0,
                            output_tokens=0,
                            cost_usd=0.0,
                            metric_count=0,
                        ),
                    )
                    bucket.input_tokens += int(details.get("input_tokens") or 0)
                    bucket.output_tokens += int(details.get("output_tokens") or 0)
                    bucket.cost_usd += float(details.get("cost_usd") or 0.0)
                    bucket.metric_count += 1
            elif meta.get("llm_model") and metric_cost is not None:
                model = str(meta["llm_model"])
                bucket = by_model.setdefault(
                    model,
                    ModelSpendSummary(
                        model=model,
                        input_tokens=0,
                        output_tokens=0,
                        cost_usd=0.0,
                        metric_count=0,
                    ),
                )
                bucket.input_tokens += int(input_tokens or 0)
                bucket.output_tokens += int(output_tokens or 0)
                bucket.cost_usd += float(metric_cost)
                bucket.metric_count += 1

    if not saw_tokens and not saw_cost:
        return None

    return JudgeSpendSummary(
        total_input_tokens=total_input,
        total_output_tokens=total_output,
        total_cost_usd=total_cost if saw_cost else None,
        cost_available=saw_cost,
        by_model=by_model,
        by_metric=by_metric,
    )


def judge_spend_to_dict(spend: JudgeSpendSummary) -> dict[str, object]:
    """Serialize :class:`JudgeSpendSummary` for JSON output."""
    payload: dict[str, object] = {
        "total_input_tokens": spend.total_input_tokens,
        "total_output_tokens": spend.total_output_tokens,
        "cost_available": spend.cost_available,
    }
    if spend.total_cost_usd is not None:
        payload["total_cost_usd"] = round(spend.total_cost_usd, 8)
    if spend.by_model:
        payload["by_model"] = {
            model: {
                "input_tokens": ms.input_tokens,
                "output_tokens": ms.output_tokens,
                "cost_usd": round(ms.cost_usd, 8),
                "metric_count": ms.metric_count,
            }
            for model, ms in sorted(spend.by_model.items())
        }
    if spend.by_metric:
        payload["by_metric"] = {name: round(cost, 8) for name, cost in sorted(spend.by_metric.items())}
    return payload


def format_judge_spend(spend: JudgeSpendSummary) -> str:
    """Human-readable judge spend block for stdout summaries."""
    lines = ["  Judge LLM spend:"]
    if spend.total_cost_usd is not None:
        lines.append(f"    total: ${spend.total_cost_usd:.6f}")
    else:
        lines.append("    total cost: unavailable (pip install 'harness-evals[cost]' for dynamic pricing)")
    lines.append(f"    tokens: {spend.total_input_tokens:,} in / {spend.total_output_tokens:,} out")
    if spend.by_model:
        lines.append("    by model:")
        for model, ms in sorted(spend.by_model.items(), key=lambda item: item[1].cost_usd, reverse=True):
            cost_part = f"${ms.cost_usd:.6f}" if spend.cost_available else "cost n/a"
            lines.append(
                f"      {model}: {cost_part} "
                f"({ms.input_tokens:,} in / {ms.output_tokens:,} out, {ms.metric_count} metric(s))"
            )
    return "\n".join(lines)


def summary_to_dict(
    result: ScoreSummary,
    *,
    judge_spend: JudgeSpendSummary | None = None,
    turn_latency: TurnLatencySummary | None = None,
    session_latency: SessionLatencySummary | None = None,
    session_cost: SessionCostSummary | None = None,
) -> dict[str, object]:
    """Serialize a :class:`ScoreSummary` for JSON output (e.g. JSONL footer record)."""
    metrics: dict[str, object] = {}
    for name, ms in result.by_metric.items():
        metric_entry: dict[str, object] = {
            "mean": round(ms.mean, 4),
            "pass_rate": round(ms.pass_rate, 4),
            "passed_count": ms.passed_count,
            "count": ms.count,
        }
        if ms.error_count:
            metric_entry["error_count"] = ms.error_count
        metrics[name] = metric_entry

    dimensions: dict[str, object] = {}
    for dim in order_dimensions(list(result.by_dimension)):
        ds = result.by_dimension[dim]
        entry: dict[str, object] = {
            "mean": round(ds.mean, 2),
            "pass_rate": round(ds.pass_rate, 4),
            "metric_count": ds.metric_count,
            "is_safety": ds.is_safety,
        }
        if ds.is_safety and result.safety_violations:
            entry["violations"] = result.safety_violations
        dimensions[dim] = entry

    payload = {
        "record_type": "summary",
        "total_cases": result.total_cases,
        "quality_pass_rate": round(result.quality_pass_rate, 4),
        "safety_pass_rate": round(result.safety_pass_rate, 4),
        "safety_violations": result.safety_violations,
        "metrics": metrics,
        "dimensions": dimensions,
    }
    if result.metric_errors:
        payload["metric_errors"] = result.metric_errors
    if judge_spend is not None:
        payload["judge_spend"] = judge_spend_to_dict(judge_spend)
    if turn_latency is not None:
        payload.update(turn_latency_to_dict(turn_latency))
    if session_latency is not None:
        payload.update(session_latency_to_dict(session_latency))
    if session_cost is not None:
        payload.update(session_cost_to_dict(session_cost))
    return payload
