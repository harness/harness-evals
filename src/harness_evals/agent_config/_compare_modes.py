"""Compare resolved authored inputs privately, not runtime or hosted parity.

The report contains only counts, input indices, booleans and static codes. Groups
follow test input order, then monitor-only order. Duplicate labels on either side
are ambiguous and are never paired. Counts of matched, test-only, monitor-only
and ambiguous entries count label groups, not individual input metrics.

For unique pairs, kind, effective threshold and weight are compared separately;
the remaining config excludes top-level kind, threshold and llm_config. The
latter is compared separately as the judge. Other authored fields, including
legacy judge-looking keys, remain in the config comparison. No factory defaults,
aliases or runtime normalization are inferred. JSON objects ignore key order,
arrays retain order, booleans differ from numbers, and missing differs from null.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

from harness_evals.agent_config.loader import ResolvedMonitorMetric
from harness_evals.agent_config.test_metric_resolution import ResolvedTestMetric

_MISSING = object()


def _reject_constant(_: str) -> None:
    raise ValueError("Invalid JSON constant")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Invalid JSON number")
    return number


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key")
        result[key] = value
    return result


def _config(raw: str) -> dict[str, Any] | None:
    try:
        value = json.loads(raw, parse_constant=_reject_constant, parse_float=_finite_float, object_pairs_hook=_object)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None
    return value if type(value) is dict else None


def _equal(left: Any, right: Any) -> bool:
    if left is _MISSING or right is _MISSING:
        return left is right
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right  # JSON has a single number type.
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(_equal(value, right[key]) for key, value in left.items())
    if type(left) is list:
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right, strict=True))
    return left == right


def _differences(test: ResolvedTestMetric, monitor: ResolvedMonitorMetric) -> dict[str, Any]:
    differences: dict[str, Any] = {
        "type_changed": test.type != monitor.type,
        "kind_changed": None,
        "threshold_changed": not _equal(test.threshold, monitor.threshold),
        "weight_changed": not _equal(test.weight, monitor.weight),
        "config_changed": None,
        "judge_changed": None,
        "config_status": "invalid",
    }
    test_config = _config(test.config_json)
    monitor_config = _config(monitor.config_json)
    if test_config is None or monitor_config is None:
        return differences

    test_kind = test_config.pop("kind", _MISSING)
    monitor_config.pop("kind", None)  # The resolved monitor kind is authoritative.
    test_config.pop("threshold", None)
    monitor_config.pop("threshold", None)
    test_judge = test_config.pop("llm_config", _MISSING)
    monitor_judge = monitor_config.pop("llm_config", _MISSING)
    try:
        kind_changed = not _equal(test_kind, monitor.kind)
        config_changed = not _equal(test_config, monitor_config)
        judge_changed = not _equal(test_judge, monitor_judge)
    except RecursionError:
        return differences
    differences.update(
        kind_changed=kind_changed,
        config_changed=config_changed,
        judge_changed=judge_changed,
        config_status="compared",
    )
    return differences


def compare_resolved_modes(
    test_metrics: Sequence[ResolvedTestMetric], monitor_metrics: Sequence[ResolvedMonitorMetric]
) -> dict[str, Any]:
    """Return a JSON-safe, label-free comparison of authored resolved metrics.

    Each report metric has test_indices and monitor_indices (zero-based), a
    presence mapping, a status, and differences for unique matches only. Invalid
    configurations use a static status and null config-derived comparisons.
    """
    groups: dict[str, dict[str, list[int]]] = {}
    for index, metric in enumerate(test_metrics):
        groups.setdefault(metric.label, {"test": [], "monitor": []})["test"].append(index)
    for index, metric in enumerate(monitor_metrics):
        groups.setdefault(metric.label, {"test": [], "monitor": []})["monitor"].append(index)

    counts = {
        "test_metrics": len(test_metrics),
        "monitor_metrics": len(monitor_metrics),
        "matched": 0,
        "test_only": 0,
        "monitor_only": 0,
        "ambiguous": 0,
    }
    metrics: list[dict[str, Any]] = []
    for indices in groups.values():
        test_indices = indices["test"]
        monitor_indices = indices["monitor"]
        if len(test_indices) > 1 or len(monitor_indices) > 1:
            status = "ambiguous"
        elif not monitor_indices:
            status = "test_only"
        elif not test_indices:
            status = "monitor_only"
        else:
            status = "matched"
        counts[status] += 1
        differences = (
            _differences(test_metrics[test_indices[0]], monitor_metrics[monitor_indices[0]])
            if status == "matched"
            else None
        )
        metrics.append(
            {
                "test_indices": test_indices,
                "monitor_indices": monitor_indices,
                "presence": {"test": bool(test_indices), "monitor": bool(monitor_indices)},
                "status": status,
                "differences": differences,
            }
        )
    return {"comparison": "authored_resolution_only", "counts": counts, "metrics": metrics}
