"""Resolve test metric inputs without loading resources or constructing metrics.

This is materialization, not validation of scoring readiness. Configurations may
contain caller-authored text; callers must not log them as sanitized output.
"""

from __future__ import annotations

import json
import math
import posixpath
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from google.protobuf import json_format

from harness_evals.agent_config import agent_evaluation_configuration_pb2 as pb
from harness_evals.agent_config.loader import AgentConfigError, resolve_metric_set_references


class TestMetricResolutionError(AgentConfigError):
    """A static diagnostic that never includes authored keys or values."""

    def __init__(self, code: str) -> None:
        super().__init__("Test metric resolution failed", code=code, path="test.metricSets")


@dataclass(frozen=True)
class ResolvedTestMetric:
    """An immutable materialized metric, not a provider or executable metric."""

    identifier: str
    name: str
    type: str
    threshold: float
    weight: float | None
    config_json: str = field(repr=False)
    output_path: str | None = None

    @property
    def label(self) -> str:
        """The score name used by the hosted test materializer."""
        return self.identifier

    def config(self) -> dict[str, Any]:
        """Return a fresh copy; edits cannot change this result."""
        return json.loads(self.config_json)


_METRIC_TYPES = {
    pb.METRIC_TYPE_HEURISTIC: "heuristic",
    pb.METRIC_TYPE_LLM: "llm",
    pb.METRIC_TYPE_CODE: "code",
    pb.METRIC_TYPE_COMPOSITE: "composite",
}


def _config_json(config: dict[str, Any]) -> str:
    try:
        return json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError):
        pass
    # Do not retain a serializer exception that might include authored content.
    raise TestMetricResolutionError("invalid_metric_configuration") from None


def _metric_config(metric: pb.Metric) -> dict[str, Any]:
    try:
        config = json_format.MessageToDict(metric.config)
    except (TypeError, ValueError, OverflowError, RecursionError):
        pass
    else:
        _config_json(config)  # Validate even fields later replaced by an override.
        return config
    raise TestMetricResolutionError("invalid_metric_configuration") from None


def _judge(config: pb.LlmConfig) -> dict[str, str]:
    if not config.connector_ref:
        raise TestMetricResolutionError("invalid_judge_configuration")
    result = {"connector_ref": config.connector_ref}
    if config.HasField("model"):
        result["model"] = config.model
    return result


def _number(value: Any, code: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise TestMetricResolutionError(code)
    return float(value)


def resolve_test_metrics(ev: pb.Evaluation, metric_sets: Sequence[pb.MetricSet]) -> tuple[ResolvedTestMetric, ...]:
    """Materialize caller-supplied sets in the evaluation's selected test order.

    Supply exactly one decoded set per selected reference, already in reference
    order. A nonempty test list replaces the shared list; legacy evaluations
    without either mode use the shared list. Monitor-only evaluations are not
    test evaluations. This function neither resolves paths nor reads datasets.
    """
    if not isinstance(ev, pb.Evaluation):
        raise TestMetricResolutionError("invalid_evaluation")
    refs = resolve_metric_set_references(ev, "test")
    if not refs or any(not ref for ref in refs):
        raise TestMetricResolutionError("test_metric_sets_unavailable")
    normalized = [posixpath.normpath(ref) for ref in refs]
    if len(set(normalized)) != len(normalized):
        raise TestMetricResolutionError("duplicate_metric_set_path")
    if len(metric_sets) != len(refs) or any(not isinstance(item, pb.MetricSet) for item in metric_sets):
        raise TestMetricResolutionError("test_metric_sets_unavailable")

    resolved: list[ResolvedTestMetric] = []
    all_labels: set[str] = set()
    for metric_set in metric_sets:
        if not metric_set.identifier or not metric_set.name:
            raise TestMetricResolutionError("invalid_metric_set")
        # Reserve all explicit identifiers before deriving the missing ones.
        explicit: set[str] = set()
        for metric in metric_set.metrics:
            if not metric.name:
                raise TestMetricResolutionError("invalid_metric_name")
            if metric.identifier:
                if metric.identifier in explicit:
                    raise TestMetricResolutionError("duplicate_metric_identifier")
                explicit.add(metric.identifier)
        used = set(explicit)
        for metric in metric_set.metrics:
            label = metric.identifier or metric.name
            if not metric.identifier:
                suffix = 2
                while label in used:
                    label = f"{metric.name} #{suffix}"
                    suffix += 1
                used.add(label)
            if label in all_labels:
                raise TestMetricResolutionError("duplicate_metric_identifier")
            all_labels.add(label)
            metric_type = _METRIC_TYPES.get(metric.type)
            if metric_type is None:
                raise TestMetricResolutionError("unsupported_metric_type")
            config = _metric_config(metric)
            threshold = config.get("threshold", metric.threshold if metric.HasField("threshold") else 0.8)
            settings = ev.metric_settings.get(label)
            if settings is not None and settings.HasField("test_override_threshold"):
                threshold = settings.test_override_threshold
            threshold = _number(threshold, "invalid_metric_threshold")
            config["threshold"] = threshold
            weight = _number(metric.weight, "invalid_metric_weight") if metric.HasField("weight") else None

            if metric.HasField("llm_config"):
                judge = _judge(metric.llm_config)
                if metric_type == "llm":
                    config["llm_config"] = judge
            settings_llm = ev.llm_settings.get(label)
            if settings_llm is not None and settings_llm.HasField("test_override_llm_config"):
                config["llm_config"] = _judge(settings_llm.test_override_llm_config)

            resolved.append(
                ResolvedTestMetric(label, metric.name, metric_type, threshold, weight, _config_json(config))
            )
    # As in hosted materialization, overrides for labels not in test sets are ignored.
    return tuple(resolved)
