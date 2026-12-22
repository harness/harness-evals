"""Selective, portable checks for authored monitor configuration.

This is not hosted compilation, admission, test-mode validation, or evidence
readiness. Inputs are an already-loaded mapping and caller-supplied decoded
metric sets keyed by normalized repository-relative paths. No files are read.
Only the chosen evaluation's monitor inputs are decoded; test and unrelated
evaluation contents are not validated or loaded.
"""

from __future__ import annotations

import math
import posixpath
import re
import unicodedata
from pathlib import PureWindowsPath

from harness_evals.agent_config import agent_evaluation_configuration_pb2 as pb
from harness_evals.agent_config.loader import (
    AgentConfigError,
    MonitorMetricResolutionError,
    decode_agent_configuration,
    resolve_metric_set_references,
    resolve_monitor_metrics,
)


class MonitorValidationError(ValueError):
    """A payload-free diagnostic with a fixed message and optional static reason."""

    def __init__(self, code: str, path: str, *, reason: str | None = None) -> None:
        self.code = code
        self.path = path
        self.reason = reason
        super().__init__("Monitor configuration check failed")


def _fail(code: str, path: str, *, reason: str | None = None) -> None:
    raise MonitorValidationError(code, path, reason=reason)


_AGENT_CONFIG_API_VERSION = "harness.ai.evals.config/v1alpha1"
_FIELDS = frozenset({"service_name", "name", "status_code", "span_type", "agent_name", "model", "tool_name"})
_ATTRIBUTE = re.compile(r"[A-Za-z0-9_.:-]+\Z")
_AMOUNT = re.compile(r"[0-9]+(?:\.[0-9]{1,9})?\Z")
_SELECTOR = "evals[].monitor.selector"
_GROUP = "evals[].monitor.group"
_METRIC_SETS = "evals[].metricSets"
_MONITOR_SETS = "evals[].monitor.metricSets"

# Only these static decoder messages may cross the diagnostic boundary.
_SCHEMA_REASONS = frozenset(
    {
        "Configuration structure is too large",
        "Expected a mapping",
        "Expected a mapping with string keys",
        "Expected a list",
        "Expected a string",
        "Expected a boolean",
        "Expected an unsigned 32-bit integer",
        "Expected a finite number",
        "Expected string mapping keys",
        "Expected finite JSON values",
        "Expected JSON values",
        "Unsupported enum value",
        "Unknown field",
        "Field is supplied more than once",
        "Fields in a oneof are mutually exclusive",
        "Invalid value in configuration",
    }
)
_SCHEMA_PATH_PART = re.compile(r"([A-Za-z][A-Za-z0-9]*)(\[(?:[0-9]+)?\])?\Z")


def _schema_path(path: object) -> str | None:
    """Verify decoder coordinates against descriptors, hiding all indexes and map keys."""
    if not isinstance(path, str) or not path or len(path) > 1024:
        return None
    descriptor = pb.AgentEvaluationConfiguration.DESCRIPTOR
    parts = []
    for component in path.split("."):
        match = _SCHEMA_PATH_PART.fullmatch(component)
        if not match or descriptor is None:
            return None
        field = descriptor.fields_by_camelcase_name.get(match[1])
        if field is None or (match[2] and not field.is_repeated):
            return None
        parts.append(field.json_name + ("[]" if match[2] else ""))
        descriptor = field.message_type
        if descriptor is not None and descriptor.GetOptions().map_entry:
            descriptor = descriptor.fields_by_name["value"].message_type
    return ".".join(parts)


def _schema_failure(error: AgentConfigError) -> MonitorValidationError:
    path = _schema_path(error.path)
    raw_path = error.path if path is not None else None
    reason = next(
        (text for text in _SCHEMA_REASONS if str(error) == (f"{raw_path}: {text}" if raw_path else text)),
        "Invalid value in configuration",
    )
    # The schema decoder currently emits only this code. Never expose an
    # arbitrary code supplied by an exception.
    return MonitorValidationError("invalid_schema", path or "configuration", reason=reason)


def _unsafe(value: str) -> bool:
    return any(c in "'\"\\" or unicodedata.category(c) == "Cc" for c in value)


def _check_filter(field: str, op: int, value: str, *, typed_field: bool) -> None:
    valid_field = field in _FIELDS or (
        not typed_field and field.startswith("attributes.") and bool(_ATTRIBUTE.fullmatch(field[11:]))
    )
    if not valid_field or op not in (pb.FILTER_OPERATOR_EQ, pb.FILTER_OPERATOR_NE) or _unsafe(value):
        _fail("invalid_selector", _SELECTOR)


def _check_selector(monitor: pb.OnlineEvaluation, raw: dict) -> None:
    # SelectorFilter.value has implicit proto3 presence. Check the original
    # mapping, and reject even an explicitly empty legacy list alongside selector.
    legacy_keys = ("selectorFilters", "selector_filters")
    if "selector" in raw and any(key in raw for key in legacy_keys):
        _fail("conflicting_selectors", _SELECTOR)
    legacy = raw.get("selectorFilters", raw.get("selector_filters", []))
    typed = raw.get("selector", {})
    for entry in [*legacy, *typed.get("fields", [])]:
        if "value" not in entry:
            _fail("missing_selector_value", _SELECTOR)
    for flt in monitor.selector_filters:
        _check_filter(flt.field, flt.op, flt.value, typed_field=False)
    if monitor.HasField("selector"):
        for flt in monitor.selector.fields:
            _check_filter(flt.field, flt.op, flt.value, typed_field=True)
        for flt in monitor.selector.attributes:
            if not flt.HasField("value"):
                _fail("missing_selector_value", _SELECTOR)
            _check_filter("attributes." + flt.key, flt.op, flt.value, typed_field=False)


def _check_group(monitor: pb.OnlineEvaluation) -> None:
    if monitor.scope == pb.MONITOR_SCOPE_TRACE:
        if monitor.HasField("group"):
            _fail("invalid_group", _GROUP)
        return
    if monitor.HasField("budget"):
        _fail("group_budget_unsupported", "evals[].monitor.budget")
    if not monitor.HasField("group"):
        _fail("invalid_group", _GROUP)
    group = monitor.group
    key_type = group.by.WhichOneof("key")
    if key_type == "field":
        key = group.by.field
    elif key_type == "attribute_key" and group.by.attribute_key:
        key = "attributes." + group.by.attribute_key
    else:
        _fail("invalid_group_key", "evals[].monitor.group.by")
    if key.startswith("attributes."):
        attribute = key[11:]
        valid = bool(attribute) and len(attribute) <= 256 and not _unsafe(attribute)
    else:
        valid = bool(key) and not key.startswith("resource_attributes.") and not _unsafe(key)
    if not valid:
        _fail("invalid_group_key", "evals[].monitor.group.by")
    minimum = group.min_traces if group.HasField("min_traces") else 2
    maximum = group.max_traces if group.HasField("max_traces") else 64
    timeout = group.idle_timeout_seconds if group.HasField("idle_timeout_seconds") else 300
    if not 2 <= minimum <= maximum <= 64 or not 1 <= timeout <= 1800:
        _fail("invalid_group_policy", _GROUP)


def _check_monitor(monitor: pb.OnlineEvaluation, raw: dict) -> None:
    if monitor.scope not in (pb.MONITOR_SCOPE_TRACE, pb.MONITOR_SCOPE_GROUP):
        _fail("unsupported_scope", "evals[].monitor.scope")
    if not monitor.HasField("sampling_percentage") or not math.isfinite(monitor.sampling_percentage):
        _fail("invalid_sampling", "evals[].monitor.samplingPercentage")
    if not 0 <= monitor.sampling_percentage <= 100:
        _fail("invalid_sampling", "evals[].monitor.samplingPercentage")
    _check_group(monitor)
    if monitor.HasField("budget"):
        amount = monitor.budget.amount_usd
        whole, _, fraction = amount.partition(".")
        if not _AMOUNT.fullmatch(amount) or len(whole) + len(fraction) > 20 or len(whole.lstrip("0")) > 11:
            _fail("invalid_budget", "evals[].monitor.budget.amountUsd")
    _check_selector(monitor, raw)


def _repository_path(directory: str, ref: str) -> str:
    if not ref or "\\" in ref or ":" in ref or PureWindowsPath(ref).drive or posixpath.isabs(ref):
        _fail("invalid_repository_path", _MONITOR_SETS)
    path = posixpath.normpath(posixpath.join(directory, ref))
    if path in (".", "..") or path.startswith("../") or len(path) > 512 or any(ord(c) < 32 for c in path):
        _fail("invalid_repository_path", _MONITOR_SETS)
    return path


def _check_known_fields(value: dict, message_type: type, path: str) -> None:
    fields = message_type.DESCRIPTOR.fields
    names = {name for field in fields for name in (field.name, field.json_name)}
    if any(not isinstance(key, str) or key not in names for key in value):
        _fail("invalid_schema", path, reason="Unknown field")


def _selected_input(raw: dict, evaluation_id: str) -> dict:
    if not isinstance(raw, dict) or not isinstance(evaluation_id, str) or not evaluation_id.strip():
        _fail("invalid_selection", "evals[].identifier")
    _check_known_fields(raw, pb.AgentEvaluationConfiguration, "configuration")
    evals = raw.get("evals", [])
    if not isinstance(evals, list):
        _fail("invalid_schema", "evals", reason="Expected a list")
    matches = [ev for ev in evals if isinstance(ev, dict) and ev.get("identifier") == evaluation_id]
    if not matches:
        _fail("evaluation_unavailable", "evals[].identifier")
    if len(matches) != 1:
        _fail("duplicate_evaluation_identifier", "evals[].identifier")
    ev = matches[0]
    _check_known_fields(ev, pb.Evaluation, "evals[]")
    if "monitor" not in ev:
        _fail("monitor_unavailable", "evals[].monitor")
    selected = {key: ev[key] for key in ("identifier", "name", "monitor") if key in ev}
    monitor = ev["monitor"]
    own_refs = isinstance(monitor, dict) and bool(monitor.get("metricSets") or monitor.get("metric_sets"))
    shared_keys = [key for key in ("metricSets", "metric_sets") if key in ev]
    if own_refs and len(shared_keys) > 1:
        # Unselected, ambiguous shared references are unknown test dependencies.
        selected["metricSets"] = ["\x00"]
    else:
        for key in shared_keys:
            value = ev[key]
            # Unselected shared references may be needed only to determine
            # whether all test metrics are visible to the resolver.
            selected[key] = (
                value
                if not own_refs or isinstance(value, list) and all(isinstance(x, str) for x in value)
                else ["\x00"]
            )
    if "test" in ev:
        test = ev["test"]
        if isinstance(test, dict):
            refs = {key: test[key] for key in ("metricSets", "metric_sets") if key in test}
            if len(refs) > 1 or any(
                not isinstance(v, list) or any(not isinstance(x, str) for x in v) for v in refs.values()
            ):
                refs = {"metricSets": ["\x00"]}
            selected["test"] = refs
        else:
            selected["test"] = {"metricSets": ["\x00"]}
    for name, test_keys in (
        ("metricSettings", ("testOverrideThreshold", "test_override_threshold")),
        ("llmSettings", ("testOverrideLlmConfig", "test_override_llm_config")),
    ):
        snake = "metric_settings" if name == "metricSettings" else "llm_settings"
        for source in (name, snake):
            if source in ev:
                settings = ev[source]
                selected[source] = (
                    {
                        k: {field: value for field, value in v.items() if field not in test_keys}
                        if isinstance(v, dict)
                        else v
                        for k, v in settings.items()
                    }
                    if isinstance(settings, dict)
                    else settings
                )
    agent = raw.get("agent")
    if isinstance(agent, dict):
        _check_known_fields(agent, pb.Agent, "agent")
        agent = {key: agent[key] for key in ("identifier", "name") if key in agent}
    result = {key: raw[key] for key in ("apiVersion", "api_version", "kind") if key in raw}
    if "agent" in raw:
        result["agent"] = agent
    result["evals"] = [selected]
    return result


def validate_selected_monitor_configuration(
    raw: dict, *, evaluation_id: str, agent_path: str, metric_sets: dict[str, pb.MetricSet]
) -> None:
    """Check selected monitor rules only, raising static diagnostics.

    Select exactly one evaluation by ID. ``agent_path`` is a normalized
    repository-relative file path; ``metric_sets`` maps normalized paths to
    decoded sets. Unrelated evaluations and test dependencies are not checked.
    Test set references are consulted only for unknown monitor-override visibility.
    Success does not validate invocation, suites, test mode, connector identity,
    metric admission, resource availability, source provenance, or other monitors.
    """
    selected_raw = _selected_input(raw, evaluation_id)
    schema_error = None
    try:
        config = decode_agent_configuration(selected_raw)
    except AgentConfigError as exc:
        schema_error = _schema_failure(exc)
    if schema_error is not None:
        # Suppressing a traceback is not enough: raising inside the handler
        # would retain the unsanitized exception in __context__.
        raise schema_error from None
    if not isinstance(agent_path, str):
        _fail("invalid_repository_path", "agentPath")
    try:
        normalized_agent = _repository_path("", agent_path)
    except MonitorValidationError:
        raise MonitorValidationError("invalid_repository_path", "agentPath") from None
    if agent_path != normalized_agent:
        _fail("invalid_repository_path", "agentPath")
    if not isinstance(metric_sets, dict):
        _fail("invalid_dependencies", _METRIC_SETS)
    if config.api_version != _AGENT_CONFIG_API_VERSION:
        _fail("unsupported_api_version", "apiVersion")
    if config.kind != "AgentEvaluationConfiguration":
        _fail("invalid_agent_kind", "kind")
    if not config.HasField("agent") or not config.agent.identifier or not config.agent.name:
        _fail("invalid_agent", "agent")
    ev = config.evals[0]
    if not ev.identifier.strip() or not ev.name:
        _fail("invalid_evaluation", "evals[]")
    _check_monitor(ev.monitor, selected_raw["evals"][0]["monitor"])
    refs = resolve_metric_set_references(ev, "monitor")
    if not refs:
        _fail("metric_set_unavailable", _MONITOR_SETS)
    paths = [_repository_path(posixpath.dirname(agent_path), ref) for ref in refs]
    if len(set(paths)) != len(paths):
        _fail("duplicate_metric_set_path", _MONITOR_SETS)
    if len(paths) > 100:
        _fail("too_many_dependencies", "evals")
    selected = [metric_sets.get(path) for path in paths]
    if any(not isinstance(item, pb.MetricSet) for item in selected):
        _fail("metric_set_unavailable", _METRIC_SETS)
    for item in selected:
        if not item.identifier or not item.name or any(not metric.name for metric in item.metrics):
            _fail("invalid_metric_set", _METRIC_SETS)
    try:
        resolve_monitor_metrics(ev, selected)
    except MonitorMetricResolutionError as exc:
        # The resolver's codes are a static vocabulary. Do not propagate
        # its path or exception text into this entry point's diagnostics.
        path = _MONITOR_SETS if exc.code == "duplicate_metric_set_path" else _METRIC_SETS
        raise MonitorValidationError(exc.code, path) from None
