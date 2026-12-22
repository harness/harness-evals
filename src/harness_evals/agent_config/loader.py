"""Safe, schema-only decoding and file references for agent configurations.

These functions do not validate mode-specific or managed-service policy. In
particular, successful decoding is not authorization or scoring readiness.
"""

from __future__ import annotations

import copy
import json
import math
import posixpath
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from google.protobuf import json_format
from google.protobuf.descriptor import Descriptor, FieldDescriptor
from google.protobuf.message import Message

from harness_evals.agent_config import agent_evaluation_configuration_pb2 as pb


class AgentConfigError(ValueError):
    """A configuration error with a safe code and optional schema field path."""

    def __init__(self, message: str, *, code: str = "invalid_schema", path: str | None = None) -> None:
        super().__init__(f"{path}: {message}" if path else message)
        self.code = code
        self.path = path


class _ConfigYamlLoader(yaml.SafeLoader):
    def get_single_data(self) -> Any:
        node = self.get_single_node()
        if node is None:
            return None
        pending = [node]
        seen: set[int] = set()
        while pending:
            current = pending.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            if isinstance(current, yaml.MappingNode):
                keys: set[str] = set()
                for key, value in current.value:
                    if key.tag != "tag:yaml.org,2002:merge":
                        if key.tag != "tag:yaml.org,2002:str":
                            raise AgentConfigError("YAML mapping keys must be strings", code="invalid_yaml")
                        if key.value in keys:
                            raise AgentConfigError("YAML contains a duplicate mapping key", code="duplicate_yaml_key")
                        keys.add(key.value)
                    pending.extend((key, value))
            elif isinstance(current, yaml.SequenceNode):
                pending.extend(current.value)
        return self.construct_document(node)


def load_config_yaml(content: str) -> dict[str, Any]:
    """Load a YAML mapping, allowing aliases and merge-key overrides."""
    if not isinstance(content, str):
        raise AgentConfigError("Expected a YAML document", code="invalid_yaml")
    try:
        raw = yaml.load(content, Loader=_ConfigYamlLoader)
    except AgentConfigError:
        raise
    except (yaml.YAMLError, UnicodeError, ValueError, OverflowError, RecursionError):
        raise AgentConfigError("Expected one valid YAML document", code="invalid_yaml") from None
    if not isinstance(raw, dict):
        raise AgentConfigError("Expected a YAML mapping", code="invalid_yaml")
    return raw


def _check_bounds(raw: Any) -> None:
    pending = [(raw, False)]
    active: set[int] = set()
    while pending:
        value, exiting = pending.pop()
        if not isinstance(value, (dict, list)):
            continue
        if exiting:
            active.remove(id(value))
            continue
        if id(value) in active:
            raise AgentConfigError("Configuration contains recursive values")
        active.add(id(value))
        pending.append((value, True))
        pending.extend((child, False) for child in (value.values() if isinstance(value, dict) else value))


def _check_struct(raw: dict[str, Any], path: str) -> None:
    pending: list[Any] = [raw]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise AgentConfigError("Expected string mapping keys", path=path)
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, float) and not math.isfinite(value):
            raise AgentConfigError("Expected finite JSON values", path=path)
        elif value is not None and not isinstance(value, (str, int, float, bool)):
            raise AgentConfigError("Expected JSON values", path=path)


def _check_field(value: Any, field: FieldDescriptor, path: str) -> None:
    if field.type == FieldDescriptor.TYPE_MESSAGE:
        if not isinstance(value, dict):
            raise AgentConfigError("Expected a mapping", path=path)
        if field.message_type.full_name == "google.protobuf.Struct":
            _check_struct(value, path)
        else:
            _check_message(value, field.message_type, path)
    elif field.type == FieldDescriptor.TYPE_STRING:
        if not isinstance(value, str):
            raise AgentConfigError("Expected a string", path=path)
    elif field.type == FieldDescriptor.TYPE_BOOL:
        if not isinstance(value, bool):
            raise AgentConfigError("Expected a boolean", path=path)
    elif field.type == FieldDescriptor.TYPE_UINT32:
        if type(value) is not int or not 0 <= value < 2**32:
            raise AgentConfigError("Expected an unsigned 32-bit integer", path=path)
    elif field.type == FieldDescriptor.TYPE_DOUBLE:
        if type(value) not in (int, float) or not -math.inf < value < math.inf:
            raise AgentConfigError("Expected a finite number", path=path)
    elif field.type == FieldDescriptor.TYPE_ENUM:
        valid = (isinstance(value, str) and value in field.enum_type.values_by_name) or (
            type(value) is int and value in field.enum_type.values_by_number
        )
        if not valid:
            raise AgentConfigError("Unsupported enum value", path=path)


def _check_message(raw: dict[str, Any], descriptor: Descriptor, path: str = "") -> None:
    seen_fields: set[str] = set()
    seen_oneofs: set[str] = set()
    for key, value in raw.items():
        field = (
            descriptor.fields_by_name.get(key) or descriptor.fields_by_camelcase_name.get(key)
            if isinstance(key, str)
            else None
        )
        if field is None:
            raise AgentConfigError("Unknown field", path=path or None)
        field_path = f"{path}.{field.json_name}" if path else field.json_name
        if field.name in seen_fields:
            raise AgentConfigError("Field is supplied more than once", path=field_path)
        seen_fields.add(field.name)
        if field.containing_oneof is not None:
            oneof = field.containing_oneof.name
            if oneof in seen_oneofs:
                raise AgentConfigError("Fields in a oneof are mutually exclusive", path=field_path)
            seen_oneofs.add(oneof)
        if field.message_type is not None and field.message_type.GetOptions().map_entry:
            if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
                raise AgentConfigError("Expected a mapping with string keys", path=field_path)
            for item in value.values():
                _check_field(item, field.message_type.fields_by_name["value"], f"{field_path}[]")
        elif field.is_repeated:
            if not isinstance(value, list):
                raise AgentConfigError("Expected a list", path=field_path)
            for index, item in enumerate(value):
                _check_field(item, field, f"{field_path}[{index}]")
        else:
            _check_field(value, field, field_path)


def _enum_shorthand(value: Any, enum: Any, prefix: str) -> Any:
    if not isinstance(value, str) or value in enum.DESCRIPTOR.values_by_name:
        return value
    candidate = f"{prefix}{value.upper()}"
    return candidate if candidate in enum.DESCRIPTOR.values_by_name else value


def _normalize_enums(raw: dict[str, Any]) -> dict[str, Any]:
    raw = copy.deepcopy(raw)
    evals = raw.get("evals")
    for ev in evals if isinstance(evals, list) else ():
        if not isinstance(ev, dict):
            continue
        test = ev.get("test")
        dataset = test.get("dataset") if isinstance(test, dict) else None
        if isinstance(dataset, dict):
            for key in ("conversationMode", "conversation_mode"):
                if key in dataset:
                    dataset[key] = _enum_shorthand(dataset[key], pb.ConversationMode, "CONVERSATION_MODE_")
        monitor = ev.get("monitor")
        if not isinstance(monitor, dict):
            continue
        if "scope" in monitor:
            monitor["scope"] = _enum_shorthand(monitor["scope"], pb.MonitorScope, "MONITOR_SCOPE_")
        filters = [monitor.get("selectorFilters"), monitor.get("selector_filters")]
        selector = monitor.get("selector")
        if isinstance(selector, dict):
            filters.extend((selector.get("fields"), selector.get("attributes")))
        for predicates in filters:
            for predicate in predicates if isinstance(predicates, list) else ():
                if isinstance(predicate, dict) and "op" in predicate:
                    predicate["op"] = _enum_shorthand(predicate["op"], pb.FilterOperator, "FILTER_OPERATOR_")
    return raw


def _decode(raw: dict[str, Any], message: Message, *, normalize_enums: bool = False) -> Message:
    if not isinstance(raw, dict):
        raise AgentConfigError("Expected a mapping")
    try:
        _check_bounds(raw)
        data = _normalize_enums(raw) if normalize_enums else raw
        _check_message(data, message.DESCRIPTOR)
        json_format.ParseDict(data, message, ignore_unknown_fields=False)
    except AgentConfigError:
        raise
    except (json_format.ParseError, TypeError, ValueError, OverflowError, RecursionError):
        pass
    else:
        return message
    # Raise outside the handler so parser errors containing authored values
    # cannot be reached through the sanitized exception's __context__.
    raise AgentConfigError("Invalid value in configuration") from None


_HARNESS_REF = re.compile(r"(?:(?:account|org)\.)?[A-Za-z_][A-Za-z0-9_$]{0,127}")


def validate_harness_bindings(agent: pb.Agent) -> None:
    if agent.HasField("harness") and not _HARNESS_REF.fullmatch(agent.harness.service_ref):
        raise AgentConfigError("Invalid scoped Harness identifier", path="agent.harness.serviceRef")
    seen: set[str] = set()
    for environment in agent.environments.values():
        if not environment.HasField("harness"):
            continue
        path = "agent.environments[].harness.environmentRef"
        ref = environment.harness.environment_ref
        if not _HARNESS_REF.fullmatch(ref):
            raise AgentConfigError("Invalid scoped Harness identifier", path=path)
        if ref in seen:
            raise AgentConfigError("Harness environment is already mapped on this agent", path=path)
        if agent.HasField("precomputed"):
            raise AgentConfigError("Precomputed agents cannot map Harness environments", path=path)
        seen.add(ref)


def decode_agent_configuration(raw: dict[str, Any]) -> pb.AgentEvaluationConfiguration:
    """Decode fields and validate Harness bindings; callers must still validate the requested mode."""
    config = _decode(raw, pb.AgentEvaluationConfiguration(), normalize_enums=True)
    validate_harness_bindings(config.agent)
    return config


def decode_metric_set(raw: dict[str, Any]) -> pb.MetricSet:
    """Decode metric-set fields without constructing or executing metrics."""
    return _decode(raw, pb.MetricSet())


def resolve_metric_set_references(ev: pb.Evaluation, mode: Literal["test", "monitor"]) -> list[str]:
    """Return mode-specific references in authored order; an empty override inherits."""
    if mode == "test":
        if ev.HasField("test"):
            return list(ev.test.metric_sets or ev.metric_sets)
        return [] if ev.HasField("monitor") else list(ev.metric_sets)
    if mode == "monitor":
        return list(ev.monitor.metric_sets or ev.metric_sets) if ev.HasField("monitor") else []
    raise ValueError("Unsupported evaluation mode")


MonitorMetricResolutionCode = Literal[
    "duplicate_metric_set_path",
    "metric_set_unavailable",
    "invalid_monitor_metric_identifier",
    "unsupported_metric_type",
    "invalid_metric_kind",
    "invalid_metric_threshold",
    "invalid_metric_weight",
    "invalid_monitor_judge_override",
    "invalid_metric_configuration",
    "unknown_metric_override",
]


class MonitorMetricResolutionError(AgentConfigError):
    """A static, payload-free monitor metric resolution error."""

    def __init__(
        self, code: MonitorMetricResolutionCode, *, path: Literal["metricSets", "monitor.metricSets"] = "metricSets"
    ) -> None:
        super().__init__("Monitor metric resolution failed", code=code, path=path)


@dataclass(frozen=True)
class ResolvedMonitorMetric:
    """Effective authored inputs, not an admitted or executable metric."""

    label: str
    name: str
    type: str
    kind: str
    threshold: float
    weight: float
    config_json: str
    output_path: str | None = None

    def config(self) -> dict[str, Any]:
        """Return a fresh copy of the effective configuration."""
        return json.loads(self.config_json)


def resolve_monitor_metrics(
    ev: pb.Evaluation, metric_sets: Sequence[pb.MetricSet]
) -> tuple[ResolvedMonitorMetric, ...]:
    """Resolve supplied monitor sets in selected-reference order without I/O.

    The caller supplies one decoded set for each selected reference. This is
    not mode validation, metric normalization, admission, or scoring.
    """
    monitor_refs = resolve_metric_set_references(ev, "monitor")
    normalized_refs = [posixpath.normpath(ref) for ref in monitor_refs]
    if len(set(normalized_refs)) != len(normalized_refs):
        raise MonitorMetricResolutionError("duplicate_metric_set_path", path="monitor.metricSets")
    if len(metric_sets) != len(monitor_refs) or not metric_sets or any(not item.metrics for item in metric_sets):
        raise MonitorMetricResolutionError("metric_set_unavailable")

    metric_types = {
        pb.METRIC_TYPE_HEURISTIC: "heuristic",
        pb.METRIC_TYPE_LLM: "llm",
        pb.METRIC_TYPE_CODE: "code",
        pb.METRIC_TYPE_COMPOSITE: "composite",
    }
    seen: set[str] = set()
    resolved: list[ResolvedMonitorMetric] = []
    for metric_set in metric_sets:
        for metric in metric_set.metrics:
            if not metric.identifier.strip() or metric.identifier in seen:
                raise MonitorMetricResolutionError("invalid_monitor_metric_identifier")
            seen.add(metric.identifier)
            metric_type = metric_types.get(metric.type)
            if metric_type is None:
                raise MonitorMetricResolutionError("unsupported_metric_type")
            try:
                raw = json_format.MessageToDict(metric)
            except (json_format.SerializeToJsonError, TypeError, ValueError, OverflowError, RecursionError):
                raise MonitorMetricResolutionError("invalid_metric_configuration") from None
            config = raw.get("config", {})
            kind = config.get("kind")
            if not isinstance(kind, str) or not kind.strip():
                raise MonitorMetricResolutionError("invalid_metric_kind")
            threshold = raw.get("threshold", config.get("threshold"))
            settings = ev.metric_settings.get(metric.identifier)
            if settings is not None and settings.HasField("monitor_override_threshold"):
                threshold = settings.monitor_override_threshold
            if threshold is None:
                threshold = 0.8
            if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise MonitorMetricResolutionError("invalid_metric_threshold")
            weight = raw.get("weight", 1.0)
            if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
                raise MonitorMetricResolutionError("invalid_metric_weight")

            judge = raw.get("llmConfig")
            judge_settings = ev.llm_settings.get(metric.identifier)
            if judge_settings is not None and judge_settings.HasField("monitor_override_llm_config"):
                judge = json_format.MessageToDict(judge_settings.monitor_override_llm_config)
            if judge is not None:
                if metric_type != "llm" or not judge.get("connectorRef"):
                    raise MonitorMetricResolutionError("invalid_monitor_judge_override")
                for field in ("model", "llm_connector_ref", "llmConfig"):
                    config.pop(field, None)
                config["llm_config"] = {"connector_ref": judge["connectorRef"]}
                if "model" in judge:
                    config["llm_config"]["model"] = judge["model"]
            try:
                config_json = json.dumps(
                    config, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
                )
            except (TypeError, ValueError, OverflowError, RecursionError):
                raise MonitorMetricResolutionError("invalid_metric_configuration") from None
            resolved.append(
                ResolvedMonitorMetric(
                    metric.identifier, metric.name, metric_type, kind, float(threshold), float(weight), config_json
                )
            )

    test_refs = resolve_metric_set_references(ev, "test")
    monitor_keys = {
        key for key, settings in ev.metric_settings.items() if settings.HasField("monitor_override_threshold")
    } | {key for key, settings in ev.llm_settings.items() if settings.HasField("monitor_override_llm_config")}
    if monitor_keys - seen and {posixpath.normpath(ref) for ref in test_refs}.issubset(normalized_refs):
        raise MonitorMetricResolutionError("unknown_metric_override")
    return tuple(resolved)


def resolve_relative_file(root: Path, declaring_file: Path, reference: str, *, field_path: str) -> Path:
    """Resolve one existing file inside a source root without exposing the reference."""

    def invalid() -> AgentConfigError:
        return AgentConfigError("Use a relative file within the source root", code="invalid_reference", path=field_path)

    try:
        if (
            not isinstance(reference, str)
            or not reference
            or "\\" in reference
            or "\x00" in reference
            or Path(reference).is_absolute()
            or PureWindowsPath(reference).drive
            or urlsplit(reference).scheme
        ):
            raise invalid()
        resolved_root = root.resolve(strict=True)
        source = declaring_file.resolve(strict=True)
        if not source.is_relative_to(resolved_root) or not source.is_file():
            raise invalid()
        target = (source.parent / reference).resolve(strict=True)
        if not target.is_relative_to(resolved_root) or not target.is_file():
            raise invalid()
        return target
    except (OSError, RuntimeError, ValueError):
        raise invalid() from None
