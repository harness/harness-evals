from __future__ import annotations

import copy
import traceback

import pytest

from harness_evals.agent_config import AgentConfigError, decode_agent_configuration, decode_metric_set
from harness_evals.agent_config.monitor_validation import (
    MonitorValidationError,
    validate_selected_monitor_configuration,
)

pytestmark = pytest.mark.unit


def _config():
    return {
        "apiVersion": "harness.ai.evals.config/v1alpha1",
        "kind": "AgentEvaluationConfiguration",
        "agent": {"identifier": "agent", "name": "Agent"},
        "evals": [
            {
                "identifier": "monitor",
                "name": "Monitor",
                "metricSets": ["../sets/shared.yaml"],
                "monitor": {"scope": "trace", "samplingPercentage": 0, "enabled": False},
            }
        ],
    }


def _set(label="latency"):
    return decode_metric_set(
        {
            "identifier": "set",
            "name": "Set",
            "metrics": [
                {
                    "identifier": label,
                    "name": "Latency",
                    "type": "METRIC_TYPE_HEURISTIC",
                    "config": {"kind": "latency"},
                }
            ],
        }
    )


def _validate(raw, sets=None, agent_path="agents/agent.yaml"):
    validate_selected_monitor_configuration(
        raw,
        evaluation_id="monitor",
        agent_path=agent_path,
        metric_sets={"sets/shared.yaml": _set()} if sets is None else sets,
    )


def _error(raw, code, path, sets=None, agent_path="agents/agent.yaml", reason=None):
    with pytest.raises(MonitorValidationError) as caught:
        _validate(raw, sets, agent_path)
    error = caught.value
    assert (error.code, error.path, str(error)) == (code, path, "Monitor configuration check failed")
    assert "sensitive-value" not in repr(error)
    if reason is not None:
        assert error.reason == reason
    return error


def test_presence_overrides_and_monitor_only_dependencies_without_io(monkeypatch):
    raw = _config()
    ev = raw["evals"][0]
    ev["test"] = {"dataset": {"itemsPath": "../../missing"}, "metricSets": ["../sets/offline.yaml"]}
    ev["monitor"]["metricSets"] = ["../sets/online.yaml"]
    ev["metricSettings"] = {
        "latency": {"testOverrideThreshold": 0.9, "monitorOverrideThreshold": 0},
        "unseen": {"testOverrideThreshold": 0.7, "monitorOverrideThreshold": 0.1},
    }
    ev["llmSettings"] = {"unseen": {"testOverrideLlmConfig": {"connectorRef": "test-only"}}}
    sets = {"sets/online.yaml": _set()}
    before = copy.deepcopy(raw), sets["sets/online.yaml"].SerializeToString()

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected I/O")

    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr("socket.create_connection", forbidden)
    _validate(raw, sets)
    assert (raw, sets["sets/online.yaml"].SerializeToString()) == before


@pytest.mark.parametrize("selection", [None, []])
def test_empty_monitor_selection_inherits_shared_sets(selection):
    raw = _config()
    if selection is not None:
        raw["evals"][0]["monitor"]["metricSets"] = selection
    _validate(raw)


@pytest.mark.parametrize("sampling", [0, 100, 17.5])
def test_sampling_and_false_are_present(sampling):
    raw = _config()
    raw["evals"][0]["monitor"]["samplingPercentage"] = sampling
    _validate(raw)


@pytest.mark.parametrize("sampling", [None, -1, 101, float("nan"), float("inf")])
def test_missing_or_invalid_sampling(sampling):
    raw = _config()
    monitor = raw["evals"][0]["monitor"]
    if sampling is None:
        del monitor["samplingPercentage"]
    else:
        monitor["samplingPercentage"] = sampling
    code = (
        "invalid_schema" if sampling is not None and not -float("inf") < sampling < float("inf") else "invalid_sampling"
    )
    _error(raw, code, "evals[].monitor.samplingPercentage")


@pytest.mark.parametrize("form", ["fields", "legacy", "attributes"])
def test_selector_empty_value_is_distinct_from_missing(form):
    raw = _config()
    monitor = raw["evals"][0]["monitor"]
    item = {"op": "eq", "value": ""}
    if form == "attributes":
        item["key"] = "test.key"
        monitor["selector"] = {"attributes": [item]}
    elif form == "legacy":
        item["field"] = "attributes.test.key"
        monitor["selector_filters"] = [item]
    else:
        item["field"] = "service_name"
        monitor["selector"] = {"fields": [item]}
    _validate(raw)
    del item["value"]
    _error(raw, "missing_selector_value", "evals[].monitor.selector")


@pytest.mark.parametrize(
    "selector",
    [
        {"fields": [{"field": "attributes.good", "op": "eq", "value": "x"}]},
        {"fields": [{"field": "secret", "op": "eq", "value": "sensitive-value"}]},
        {"fields": [{"field": "name", "op": "FILTER_OPERATOR_UNSPECIFIED", "value": "x"}]},
        {"attributes": [{"key": "unsafe key", "op": "eq", "value": "x"}]},
        {"attributes": [{"key": "ok", "op": "ne", "value": "bad'quote"}]},
        {"attributes": [{"key": "ok", "op": "eq", "value": "bad\ncontrol"}]},
    ],
)
def test_selector_invalid_field_operator_key_or_value(selector):
    raw = _config()
    raw["evals"][0]["monitor"]["selector"] = selector
    _error(raw, "invalid_selector", "evals[].monitor.selector")


def test_no_positive_filter_required_and_empty_forms_conflict():
    raw = _config()
    raw["evals"][0]["monitor"]["selector"] = {"attributes": [{"key": "region", "op": "ne", "value": "west"}]}
    _validate(raw)
    raw["evals"][0]["monitor"]["selectorFilters"] = []
    _error(raw, "conflicting_selectors", "evals[].monitor.selector")


@pytest.mark.parametrize("scope", ["MONITOR_SCOPE_UNSPECIFIED", "span"])
def test_unsupported_scope(scope):
    raw = _config()
    raw["evals"][0]["monitor"]["scope"] = scope
    code, path = (
        ("invalid_schema", "evals[].monitor.scope")
        if scope == "span"
        else ("unsupported_scope", "evals[].monitor.scope")
    )
    _error(raw, code, path)


@pytest.mark.parametrize("amount", ["0", "00000000000.000000000", "99999999999.123456789"])
def test_trace_budget_valid(amount):
    raw = _config()
    raw["evals"][0]["monitor"]["budget"] = {"amountUsd": amount}
    _validate(raw)


@pytest.mark.parametrize("amount", ["", "-1", "1e2", "1.1234567890", "100000000000", "000000000000000000000"])
def test_invalid_budget(amount):
    raw = _config()
    raw["evals"][0]["monitor"]["budget"] = {"amountUsd": amount}
    _error(raw, "invalid_budget", "evals[].monitor.budget.amountUsd")


def test_numeric_budget_is_not_coerced():
    raw = _config()
    raw["evals"][0]["monitor"]["budget"] = {"amountUsd": 0}
    _error(raw, "invalid_schema", "evals[].monitor.budget.amountUsd", reason="Expected a string")


def test_group_settings_defaults_and_explicit_false():
    raw = _config()
    raw["evals"][0]["monitor"].update(
        {"scope": "group", "group": {"by": {"attributeKey": "session.id"}, "rescoreOnNewActivity": False}}
    )
    _validate(raw)
    raw["evals"][0]["monitor"]["group"] = {
        "by": {"field": "session_id"},
        "minTraces": 64,
        "maxTraces": 64,
        "idleTimeoutSeconds": 1800,
    }
    _validate(raw)


@pytest.mark.parametrize("field", ["status_message", "trace_id", "start_timestamp"])
def test_group_accepts_bare_columns(field):
    raw = _config()
    raw["evals"][0]["monitor"].update({"scope": "group", "group": {"by": {"field": field}}})
    _validate(raw)


@pytest.mark.parametrize("form", ["field", "attributeKey"])
@pytest.mark.parametrize("attribute", ["gen_ai.input", "gen_ai.output.messages", "GEN_AI.PROMPT.0.content"])
def test_group_accepts_trace_attribute_keys(form, attribute):
    raw = _config()
    key = "attributes." + attribute if form == "field" else attribute
    raw["evals"][0]["monitor"].update({"scope": "group", "group": {"by": {form: key}}})
    _validate(raw)


@pytest.mark.parametrize("form", ["field", "attributeKey"])
@pytest.mark.parametrize("attribute", ["x", "gen_ai.prompted", "gen_ai.prompt_extra", "literal key/é", "x" * 256])
def test_group_accepts_compatible_literal_attribute_keys(form, attribute):
    raw = _config()
    key = "attributes." + attribute if form == "field" else attribute
    raw["evals"][0]["monitor"].update({"scope": "group", "group": {"by": {form: key}}})
    _validate(raw)


@pytest.mark.parametrize("form", ["field", "attributeKey"])
@pytest.mark.parametrize("attribute", ["x" * 257, "quoted'key", 'quoted"key', "back\\slash", "control\nkey"])
def test_group_rejects_unsafe_or_overlong_attribute_keys(form, attribute):
    raw = _config()
    key = "attributes." + attribute if form == "field" else attribute
    raw["evals"][0]["monitor"].update({"scope": "group", "group": {"by": {form: key}}})
    _error(raw, "invalid_group_key", "evals[].monitor.group.by")


@pytest.mark.parametrize(
    ("change", "code", "path"),
    [
        ({"group": None}, "invalid_group", "evals[].monitor.group"),
        ({"group": {"by": {"field": "resource_attributes.x"}}}, "invalid_group_key", "evals[].monitor.group.by"),
        ({"group": {"by": {"attributeKey": ""}}}, "invalid_group_key", "evals[].monitor.group.by"),
        ({"group": {"by": {"field": "session_id"}, "minTraces": 0}}, "invalid_group_policy", "evals[].monitor.group"),
        ({"group": {"by": {"field": "session_id"}, "maxTraces": 1}}, "invalid_group_policy", "evals[].monitor.group"),
        (
            {"group": {"by": {"field": "session_id"}, "idleTimeoutSeconds": 0}},
            "invalid_group_policy",
            "evals[].monitor.group",
        ),
        ({"budget": {"amountUsd": "0"}}, "group_budget_unsupported", "evals[].monitor.budget"),
    ],
)
def test_group_rejects_invalid_policy(change, code, path):
    raw = _config()
    monitor = raw["evals"][0]["monitor"]
    monitor.update({"scope": "group", "group": {"by": {"field": "session_id"}}})
    if change == {"group": None}:
        del monitor["group"]
    else:
        monitor.update(change)
    _error(raw, code, path)


def test_trace_cannot_contain_group():
    raw = _config()
    raw["evals"][0]["monitor"]["group"] = {}
    _error(raw, "invalid_group", "evals[].monitor.group")


@pytest.mark.parametrize(
    "ref", ["../../outside", "/absolute", "C:/path", "https://example/x", "../a\\b", "../bad\x00x"]
)
def test_invalid_monitor_reference_is_never_echoed(ref):
    raw = _config()
    raw["evals"][0]["monitor"]["metricSets"] = [ref]
    _error(raw, "invalid_repository_path", "evals[].monitor.metricSets")


def test_normalized_duplicate_paths_and_missing_dependencies():
    raw = _config()
    raw["evals"][0]["monitor"]["metricSets"] = ["../sets/shared.yaml", "../sets/./shared.yaml"]
    _error(raw, "duplicate_metric_set_path", "evals[].monitor.metricSets")
    raw["evals"][0]["monitor"]["metricSets"] = ["../sets/sensitive-value.yaml"]
    _error(raw, "metric_set_unavailable", "evals[].metricSets")


def test_flattened_metric_identifier_uniqueness_and_empty_sets():
    raw = _config()
    raw["evals"][0]["monitor"]["metricSets"] = ["../sets/a", "../sets/b"]
    sets = {"sets/a": _set(), "sets/b": _set()}
    _error(raw, "invalid_monitor_metric_identifier", "evals[].metricSets", sets)
    sets["sets/b"].ClearField("metrics")
    _error(raw, "metric_set_unavailable", "evals[].metricSets", sets)


def test_mode_isolation_and_unknown_monitor_override_visibility():
    raw = _config()
    ev = raw["evals"][0]
    ev["test"] = {"metricSets": ["../sets/test-only.yaml"]}
    ev["metricSettings"] = {"unseen": {"monitorOverrideThreshold": 0}}
    raw["evals"].append({"identifier": "test", "name": "Test", "test": {"metricSets": ["../../outside"]}})
    _validate(raw)
    ev["test"]["metricSets"] = ["../sets/./shared.yaml"]
    _error(raw, "unknown_metric_override", "evals[].metricSets")
    ev["metricSettings"]["unseen"] = {"testOverrideThreshold": 0}
    _validate(raw)


def test_duplicate_evaluation_identity_across_modes():
    raw = _config()
    raw["evals"].append({"identifier": "monitor", "name": "sensitive-value", "test": {}})
    _error(raw, "duplicate_evaluation_identifier", "evals[].identifier")


def test_static_schema_error_and_nested_metric_data():
    raw = _config()
    raw["evals"][0]["monitor"]["unknown-sensitive-value"] = "sensitive-value"
    _error(raw, "invalid_schema", "evals[].monitor", reason="Unknown field")
    del raw["evals"][0]["monitor"]["unknown-sensitive-value"]
    metric_set = _set()
    metric_set.metrics[0].config["nested"] = {"apiKey": "sensitive-value"}
    _validate(raw, {"sets/shared.yaml": metric_set})


@pytest.mark.parametrize(
    ("selector", "path", "reason"),
    [
        (None, "evals[].monitor.selector", "Expected a mapping"),
        ([], "evals[].monitor.selector", "Expected a mapping"),
        ({"fields": None}, "evals[].monitor.selector.fields", "Expected a list"),
        ({"fields": [None]}, "evals[].monitor.selector.fields[]", "Expected a mapping"),
        ({"fields": ["sensitive-value"]}, "evals[].monitor.selector.fields[]", "Expected a mapping"),
        (
            {"fields": [{"field": "name", "op": "eq", "value": None}]},
            "evals[].monitor.selector.fields[].value",
            "Expected a string",
        ),
        (
            {"attributes": [{"key": "x", "op": "eq", "value": []}]},
            "evals[].monitor.selector.attributes[].value",
            "Expected a string",
        ),
    ],
)
def test_malformed_selector_returns_static_error(selector, path, reason):
    raw = _config()
    raw["evals"][0]["monitor"]["selector"] = selector
    _error(raw, "invalid_schema", path, reason=reason)


@pytest.mark.parametrize(
    ("filters", "path", "reason"),
    [
        (None, "evals[].monitor.selectorFilters", "Expected a list"),
        ({}, "evals[].monitor.selectorFilters", "Expected a list"),
        ([None], "evals[].monitor.selectorFilters[]", "Expected a mapping"),
        (["sensitive-value"], "evals[].monitor.selectorFilters[]", "Expected a mapping"),
        ([{"field": "name", "op": "eq", "value": {}}], "evals[].monitor.selectorFilters[].value", "Expected a string"),
    ],
)
def test_malformed_legacy_selector_returns_static_error(filters, path, reason):
    raw = _config()
    raw["evals"][0]["monitor"]["selectorFilters"] = filters
    _error(raw, "invalid_schema", path, reason=reason)


def test_other_monitors_are_not_decoded_or_loaded():
    raw = _config()
    raw["evals"].append(
        {"identifier": "other", "name": "Other", "monitor": {"selector": {"fields": [None]}, "metricSets": ["missing"]}}
    )
    _validate(raw)
    with pytest.raises(MonitorValidationError) as caught:
        validate_selected_monitor_configuration(
            raw, evaluation_id="other", agent_path="agents/agent.yaml", metric_sets={}
        )
    assert (caught.value.code, caught.value.path) == ("invalid_schema", "evals[].monitor.selector.fields[]")


def test_selecting_different_evaluations_uses_only_their_dependencies():
    raw = _config()
    raw["evals"].append(
        {
            "identifier": "second",
            "name": "Second",
            "monitor": {"scope": "trace", "samplingPercentage": 5, "metricSets": ["../sets/other.yaml"]},
        }
    )
    _validate(raw)
    validate_selected_monitor_configuration(
        raw, evaluation_id="second", agent_path="agents/agent.yaml", metric_sets={"sets/other.yaml": _set()}
    )
    with pytest.raises(MonitorValidationError) as caught:
        validate_selected_monitor_configuration(
            raw, evaluation_id="second", agent_path="agents/agent.yaml", metric_sets={"sets/shared.yaml": _set()}
        )
    assert (caught.value.code, caught.value.path) == ("metric_set_unavailable", "evals[].metricSets")


def test_selection_is_required_and_must_be_unique_monitor():
    raw = _config()
    for selection, code in (("absent", "evaluation_unavailable"), ("", "invalid_selection")):
        with pytest.raises(MonitorValidationError) as caught:
            validate_selected_monitor_configuration(
                raw, evaluation_id=selection, agent_path="agents/agent.yaml", metric_sets={}
            )
        assert (caught.value.code, caught.value.path) == (code, "evals[].identifier")
    raw["evals"][0].pop("monitor")
    _error(raw, "monitor_unavailable", "evals[].monitor")


def test_unrelated_test_shapes_and_overrides_are_not_decoded():
    raw = _config()
    raw["evals"][0]["test"] = {"dataset": "invalid", "metricSets": 3}
    raw["evals"][0]["metricSettings"] = {"latency": {"testOverrideThreshold": "invalid"}}
    raw["evals"][0]["llmSettings"] = {"latency": {"testOverrideLlmConfig": {"model": 7}}}
    _validate(raw)


def test_unknown_selected_override_fields_are_not_silently_dropped():
    raw = _config()
    raw["evals"][0]["metricSettings"] = {"latency": {"monitorOverrideThresholdd": 0}}
    _error(raw, "invalid_schema", "evals[].metricSettings[]", reason="Unknown field")


@pytest.mark.parametrize("location", ["root", "agent", "evaluation"])
def test_unknown_fields_in_selected_packet_are_rejected(location):
    raw = _config()
    target = {"root": raw, "agent": raw["agent"], "evaluation": raw["evals"][0]}[location]
    target["metricSetting"] = {"latency": {"monitorOverrideThreshold": 2}}
    _error(
        raw,
        "invalid_schema",
        {"root": "configuration", "agent": "agent", "evaluation": "evals[]"}[location],
        reason="Unknown field",
    )


@pytest.mark.parametrize(
    ("change", "path", "reason"),
    [
        ({"monitor": {"scope": "sensitive-value"}}, "evals[].monitor.scope", "Unsupported enum value"),
        ({"monitor": {"enabled": "sensitive-value"}}, "evals[].monitor.enabled", "Expected a boolean"),
        (
            {"monitor": {"samplingPercentage": 1, "sampling_percentage": 2}},
            "evals[].monitor.samplingPercentage",
            "Field is supplied more than once",
        ),
        (
            {"metricSettings": {"sensitive-value\nmalicious": {"monitorOverrideThreshold": "sensitive-value"}}},
            "evals[].metricSettings[].monitorOverrideThreshold",
            "Expected a finite number",
        ),
        ({"metricSettings": {"sensitive-value": {"secret-value": 0}}}, "evals[].metricSettings[]", "Unknown field"),
    ],
)
def test_schema_diagnostics_hide_untrusted_names_and_values(change, path, reason):
    raw = _config()
    raw["evals"][0].update(change)
    error = _error(raw, "invalid_schema", path, reason=reason)
    diagnostic = str(error) + repr(error) + error.code + error.path + error.reason
    assert "sensitive-value" not in diagnostic
    assert "secret-value" not in diagnostic
    assert "malicious" not in diagnostic
    assert "sensitive-value" not in "".join(traceback.format_exception(error))


def test_untrusted_decoder_diagnostics_are_not_propagated(monkeypatch):
    def bad_decoder(_raw):
        raise AgentConfigError("sensitive-value", code="sensitive-value", path="evals[0].sensitiveValue")

    monkeypatch.setattr("harness_evals.agent_config.monitor_validation.decode_agent_configuration", bad_decoder)
    error = _error(_config(), "invalid_schema", "configuration", reason="Invalid value in configuration")
    assert "sensitive-value" not in error.reason + error.code + error.path
    assert "sensitive-value" not in "".join(traceback.format_exception(error))
    assert error.__cause__ is None and error.__context__ is None


def test_invalid_unicode_does_not_leak_through_exception_graph():
    raw = _config()
    raw["evals"][0]["llmSettings"] = {
        "sensitive-value": {"monitorOverrideLlmConfig": {"connectorRef": "connector", "model": "\ud800"}}
    }
    with pytest.raises(AgentConfigError) as caught:
        decode_agent_configuration(raw)
    assert caught.value.code == "invalid_schema"
    assert caught.value.__cause__ is None and caught.value.__context__ is None

    error = _error(raw, "invalid_schema", "configuration", reason="Invalid value in configuration")
    assert error.__cause__ is None and error.__context__ is None


def test_unselected_shared_aliases_are_treated_as_unknown_dependencies():
    raw = _config()
    ev = raw["evals"][0]
    ev["monitor"]["metricSets"] = ["../sets/shared.yaml"]
    ev["metric_sets"] = ["../sets/other.yaml"]
    ev["test"] = {}
    ev["metricSettings"] = {"unseen": {"monitorOverrideThreshold": 0.5}}
    _validate(raw)


def test_success_is_not_admission_or_test_validation():
    raw = _config()
    raw["evals"][0]["test"] = {}
    metric_set = _set()
    metric_set.metrics[0].config["kind"] = "unreviewed_metric"
    _validate(raw, {"sets/shared.yaml": metric_set})
