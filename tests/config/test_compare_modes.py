from __future__ import annotations

import json
from dataclasses import replace

import pytest

from harness_evals.agent_config import decode_agent_configuration, decode_metric_set, resolve_monitor_metrics
from harness_evals.agent_config._compare_modes import compare_resolved_modes
from harness_evals.agent_config.loader import ResolvedMonitorMetric
from harness_evals.agent_config.test_metric_resolution import ResolvedTestMetric, resolve_test_metrics

pytestmark = pytest.mark.unit


def _test_metric(label="metric", *, config=None, threshold=0.8, weight=None, metric_type="heuristic"):
    if config is None:
        config = {"kind": "latency", "threshold": threshold}
    return ResolvedTestMetric(label, "display", metric_type, threshold, weight, json.dumps(config))


def _monitor_metric(label="metric", *, config=None, threshold=0.8, weight=1.0, metric_type="heuristic"):
    if config is None:
        config = {"kind": "latency"}
    return ResolvedMonitorMetric(label, "display", metric_type, "latency", threshold, weight, json.dumps(config))


def _diff(test_metric, monitor_metric):
    return compare_resolved_modes([test_metric], [monitor_metric])["metrics"][0]["differences"]


def test_real_resolvers_report_effective_threshold_and_weight_divergence():
    evaluation = decode_agent_configuration(
        {
            "evals": [
                {
                    "metricSets": ["shared"],
                    "test": {},
                    "monitor": {},
                    "metricSettings": {"score": {"testOverrideThreshold": 0, "monitorOverrideThreshold": 0.7}},
                }
            ]
        }
    ).evals[0]
    metric_set = decode_metric_set(
        {
            "identifier": "shared",
            "name": "shared",
            "metrics": [
                {
                    "identifier": "score",
                    "name": "score",
                    "type": "METRIC_TYPE_HEURISTIC",
                    "config": {"kind": "latency", "threshold": 0.5, "options": {"max_ms": 20}},
                }
            ],
        }
    )
    test_metrics = resolve_test_metrics(evaluation, [metric_set])
    monitor_metrics = resolve_monitor_metrics(evaluation, [metric_set])
    report = compare_resolved_modes(test_metrics, monitor_metrics)
    assert report["comparison"] == "authored_resolution_only"
    assert report["counts"] == {
        "test_metrics": 1,
        "monitor_metrics": 1,
        "matched": 1,
        "test_only": 0,
        "monitor_only": 0,
        "ambiguous": 0,
    }
    assert report["metrics"][0]["differences"] == {
        "type_changed": False,
        "kind_changed": False,
        "threshold_changed": True,
        "weight_changed": True,
        "config_changed": False,
        "judge_changed": False,
        "config_status": "compared",
    }


def test_real_judge_overrides_are_compared_without_exposing_them():
    evaluation = decode_agent_configuration(
        {
            "evals": [
                {
                    "metricSets": ["shared"],
                    "test": {},
                    "monitor": {},
                    "llmSettings": {
                        "judge": {
                            "testOverrideLlmConfig": {"connectorRef": "test-private-ref", "model": "private-model"},
                            "monitorOverrideLlmConfig": {
                                "connectorRef": "monitor-private-ref",
                                "model": "private-model",
                            },
                        }
                    },
                }
            ]
        }
    ).evals[0]
    metric_set = decode_metric_set(
        {
            "identifier": "shared",
            "name": "shared",
            "metrics": [
                {
                    "identifier": "judge",
                    "name": "judge",
                    "type": "METRIC_TYPE_LLM",
                    "weight": 1,
                    "config": {"kind": "geval", "criteria": "private-criteria"},
                }
            ],
        }
    )
    report = compare_resolved_modes(
        resolve_test_metrics(evaluation, [metric_set]), resolve_monitor_metrics(evaluation, [metric_set])
    )
    diff = report["metrics"][0]["differences"]
    assert diff["judge_changed"] is True
    assert diff["config_changed"] is diff["threshold_changed"] is diff["weight_changed"] is False
    serialized = json.dumps(report, allow_nan=False)
    for private in ("private-ref", "private-model", "private-criteria"):
        assert private not in serialized


def test_disjoint_and_reordered_metrics_have_deterministic_positions():
    test_metrics = [_test_metric("a"), _test_metric("shared"), _test_metric("b")]
    monitor_metrics = [_monitor_metric("other"), _monitor_metric("shared"), _monitor_metric("last")]
    report = compare_resolved_modes(test_metrics, monitor_metrics)
    assert report == compare_resolved_modes(tuple(test_metrics), tuple(monitor_metrics))
    assert report["counts"] == {
        "test_metrics": 3,
        "monitor_metrics": 3,
        "matched": 1,
        "test_only": 2,
        "monitor_only": 2,
        "ambiguous": 0,
    }
    assert [(entry["test_indices"], entry["monitor_indices"], entry["status"]) for entry in report["metrics"]] == [
        ([0], [], "test_only"),
        ([1], [1], "matched"),
        ([2], [], "test_only"),
        ([], [0], "monitor_only"),
        ([], [2], "monitor_only"),
    ]
    assert report["metrics"][0]["presence"] == {"test": True, "monitor": False}
    assert report["metrics"][3]["presence"] == {"test": False, "monitor": True}
    assert all(entry["differences"] is None for entry in report["metrics"] if entry["status"] != "matched")
    assert compare_resolved_modes([], [])["metrics"] == []


def test_duplicate_labels_are_ambiguous_even_on_one_side():
    test_metrics = [
        _test_metric("duplicate"),
        _test_metric("duplicate"),
        _test_metric("test-dupe"),
        _test_metric("test-dupe"),
    ]
    monitor_metrics = [_monitor_metric("duplicate"), _monitor_metric("monitor-dupe"), _monitor_metric("monitor-dupe")]
    report = compare_resolved_modes(test_metrics, monitor_metrics)
    assert report["counts"]["ambiguous"] == 3
    assert report["counts"]["matched"] == report["counts"]["test_only"] == report["counts"]["monitor_only"] == 0
    assert [(entry["test_indices"], entry["monitor_indices"]) for entry in report["metrics"]] == [
        ([0, 1], [0]),
        ([2, 3], []),
        ([], [1, 2]),
    ]
    assert all(entry["status"] == "ambiguous" and entry["differences"] is None for entry in report["metrics"])


def test_nested_config_and_judge_ignore_object_key_order_but_not_array_order():
    test_config = {
        "kind": "latency",
        "threshold": 0.1,
        "options": {"b": [1, {"x": True, "y": None}], "a": 0},
        "llm_config": {"connector_ref": "private-ref", "model": "private-model"},
    }
    monitor_config = {
        "llm_config": {"model": "private-model", "connector_ref": "private-ref"},
        "options": {"a": 0.0, "b": [1.0, {"y": None, "x": True}]},
        "threshold": 0.9,
        "kind": "latency",
    }
    test_metric = _test_metric(config=test_config, threshold=0.5, weight=1)
    monitor_metric = _monitor_metric(config=monitor_config, threshold=0.5)
    diff = _diff(test_metric, monitor_metric)
    assert diff["config_changed"] is diff["judge_changed"] is diff["threshold_changed"] is False
    monitor_config["options"]["b"].reverse()
    monitor_config["llm_config"]["model"] = "another-private-model"
    diff = _diff(test_metric, _monitor_metric(config=monitor_config, threshold=0.5))
    assert diff["config_changed"] is diff["judge_changed"] is True


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (None, 0),
        (False, 0),
        (True, 1),
        ([], {}),
        ([1, 2], [2, 1]),
        ({"nested": None}, {}),
        ({"nested": [False]}, {"nested": [0]}),
        ("0", 0),
    ],
)
def test_nested_json_types_and_missing_values_are_distinct(left, right):
    diff = _diff(
        _test_metric(config={"kind": "latency", "options": left}),
        _monitor_metric(config={"kind": "latency", "options": right}),
    )
    assert diff["config_changed"] is True


def test_kind_type_weight_zero_and_judge_presence_are_separate():
    test_metric = _test_metric(
        config={"kind": "different", "threshold": 0, "llm_config": None},
        threshold=0,
        weight=0,
        metric_type="llm",
    )
    monitor_metric = _monitor_metric(threshold=0, weight=0, metric_type="heuristic")
    diff = _diff(test_metric, monitor_metric)
    assert diff["kind_changed"] is diff["type_changed"] is diff["judge_changed"] is True
    assert diff["weight_changed"] is diff["threshold_changed"] is diff["config_changed"] is False
    assert _diff(replace(test_metric, weight=None), monitor_metric)["weight_changed"] is True
    assert _diff(replace(test_metric, threshold=0.1), monitor_metric)["threshold_changed"] is True
    assert _diff(replace(test_metric, config_json='{"threshold":0}'), monitor_metric)["kind_changed"] is True


@pytest.mark.parametrize("raw", ['{"private": NaN}', '{"private": 1e400}', '{"a":1,"a":2}', "[]", '{"secret":'])
def test_invalid_configuration_is_not_echoed_or_treated_as_equal(raw):
    diff = _diff(replace(_test_metric(), config_json=raw), _monitor_metric())
    assert diff["config_status"] == "invalid"
    assert diff["kind_changed"] is diff["judge_changed"] is diff["config_changed"] is None
    assert diff["threshold_changed"] is False
    assert raw not in json.dumps(diff, allow_nan=False)


def test_private_values_never_appear_and_no_external_execution(monkeypatch):
    import socket
    import subprocess

    from harness_evals import plugins
    from harness_evals.metrics import factory

    sensitive_label = "private-label-1937"
    sensitive_kind = "private-kind-1937"
    sensitive_text = "private-options-1937"
    sensitive_ref = "private-connector-1937"
    sensitive_model = "private-model-1937"
    config = {
        "kind": sensitive_kind,
        "options": {"private-key-1937": [sensitive_text]},
        "llm_config": {"connector_ref": sensitive_ref, "model": sensitive_model},
    }
    test_metric = _test_metric(sensitive_label, config=config, metric_type="llm")
    monitor_metric = replace(_monitor_metric(sensitive_label, config=config, metric_type="llm"), kind=sensitive_kind)

    def forbidden(*args, **kwargs):
        raise AssertionError("External execution is forbidden")

    monkeypatch.setattr(factory, "build_metric", forbidden)
    monkeypatch.setattr(factory, "build_llm_provider", forbidden)
    monkeypatch.setattr(plugins, "load_plugins", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr("builtins.open", forbidden)
    report = compare_resolved_modes([test_metric], [monitor_metric])
    serialized = json.dumps(report, allow_nan=False, sort_keys=True)
    for sensitive in (
        sensitive_label,
        sensitive_kind,
        sensitive_text,
        sensitive_ref,
        sensitive_model,
        "private-key-1937",
    ):
        assert sensitive not in serialized
    assert report["metrics"][0]["differences"]["judge_changed"] is False
