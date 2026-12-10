from __future__ import annotations

import socket
import subprocess
from dataclasses import FrozenInstanceError

import pytest

from harness_evals.agent_config import agent_evaluation_configuration_pb2 as pb
from harness_evals.agent_config import decode_agent_configuration, decode_metric_set
from harness_evals.agent_config.test_metric_resolution import (
    TestMetricResolutionError as ResolutionError,
)
from harness_evals.agent_config.test_metric_resolution import resolve_test_metrics

pytestmark = pytest.mark.unit


def evaluation(**values):
    return decode_agent_configuration({"evals": [values]}).evals[0]


def metric_set(*metrics, identifier="set"):
    return decode_metric_set({"identifier": identifier, "name": "Metric set", "metrics": list(metrics)})


def metric(identifier="score", **values):
    return {"identifier": identifier, "name": "Display name", "type": "METRIC_TYPE_HEURISTIC", **values}


def test_threshold_precedence_and_explicit_zero():
    ev = evaluation(
        metricSets=["metrics"],
        test={},
        metricSettings={"overridden": {"testOverrideThreshold": 0, "monitorOverrideThreshold": 0.99}},
    )
    ms = metric_set(
        metric("overridden", threshold=0.9, config={"threshold": 0.7}),
        metric("configured", threshold=0.9, config={"threshold": 0.4}),
        metric("top", threshold=0),
        metric("default"),
        metric("config-zero", threshold=0.9, config={"threshold": 0}),
        metric("unbounded", threshold=2, weight=-1),
    )
    result = resolve_test_metrics(ev, [ms])
    assert [item.threshold for item in result] == [0, 0.4, 0, 0.8, 0, 2]
    assert [item.config()["threshold"] for item in result] == [0, 0.4, 0, 0.8, 0, 2]
    assert result[-1].weight == -1


def test_replacement_fallback_legacy_and_monitor_only():
    selected = metric_set(metric("selected"))
    replacement = evaluation(metricSets=["shared", "unused"], test={"metricSets": ["test"]}, monitor={})
    assert [m.identifier for m in resolve_test_metrics(replacement, [selected])] == ["selected"]
    fallback = evaluation(metricSets=["shared"], test={"metricSets": []}, monitor={"metricSets": ["monitor"]})
    assert resolve_test_metrics(fallback, [selected])[0].identifier == "selected"
    legacy = evaluation(metricSets=["shared"])
    assert resolve_test_metrics(legacy, [selected])[0].identifier == "selected"
    with pytest.raises(ResolutionError, match="Test metric resolution failed") as caught:
        resolve_test_metrics(evaluation(metricSets=["shared"], monitor={}), [selected])
    assert caught.value.code == "test_metric_sets_unavailable"
    with pytest.raises(ResolutionError):
        resolve_test_metrics(replacement, [selected, selected])


def test_order_labels_weights_and_backend_identifier_minting():
    ev = evaluation(metricSets=["b", "a"], test={})
    first = metric_set(
        metric("", name="Repeated", weight=0),
        metric("Repeated", name="Explicit", weight=0.25),
        metric("", name="Repeated", config={"weight": 0.9}),
        identifier="b",
    )
    second = metric_set(metric("last", type="METRIC_TYPE_COMPOSITE"), identifier="a")
    result = resolve_test_metrics(ev, [first, second])
    assert [item.identifier for item in result] == ["Repeated #2", "Repeated", "Repeated #3", "last"]
    assert [item.label for item in result] == ["Repeated #2", "Repeated", "Repeated #3", "last"]
    assert [item.name for item in result] == ["Repeated", "Explicit", "Repeated", "Display name"]
    assert [item.type for item in result] == ["heuristic", "heuristic", "heuristic", "composite"]
    assert [item.weight for item in result] == [0, 0.25, None, None]
    assert result[2].config()["weight"] == 0.9


def test_judge_override_replaces_nested_config_even_when_model_omitted():
    ev = evaluation(
        metricSets=["a"],
        test={},
        llmSettings={
            "judge": {
                "testOverrideLlmConfig": {"connectorRef": "test-ref"},
                "monitorOverrideLlmConfig": {"connectorRef": "monitor-ref", "model": "monitor-model"},
            }
        },
    )
    ms = metric_set(
        metric(
            "judge",
            type="METRIC_TYPE_LLM",
            llmConfig={"connectorRef": "base-ref", "model": "base-model"},
            config={"llm_config": {"connector_ref": "config-ref", "model": "config-model"}, "model": "sibling"},
        )
    )
    (result,) = resolve_test_metrics(ev, [ms])
    assert result.type == "llm"
    assert result.config()["llm_config"] == {"connector_ref": "test-ref"}
    assert result.config()["model"] == "sibling"
    ev.llm_settings["judge"].ClearField("test_override_llm_config")
    assert resolve_test_metrics(ev, [ms])[0].config()["llm_config"] == {
        "connector_ref": "base-ref",
        "model": "base-model",
    }
    ev.llm_settings["judge"].test_override_llm_config.connector_ref = "new-ref"
    ev.llm_settings["judge"].test_override_llm_config.model = ""
    assert resolve_test_metrics(ev, [ms])[0].config()["llm_config"] == {"connector_ref": "new-ref", "model": ""}


def test_overrides_apply_to_all_types_and_unknown_labels_are_ignored():
    ev = evaluation(
        metricSets=["a"],
        test={},
        metricSettings={"unknown": {"testOverrideThreshold": 0.1}},
        llmSettings={"score": {"testOverrideLlmConfig": {"connectorRef": "ref"}}, "unknown": {}},
    )
    assert resolve_test_metrics(ev, [metric_set(metric())])[0].config()["llm_config"] == {"connector_ref": "ref"}


def test_input_protos_and_returned_config_are_independent():
    ev = evaluation(metricSets=["a"], test={}, metricSettings={"Display name": {"testOverrideThreshold": 0}})
    ms = metric_set(metric("", config={"options": {"items": [1, 2]}}))
    before_ev = ev.SerializeToString(deterministic=True)
    before_ms = ms.SerializeToString(deterministic=True)
    (result,) = resolve_test_metrics(ev, [ms])
    assert ev.SerializeToString(deterministic=True) == before_ev
    assert ms.SerializeToString(deterministic=True) == before_ms
    assert not ms.metrics[0].identifier
    config = result.config()
    config["options"]["items"].append(3)
    assert result.config()["options"]["items"] == [1, 2]
    with pytest.raises(FrozenInstanceError):
        result.threshold = 1


@pytest.mark.parametrize(
    ("entry", "code"),
    [
        (metric(config={"nested": [{"apiKey": "sensitive-value"}]}), "plaintext_metric_credential"),
        (metric(config={"llm_config": {"provider_access_token": "sensitive-value"}}), "plaintext_metric_credential"),
        (metric(config={"nested": {"module_path": "sensitive-value"}}), "unsupported_code_configuration"),
        (metric(type="METRIC_TYPE_CODE"), "unsupported_metric_type"),
        (metric(type="METRIC_TYPE_UNSPECIFIED"), "unsupported_metric_type"),
        (metric(config={"threshold": True}), "invalid_metric_threshold"),
        (metric(config={"threshold": "sensitive-value"}), "invalid_metric_threshold"),
        (metric(type="METRIC_TYPE_LLM", llmConfig={"model": "sensitive-value"}), "invalid_judge_configuration"),
    ],
)
def test_resolution_validates_shapes_without_restricting_authored_data(entry, code):
    ev = evaluation(metricSets=["a"], test={}, llmSettings={"score": {"testOverrideLlmConfig": {"connectorRef": "r"}}})
    if code in {"plaintext_metric_credential", "unsupported_code_configuration"} or entry["type"] == "METRIC_TYPE_CODE":
        result = resolve_test_metrics(ev, [metric_set(entry)])
        assert result[0].type == ("code" if entry["type"] == "METRIC_TYPE_CODE" else entry["type"][12:].lower())
    else:
        with pytest.raises(ResolutionError) as caught:
            resolve_test_metrics(ev, [metric_set(entry)])
        assert caught.value.code == code
        assert "sensitive-value" not in str(caught.value)
        assert caught.value.__context__ is None


@pytest.mark.parametrize(
    "key",
    [
        "apikey",
        "APIKEY",
        "providerapikey",
        "accesstoken",
        "PROVIDERACCESSTOKEN",
        "clientsecret",
        "providersecret",
        "awssecretkey",
        "privatekey",
        "accesskeyid",
        "refreshtoken",
        "githubpat",
        "idtoken",
        "provideridtoken",
        "provider_id_token",
    ],
)
def test_authored_keys_are_allowed_before_judge_override(key, caplog):
    ev = evaluation(metricSets=["a"], test={}, llmSettings={"score": {"testOverrideLlmConfig": {"connectorRef": "r"}}})
    ms = metric_set(metric(type="METRIC_TYPE_LLM", config={"llm_config": {"nested": [{key: "sentinel-value"}]}}))
    (result,) = resolve_test_metrics(ev, [ms])
    assert result.config()["llm_config"] == {"connector_ref": "r"}
    assert key not in caplog.text
    assert "sentinel-value" not in caplog.text


def test_compact_references_and_noncredential_tokens_are_allowed():
    ev = evaluation(metricSets=["a"], test={})
    options = {
        "apikeyref": "reference",
        "APIKEYREFERENCE": "reference",
        "provideraccesstokenref": "reference",
        "clientsecretreference": "reference",
        "providersecretref": "reference",
        "max_tokens": 123,
        "stop_token": "END",
        "provider_token": "option",
        "valid_token": "option",
        "paid_token": "option",
        "stoptoken": "END",
    }
    ms = metric_set(metric(config={"options": options}))
    assert resolve_test_metrics(ev, [ms])[0].config()["options"] == options


def test_nonfinite_values_and_bad_overrides_are_rejected_safely():
    ev = evaluation(metricSets=["a"], test={})
    ms = metric_set(metric())
    ms.metrics[0].config.update({"options": {"x": float("nan")}})
    with pytest.raises(ResolutionError) as caught:
        resolve_test_metrics(ev, [ms])
    assert caught.value.code == "invalid_metric_configuration"
    assert caught.value.__context__ is None
    ms.metrics[0].ClearField("config")
    ev.metric_settings["score"].test_override_threshold = float("nan")
    with pytest.raises(ResolutionError) as caught:
        resolve_test_metrics(ev, [ms])
    assert caught.value.code == "invalid_metric_threshold"
    ev.metric_settings["score"].ClearField("test_override_threshold")
    ms.metrics[0].weight = float("inf")
    with pytest.raises(ResolutionError) as caught:
        resolve_test_metrics(ev, [ms])
    assert caught.value.code == "invalid_metric_weight"
    ms.metrics[0].ClearField("weight")
    ev.llm_settings["score"].test_override_llm_config.model = "sensitive-value"
    with pytest.raises(ResolutionError) as caught:
        resolve_test_metrics(ev, [ms])
    assert caught.value.code == "invalid_judge_configuration"
    assert "sensitive-value" not in str(caught.value)


def test_secret_references_are_allowed_and_ignored_monitor_override_is_not_applied():
    ev = evaluation(
        metricSets=["a"], test={}, llmSettings={"score": {"monitorOverrideLlmConfig": {"connectorRef": "monitor"}}}
    )
    ms = metric_set(metric(config={"options": {"api_key_ref": "secret-reference"}}))
    assert resolve_test_metrics(ev, [ms])[0].config() == {
        "options": {"api_key_ref": "secret-reference"},
        "threshold": 0.8,
    }


def test_schema_properties_resolve_and_score_with_sdk_factory():
    from harness_evals.core.eval_case import EvalCase
    from harness_evals.metrics.factory import build_metric

    properties = {key: {"type": "string"} for key in ("token", "path", "code", "apiKey", "nonsecret")}
    schema = {"type": "object", "properties": properties, "required": list(properties)}
    config = {"kind": "schema_validation", "options": {"schema": schema}}
    (resolved,) = resolve_test_metrics(evaluation(metricSets=["a"], test={}), [metric_set(metric(config=config))])
    instance = build_metric(resolved.type, resolved.config(), threshold=resolved.threshold)
    assert instance.measure(EvalCase(input="", output=dict.fromkeys(properties, "value"))).passed
    assert not instance.measure(EvalCase(input="", output={"path": "value"})).passed


def test_code_and_composite_configs_resolve_without_loading_code(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Resolution must not import metric code")

    monkeypatch.setattr("importlib.import_module", forbidden)
    code = {"path": "custom_metric.py", "config": {"validtoken": True, "nonsecret": "ordinary"}}
    composite = {
        "metrics": [
            {"ref": "custom", "type": "code", "config": code},
            {"ref": "match", "type": "heuristic", "config": {"kind": "exact_match"}},
        ]
    }
    ms = metric_set(
        metric("code", type="METRIC_TYPE_CODE", config=code),
        metric("composite", type="METRIC_TYPE_COMPOSITE", config=composite),
    )
    result = resolve_test_metrics(evaluation(metricSets=["a"], test={}), [ms])
    assert [item.type for item in result] == ["code", "composite"]
    assert result[0].config() == {**code, "threshold": 0.8}
    assert result[1].config() == {**composite, "threshold": 0.8}


def test_resolved_code_and_composite_can_be_built_locally():
    from harness_evals.core.eval_case import EvalCase
    from harness_evals.metrics.factory import build_metric

    code = {"path": "harness_evals.metrics.deterministic.exact_match:ExactMatchMetric"}
    composite = {"metrics": [{"ref": "custom", "type": "code", "config": code}]}
    ms = metric_set(
        metric("code", type="METRIC_TYPE_CODE", config=code),
        metric("composite", type="METRIC_TYPE_COMPOSITE", config=composite),
    )
    for result in resolve_test_metrics(evaluation(metricSets=["a"], test={}), [ms]):
        built = build_metric(result.type, result.config(), threshold=result.threshold)
        assert built.measure(EvalCase(input="", output="answer", expected="answer")).passed
        with pytest.raises(ValueError, match="Code metrics are not allowed"):
            build_metric(result.type, result.config(), allow_code_loading=False)


def test_benign_and_credential_like_names_are_preserved_in_user_data():
    options = {
        "validtoken": True,
        "nonsecret": "ordinary",
        "nested": [{key: {"type": "code", "path": "example"} for key in ("token", "apiKey", "code")}],
    }
    (result,) = resolve_test_metrics(
        evaluation(metricSets=["a"], test={}), [metric_set(metric(config={"options": options}))]
    )
    assert result.config()["options"] == options


def test_resolution_does_not_read_files_connect_or_run_processes(monkeypatch):
    ev = evaluation(metricSets=["a"], test={})
    ms = metric_set(metric())

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected I/O or execution")

    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    assert resolve_test_metrics(ev, [ms])[0].identifier == "score"


def test_invalid_sets_and_duplicate_labels_are_rejected():
    ev = evaluation(metricSets=["a", "b"], test={})
    with pytest.raises(ResolutionError) as caught:
        resolve_test_metrics(ev, [metric_set(metric("same")), metric_set(metric("same"), identifier="b")])
    assert caught.value.code == "duplicate_metric_identifier"
    with pytest.raises(ResolutionError) as caught:
        resolve_test_metrics(ev, [pb.MetricSet(), metric_set(identifier="b")])
    assert caught.value.code == "invalid_metric_set"
    duplicate = evaluation(metricSets=["a", "./a"], test={})
    with pytest.raises(ResolutionError) as caught:
        resolve_test_metrics(duplicate, [metric_set(), metric_set()])
    assert caught.value.code == "duplicate_metric_set_path"
