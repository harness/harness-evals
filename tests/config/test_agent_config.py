from __future__ import annotations

import copy
import pickle
import subprocess
import sys

import pytest
from google.protobuf import json_format

from harness_evals.agent_config import (
    AgentConfigError,
    MonitorMetricResolutionError,
    decode_agent_configuration,
    decode_metric_set,
    load_config_yaml,
    resolve_metric_set_references,
    resolve_monitor_metrics,
    resolve_relative_file,
)
from harness_evals.agent_config import agent_evaluation_configuration_pb2 as pb

pytestmark = pytest.mark.unit


def test_load_yaml_aliases_and_merge_override():
    raw = load_config_yaml("defaults: &base {name: original, enabled: true}\nitem: {<<: *base, name: updated}\n")
    assert raw["item"] == {"name": "updated", "enabled": True}


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("key: one\nkey: two\n", "duplicate_yaml_key"),
        ("key: [unterminated\n", "invalid_yaml"),
        ("[one, two]", "invalid_yaml"),
        ("key: 1\n---\nkey: 2\n", "invalid_yaml"),
        ("1: value\n", "invalid_yaml"),
    ],
)
def test_load_yaml_rejects_invalid_documents_without_echoing_content(text, code):
    with pytest.raises(AgentConfigError) as caught:
        load_config_yaml(text)
    assert caught.value.code == code
    assert "unterminated" not in str(caught.value)


def test_load_yaml_allows_large_documents_and_aliases():
    text = "a: &a [x,x,x,x,x,x,x,x,x,x]\n"
    for level, previous in zip("bcdef", "abcde", strict=True):
        text += f"{level}: &{level} [" + ",".join(f"*{previous}" for _ in range(10)) + "]\n"
    text += "large: " + "x" * (256 * 1024 + 1) + "\n"
    raw = load_config_yaml(text)
    assert raw["f"][0][0][0][0][0] == ["x"] * 10
    assert len(raw["large"]) == 256 * 1024 + 1


def test_decode_preserves_presence_shorthand_and_input():
    raw = {
        "apiVersion": "example/v1alpha1",
        "kind": "AgentEvaluationConfiguration",
        "evals": [
            {
                "identifier": "quality",
                "test": {"dataset": {"itemsPath": "data.jsonl", "conversationMode": "simulate"}},
                "monitor": {
                    "scope": "trace",
                    "enabled": False,
                    "samplingPercentage": 0,
                    "selector": {"fields": [{"field": "service_name", "op": "eq", "value": ""}]},
                },
            }
        ],
    }
    original = copy.deepcopy(raw)
    msg = decode_agent_configuration(raw)
    monitor = msg.evals[0].monitor
    assert raw == original
    assert monitor.scope == pb.MONITOR_SCOPE_TRACE
    assert monitor.HasField("enabled") and not monitor.enabled
    assert monitor.HasField("sampling_percentage") and monitor.sampling_percentage == 0
    assert monitor.selector.fields[0].op == pb.FILTER_OPERATOR_EQ
    assert msg.evals[0].test.dataset.conversation_mode == pb.CONVERSATION_MODE_SIMULATE
    assert not decode_agent_configuration({"evals": [{"monitor": {}}]}).evals[0].monitor.HasField("enabled")
    assert pickle.loads(pickle.dumps(msg)) == msg


@pytest.mark.parametrize(
    "raw",
    [
        {"apiVersion": "safe", "api_version": "also-supplied"},
        {"agent": {"headers": "sensitive-value"}},
        {"evals": [{"monitor": {"scope": "sensitive-value"}}]},
        {"evals": [{"monitor": {"enabled": "true"}}]},
        {"agent": {"timeoutMs": True}},
        {"agent": {"timeoutMs": -1}},
        {"agent": {"request": {"headers": {"x": {"value": "a", "envRef": "b"}}}}},
        {"agent": {"request": {"body": {"x": float("nan")}}}},
        {"agent": {"request": {"body": {"x": {1: "value"}}}}},
    ],
)
def test_invalid_shapes_fail_without_echoing_values(raw):
    with pytest.raises(AgentConfigError) as caught:
        decode_agent_configuration(raw)
    assert "sensitive-value" not in str(caught.value)


def test_package_root_does_not_eagerly_register_agent_descriptor():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, harness_evals; "
            "assert 'harness_evals.agent_config.agent_evaluation_configuration_pb2' not in sys.modules",
        ],
        check=True,
    )


def test_existing_monitor_wire_contract():
    raw = {
        "apiVersion": "harness.ai.evals.config/v1alpha1",
        "kind": "AgentEvaluationConfiguration",
        "agent": {"identifier": "sample", "name": "Sample"},
        "evals": [
            {
                "identifier": "quality",
                "name": "Quality",
                "metricSets": ["metrics.yaml"],
                "monitor": {
                    "scope": "trace",
                    "samplingPercentage": 0,
                    "enabled": False,
                    "selector": {"fields": [{"field": "service_name", "op": "eq", "value": "sample"}]},
                },
            }
        ],
    }
    expected = bytes.fromhex(
        "0a206861726e6573732e61692e6576616c732e636f6e6669672f7631616c70686131"
        "121c4167656e744576616c756174696f6e"
        "436f6e66696775726174696f6e1a100a0673616d706c65120653616d706c65224b0a077175616c6974"
        "7912075175616c697479320c6d6574726963732e79616d6c5229080111000000000000000020002a1a"
        "0a180a0c736572766963655f6e616d6510011a0673616d706c65"
    )
    assert decode_agent_configuration(raw).SerializeToString(deterministic=True) == expected


def test_structural_decode_is_not_semantic_validation():
    assert not decode_agent_configuration({}).HasField("agent")
    msg = decode_metric_set({"identifier": "m", "metrics": [{"name": "one", "type": "METRIC_TYPE_HEURISTIC"}]})
    assert json_format.MessageToDict(msg)["metrics"][0]["type"] == "METRIC_TYPE_HEURISTIC"


def test_decode_bounds_cyclic_mapping():
    value = {}
    value["cycle"] = value
    with pytest.raises(AgentConfigError, match="recursive"):
        decode_agent_configuration(value)


@pytest.mark.parametrize(
    ("raw", "test_paths", "monitor_paths"),
    [
        ({"metricSets": ["shared"]}, ["shared"], []),
        ({"metricSets": ["shared"], "monitor": {}}, [], ["shared"]),
        ({"metricSets": ["shared"], "test": {}, "monitor": {}}, ["shared"], ["shared"]),
        (
            {"metricSets": ["shared"], "test": {"metricSets": ["offline"]}, "monitor": {"metricSets": ["online"]}},
            ["offline"],
            ["online"],
        ),
    ],
)
def test_mode_metric_set_override_and_fallback(raw, test_paths, monitor_paths):
    ev = decode_agent_configuration({"evals": [raw]}).evals[0]
    assert resolve_metric_set_references(ev, "test") == test_paths
    assert resolve_metric_set_references(ev, "monitor") == monitor_paths


def _monitor_metric_fixture():
    ev = decode_agent_configuration(
        {
            "evals": [
                {
                    "metricSets": ["shared.yaml"],
                    "test": {"metricSets": ["unseen.yaml"]},
                    "monitor": {"metricSets": ["trace.yaml", "judge.yaml"]},
                    "metricSettings": {
                        "override": {"monitorOverrideThreshold": 0, "testOverrideThreshold": 0.9},
                        "unseen": {"monitorOverrideThreshold": 0.3},
                    },
                    "llmSettings": {
                        "judge": {
                            "testOverrideLlmConfig": {"connectorRef": "test", "model": "test-model"},
                            "monitorOverrideLlmConfig": {"connectorRef": "monitor-connector"},
                        }
                    },
                }
            ]
        }
    ).evals[0]
    trace = decode_metric_set(
        {
            "metrics": [
                {
                    "identifier": "override",
                    "name": "Override",
                    "type": "METRIC_TYPE_HEURISTIC",
                    "threshold": 0.6,
                    "weight": 0,
                    "config": {"kind": "latency", "threshold": 0.4},
                },
                {
                    "identifier": "top",
                    "name": "Top",
                    "type": "METRIC_TYPE_HEURISTIC",
                    "threshold": 0.7,
                    "weight": 2,
                    "config": {"kind": "latency", "threshold": 0.3},
                },
                {
                    "identifier": "zero",
                    "name": "Zero",
                    "type": "METRIC_TYPE_HEURISTIC",
                    "threshold": 0,
                    "config": {"kind": "latency", "threshold": 0.6},
                },
                {
                    "identifier": "config",
                    "name": "Config",
                    "type": "METRIC_TYPE_HEURISTIC",
                    "config": {"kind": "latency", "threshold": 0.5},
                },
                {
                    "identifier": "default",
                    "name": "Default",
                    "type": "METRIC_TYPE_HEURISTIC",
                    "config": {"kind": "latency"},
                },
            ]
        }
    )
    judge = decode_metric_set(
        {
            "metrics": [
                {
                    "identifier": "judge",
                    "name": "Judge",
                    "type": "METRIC_TYPE_LLM",
                    "config": {
                        "kind": "geval",
                        "criteria": "quality",
                        "model": "old-model",
                        "llm_connector_ref": "old-connector",
                    },
                    "llmConfig": {"connectorRef": "base-connector", "model": "base-model"},
                }
            ]
        }
    )
    return ev, [trace, judge]


def test_resolved_monitor_metrics_match_fixed_effective_inputs(monkeypatch):
    ev, metric_sets = _monitor_metric_fixture()
    before = (ev.SerializeToString(), [item.SerializeToString() for item in metric_sets])

    def forbidden(*args, **kwargs):
        raise AssertionError("resolution must not access files or the network")

    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr("socket.create_connection", forbidden)
    result = resolve_monitor_metrics(ev, metric_sets)
    assert [(m.label, m.name, m.type, m.kind, m.threshold, m.weight, m.config()) for m in result] == [
        ("override", "Override", "heuristic", "latency", 0.0, 0.0, {"kind": "latency", "threshold": 0.4}),
        ("top", "Top", "heuristic", "latency", 0.7, 2.0, {"kind": "latency", "threshold": 0.3}),
        ("zero", "Zero", "heuristic", "latency", 0.0, 1.0, {"kind": "latency", "threshold": 0.6}),
        ("config", "Config", "heuristic", "latency", 0.5, 1.0, {"kind": "latency", "threshold": 0.5}),
        ("default", "Default", "heuristic", "latency", 0.8, 1.0, {"kind": "latency"}),
        (
            "judge",
            "Judge",
            "llm",
            "geval",
            0.8,
            1.0,
            {"kind": "geval", "criteria": "quality", "llm_config": {"connector_ref": "monitor-connector"}},
        ),
    ]
    assert before == (ev.SerializeToString(), [item.SerializeToString() for item in metric_sets])
    config = result[-1].config()
    config["llm_config"]["connector_ref"] = "changed"
    assert result[-1].config()["llm_config"]["connector_ref"] == "monitor-connector"
    metric_sets[1].metrics[0].config["criteria"] = "changed"
    assert result[-1].config()["criteria"] == "quality"


def test_group_monitor_uses_shared_metric_set_and_default_threshold():
    ev = decode_agent_configuration({"evals": [{"metricSets": ["group.yaml"], "monitor": {"scope": "group"}}]}).evals[0]
    metric_set = decode_metric_set(
        {
            "metrics": [
                {
                    "identifier": "turn",
                    "name": "Turn",
                    "type": "METRIC_TYPE_HEURISTIC",
                    "config": {"kind": "turn_latency"},
                }
            ]
        }
    )
    (metric,) = resolve_monitor_metrics(ev, [metric_set])
    assert (metric.label, metric.type, metric.kind, metric.threshold, metric.weight, metric.config()) == (
        "turn",
        "heuristic",
        "turn_latency",
        0.8,
        1.0,
        {"kind": "turn_latency"},
    )


def test_monitor_judge_base_is_whole_fallback_and_test_override_is_ignored():
    ev, metric_sets = _monitor_metric_fixture()
    ev.llm_settings["judge"].ClearField("monitor_override_llm_config")
    assert resolve_monitor_metrics(ev, metric_sets)[-1].config() == {
        "kind": "geval",
        "criteria": "quality",
        "llm_config": {"connector_ref": "base-connector", "model": "base-model"},
    }


@pytest.mark.parametrize("empty_override", [False, True])
def test_resolver_inherits_shared_sets_for_absent_or_empty_override(empty_override):
    ev, metric_sets = _monitor_metric_fixture()
    ev.monitor.ClearField("metric_sets")
    if not empty_override:
        ev.ClearField("monitor")
        ev.monitor.SetInParent()
    del ev.metric_settings["unseen"]
    ev.test.metric_sets[:] = ["unseen.yaml"]
    ev.metric_sets[:] = ["shared.yaml"]
    ev.metric_settings["override"].ClearField("monitor_override_threshold")
    ev.llm_settings["judge"].ClearField("monitor_override_llm_config")
    result = resolve_monitor_metrics(ev, metric_sets[:1])
    assert [item.label for item in result] == ["override", "top", "zero", "config", "default"]
    assert result[0].threshold == 0.6


def test_unknown_overrides_depend_on_test_set_visibility():
    ev, metric_sets = _monitor_metric_fixture()
    assert len(resolve_monitor_metrics(ev, metric_sets)) == 6
    ev.test.metric_sets[:] = ["./trace.yaml", "judge.yaml"]
    with pytest.raises(MonitorMetricResolutionError) as caught:
        resolve_monitor_metrics(ev, metric_sets)
    assert (caught.value.code, caught.value.path) == ("unknown_metric_override", "metricSets")
    ev.metric_settings["unseen"].ClearField("monitor_override_threshold")
    ev.metric_settings["unseen"].test_override_threshold = 0.3
    assert len(resolve_monitor_metrics(ev, metric_sets)) == 6
    ev.llm_settings["unseen"].monitor_override_llm_config.connector_ref = "private-value"
    with pytest.raises(MonitorMetricResolutionError) as caught:
        resolve_monitor_metrics(ev, metric_sets)
    assert caught.value.code == "unknown_metric_override"
    assert "private-value" not in str(caught.value)


@pytest.mark.parametrize(
    ("case", "code", "path"),
    [
        ("missing_set", "metric_set_unavailable", "metricSets"),
        ("empty_set", "metric_set_unavailable", "metricSets"),
        ("duplicate_path", "duplicate_metric_set_path", "monitor.metricSets"),
        ("duplicate_label", "invalid_monitor_metric_identifier", "metricSets"),
        ("empty_label", "invalid_monitor_metric_identifier", "metricSets"),
        ("unsupported", "unsupported_metric_type", "metricSets"),
        ("kind", "invalid_metric_kind", "metricSets"),
        ("threshold", "invalid_metric_threshold", "metricSets"),
        ("bool_threshold", "invalid_metric_threshold", "metricSets"),
        ("infinite_config", "invalid_metric_configuration", "metricSets"),
        ("weight", "invalid_metric_weight", "metricSets"),
        ("infinite_weight", "invalid_metric_weight", "metricSets"),
        ("judge", "invalid_monitor_judge_override", "metricSets"),
    ],
)
def test_monitor_metric_resolution_static_errors(case, code, path):
    ev, metric_sets = _monitor_metric_fixture()
    metric = metric_sets[0].metrics[0]
    if case == "missing_set":
        metric_sets.pop()
    elif case == "empty_set":
        metric_sets[0].ClearField("metrics")
    elif case == "duplicate_path":
        ev.monitor.metric_sets[1] = "./trace.yaml"
    elif case == "duplicate_label":
        metric_sets[1].metrics[0].identifier = metric.identifier
    elif case == "empty_label":
        metric.identifier = " "
    elif case == "unsupported":
        metric.type = pb.METRIC_TYPE_UNSPECIFIED
    elif case == "kind":
        metric.config["kind"] = " "
    elif case == "threshold":
        ev.metric_settings[metric.identifier].monitor_override_threshold = float("nan")
    elif case == "bool_threshold":
        ev.metric_settings[metric.identifier].ClearField("monitor_override_threshold")
        metric.ClearField("threshold")
        metric.config["threshold"] = True
    elif case == "infinite_config":
        metric.config["extra"] = float("inf")
    elif case == "weight":
        metric.weight = -1
    elif case == "infinite_weight":
        metric.weight = float("inf")
    elif case == "judge":
        metric.llm_config.connector_ref = "private-value"
    with pytest.raises(MonitorMetricResolutionError) as caught:
        resolve_monitor_metrics(ev, metric_sets)
    assert (caught.value.code, caught.value.path) == (code, path)
    assert "private-value" not in str(caught.value)


@pytest.mark.parametrize("field", ["llmConfig", "llm_config"])
@pytest.mark.parametrize(
    "key",
    [
        "apiKey",
        "APIKey",
        "Authorization",
        "aws-secret-key",
        "credentials",
        "accessToken",
        "token",
        "github_token",
        "GitHubToken",
        "X-GitHub-Token",
        "gitlab_token",
        "private_token",
        "X-Private-Token",
        "gh_token",
        "GH_TOKEN",
        "github_pat",
        "GitHubPAT",
        "bitbucket_token",
        "azure_devops_token",
        "AzureDevOpsToken",
        "ado_token",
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
def test_monitor_accepts_authored_keys_before_judge_override(key, field, caplog):
    ev, metric_sets = _monitor_metric_fixture()
    metric_sets[1].metrics[0].config[field] = {"nested": [{key: "sensitive-value"}]}
    result = resolve_monitor_metrics(ev, metric_sets)
    assert result[-1].config()["llm_config"] == {"connector_ref": "monitor-connector"}
    assert key not in caplog.text
    assert "sensitive-value" not in caplog.text


@pytest.mark.parametrize(
    "key",
    [
        "private_token_ref",
        "X-Private-Token-Reference",
        "GH_TOKEN_REF",
        "GitHubPATReference",
        "bitbucket_token_reference",
        "AzureDevOpsTokenRef",
        "ado_token_ref",
        "apikeyref",
        "APIKEYREFERENCE",
        "provideraccesstokenref",
        "clientsecretreference",
        "providersecretref",
    ],
)
def test_monitor_allows_new_credential_references(key):
    ev, metric_sets = _monitor_metric_fixture()
    metric_sets[0].metrics[0].config["nested"] = [{key: "reference"}]
    assert resolve_monitor_metrics(ev, metric_sets)[0].config()["nested"] == [{key: "reference"}]


def test_monitor_allows_credential_references_and_unrelated_fields():
    ev, metric_sets = _monitor_metric_fixture()
    metric_sets[0].metrics[0].config.update(
        {
            "apiKeyRef": "reference",
            "access_token_reference": "reference",
            "nested": [{"github_token_ref": "reference", "GitHubTokenReference": "reference"}],
            "max_tokens": 123,
            "stop_token": "END",
            "provider_token": "option",
            "valid_token": "option",
            "paid_token": "option",
            "stoptoken": "END",
            "notes": "token",
        }
    )
    config = resolve_monitor_metrics(ev, metric_sets)[0].config()
    assert config["apiKeyRef"] == "reference"
    assert config["access_token_reference"] == "reference"
    assert config["nested"] == [{"github_token_ref": "reference", "GitHubTokenReference": "reference"}]
    assert config["max_tokens"] == 123
    assert config["stop_token"] == "END"
    assert config["provider_token"] == "option"
    assert config["valid_token"] == "option"
    assert config["paid_token"] == "option"
    assert config["stoptoken"] == "END"
    assert config["notes"] == "token"


def test_monitor_resolves_code_and_composite_without_skipping_required_kind():
    ev = decode_agent_configuration({"evals": [{"metricSets": ["metrics"], "monitor": {}}]}).evals[0]
    code = {"kind": "custom", "path": "metric.py"}
    composite = {"kind": "composite", "metrics": [{"ref": "custom", "type": "code", "config": code}]}
    metric_set = decode_metric_set(
        {
            "metrics": [
                {"identifier": "code", "name": "Code", "type": "METRIC_TYPE_CODE", "config": code},
                {"identifier": "composite", "name": "Composite", "type": "METRIC_TYPE_COMPOSITE", "config": composite},
            ]
        }
    )
    result = resolve_monitor_metrics(ev, [metric_set])
    assert [item.type for item in result] == ["code", "composite"]
    assert [item.config() for item in result] == [code, composite]
    del metric_set.metrics[0].config["kind"]
    with pytest.raises(MonitorMetricResolutionError) as caught:
        resolve_monitor_metrics(ev, [metric_set])
    assert caught.value.code == "invalid_metric_kind"


def test_monitor_resolution_preserves_schema_properties_and_benign_options():
    ev = decode_agent_configuration({"evals": [{"metricSets": ["metrics"], "monitor": {}}]}).evals[0]
    schema = {
        "type": "object",
        "properties": {
            key: {"type": "string"} for key in ("token", "path", "code", "script", "apiKey", "validtoken", "nonsecret")
        },
        "required": ["token", "path", "code"],
    }
    config = {
        "kind": "schema_validation",
        "options": {"schema": schema, "validtoken": True, "nonsecret": "ordinary"},
    }
    metric_set = decode_metric_set(
        {"metrics": [{"identifier": "schema", "name": "Schema", "type": "METRIC_TYPE_HEURISTIC", "config": config}]}
    )
    (result,) = resolve_monitor_metrics(ev, [metric_set])
    assert result.config() == config


def test_local_references_stay_within_root_and_follow_declaring_file(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    subdir = root / "evals"
    subdir.mkdir()
    declaration = subdir / "eval.yaml"
    declaration.write_text("{}")
    metrics = root / "metrics.yaml"
    metrics.write_text("{}")
    outside = tmp_path / "outside.yaml"
    outside.write_text("{}")
    (root / "link.yaml").symlink_to(outside)
    assert resolve_relative_file(root, declaration, "../metrics.yaml", field_path="evals[0].metricSets[0]") == metrics
    for ref in ("../../outside.yaml", "../link.yaml", str(outside), "https://example.com/x", "C:\\x", "no-such-file"):
        with pytest.raises(AgentConfigError) as caught:
            resolve_relative_file(root, declaration, ref, field_path="evals[0].metricSets[0]")
        assert caught.value.code == "invalid_reference"
        assert caught.value.path == "evals[0].metricSets[0]"
        assert ref not in str(caught.value)


def test_harness_binding_round_trip():
    agent = {
        "harness": {"serviceRef": "account.SupportAgent"},
        "environments": {"staging": {"harness": {"environmentRef": "org.Staging"}}},
    }
    cfg = decode_agent_configuration({"agent": agent})
    assert json_format.MessageToDict(cfg.agent) == agent


@pytest.mark.parametrize(
    "agent",
    [
        {"harness": {}},
        {"harness": {"serviceRef": "other.Service"}},
        {"harness": {"serviceRef": "account.my-agent"}},
        {"environments": {"test": {"harness": {}}}},
        {"environments": {"test": {"harness": {"environmentRef": "org.my-env"}}}},
        {"environments": {name: {"harness": {"environmentRef": "Prod"}} for name in ("one", "two")}},
        {"precomputed": {}, "environments": {"test": {"harness": {"environmentRef": "Prod"}}}},
    ],
)
def test_invalid_harness_binding(agent):
    with pytest.raises(AgentConfigError, match=r"agent\..*harness\."):
        decode_agent_configuration({"agent": agent})
