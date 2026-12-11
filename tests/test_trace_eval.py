from __future__ import annotations

import asyncio
import json
import os

import pytest

from harness_evals.cli import main
from harness_evals.trace_eval import _normalize, _score

pytestmark = pytest.mark.unit
TRACE = "1" * 32
OTHER = "3" * 32


def non_evidence_output(output):
    try:
        data = json.loads(output)
    except json.JSONDecodeError:
        return "\n".join(
            line
            for line in output.splitlines()
            if not line.startswith(("Values: ", "Eval case: ", "  Reason: ", "  Label: "))
        )
    if isinstance(data, dict):
        data.pop("values", None)
        data.pop("eval_case", None)
        for metric_result in data.get("metrics", []):
            metric_result.pop("score_reason", None)
            metric_result.pop("label", None)
    return json.dumps(data)


@pytest.fixture(autouse=True)
def isolated_metric_plugins(monkeypatch):
    """Preview tests start without registrations left by other test modules."""
    from harness_evals import plugins

    monkeypatch.setitem(plugins._REGISTRIES, plugins.METRICS, {})
    monkeypatch.setitem(plugins._ENTRY_POINTS, plugins.METRICS, {})
    monkeypatch.setattr(plugins, "_ENTRY_POINTS_DISCOVERED", True)


def metric(label="latency", kind="latency", options=None, **extra):
    return {
        "identifier": label,
        "name": label,
        "type": "METRIC_TYPE_HEURISTIC",
        "config": {"kind": kind, "options": options or {}},
        **extra,
    }


def setup_files(tmp_path, metrics, *, overrides=None, capture=None):
    agents = tmp_path / "agents"
    sets = tmp_path / "sets"
    agents.mkdir(exist_ok=True)
    sets.mkdir(exist_ok=True)
    ev = {
        "identifier": "chosen",
        "name": "Chosen",
        "metricSets": ["../sets/metrics.yaml"],
        "monitor": {"scope": "trace", "samplingPercentage": 100},
    }
    if overrides:
        ev.update(overrides)
    config = {
        "apiVersion": "ai.harness.io/v1alpha1",
        "kind": "AgentEvaluationConfiguration",
        "agent": {"identifier": "agent", "name": "Agent"},
        "evals": [ev],
    }
    agent = agents / "agent.yaml"
    agent.write_text(json.dumps(config))
    (sets / "metrics.yaml").write_text(json.dumps({"identifier": "set", "name": "Set", "metrics": metrics}))
    trace = tmp_path / "trace.jsonl"
    if capture is None:
        capture = record()
    trace.write_text(json.dumps(capture) + "\n")
    return agent, trace


def record(*, ids=(TRACE,), input_text=None, output=None, tokens=None, end="10000000"):
    spans = []
    for index, trace_id in enumerate(ids):
        attrs = [{"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}}]
        if input_text is not None:
            attrs.append(
                {
                    "key": "gen_ai.input.messages",
                    "value": {"stringValue": json.dumps([{"role": "user", "content": input_text}])},
                }
            )
        if output is not None:
            attrs.append(
                {
                    "key": "gen_ai.output.messages",
                    "value": {"stringValue": json.dumps([{"role": "assistant", "content": output}])},
                }
            )
        if tokens is not None:
            attrs.append({"key": "gen_ai.usage.output_tokens", "value": {"intValue": str(tokens)}})
        spans.append(
            {
                "traceId": trace_id,
                "spanId": f"{index + 1:016x}",
                "startTimeUnixNano": "0",
                "endTimeUnixNano": end,
                "attributes": attrs,
            }
        )
    return {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}


def args(tmp_path, agent, trace, *extra):
    return [
        "trace",
        "eval",
        "--trace-file",
        str(trace),
        "--eval",
        str(agent),
        "--source-root",
        str(tmp_path),
        "--mode",
        "monitor",
        *extra,
    ]


@pytest.mark.parametrize("label", ["gen_ai.request.model", "gen_ai.agent.name", "service.name"])
@pytest.mark.parametrize("output_format", ["text", "json"])
@pytest.mark.parametrize("command_name", ["eval", "validate"])
@pytest.mark.parametrize("kind", ["latency", "regex", "schema_validation"])
def test_byte_valued_otlp_labels_are_serializable(tmp_path, capsys, label, output_format, command_name, kind):
    capture = record(input_text="question", output='{"ok":true}')
    group = capture["resourceSpans"][0]
    group["scopeSpans"][0]["spans"][0]["attributes"][0]["value"] = {"stringValue": "invoke_agent"}
    child = record(output='{"ok":true}')["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    child["spanId"] = "0000000000000002"
    child["parentSpanId"] = "0000000000000001"
    group["scopeSpans"][0]["spans"].append(child)
    attribute = {"key": label, "value": {"bytesValue": "AP8="}}
    if label == "service.name":
        group["resource"] = {"attributes": [attribute]}
    else:
        group["scopeSpans"][0]["spans"][0]["attributes"].append(attribute)
    options = {
        "latency": {},
        "regex": {"negate": True, "forbidden": "bad"},
        "schema_validation": {"schema": {"type": "object"}},
    }[kind]
    agent, trace = setup_files(tmp_path, [metric(kind, kind, options)], capture=capture)
    command = args(tmp_path, agent, trace, "--format", output_format)
    command[1] = command_name
    assert main(command) == 0
    out, err = capsys.readouterr()
    assert "Warning" in err
    if output_format == "json":
        metadata = json.loads(out)["eval_case"]["metadata"]
        key = {"gen_ai.request.model": "model", "gen_ai.agent.name": "agent_name", "service.name": "service_name"}[
            label
        ]
        assert metadata[key] == "AP8="
    else:
        assert "AP8=" in out


def test_preview_does_not_change_binary_metadata_passed_to_metric(tmp_path, capsys, monkeypatch):
    from harness_evals import trace_eval

    capture = record(output="answer")
    span = capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    span["attributes"][0]["value"] = {"stringValue": "invoke_agent"}
    span["attributes"].append({"key": "gen_ai.request.model", "value": {"bytesValue": "AP8="}})
    agent, trace = setup_files(tmp_path, [metric()], capture=capture)
    observed = []
    original = trace_eval._score

    async def score(case, selected):
        observed.append(case.metadata["model"])
        return await original(case, selected)

    monkeypatch.setattr(trace_eval, "_score", score)
    assert main(args(tmp_path, agent, trace, "--format", "json")) == 0
    assert json.loads(capsys.readouterr().out)["eval_case"]["metadata"]["model"] == "AP8="
    assert observed == [b"\x00\xff"]


def test_preview_accepts_large_trace_file(tmp_path, capsys):
    agent, trace = setup_files(tmp_path, [metric()])
    trace.write_bytes(b" " * (16 * 1024 * 1024 + 1) + trace.read_bytes())
    assert main(args(tmp_path, agent, trace)) in (0, 1)
    assert "Metric 1" in capsys.readouterr().out


@pytest.mark.parametrize("command_name", ["eval", "validate"])
def test_preview_reports_trace_file_errors(tmp_path, capsys, command_name):
    import errno

    agent, trace = setup_files(tmp_path, [metric()])
    missing = trace.parent / "missing-trace.jsonl"
    command = args(tmp_path, agent, missing, "--format", "json")
    command[1] = command_name
    assert main(command) == 4
    out, err = capsys.readouterr()
    assert json.loads(out)["error"]["code"] == "trace_read_error"
    assert os.strerror(errno.ENOENT) in err


@pytest.mark.parametrize("command_name", ["eval", "validate"])
def test_preview_without_posix_anchored_opens(tmp_path, capsys, monkeypatch, command_name):
    monkeypatch.setattr("harness_evals.agent_config._dataset_evidence._supports_anchored_open", lambda: False)
    agent, trace = setup_files(tmp_path, [metric()], capture=record(input_text="x", output="answer"))
    mapping = tmp_path / "mapping.yaml"
    mapping.write_text("output:\n  parse: json\n")
    trace.write_text(json.dumps(record(input_text="x", output='{"answer": true}')) + "\n")
    command = args(tmp_path, agent, trace, "--trace-mapping", str(mapping), "--format", "json")
    command[1] = command_name
    assert main(command) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mapping_file"]["status"] == "mapped"
    assert result["metrics"][0]["outcome"] == ("PASS" if command_name == "eval" else "READY")


def test_scoring_monitor_compiler_precedence_and_options(tmp_path, capsys):
    metrics = [
        metric("fast", options={"max_value": 5}, threshold=0.8, weight=2),
        metric("zero", options={"max_value": 5, "max_ms": 2}, threshold=0.8),
        metric("tokens", "token_cost", threshold=0.97),
    ]
    agent, trace = setup_files(
        tmp_path,
        metrics,
        overrides={"metricSettings": {"zero": {"testOverrideThreshold": 0.9, "monitorOverrideThreshold": 0}}},
        capture=record(tokens=400),
    )
    assert main(args(tmp_path, agent, trace, "--eval-id", "chosen")) == 1
    out, err = capsys.readouterr()
    assert "Metric 1 type=heuristic kind=latency FAIL score=0" in out
    assert "Metric 2 type=heuristic kind=latency PASS score=0" in out
    assert "Metric 3 type=heuristic kind=token_cost FAIL score=0.96" in out
    assert "chosen" not in out and "unknown" in out
    assert "max_value" not in err
    # The compiler normalizes options in the envelope, with canonical keys winning.
    assert _normalize("latency", {"kind": "latency", "options": {"max_value": 9, "max_ms": 2}})["options"] == {
        "max_ms": 2
    }
    assert _normalize("token_cost", {"kind": "token_cost", "options": {"max_value": 1000}})["options"] == {
        "max_tokens": 1000
    }


@pytest.mark.parametrize("option", ["max_tokens", "max_value"])
def test_integer_token_limits_survive_protobuf_struct_roundtrip(tmp_path, capsys, option):
    agent, trace = setup_files(tmp_path, [metric("tokens", "token_cost", {option: 100})], capture=record(tokens=10))
    assert main(args(tmp_path, agent, trace)) == 0
    assert "PASS" in capsys.readouterr().out
    assert main(["trace", "validate", "--eval", str(agent), "--source-root", str(tmp_path), "--mode", "monitor"]) == 0
    assert "VALID" in capsys.readouterr().out


def test_conflicting_span_observations_cannot_produce_a_passing_preview(tmp_path, capsys):
    first = record(input_text="synthetic input", output="synthetic first")
    second = record(input_text="synthetic input", output="synthetic second")
    agent, trace = setup_files(tmp_path, [metric()], capture=first)
    trace.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n")
    assert main(args(tmp_path, agent, trace, "--format", "json", "--output-attribute", "gen_ai.output.messages")) == 3
    stdout, stderr = capsys.readouterr()
    result = json.loads(stdout)
    assert result["result"] == "INCOMPLETE"
    assert result["mapping"]["output"]["status"] == "mapped"
    assert any(reason["code"] == "conflicting_span" for reason in result["reasons"])
    assert "synthetic" not in non_evidence_output(stdout) + stderr


def test_presence_empty_is_observed_but_missing_is_not(tmp_path, capsys):
    agent, trace = setup_files(
        tmp_path, [metric("not-empty", "exact_match", {"negate": True, "forbidden": ""})], capture=record()
    )
    assert main(args(tmp_path, agent, trace)) == 3
    assert "SKIP" in capsys.readouterr().out
    trace.write_text(json.dumps(record(output="")) + "\n")
    assert main(args(tmp_path, agent, trace)) == 1
    out, err = capsys.readouterr()
    assert "FAIL score=0" in out
    assert "Warning" in err
    trace.write_text(json.dumps(record(output="ok")) + "\n")
    assert main(args(tmp_path, agent, trace)) == 0
    assert "PASS score=1" in capsys.readouterr().out


def _preview_capture(dialect, observations):
    capture = record()
    spans = []
    for index, (kind, output, parent) in enumerate(observations, 1):
        if dialect == "otel":
            attrs = [
                {
                    "key": "gen_ai.operation.name",
                    "value": {"stringValue": "invoke_agent" if kind == "agent" else "chat"},
                }
            ]
            if output is not None:
                attrs.append(
                    {
                        "key": "gen_ai.output.messages",
                        "value": {"stringValue": json.dumps([{"role": "assistant", "content": output}])},
                    }
                )
        else:
            attrs = [{"key": "langfuse.observation.type", "value": {"stringValue": kind}}]
            if output is not None:
                attrs.append({"key": "langfuse.observation.output", "value": {"stringValue": output}})
        span = {
            "traceId": TRACE,
            "spanId": f"{index:016x}",
            "startTimeUnixNano": str(index),
            "endTimeUnixNano": "10000000",
            "attributes": attrs,
        }
        if parent is not None:
            span["parentSpanId"] = f"{parent:016x}"
        spans.append(span)
    capture["resourceSpans"][0]["scopeSpans"][0]["spans"] = spans
    return capture


@pytest.mark.parametrize("dialect", ["otel", "langfuse"])
@pytest.mark.parametrize(
    "observations, forbidden, exit_code, outcome",
    [
        ([("agent", "private-root", None)], "private-root", 3, "SKIP"),
        ([("agent", "", None), ("generation", "private-child", 1)], "", 0, "PASS"),
        ([("agent", "private-root", None), ("generation", "private-child", 1)], "private-root", 0, "PASS"),
        ([("agent", None, None), ("generation", "private-child", 1)], "private-child", 1, "FAIL"),
        ([("generation", "private-first", None), ("generation", "", None)], "", 0, "PASS"),
        ([("generation", "private-first", None), ("generation", None, None)], "private-first", 1, "FAIL"),
        ([("generation", None, None)], "", 3, "SKIP"),
        ([("agent", "private-root", None), ("generation", "private-child", 1)], "private-child", 1, "FAIL"),
        ([("generation", "private-first", None), ("generation", "", None)], "private-first", 1, "FAIL"),
        (
            [("agent", "private-root", None), ("agent", None, 1), ("generation", "private-child", 2)],
            "private-root",
            0,
            "PASS",
        ),
        ([("agent", "private-root", None), ("generation", "private-unrelated", None)], "private-unrelated", 1, "FAIL"),
    ],
)
def test_preview_scores_selected_observed_output(
    tmp_path, capsys, dialect, observations, forbidden, exit_code, outcome
):
    agent, trace = setup_files(
        tmp_path,
        [metric("selected", "exact_match", {"negate": True, "forbidden": forbidden})],
        capture=_preview_capture(dialect, observations),
    )

    assert main(args(tmp_path, agent, trace)) == exit_code
    out, err = capsys.readouterr()
    assert f"kind=exact_match {outcome}" in out
    assert "private" not in non_evidence_output(out) + err


def test_preview_uses_shared_adapter_order_for_case_and_selected_output(tmp_path, capsys, monkeypatch):
    import harness_evals.trace_eval as trace_eval

    capture = _preview_capture("otel", [("generation", "private-late", None), ("generation", "private-early", None)])
    spans = capture["resourceSpans"][0]["scopeSpans"][0]["spans"]
    for span, nanos, text in (
        (spans[0], 1_720_000_000_000_000_100, "private-late-input"),
        (spans[1], 1_720_000_000_000_000_000, "private-early-input"),
    ):
        span["startTimeUnixNano"] = str(nanos)
        span["endTimeUnixNano"] = str(nanos + 1_000_000)
        span["attributes"].append(
            {
                "key": "gen_ai.input.messages",
                "value": {"stringValue": json.dumps([{"role": "user", "content": text}])},
            }
        )
    agent, trace = setup_files(
        tmp_path,
        [metric("selected", "exact_match", {"negate": True, "forbidden": "private-late"})],
        capture=capture,
    )
    observed = []
    validate = trace_eval.validate_metric

    def record_case(contract, case, **kwargs):
        observed.append(case)
        return validate(contract, case, **kwargs)

    monkeypatch.setattr(trace_eval, "validate_metric", record_case)
    assert main(args(tmp_path, agent, trace)) == 0
    out, err = capsys.readouterr()
    assert "kind=exact_match PASS" in out
    assert "private" not in non_evidence_output(out) + err
    assert len(observed) == 1
    assert observed[0].input == "private-late-input"
    assert observed[0].output == "private-early"
    assert [message.content for message in observed[0].messages] == [
        "private-late-input",
        "private-late",
        "private-early-input",
        "private-early",
    ]


def test_preview_ignores_unreadable_root_output_without_exposing_content(tmp_path, capsys):
    capture = _preview_capture("otel", [("agent", None, None), ("generation", "private-child", 1)])
    root = capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    root["attributes"].append(
        {"key": "gen_ai.output.messages", "value": {"stringValue": json.dumps([[{"content": "private-root"}]])}}
    )
    agent, trace = setup_files(
        tmp_path, [metric("selected", "exact_match", {"negate": True, "forbidden": "private-root"})], capture=capture
    )

    assert main(args(tmp_path, agent, trace)) == 0
    out, err = capsys.readouterr()
    assert "kind=exact_match PASS" in out
    assert "private" not in non_evidence_output(out) + err


def test_selectors_and_mode_isolation(tmp_path, capsys):
    agent, trace = setup_files(tmp_path, [metric()], capture=record(ids=(TRACE, OTHER)))
    config = json.loads(agent.read_text())
    config["evals"][0]["test"] = {"dataset": {"itemsPath": "../../missing"}, "metricSets": ["missing.yaml"]}
    config["evals"].append({"identifier": "unrelated", "bad": "private"})
    agent.write_text(json.dumps(config))
    assert main(args(tmp_path, agent, trace)) == 2
    assert "--eval-id" in capsys.readouterr().err
    assert main(args(tmp_path, agent, trace, "--eval-id", "chosen")) == 2
    assert "--trace-id" in capsys.readouterr().err
    assert main(args(tmp_path, agent, trace, "--eval-id", "chosen", "--trace-id", "1")) == 0
    capsys.readouterr()
    assert main(args(tmp_path, agent, trace, "--eval-id", "chosen", "--latest")) == 0
    assert OTHER in capsys.readouterr().out
    assert main(["trace", "eval", "--trace-file", str(trace), "--eval", str(agent), "--mode", "test"]) == 2
    assert "--eval-id" in capsys.readouterr().err


def test_safety_mixed_results_no_code_or_network(tmp_path, capsys, monkeypatch):
    entries = [
        metric("pass", options={"max_ms": 100}),
        metric("fail", options={"max_ms": 1}),
        {"identifier": "judge", "name": "Judge", "type": "METRIC_TYPE_LLM", "config": {"kind": "geval"}},
        {
            "identifier": "nested",
            "name": "Nested",
            "type": "METRIC_TYPE_COMPOSITE",
            "config": {
                "kind": "composite",
                "metrics": [
                    {"type": "code", "ref": "x", "config": {"path": "private.py"}},
                    {"type": "llm", "ref": "y", "config": {"kind": "geval"}},
                ],
            },
        },
    ]
    agent, trace = setup_files(tmp_path, entries, capture=record(output="private payload"))

    def forbidden(*a, **kw):
        raise AssertionError("network-or-code-executed")

    monkeypatch.setattr("socket.create_connection", forbidden)
    monkeypatch.setattr("importlib.util.spec_from_file_location", forbidden)
    assert main(args(tmp_path, agent, trace)) == 1
    out, err = capsys.readouterr()
    assert "PASS" in out and "FAIL" in out and out.count("SKIP") == 2
    assert "Required evidence was not observed" in out
    assert "private" not in non_evidence_output(out) + err and "network-or-code-executed" not in out + err


def test_error_redaction_and_priority(tmp_path, capsys, monkeypatch):
    agent, trace = setup_files(
        tmp_path,
        [metric("broken", options={"max_ms": 50}), metric("fail", options={"max_ms": 1})],
        overrides={"metricSettings": {"broken": {"monitorOverrideThreshold": 0}}},
    )
    from harness_evals.metrics.operational.latency import LatencyMetric

    original = LatencyMetric.measure

    def broken(self, case):
        if self.name == "broken":
            raise ValueError("private exception payload")
        return original(self, case)

    monkeypatch.setattr(LatencyMetric, "measure", broken)
    assert main(args(tmp_path, agent, trace)) == 4
    out, err = capsys.readouterr()
    assert "Metric 1" in out and "ERROR" in out and "FAIL" in out
    assert "broken" not in out
    assert "private exception" not in out + err


def test_limits_reference_escape_and_truncation(tmp_path, capsys):
    agent, trace = setup_files(tmp_path, [metric(options={"max_ms": 100})])
    trace.write_text(trace.read_text() + '{"resourceSpans": [')
    assert main(args(tmp_path, agent, trace)) == 3
    out, err = capsys.readouterr()
    assert "PASS" in out and "Result: INCOMPLETE" in out and "incomplete final" in err
    agent_data = json.loads(agent.read_text())
    agent_data["evals"][0]["metricSets"] = ["../../outside.yaml"]
    agent.write_text(json.dumps(agent_data))
    assert main(args(tmp_path, agent, trace)) == 2
    assert "outside" not in capsys.readouterr().err
    agent_data["evals"][0]["metricSets"] = []
    agent.write_text(json.dumps(agent_data))
    assert main(args(tmp_path, agent, trace)) == 2
    assert "at least one" in capsys.readouterr().err


def test_test_mode_allows_more_than_100_metric_set_references(tmp_path, capsys):
    agent, trace = setup_files(
        tmp_path,
        [metric(options={"max_ms": 100})],
        overrides={"test": {"dataset": {"itemsPath": "../empty.json"}}},
    )
    (tmp_path / "empty.json").write_text("[]")
    sets_dir = tmp_path / "sets"
    refs = []
    for idx in range(101):
        (sets_dir / f"m{idx}.yaml").write_text(
            json.dumps(
                {
                    "identifier": f"set-{idx}",
                    "name": f"Set {idx}",
                    "metrics": [metric(f"latency-{idx}", options={"max_ms": 100})],
                }
            )
        )
        refs.append(f"../sets/m{idx}.yaml")
    agent_data = json.loads(agent.read_text())
    agent_data["evals"][0]["metricSets"] = refs
    agent.write_text(json.dumps(agent_data))
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 0
    assert "Result: PASS" in capsys.readouterr().out
    agent_data["evals"][0]["metricSets"] = []
    agent.write_text(json.dumps(agent_data))
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 2
    assert "at least one test" in capsys.readouterr().err


def test_ambiguous_trace_and_group_are_rejected(tmp_path, capsys):
    agent, trace = setup_files(tmp_path, [metric()], capture=record(ids=(TRACE, "1" * 31 + "2")))
    assert main(args(tmp_path, agent, trace, "--trace-id", "1")) == 2
    assert "ambiguous" in capsys.readouterr().err
    config = json.loads(agent.read_text())
    config["evals"][0]["monitor"]["scope"] = "group"
    agent.write_text(json.dumps(config))
    assert main(args(tmp_path, agent, trace, "--latest")) == 2
    assert "Group preview is not implemented" in capsys.readouterr().err


def test_ambiguous_token_alias_fails_without_fabrication(tmp_path, capsys):
    agent, trace = setup_files(tmp_path, [metric("tokens", "token_cost", {"max_value": 10})])
    assert main(args(tmp_path, agent, trace)) == 2
    assert "Ambiguous token_cost max_value" in capsys.readouterr().out


@pytest.mark.parametrize("command_name", ["eval", "validate"])
@pytest.mark.parametrize("kind", ["latency", "regex", "schema_validation", "composite"])
def test_preview_never_discovers_metric_plugins(tmp_path, capsys, monkeypatch, command_name, kind):
    from harness_evals import plugins
    from harness_evals.metrics import factory

    # Exercise fresh catalog construction even if another test warmed its cache.
    monkeypatch.setattr(factory, "_catalog_registry", factory._catalog_registry.__wrapped__)

    class Plugin:
        def __init__(self, name):
            self.name = name

        def load(self):
            pytest.fail("plugin entry point loaded")

    def discover(group):
        pytest.fail("plugin entry points discovered")

    monkeypatch.setattr(plugins, "entry_points", discover)
    monkeypatch.setattr(plugins, "_ENTRY_POINTS_DISCOVERED", False)
    monkeypatch.setitem(plugins._ENTRY_POINTS, plugins.METRICS, {name: Plugin(name) for name in (kind, "unrelated")})
    monkeypatch.setitem(plugins._REGISTRIES, plugins.METRICS, {kind: object})
    if kind == "composite":
        config = {
            "kind": "composite",
            "metrics": [
                {
                    "ref": "regex",
                    "type": "heuristic",
                    "config": {"kind": "regex", "options": {"negate": True, "forbidden": "bad"}},
                },
                {"ref": "latency", "type": "heuristic", "config": {"kind": "latency"}},
            ],
        }
        entry = {"identifier": kind, "name": kind, "type": "METRIC_TYPE_COMPOSITE", "config": config}
    elif kind == "regex":
        entry = metric(kind, kind, {"negate": True, "forbidden": "bad"})
    elif kind == "schema_validation":
        entry = metric(kind, kind, {"schema": {"type": "object"}})
    else:
        entry = metric(kind, kind)
    agent, trace = setup_files(tmp_path, [entry], capture=record(output="{}"))
    command = args(tmp_path, agent, trace, "--format", "json")
    command[1] = command_name
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["metrics"][0]["outcome"] in {"PASS", "READY"}
    if command_name == "validate":
        command = [
            "trace",
            "validate",
            "--eval",
            str(agent),
            "--source-root",
            str(tmp_path),
            "--mode",
            "monitor",
            "--format",
            "json",
        ]
        assert main(command) == 0
        assert json.loads(capsys.readouterr().out)["metrics"][0]["outcome"] == "VALID"


def test_test_only_threshold_precedence_and_missing_expected(tmp_path, capsys, monkeypatch):
    metrics = [
        metric("override", "token_cost", threshold=0.99, weight=0),
        metric("configured", "token_cost", threshold=0.99),
        metric("top", "token_cost", threshold=0.97),
        metric("default", "token_cost"),
        metric("expected", "exact_match", threshold=0),
        metric("negative", "contains", {"negate": True, "forbidden": "not present"}),
        {"identifier": "judge", "name": "Judge", "type": "METRIC_TYPE_LLM", "config": {"kind": "geval"}},
    ]
    metrics[1]["config"]["threshold"] = 0.95
    agent, trace = setup_files(
        tmp_path,
        metrics,
        overrides={
            "test": {"dataset": {"itemsPath": "private-unmatched-dataset.jsonl"}},
            "metricSettings": {"override": {"testOverrideThreshold": 0, "monitorOverrideThreshold": 0.99}},
        },
        capture=record(output="private trace", tokens=400),
    )
    data = json.loads(agent.read_text())
    del data["evals"][0]["monitor"]
    agent.write_text(json.dumps(data))

    def forbidden(*args, **kwargs):
        raise AssertionError("network or code executed")

    monkeypatch.setattr("socket.create_connection", forbidden)
    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("subprocess.Popen", forbidden)
    monkeypatch.setattr("importlib.util.spec_from_file_location", forbidden)
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 4
    out, err = capsys.readouterr()
    assert "Metric 1 type=heuristic kind=token_cost PASS score=0.96" in out
    assert "Metric 2 type=heuristic kind=token_cost PASS" in out
    assert "Metric 3 type=heuristic kind=token_cost FAIL" in out
    assert "Metric 4 type=heuristic kind=token_cost PASS" in out
    assert "Metric 5 type=heuristic kind=exact_match SKIP" in out
    assert "Metric 6 type=heuristic kind=contains PASS score=1" in out
    assert "Metric 7 type=llm kind=geval SKIP" in out
    assert "private" not in non_evidence_output(out) + err and "network or code" not in out + err


def test_test_override_isolated_from_monitor_and_only_selected_dependencies(tmp_path, capsys, monkeypatch):
    agent, trace = setup_files(
        tmp_path,
        [metric("shared", "token_cost", threshold=0.99)],
        overrides={
            "test": {"dataset": {"itemsPath": "never-read"}, "metricSets": ["../sets/test.yaml"]},
            "metricSettings": {"chosen-metric": {"testOverrideThreshold": 0.95, "monitorOverrideThreshold": 0.99}},
        },
        capture=record(tokens=400),
    )
    (tmp_path / "sets" / "test.yaml").write_text(
        json.dumps({"identifier": "test", "name": "Test", "metrics": [metric("chosen-metric", "token_cost")]})
    )
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 4
    out, _ = capsys.readouterr()
    assert "PASS score=0.96" in out and "Result: ERROR" in out
    assert "chosen-metric" not in out and "shared" not in out
    assert main(args(tmp_path, agent, trace)) == 1
    out, _ = capsys.readouterr()
    assert "shared" not in out and "FAIL score=0.96" in out

    data = json.loads(agent.read_text())
    data["evals"][0]["metricSets"] = ["../../private-unselected"]
    data["evals"][0]["monitor"] = {"metricSets": ["private-unselected"], "scope": "invalid", "unknown": "ignored"}
    data["evals"][0]["metricSettings"]["chosen-metric"]["monitorOverrideThreshold"] = "invalid"
    agent.write_text(json.dumps(data))
    opened = []
    original_open = os.open

    def tracked_open(path, *args, **kwargs):
        opened.append((str(path), kwargs.get("dir_fd")))
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", tracked_open)
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 4
    assert {path for path, _ in opened} == {
        str(tmp_path.resolve()),
        str(trace),
        "agents",
        "agent.yaml",
        "sets",
        "test.yaml",
    }
    assert all(fd is not None for path, fd in opened if path in {"agents", "agent.yaml", "sets", "test.yaml"})
    out, err = capsys.readouterr()
    assert "PASS score=0.96" in out and "private" not in non_evidence_output(out) + err


def test_mixed_mode_uses_its_own_override_for_the_same_metric(tmp_path, capsys):
    agent, trace = setup_files(
        tmp_path,
        [metric("cost", "token_cost", threshold=0.9)],
        overrides={
            "test": {"dataset": {"itemsPath": "unread"}},
            "metricSettings": {"cost": {"testOverrideThreshold": 0.95, "monitorOverrideThreshold": 0.99}},
        },
        capture=record(tokens=400),
    )
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 4
    assert "PASS score=0.96" in capsys.readouterr().out
    assert main(args(tmp_path, agent, trace)) == 1
    assert "FAIL score=0.96" in capsys.readouterr().out


def test_test_mode_requires_explicit_test_and_nonempty_selected_metrics(tmp_path, capsys):
    agent, trace = setup_files(tmp_path, [metric()])
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 2
    assert "explicit test" in capsys.readouterr().err
    data = json.loads(agent.read_text())
    data["evals"][0]["test"] = {}
    agent.write_text(json.dumps(data))
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 2
    assert "incomplete" in capsys.readouterr().err
    data["evals"][0]["test"] = {"dataset": {"itemsPath": "unread"}, "metricSets": []}
    agent.write_text(json.dumps(data))
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 4
    assert "PASS" in capsys.readouterr().out
    (tmp_path / "sets" / "metrics.yaml").write_text(json.dumps({"identifier": "s", "name": "S", "metrics": []}))
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 2
    assert "must contain metrics" in capsys.readouterr().err


@pytest.mark.parametrize("location", ["root", "evaluation", "agent", "test"])
def test_test_mode_rejects_unknown_selected_fields_without_echoing_values(tmp_path, capsys, location):
    agent, trace = setup_files(tmp_path, [metric()], overrides={"test": {"dataset": {"itemsPath": "unread"}}})
    data = json.loads(agent.read_text())
    locations = {"root": data, "evaluation": data["evals"][0], "agent": data["agent"], "test": data["evals"][0]["test"]}
    locations[location]["private-field"] = "private-value"
    agent.write_text(json.dumps(data))
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 2
    out, err = capsys.readouterr()
    assert "private" not in non_evidence_output(out) + err


def test_test_mode_rejects_symlink_escape_and_plugins(tmp_path, capsys, monkeypatch):
    from harness_evals import plugins

    agent, trace = setup_files(tmp_path, [metric()], overrides={"test": {"dataset": {"itemsPath": "unread"}}})
    data = json.loads(agent.read_text())
    data["evals"][0]["test"]["metricSets"] = ["link.yaml"]
    agent.write_text(json.dumps(data))
    (agent.parent / "link.yaml").symlink_to(tmp_path / "sets" / "metrics.yaml")
    command = args(tmp_path, agent, trace, "--mode", "test", "--source-root", str(agent.parent))
    assert main(command) == 2
    out, err = capsys.readouterr()
    assert "link.yaml" not in out + err and str(tmp_path) not in out + err

    data["evals"][0]["test"]["metricSets"] = []
    agent.write_text(json.dumps(data))
    from harness_evals.metrics.deterministic.exact_match import ExactMatchMetric

    monkeypatch.setitem(plugins._REGISTRIES, plugins.METRICS, {"unrelated": ExactMatchMetric})
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 4
    out, err = capsys.readouterr()
    assert "kind=latency PASS" in out and "private" not in non_evidence_output(out) + err


def test_test_mode_no_evidence_zero_and_redacted_errors(tmp_path, capsys, monkeypatch):
    entries = [
        metric("private-label", "token_cost", threshold=0),
        metric("private-expected", "exact_match", threshold=0),
        metric("private-kind", "private-path-or-payload"),
        {"identifier": "private-judge", "name": "Judge", "type": "METRIC_TYPE_LLM", "config": {"kind": "geval"}},
    ]
    agent, trace = setup_files(tmp_path, entries, overrides={"test": {"dataset": {"itemsPath": "private-dataset"}}})
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 4
    out, err = capsys.readouterr()
    assert out.count("SKIP") == 4 and "PASS" not in out
    assert "private" not in non_evidence_output(out) + err and "Result: ERROR" in out
    trace.write_text(json.dumps(record(tokens=0)) + "\n")
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 4
    out, err = capsys.readouterr()
    assert "kind=token_cost PASS score=1" in out
    assert "private" not in non_evidence_output(out) + err

    data = json.loads(agent.read_text())
    data["evals"][0]["test"]["metricSets"] = ["../../private-path.yaml"]
    agent.write_text(json.dumps(data))
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 2
    out, err = capsys.readouterr()
    assert "private" not in non_evidence_output(out) + err

    data["evals"][0]["test"]["metricSets"] = []
    agent.write_text(json.dumps(data))
    (tmp_path / "sets" / "metrics.yaml").write_text(
        json.dumps({"identifier": "s", "name": "S", "metrics": [metric(config={"apiKey": "private-secret"})]})
    )
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 2
    out, err = capsys.readouterr()
    assert "private" not in non_evidence_output(out) + err

    from harness_evals.metrics.operational.latency import LatencyMetric

    def broken(self, case):
        raise ValueError("private exception")

    monkeypatch.setattr(LatencyMetric, "measure", broken)
    (tmp_path / "sets" / "metrics.yaml").write_text(
        json.dumps({"identifier": "s", "name": "S", "metrics": [metric("private-name")]})
    )
    assert main(args(tmp_path, agent, trace, "--mode", "test")) == 4
    out, err = capsys.readouterr()
    assert "ERROR" in out and "private" not in non_evidence_output(out) + err


def test_cancellation_is_not_converted_to_score():
    from harness_evals.metrics.operational.latency import LatencyMetric

    class Metric(LatencyMetric):
        async def a_measure(self, case):
            raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_score(None, Metric()))


JUDGE_FLAGS = ()


def judge_metric(**config):
    return {
        "identifier": "private-judge-label",
        "name": "private-judge-name",
        "type": "METRIC_TYPE_LLM",
        "config": {"kind": "geval", "metadata": {"provider": "harness_gateway", "model": "local-model"}, **config},
    }


@pytest.mark.parametrize("command_name", ["eval", "validate"])
def test_judge_preview_does_not_discover_plugins(tmp_path, capsys, monkeypatch, command_name):
    from harness_evals import plugins
    from harness_evals.llm.base import BaseLLM
    from harness_evals.metrics import factory

    class Judge(BaseLLM):
        async def generate(self, prompt, **kwargs):
            raise AssertionError("unexpected request")

        async def generate_json(self, prompt, schema, **kwargs):
            return {"score": 1, "reasoning": "ok"}

    def discover(group):
        pytest.fail("plugin entry points discovered")

    monkeypatch.setattr(factory, "_catalog_registry", factory._catalog_registry.__wrapped__)
    monkeypatch.setattr(plugins, "entry_points", discover)
    monkeypatch.setattr(plugins, "_ENTRY_POINTS_DISCOVERED", False)
    monkeypatch.setitem(plugins._REGISTRIES, plugins.METRICS, {"geval": object})
    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda *args: Judge())
    agent, trace = setup_files(tmp_path, [judge_metric()], capture=record(input_text="x", output="y"))
    flags = JUDGE_FLAGS if command_name == "eval" else ()
    command = args(tmp_path, agent, trace, "--format", "json", *flags)
    command[1] = command_name
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["metrics"][0]["outcome"] == (
        "PASS" if command_name == "eval" else "READY"
    )


@pytest.mark.parametrize(
    "latency_limit, broken, expected_exit, expected_result",
    [(100, False, 3, "INCOMPLETE"), (1, False, 1, "FAIL"), (1, True, 4, "ERROR")],
)
def test_missing_parent_skips_output_and_judge_with_result_precedence(
    tmp_path, capsys, caplog, monkeypatch, latency_limit, broken, expected_exit, expected_result
):
    from harness_evals.metrics.deterministic.contains import ContainsMetric
    from harness_evals.metrics.deterministic.exact_match import ExactMatchMetric
    from harness_evals.metrics.operational.latency import LatencyMetric

    capture = record(input_text="private-input", output="private-output")
    capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["parentSpanId"] = "00000000000000ff"
    metrics = [
        metric("latency", options={"max_ms": latency_limit}),
        metric("exact", "exact_match", {"negate": True, "forbidden": "private-forbidden"}),
        metric("contains", "contains", {"negate": True, "forbidden": "private-forbidden"}),
        judge_metric(criteria="private-criteria"),
    ]
    if broken:
        metrics.append(metric("broken", options={"max_ms": 100}))
    agent, trace = setup_files(tmp_path, metrics, capture=capture)
    calls = []

    def forbidden(*args, **kwargs):
        calls.append("unexpected output scoring or network")
        raise AssertionError("private-unexpected-call")

    original_latency = LatencyMetric.measure

    def latency_measure(self, case):
        if self.name == "broken":
            raise ValueError("private-error")
        return original_latency(self, case)

    monkeypatch.setattr(LatencyMetric, "measure", latency_measure)
    monkeypatch.setattr(ExactMatchMetric, "measure", forbidden)
    monkeypatch.setattr(ContainsMetric, "measure", forbidden)
    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", forbidden)
    monkeypatch.setattr("harness_evals.trace_eval._preview_output", forbidden)
    monkeypatch.setattr("socket.create_connection", forbidden)
    monkeypatch.setattr("socket.socket.connect", forbidden)

    assert main(args(tmp_path, agent, trace, *JUDGE_FLAGS)) == expected_exit
    out, err = capsys.readouterr()
    assert f"Result: {expected_result}" in out
    assert f"kind=latency {'PASS' if latency_limit == 100 else 'FAIL'}" in out
    assert "kind=exact_match SKIP" in out
    assert "kind=contains SKIP" in out
    assert "kind=geval SKIP" in out
    assert "parent not present" in err
    assert "will leave this machine" not in err
    assert "private" not in non_evidence_output(out) + err + caplog.text
    assert calls == []


def test_missing_parent_latency_only_is_incomplete(tmp_path, capsys):
    capture = record()
    capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["parentSpanId"] = "00000000000000ff"
    agent, trace = setup_files(tmp_path, [metric(options={"max_ms": 100})], capture=capture)

    assert main(args(tmp_path, agent, trace)) == 3
    out, err = capsys.readouterr()
    assert "kind=latency PASS" in out and "Result: INCOMPLETE" in out
    assert "parent not present" in err


@pytest.mark.parametrize("kind", ["exact_match", "geval"])
def test_missing_parent_blocks_output_even_if_admission_allows_missing(tmp_path, capsys, monkeypatch, kind):
    from types import SimpleNamespace

    from harness_evals.metrics.deterministic.exact_match import ExactMatchMetric

    capture = record(input_text="private-input", output="private-output")
    capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["parentSpanId"] = "00000000000000ff"
    entry = (
        metric("exact", "exact_match", {"negate": True, "forbidden": "private-forbidden"})
        if kind == "exact_match"
        else judge_metric(criteria="private-criteria")
    )
    agent, trace = setup_files(tmp_path, [entry], capture=capture)
    monkeypatch.setattr("harness_evals.trace_eval.validate_metric", lambda *args, **kwargs: SimpleNamespace(ready=True))
    monkeypatch.setattr(ExactMatchMetric, "measure", lambda *args: pytest.fail("output was scored"))
    monkeypatch.setattr(
        "harness_evals.metrics.factory.build_llm_provider", lambda *args: pytest.fail("provider was created")
    )

    assert main(args(tmp_path, agent, trace, *JUDGE_FLAGS)) == 3
    out, err = capsys.readouterr()
    assert f"kind={kind} SKIP: Output cannot be selected" in out
    assert "Result: INCOMPLETE" in out and "private" not in non_evidence_output(out) + err


def test_missing_parent_invalid_output_configuration_remains_error(tmp_path, capsys):
    capture = record(output="private-output")
    capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["parentSpanId"] = "00000000000000ff"
    metrics = [metric("latency", options={"max_ms": 1}), metric("exact", "exact_match", {"negate": True})]
    agent, trace = setup_files(tmp_path, metrics, capture=capture)

    assert main(args(tmp_path, agent, trace)) == 2
    out, err = capsys.readouterr()
    assert "kind=latency FAIL" in out and "kind=exact_match ERROR" in out
    assert "Result: ERROR" in out and "private" not in non_evidence_output(out) + err


def test_linked_complete_trace_still_scores_output_and_judge(tmp_path, capsys, monkeypatch):
    from harness_evals.llm.base import BaseLLM

    calls = []

    class StubGateway(BaseLLM):
        async def generate(self, prompt, **kwargs):
            raise AssertionError("unexpected generation")

        async def generate_json(self, prompt, schema, **kwargs):
            calls.append("scored")
            return {"score": 1, "reasoning": "private-reason"}

    def provider(model):
        calls.append("provider")
        return StubGateway()

    capture = _preview_capture("otel", [("agent", None, None), ("generation", "private-output", 1)])
    root = capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    root["attributes"].append(
        {
            "key": "gen_ai.input.messages",
            "value": {"stringValue": json.dumps([{"role": "user", "content": "private-input"}])},
        }
    )
    metrics = [
        metric("latency", options={"max_ms": 100}),
        metric("exact", "exact_match", {"negate": True, "forbidden": "private-forbidden"}),
        judge_metric(criteria="private-criteria"),
    ]
    agent, trace = setup_files(tmp_path, metrics, capture=capture)
    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", provider)

    assert main(args(tmp_path, agent, trace, *JUDGE_FLAGS)) == 0
    out, err = capsys.readouterr()
    assert "kind=latency PASS" in out and "kind=exact_match PASS" in out and "kind=geval PASS" in out
    assert "Result: PASS" in out and calls == ["provider", "scored"]
    assert "private" not in non_evidence_output(out) + err


def gateway_env(monkeypatch):
    monkeypatch.setenv("HARNESS_TOKEN", "private-credential")
    monkeypatch.delenv("LLM_GATEWAY_API_KEY", raising=False)
    monkeypatch.setenv("LLM_GATEWAY_BASE_URL", "https://gateway.invalid/llm-gw/v1")


@pytest.mark.parametrize("mode", ["monitor", "test"])
def test_judge_scored_through_factory_and_async_runner(tmp_path, capsys, monkeypatch, mode):
    from harness_evals.llm.base import BaseLLM

    gateway_env(monkeypatch)
    calls = []

    class StubGateway(BaseLLM):
        def __init__(self, *, model, base_url, **kwargs):
            calls.append((model, base_url))

        async def generate(self, prompt, **kwargs):
            raise AssertionError("GEval should use generate_json")

        async def generate_json(self, prompt, schema, **kwargs):
            warning = capsys.readouterr().err
            assert "will leave this machine" in warning and "expected evidence" in warning
            assert "private-input" in prompt and "private-output" in prompt and "private-criteria" in prompt
            assert schema["required"] == ["reasoning", "score"]
            calls.append("scored")
            return {"score": 0.75, "reasoning": "private reasoning"}

    monkeypatch.setattr("harness_evals.metrics.factory.HarnessGatewayOpenAILLM", StubGateway)
    judge = judge_metric(criteria="private-criteria")
    judge["llmConfig"] = {"connectorRef": "private-connector", "model": "local-model"}
    overrides = {"test": {"dataset": {"itemsPath": "../empty.json"}}}
    agent, trace = setup_files(
        tmp_path, [judge], overrides=overrides, capture=record(input_text="private-input", output="private-output")
    )
    (tmp_path / "empty.json").write_text("[]")
    assert main(args(tmp_path, agent, trace, "--mode", mode)) == 1
    out, err = capsys.readouterr()
    assert "PASS score=0.75" not in out  # Default threshold is 0.8.
    assert "FAIL score=0.75" in out
    assert calls == [("local-model", "https://gateway.invalid/llm-gw/v1"), "scored"]
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("provider", ["openai", "anthropic", "harness_gateway"])
def test_judge_uses_provider_and_model_from_config(tmp_path, capsys, monkeypatch, provider):
    from harness_evals.llm.base import BaseLLM

    class Judge(BaseLLM):
        async def generate(self, prompt, **kwargs):
            raise AssertionError("unexpected generation")

        async def generate_json(self, prompt, schema, **kwargs):
            return {"score": 1, "reasoning": "ok"}

    seen = []

    def build(config):
        seen.append(config["metadata"])
        return Judge()

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", build)
    agent, trace = setup_files(
        tmp_path,
        [judge_metric(metadata={"provider": provider, "model": "configured-model"})],
        capture=record(input_text="x", output="y"),
    )
    assert main(args(tmp_path, agent, trace)) == 0
    assert seen == [{"provider": provider, "model": "configured-model"}]


@pytest.mark.parametrize("missing", ["input", "output"])
def test_judge_requires_actual_evidence_before_provider(tmp_path, capsys, monkeypatch, missing):
    capture = record(input_text=None if missing == "input" else "x", output=None if missing == "output" else "y")
    agent, trace = setup_files(tmp_path, [judge_metric()], capture=capture)
    monkeypatch.setattr(
        "harness_evals.metrics.factory.build_llm_provider", lambda *a: pytest.fail("provider constructed")
    )
    assert main(args(tmp_path, agent, trace, *JUDGE_FLAGS)) == 3
    out, err = capsys.readouterr()
    assert "Required evidence was not observed" in out and "will leave" not in err


def test_judge_requires_credentials_without_leaking_values(tmp_path, capsys, monkeypatch):
    agent, trace = setup_files(tmp_path, [judge_metric()], capture=record(input_text="x", output="y"))
    monkeypatch.delenv("HARNESS_TOKEN", raising=False)
    monkeypatch.delenv("LLM_GATEWAY_API_KEY", raising=False)
    assert main(args(tmp_path, agent, trace, *JUDGE_FLAGS)) == 4
    out, err = capsys.readouterr()
    assert "ERROR" in out and "private-credential" not in out + err


@pytest.mark.parametrize(
    "url",
    [
        "http://remote.invalid/llm-gw/v1",
        "https://user:password@gateway.invalid/v1",
        "https://gateway.invalid/v1?private",
        "https://gateway.invalid/v1#private",
        "https://gateway.invalid/v1?",
        "https://gateway.invalid/no-version",
        "https://gateway.invalid:bad/v1",
    ],
)
def test_judge_rejects_unsafe_url_without_logging_it(tmp_path, capsys, monkeypatch, url):
    gateway_env(monkeypatch)
    monkeypatch.setenv("LLM_GATEWAY_BASE_URL", url)
    monkeypatch.setattr("harness_evals.metrics.factory.HarnessGatewayOpenAILLM", lambda **kw: pytest.fail("built"))
    agent, trace = setup_files(tmp_path, [judge_metric()], capture=record(input_text="x", output="y"))
    assert main(args(tmp_path, agent, trace, *JUDGE_FLAGS)) == 4
    out, err = capsys.readouterr()
    assert "gateway.invalid" not in out + err and "password" not in out + err
    assert "ERROR" in out


def test_judge_uses_effective_yaml_override(tmp_path, capsys, monkeypatch):
    chosen = []
    from harness_evals.llm.base import BaseLLM

    class StubGateway(BaseLLM):
        async def generate(self, prompt, **kwargs):
            raise AssertionError

        async def generate_json(self, prompt, schema, **kwargs):
            return {"score": 1, "reasoning": "private"}

    def build(config):
        chosen.append(config["metadata"]["model"])
        return StubGateway()

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", build)
    judge = judge_metric()
    judge["llmConfig"] = {"connectorRef": "private-ref", "model": "local-model"}
    overrides = {
        "llmSettings": {
            "private-judge-label": {"monitorOverrideLlmConfig": {"connectorRef": "private-ref", "model": "other-model"}}
        }
    }
    agent, trace = setup_files(tmp_path, [judge], overrides=overrides, capture=record(input_text="x", output="y"))
    assert main(args(tmp_path, agent, trace)) == 0
    assert chosen == ["other-model"]


@pytest.mark.parametrize("mode", ["monitor", "test"])
@pytest.mark.parametrize(
    "response, expected_score",
    [
        ({"reasoning": "private-reason"}, 0),
        ({"score": None, "reasoning": "private-reason"}, 0),
        ({"score": "private-malformed", "reasoning": "private-reason"}, 0),
        ({"score": True, "reasoning": "private-reason"}, 1),
        ({"score": False, "reasoning": "private-reason"}, 0),
        ({"score": float("nan"), "reasoning": "private-reason"}, 1),
        ({"score": float("inf"), "reasoning": "private-reason"}, 1),
        ({"score": float("-inf"), "reasoning": "private-reason"}, 0),
        ({"score": "NaN", "reasoning": "private-reason"}, 1),
        ({"score": "1e999", "reasoning": "private-reason"}, 1),
        ({"score": -0.01, "reasoning": "private-reason"}, 0),
        ({"score": 1.01, "reasoning": "private-reason"}, 1),
        ({"score": 10**400, "reasoning": "private-reason"}, None),
        ({"score": {"private": "payload"}, "reasoning": "private-reason"}, 0),
        (["private-response"], None),
        ({"score": 0, "reasoning": "private-reason"}, 0),
        ({"score": 1, "reasoning": "private-reason"}, 1),
        ({"score": 0.75, "reasoning": "private-reason"}, 0.75),
        ({"score": "0.625", "reasoning": "private-reason"}, 0.625),
    ],
)
def test_judge_score_validation_at_zero_threshold(
    tmp_path, capsys, caplog, monkeypatch, mode, response, expected_score
):
    from harness_evals.llm.base import BaseLLM

    calls = []

    class StubGateway(BaseLLM):
        async def generate(self, prompt, **kwargs):
            raise AssertionError("unexpected generation")

        async def generate_json(self, prompt, schema, **kwargs):
            calls.append("scored")
            return response

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda model: StubGateway())
    judge = judge_metric(criteria="private-criteria")
    judge["threshold"] = 0.0
    agent, trace = setup_files(
        tmp_path,
        [judge],
        overrides={"test": {"dataset": {"itemsPath": "../empty.json"}}},
        capture=record(input_text="private-input", output="private-output"),
    )
    (tmp_path / "empty.json").write_text("[]")
    expected_exit = 4 if expected_score is None else 0
    assert main(args(tmp_path, agent, trace, "--mode", mode, *JUDGE_FLAGS)) == expected_exit
    out, err = capsys.readouterr()
    assert calls == ["scored"]
    if expected_score is None:
        assert "kind=geval ERROR: Metric execution failed." in out
        assert "Result: ERROR" in out and "PASS" not in out
    else:
        assert f"kind=geval PASS score={expected_score:g}" in out
        assert "Result: PASS" in out
    assert "private" not in non_evidence_output(out) + err + caplog.text


def test_preview_judge_preserves_sdk_fallback(tmp_path, capsys, monkeypatch):
    from harness_evals.llm.base import BaseLLM

    class Judge(BaseLLM):
        async def generate(self, prompt, **kwargs):
            raise AssertionError("unexpected generation")

        async def generate_json(self, prompt, schema, **kwargs):
            return {"score": "not-a-number", "reasoning": "fallback"}

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda config: Judge())
    judge = judge_metric(threshold=0.0)
    judge["threshold"] = 0.0
    agent, trace = setup_files(tmp_path, [judge], capture=record(input_text="x", output="y"))
    assert main(args(tmp_path, agent, trace)) == 0
    assert "PASS score=0" in capsys.readouterr().out


def test_judge_errors_are_sanitized_and_take_precedence(tmp_path, capsys, caplog, monkeypatch):
    import logging

    gateway_env(monkeypatch)
    from harness_evals.llm.base import BaseLLM

    class BrokenGateway(BaseLLM):
        def __init__(self, *, model, base_url):
            pass

        async def generate(self, prompt, **kwargs):
            raise AssertionError

        async def generate_json(self, prompt, schema, **kwargs):
            logging.getLogger("provider").error("private-provider-log %s", prompt)
            raise RuntimeError("private-provider-error")

    monkeypatch.setattr("harness_evals.llm.harness_gateway.HarnessGatewayOpenAILLM", BrokenGateway)
    agent, trace = setup_files(
        tmp_path,
        [judge_metric(), metric("fail", options={"max_ms": 1})],
        capture=record(input_text="private-input", output="private-output"),
    )
    assert main(args(tmp_path, agent, trace, *JUDGE_FLAGS)) == 4
    out, err = capsys.readouterr()
    assert "ERROR" in out and "FAIL" in out and "Result: ERROR" in out
    assert "private" not in non_evidence_output(out) + err + caplog.text


@pytest.mark.parametrize(
    "config",
    [
        {"kind": "other-judge"},
        {"options": {"unknown-private": "private"}},
        {"rubric": [{"min_score": 0, "max_score": 1, "description": "private"}]},
        {"criteria": 4},
        {"llm_config": None},
        {"llm_config": {"model": "local-model"}},
        {"llm_config": {"model": "local-model", "unknown": "private"}},
    ],
)
def test_judge_unknown_config_never_constructs_provider(tmp_path, capsys, monkeypatch, config):
    agent, trace = setup_files(tmp_path, [judge_metric(**config)], capture=record(input_text="x", output="y"))
    monkeypatch.setattr(
        "harness_evals.metrics.factory.build_llm_provider", lambda *a: pytest.fail("provider constructed")
    )
    assert main(args(tmp_path, agent, trace, *JUDGE_FLAGS)) == 2
    out, err = capsys.readouterr()
    assert "private" not in non_evidence_output(out) + err


def test_judge_registry_mismatch_never_constructs_provider(tmp_path, capsys, monkeypatch):
    agent, trace = setup_files(tmp_path, [judge_metric()], capture=record(input_text="x", output="y"))
    monkeypatch.setattr("harness_evals.trace_eval._llm_metric_registry", lambda **kwargs: {})
    monkeypatch.setattr(
        "harness_evals.metrics.factory.build_llm_provider", lambda *a: pytest.fail("provider constructed")
    )
    assert main(args(tmp_path, agent, trace, *JUDGE_FLAGS)) == 4
    assert "reviewed built-in" in capsys.readouterr().out


@pytest.mark.parametrize(
    "base,expected",
    [
        ("http://127.0.0.1:8000/llm-gw/v1", "http://127.0.0.1:8000/llm-gw/v1"),
        ("https://gateway.invalid/ng", "https://gateway.invalid/llm-gw/v1"),
    ],
)
def test_gateway_url_resolution(monkeypatch, base, expected):
    from harness_evals.trace_eval import _gateway_url

    monkeypatch.delenv("LLM_GATEWAY_BASE_URL", raising=False)
    monkeypatch.delenv("HARNESS_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_GATEWAY_BASE_URL" if base.endswith("/v1") else "HARNESS_BASE_URL", base)
    assert _gateway_url() == expected


def test_judge_interruption_is_not_an_error_score(tmp_path, capsys, monkeypatch):
    from harness_evals.llm.base import BaseLLM

    gateway_env(monkeypatch)

    class CancelledGateway(BaseLLM):
        def __init__(self, *, model, base_url, **kwargs):
            pass

        async def generate(self, prompt, **kwargs):
            raise AssertionError

        async def generate_json(self, prompt, schema, **kwargs):
            raise asyncio.CancelledError()

    monkeypatch.setattr("harness_evals.metrics.factory.HarnessGatewayOpenAILLM", CancelledGateway)
    agent, trace = setup_files(tmp_path, [judge_metric()], capture=record(input_text="x", output="y"))
    with pytest.raises(asyncio.CancelledError):
        main(args(tmp_path, agent, trace, *JUDGE_FLAGS))
    out, err = capsys.readouterr()
    assert "Result: ERROR" not in out and "will leave" in err


def test_json_shows_scored_values_and_config_on_request(tmp_path, capsys):
    capture = _preview_capture("otel", [("agent", "private-root", None), ("generation", "private-child", 1)])
    span = capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    span["attributes"].append(
        {
            "key": "gen_ai.input.messages",
            "value": {"stringValue": json.dumps([{"role": "user", "content": "private-input"}])},
        }
    )
    entries = [metric("private-label", "exact_match", {"negate": True, "forbidden": "private-child"}, threshold=0.7)]
    agent, trace = setup_files(
        tmp_path,
        entries,
        capture=capture,
        overrides={"metricSettings": {"private-label": {"monitorOverrideThreshold": 0.9}}},
    )
    command = args(tmp_path, agent, trace, "--format", "json", "--explain")
    assert main(command) == 1
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["schema_version"] == 1 and result["sdk_version"] and result["mode"] == "monitor"
    assert result["result"] == "FAIL" and result["metrics"][0]["threshold"] == 0.9
    assert result["metrics"][0]["reasons"][0]["code"] == "threshold_not_met"
    assert result["evidence"] == {"input_observed": True, "output_observed": True}
    assert "private" not in non_evidence_output(out) + err

    assert main([*command, "--show-config"]) == 1
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["values"] == {"input": "private-input", "output": "private-child"}
    assert result["metrics"][0]["config"] == {
        "label": "private-label",
        "options": {"case_sensitive": True, "negate": True, "forbidden": "private-child"},
        "threshold": 0.9,
    }
    assert "trace diagnostics" in err and "--show-config" in err
    assert any(message["content"] == "private-child" for message in result["eval_case"]["messages"])


@pytest.mark.parametrize("mode", ["monitor", "test"])
def test_validate_is_config_only_and_checks_trace_readiness(tmp_path, capsys, monkeypatch, mode):
    entries = [
        metric("cost", "latency", {"max_value": 1000}),
        metric("negative", "contains", {"negate": True, "forbidden": "secret"}),
        judge_metric(criteria="private-criteria"),
    ]
    agent, trace = setup_files(
        tmp_path,
        entries,
        overrides={"test": {"dataset": {"itemsPath": "unread"}}},
        capture=record(input_text="x", output="y", tokens=2),
    )
    command = [
        "trace",
        "validate",
        "--eval",
        str(agent),
        "--source-root",
        str(tmp_path),
        "--mode",
        mode,
        "--format",
        "json",
    ]

    def forbidden(*args, **kwargs):
        pytest.fail("scorer, factory, plugin or network invoked")

    monkeypatch.setattr("harness_evals.trace_eval.build_metric", forbidden)
    monkeypatch.setattr("harness_evals.trace_eval._ensure_builtin_factory", forbidden)
    monkeypatch.setattr("harness_evals.plugins._discover_entry_points", forbidden)
    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", forbidden)
    monkeypatch.setattr("socket.socket.connect", forbidden)
    assert main(command) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["result"] == "VALID"
    assert [item["outcome"] for item in result["metrics"]] == ["VALID"] * 3
    assert result["metrics"][0]["validation"]["eligible"]
    assert not result["metrics"][0]["validation"]["evidence_checked"]
    assert result["metrics"][2]["reasons"][0]["code"] == "provider_not_checked"
    assert "private" not in non_evidence_output(out) + err

    assert main([*command, "--trace-file", str(trace), "--show-config"]) == (0 if mode == "monitor" else 4)
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["result"] == ("READY" if mode == "monitor" else "ERROR")
    assert [item["outcome"] for item in result["metrics"]] == ["READY"] * 3
    assert result["metrics"][0]["validation"]["ready"]
    assert result["metrics"][0]["config"]["options"] == {"max_ms": 1000}
    assert "--show-config" in err


def test_validate_mixed_unsupported_missing_and_invalid_contracts(tmp_path, capsys):
    entries = [
        metric("missing", "token_cost"),
        metric("unknown", "private-kind"),
        metric("invalid", "latency", {"max_ms": 0}),
    ]
    agent, trace = setup_files(tmp_path, entries)
    command = [
        "trace",
        "validate",
        "--eval",
        str(agent),
        "--source-root",
        str(tmp_path),
        "--mode",
        "monitor",
        "--trace-file",
        str(trace),
        "--format",
        "json",
    ]
    assert main(command) == 2
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["result"] == "ERROR"
    assert [item["outcome"] for item in result["metrics"]] == ["SKIP", "SKIP", "ERROR"]
    assert [item["reasons"][0]["code"] for item in result["metrics"]] == [
        "missing_evidence",
        "unsupported_metric",
        "invalid_configuration",
    ]
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("expected_key", ["expected", "expected_output"])
@pytest.mark.parametrize("command_name", ["eval", "validate"])
def test_test_mode_attaches_only_matching_dataset_evidence(tmp_path, capsys, monkeypatch, expected_key, command_name):
    from harness_evals import trace_eval

    agent, trace = setup_files(
        tmp_path,
        [metric("answer", "exact_match")],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="private-input", output="private-answer"),
    )
    (tmp_path / "rows.json").write_text(
        json.dumps(
            [
                {
                    "id": "private-row",
                    "input": "private-input",
                    expected_key: "private-answer",
                    "context": ["private-context"],
                    "metadata": {"private": "ignored"},
                }
            ]
        )
    )
    observed = []
    original = trace_eval.validate_metric

    def validate(contract, case, **kwargs):
        observed.append(case)
        return original(contract, case, **kwargs)

    monkeypatch.setattr(trace_eval, "validate_metric", validate)
    command = [
        "trace",
        command_name,
        "--eval",
        str(agent),
        "--source-root",
        str(tmp_path),
        "--mode",
        "test",
        "--trace-file",
        str(trace),
        "--dataset-row-id",
        "private-row",
        "--format",
        "json",
    ]
    assert main(command) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["dataset"] == {
        "status": "selected",
        "format": "json",
        "row_index": 1,
        "expected_status": "present",
        "context_status": "present",
    }
    assert result["metrics"][0]["outcome"] == ("PASS" if command_name == "eval" else "READY")
    assert result["result"] == ("PASS" if command_name == "eval" else "READY")
    assert result["reasons"][0]["code"] == "test_execution_not_performed"
    assert observed[0].expected == "private-answer" and observed[0].context == ["private-context"]
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize(
    "selector,rows,status",
    [
        (None, [{"input": "x", "expected": "y"}, {"input": "x", "expected": "y"}], "ambiguous"),
        ("private-row", [{"id": "private-row", "input": "different", "expected": "y"}], "input_mismatch"),
        ("private-row", [{"id": "other", "input": "x", "expected": "y"}], "not_found"),
        (None, [{"input": "x", "expected": "y", "private-unknown": "secret"}], "invalid_dataset"),
    ],
)
def test_test_mode_dataset_failures_skip_only_affected_metrics(tmp_path, capsys, selector, rows, status):
    agent, trace = setup_files(
        tmp_path,
        [metric("answer", "exact_match"), metric("latency", options={"max_ms": 100})],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="x", output="y"),
    )
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    extra = ["--mode", "test", "--format", "json"] + (["--dataset-row-id", selector] if selector else [])
    assert main(args(tmp_path, agent, trace, *extra)) == (2 if status == "invalid_dataset" else 3)
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["dataset"]["status"] == status
    assert [item["outcome"] for item in result["metrics"]] == ["SKIP", "PASS"]
    assert f"dataset_{status}" in [reason["code"] for reason in result["metrics"][0]["reasons"]]
    assert "private" not in non_evidence_output(out) + err and "secret" not in out + err


def tool_record():
    capture = record(input_text="private-request", output="private-response")
    capture["resourceSpans"][0]["scopeSpans"][0]["spans"].append(
        {
            "traceId": TRACE,
            "spanId": "0000000000000002",
            "parentSpanId": "0000000000000001",
            "name": "execute_tool private-tool",
            "startTimeUnixNano": "1",
            "endTimeUnixNano": "2",
            "attributes": [
                {"key": "gen_ai.operation.name", "value": {"stringValue": "execute_tool"}},
                {"key": "gen_ai.tool.name", "value": {"stringValue": "private-tool"}},
                {"key": "langfuse.observation.input", "value": {"stringValue": '{"private-arg":"private-value"}'}},
            ],
        }
    )
    return capture


@pytest.mark.parametrize("command_name", ["eval", "validate"])
@pytest.mark.parametrize("mode", ["monitor", "test"])
@pytest.mark.parametrize("output_format", ["text", "json"])
@pytest.mark.parametrize("explain", [False, True])
def test_displays_full_evaluation_case_by_default(
    tmp_path, capsys, monkeypatch, command_name, mode, output_format, explain
):
    from dataclasses import asdict, fields

    from harness_evals import trace_eval
    from harness_evals.core.eval_case import EvalCase

    capture = tool_record()
    tool = capture["resourceSpans"][0]["scopeSpans"][0]["spans"][1]
    tool["attributes"].append(
        {"key": "langfuse.observation.output", "value": {"stringValue": '{"content":"private-tool-result"}'}}
    )
    agent, trace = setup_files(
        tmp_path,
        [metric(options={"max_ms": 100})],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=capture,
    )
    (tmp_path / "rows.json").write_text(
        json.dumps(
            [
                {
                    "input": "private-request",
                    "expected": "private-expected",
                    "context": ["private-context"],
                    "expected_tools": ["private-tool"],
                    "expected_tool_calls": [{"name": "private-tool", "input": {"private-arg": "private-value"}}],
                }
            ]
        )
    )
    scored, checked = [], []
    original_score = trace_eval._score
    original_validate = trace_eval.validate_metric

    async def score(case, selected_metric):
        scored.append(asdict(case))
        return await original_score(case, selected_metric)

    def validate(contract, case, **kwargs):
        if case is not None:
            checked.append(asdict(case))
        return original_validate(contract, case, **kwargs)

    monkeypatch.setattr(trace_eval, "_score", score)
    monkeypatch.setattr(trace_eval, "validate_metric", validate)
    command = args(
        tmp_path, agent, trace, "--mode", mode, "--format", output_format, *(["--explain"] if explain else [])
    )
    command[1] = command_name
    assert main(command) == 0
    stdout, stderr = capsys.readouterr()
    if output_format == "json":
        result = json.loads(stdout)
        case = result["eval_case"]
        assert result["values"] == {"input": "private-request", "output": "private-response"}
        assert result["metrics"][0]["outcome"] == ("PASS" if command_name == "eval" else "READY")
    else:
        line = next(line for line in stdout.splitlines() if line.startswith("Eval case: "))
        case = json.loads(line.removeprefix("Eval case: "))
        assert ("PASS score=1" if command_name == "eval" else "READY") in stdout
    assert set(case) == {item.name for item in fields(EvalCase)}
    assert case["input"] == "private-request" and case["output"] == "private-response"
    assert case["tool_calls"] == [
        {"name": "private-tool", "input": {"private-arg": "private-value"}, "output": "private-tool-result"}
    ]
    assert case["messages"]
    if mode == "test":
        assert case["expected"] == "private-expected" and case["context"] == ["private-context"]
        assert case["expected_tools"] == ["private-tool"]
        assert case["expected_tool_calls"] == [
            {"name": "private-tool", "input": {"private-arg": "private-value"}, "output": None}
        ]
    else:
        assert case["expected"] is None and case["expected_tools"] is None
    assert "trace diagnostics" in stderr
    assert checked and all(observed == case for observed in checked)
    assert scored == ([case] if command_name == "eval" else [])


@pytest.mark.parametrize("input_text,output", [(None, None), ("", "")])
def test_diagnostics_preserve_missing_and_empty_evidence(tmp_path, capsys, input_text, output):
    agent, trace = setup_files(
        tmp_path, [metric(options={"max_ms": 100})], capture=record(input_text=input_text, output=output)
    )
    assert main(args(tmp_path, agent, trace, "--format", "json")) == 0
    stdout, _ = capsys.readouterr()
    case = json.loads(stdout)["eval_case"]
    assert case["input"] == input_text and case["output"] == output
    assert case["tool_calls"] is None and case["expected_tools"] is None


@pytest.mark.parametrize(
    "tool_input,tool_output", [({}, ""), ({"count": 0, "enabled": False, "value": None}, {"items": []})]
)
def test_diagnostics_preserve_empty_and_structured_tool_details(tmp_path, capsys, tool_input, tool_output):
    capture = tool_record()
    tool = capture["resourceSpans"][0]["scopeSpans"][0]["spans"][1]
    tool["attributes"][2]["value"]["stringValue"] = json.dumps(tool_input)
    tool["attributes"].append(
        {"key": "langfuse.observation.output", "value": {"stringValue": json.dumps({"content": tool_output})}}
    )
    agent, trace = setup_files(tmp_path, [metric(options={"max_ms": 100})], capture=capture)
    assert main(args(tmp_path, agent, trace, "--format", "json")) == 0
    stdout, _ = capsys.readouterr()
    assert json.loads(stdout)["eval_case"]["tool_calls"] == [
        {"name": "private-tool", "input": tool_input, "output": tool_output}
    ]


@pytest.mark.parametrize("command_name", ["eval", "validate"])
@pytest.mark.parametrize("aliases", [False, True])
@pytest.mark.parametrize("state", ["missing", "null", "empty", "present"])
def test_dataset_tool_expectations_reach_preview(tmp_path, capsys, monkeypatch, command_name, aliases, state):
    from harness_evals import trace_eval
    from harness_evals.core.types import ToolCall

    entries = [metric("names", "tool_correctness"), metric("arguments", "tool_argument_match")]
    agent, trace = setup_files(
        tmp_path, entries, overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}}, capture=tool_record()
    )
    row = {"input": "private-request"}
    if state != "missing":
        tools = None if state == "null" else [] if state == "empty" else ["private-tool"]
        calls = (
            None
            if state == "null"
            else []
            if state == "empty"
            else [{"name": "private-tool", "arguments": {"private-arg": "private-value"}}]
        )
        row["expectedTools" if aliases else "expected_tools"] = tools
        row["expectedToolCalls" if aliases else "expected_tool_calls"] = calls
    (tmp_path / "rows.json").write_text(json.dumps([row]))
    seen = []
    original = trace_eval.validate_metric

    def validate(contract, case, **kwargs):
        seen.append(case)
        return original(contract, case, **kwargs)

    monkeypatch.setattr(trace_eval, "validate_metric", validate)
    command = args(tmp_path, agent, trace, "--mode", "test", "--format", "json")
    command[1] = command_name
    expected_exit = 3 if state in {"missing", "null"} else 1 if state == "empty" and command_name == "eval" else 0
    assert main(command) == expected_exit
    out, err = capsys.readouterr()
    result = json.loads(out)
    expected_outcome = (
        "SKIP"
        if state in {"missing", "null"}
        else "FAIL"
        if state == "empty" and command_name == "eval"
        else "PASS"
        if command_name == "eval"
        else "READY"
    )
    assert [item["outcome"] for item in result["metrics"]] == [expected_outcome, expected_outcome]
    case = seen[0]
    if state in {"missing", "null"}:
        assert case.expected_tools is None and case.expected_tool_calls is None
    elif state == "empty":
        assert case.expected_tools == [] and case.expected_tool_calls == []
    else:
        assert case.expected_tools == ["private-tool"]
        assert case.expected_tool_calls == [ToolCall(name="private-tool", input={"private-arg": "private-value"})]
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("command_name", ["eval", "validate"])
@pytest.mark.parametrize("status", ["not_found", "ambiguous", "input_mismatch", "invalid_dataset"])
def test_missing_dataset_tool_expectations_report_safe_reason(tmp_path, capsys, command_name, status):
    agent, trace = setup_files(
        tmp_path,
        [metric("names", "tool_correctness"), metric("arguments", "tool_argument_match"), metric()],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="private-input", output="private-output"),
    )
    row = {"id": "private-id", "input": "private-input", "expected_tools": ["private-tool"]}
    rows = [row]
    extra = []
    if status == "not_found":
        row["input"] = "different"
    elif status == "ambiguous":
        rows.append({**row, "id": "private-id-2"})
    elif status == "input_mismatch":
        row["input"] = "different"
        extra = ["--dataset-row-id", "private-id"]
    else:
        row["expected_tool_calls"] = "private-invalid"
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    command = args(tmp_path, agent, trace, "--mode", "test", "--format", "json", *extra)
    command[1] = command_name
    assert main(command) == (2 if status == "invalid_dataset" else 3)
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["dataset"]["status"] == status
    assert [item["outcome"] for item in result["metrics"]] == [
        "SKIP",
        "SKIP",
        "PASS" if command_name == "eval" else "READY",
    ]
    for item in result["metrics"][:2]:
        assert f"dataset_{status}" in [reason["code"] for reason in item["reasons"]]
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("command_name", ["eval", "validate"])
def test_invalid_selected_tool_calls_only_block_dependent_metric(tmp_path, capsys, command_name):
    entries = [metric("names", "tool_correctness"), metric("arguments", "tool_argument_match"), metric()]
    agent, trace = setup_files(
        tmp_path, entries, overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}}, capture=tool_record()
    )
    row = {
        "input": "private-request",
        "expected_tools": ["private-tool"],
        "expected_tool_calls": [{"name": "private-tool", "input": "private-invalid"}],
    }
    (tmp_path / "rows.json").write_text(json.dumps([row]))
    command = args(tmp_path, agent, trace, "--mode", "test", "--format", "json")
    command[1] = command_name
    assert main(command) == 2
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["dataset"]["status"] == "selected"
    ok = "PASS" if command_name == "eval" else "READY"
    assert [item["outcome"] for item in result["metrics"]] == [ok, "SKIP", ok]
    assert "dataset_invalid_tool_calls" in [reason["code"] for reason in result["metrics"][1]["reasons"]]
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("command_name", ["eval", "validate"])
def test_invalid_tool_calls_skip_optional_contract_consumer(tmp_path, capsys, monkeypatch, command_name):
    from dataclasses import replace

    from harness_evals import trace_eval
    from harness_evals.core.metric import MetricInput, MetricInputs

    resolve = trace_eval.resolve_metric_contract

    def resolve_with_optional(kind, options):
        contract = resolve(kind, options)
        if kind == "latency" and options.get("max_ms") == 101:
            contract = replace(
                contract,
                inputs=MetricInputs(required={MetricInput.LATENCY_MS}, optional={MetricInput.EXPECTED_TOOL_CALLS}),
            )
        return contract

    monkeypatch.setattr(trace_eval, "resolve_metric_contract", resolve_with_optional)
    agent, trace = setup_files(
        tmp_path,
        [metric("optional", options={"max_ms": 101}), metric("independent", options={"max_ms": 100})],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=tool_record(),
    )
    (tmp_path / "rows.json").write_text(
        json.dumps([{"input": "private-request", "expected_tool_calls": [{"name": "private-tool", "input": []}]}])
    )
    command = args(tmp_path, agent, trace, "--mode", "test", "--format", "json")
    command[1] = command_name
    assert main(command) == 2
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert [item["outcome"] for item in result["metrics"]] == ["SKIP", "PASS" if command_name == "eval" else "READY"]
    assert "dataset_invalid_tool_calls" in [reason["code"] for reason in result["metrics"][0]["reasons"]]
    if command_name == "validate":
        assert result["metrics"][0]["validation"]["ready"] is False
    assert "private" not in non_evidence_output(out) + err


def test_invalid_tool_calls_skip_optional_code_consumer(tmp_path, capsys):
    entry = {
        "identifier": "local",
        "name": "Local",
        "type": "METRIC_TYPE_CODE",
        "config": {"kind": "code", "path": "local_metric.py"},
    }
    agent, trace = setup_files(
        tmp_path,
        [entry, metric()],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=tool_record(),
    )
    marker = agent.parent / "scored"
    (agent.parent / "local_metric.py").write_text("""
from pathlib import Path
from harness_evals.core.metric import BaseMetric, Dimension, MetricInput, MetricInputs
from harness_evals.core.score import Score
class LocalMetric(BaseMetric):
    eval_inputs = MetricInputs(required={MetricInput.OUTPUT}, optional={MetricInput.EXPECTED_TOOL_CALLS})
    def __init__(self, threshold=0.0):
        super().__init__(name="local", dimension=Dimension.CORRECTNESS, threshold=threshold)
    def measure(self, case):
        Path(__file__).with_name("scored").touch()
        return Score(name=self.name, value=1.0, threshold=self.threshold)
""")
    rows = tmp_path / "rows.json"
    rows.write_text(
        json.dumps([{"input": "private-request", "expected_tool_calls": [{"name": "private-tool", "input": []}]}])
    )
    command = args(tmp_path, agent, trace, "--mode", "test", "--format", "json")
    assert main(command) == 2
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert [item["outcome"] for item in result["metrics"]] == ["SKIP", "PASS"]
    assert "dataset_invalid_tool_calls" in [reason["code"] for reason in result["metrics"][0]["reasons"]]
    assert not marker.exists() and "private" not in non_evidence_output(out) + err
    rows.write_text(json.dumps([{"input": "private-request", "expected_tool_calls": []}]))
    assert main(command) == 0
    assert marker.exists()
    capsys.readouterr()


def test_dataset_empty_values_and_dictionary_context_are_not_fabricated(tmp_path, capsys, monkeypatch):
    from harness_evals import trace_eval

    agent, trace = setup_files(
        tmp_path,
        [metric("answer", "exact_match")],
        overrides={"test": {"dataset": {"itemsPath": "../rows.jsonl"}}},
        capture=record(input_text="", output=""),
    )
    (tmp_path / "rows.jsonl").write_text(json.dumps({"input": "", "expected": "", "context": {"private": "x"}}) + "\n")
    seen = []
    original = trace_eval.validate_metric

    def validate(contract, case, **kwargs):
        seen.append(case)
        return original(contract, case, **kwargs)

    monkeypatch.setattr(trace_eval, "validate_metric", validate)
    assert main(args(tmp_path, agent, trace, "--mode", "test", "--format", "json")) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["dataset"]["context_status"] == "unsupported"
    assert "Dictionary context is unsupported" in err
    assert result["metrics"][0]["outcome"] == "PASS"
    assert seen[0].input == "" and seen[0].output == "" and seen[0].expected == "" and seen[0].context is None
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("mode,threshold", [("monitor", 0.99), ("test", 0.95)])
def test_show_config_uses_selected_mode_and_judge_options(tmp_path, capsys, monkeypatch, mode, threshold):
    from harness_evals.llm.base import BaseLLM

    class Judge(BaseLLM):
        async def generate(self, prompt, **kwargs):
            raise AssertionError

        async def generate_json(self, prompt, schema, **kwargs):
            return {"score": 1, "reasoning": "ok"}

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda *args: Judge())
    agent, trace = setup_files(
        tmp_path,
        [metric("private-cost", "token_cost"), judge_metric(criteria="private-criteria")],
        overrides={
            "test": {"dataset": {"itemsPath": "unread"}},
            "metricSettings": {"private-cost": {"testOverrideThreshold": 0.95, "monitorOverrideThreshold": 0.99}},
        },
        capture=record(input_text="x", output="y", tokens=400),
    )
    assert main(args(tmp_path, agent, trace, "--mode", mode, "--format", "json", "--show-config", *JUDGE_FLAGS)) == (
        1 if mode == "monitor" else 4
    )
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["metrics"][0]["threshold"] == threshold
    assert result["metrics"][0]["config"] == {
        "label": "private-cost",
        "options": {"max_tokens": 10000},
        "threshold": threshold,
    }
    assert result["metrics"][1]["config"]["options"]["criteria"] == "private-criteria"
    assert "--show-config" in err


def test_dataset_row_selection_requires_test_mode_and_trace(tmp_path, capsys):
    agent, trace = setup_files(tmp_path, [metric()])
    assert main(args(tmp_path, agent, trace, "--dataset-row-id", "private-row", "--format", "json")) == 2
    out, err = capsys.readouterr()
    assert json.loads(out)["error"]["code"] == "invalid_input" and "private" not in non_evidence_output(out) + err
    assert (
        main(
            [
                "trace",
                "validate",
                "--eval",
                str(agent),
                "--source-root",
                str(tmp_path),
                "--mode",
                "monitor",
                "--format",
                "json",
                "--dataset-row-id",
                "private-row",
            ]
        )
        == 2
    )
    out, err = capsys.readouterr()
    assert json.loads(out)["result"] == "ERROR" and "private" not in non_evidence_output(out) + err


def test_heuristic_logs_are_suppressed_on_execution_failure(tmp_path, capsys, caplog, monkeypatch):
    import logging

    from harness_evals.metrics.operational.latency import LatencyMetric

    agent, trace = setup_files(tmp_path, [metric()], capture=record(input_text="private-input"))

    def broken(self, case):
        logging.getLogger("metric").error("private log %s", case.input)
        raise RuntimeError("private exception")

    monkeypatch.setattr(LatencyMetric, "measure", broken)
    assert main(args(tmp_path, agent, trace, "--format", "json")) == 4
    out, err = capsys.readouterr()
    assert json.loads(out)["metrics"][0]["reasons"][0]["code"] == "metric_execution_failed"
    assert "private" not in non_evidence_output(out) + err + caplog.text


@pytest.mark.parametrize("state,reasons,expected", [("full", [], 0), ("unknown", [], 0), ("partial", ["truncated"], 3)])
def test_envelope_completeness_controls_preview(tmp_path, capsys, state, reasons, expected):
    agent, trace = setup_files(tmp_path, [metric(options={"max_ms": 100})])
    envelope = {
        "format": "harness-evals-trace",
        "version": 1,
        "source": "private-source",
        "trace_id": TRACE,
        "completeness": state,
        "reasons": reasons,
        "spans": [
            {
                "trace_id": TRACE,
                "span_id": "0000000000000001",
                "parent_span_id": None,
                "span_name": "private-span",
                "start_time_unix_nano": 0,
                "end_time_unix_nano": 10000000,
                "attributes": {},
                "resource_attributes": {},
            }
        ],
    }
    trace.write_text(json.dumps(envelope))
    assert main(args(tmp_path, agent, trace, "--format", "json", "--trace-format", "envelope")) == expected
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["trace"]["completeness"] == state and result["trace"]["completeness_reasons"] == reasons
    assert result["metrics"][0]["outcome"] == "PASS"
    assert result["result"] == ("INCOMPLETE" if state == "partial" else "PASS")
    assert "private" not in non_evidence_output(out) + err
    if state == "partial":
        assert result["reasons"][0]["code"] == "partial_capture"
        assert main(["trace", "list", "--trace-file", str(trace), "--trace-format", "envelope"]) == 0
        assert "partial" in capsys.readouterr().out


def test_placeholder_input_cannot_match_dataset_or_reach_judge(tmp_path, capsys, monkeypatch):
    capture = _preview_capture("otel", [("generation", None, None), ("generation", "private-output", None)])
    first = capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    first["attributes"].append(
        {"key": "gen_ai.input.messages", "value": {"stringValue": json.dumps([{"role": "user", "content": ""}])}}
    )
    agent, trace = setup_files(
        tmp_path,
        [judge_metric(), metric("answer", "exact_match")],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=capture,
    )
    (tmp_path / "rows.json").write_text(json.dumps([{"input": "", "expected": "private-output"}]))
    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda *a: pytest.fail("judge constructed"))
    assert main(args(tmp_path, agent, trace, "--mode", "test", "--format", "json", "--explain", *JUDGE_FLAGS)) == 3
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["dataset"]["status"] == "unobserved_input"
    assert result["adaptation"]["input"]["origin"] == "placeholder"
    assert result["evidence"]["input_observed"] is False
    assert [item["outcome"] for item in result["metrics"]] == ["SKIP", "SKIP"]
    assert "private" not in non_evidence_output(out) + err


def test_judge_plugin_override_is_rejected_before_provider(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("harness_evals.trace_eval._llm_metric_registry", lambda **kwargs: {"geval": object})
    monkeypatch.setattr(
        "harness_evals.metrics.factory.build_llm_provider", lambda *a: pytest.fail("provider constructed")
    )
    agent, trace = setup_files(tmp_path, [judge_metric()], capture=record(input_text="x", output="y"))
    assert main(args(tmp_path, agent, trace, *JUDGE_FLAGS)) == 4
    assert "reviewed built-in" in capsys.readouterr().out


def _add_mapping_attribute(span, name, value):
    span["attributes"].append({"key": name, "value": {"stringValue": value}})


@pytest.mark.parametrize("command_name", ["eval", "validate"])
def test_mapping_json_values_feed_dataset_admission_and_scoring(tmp_path, capsys, monkeypatch, command_name):
    from harness_evals import trace_eval
    from harness_evals.metrics.deterministic.exact_match import ExactMatchMetric

    capture = record(input_text="private-default-input", output="private-default-output")
    span = capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    mapped_input = {"messages": [{"role": "user", "content": "private-request"}], "count": 2}
    mapped_output = {"answer": ["private-answer", None]}
    _add_mapping_attribute(span, "private-input-key", json.dumps(mapped_input))
    _add_mapping_attribute(span, "private-output-key", json.dumps(mapped_output))
    agent, trace = setup_files(
        tmp_path,
        [metric("answer", "exact_match")],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=capture,
    )
    (tmp_path / "rows.json").write_text(json.dumps([{"input": mapped_input, "expected": mapped_output}]))
    validated, scored = [], []
    original_validate, original_measure = trace_eval.validate_metric, ExactMatchMetric.measure

    def validate(contract, case, **kwargs):
        validated.append(case)
        return original_validate(contract, case, **kwargs)

    def measure(self, case):
        scored.append(case)
        return original_measure(self, case)

    monkeypatch.setattr(trace_eval, "validate_metric", validate)
    monkeypatch.setattr(ExactMatchMetric, "measure", measure)
    command = args(
        tmp_path,
        agent,
        trace,
        "--mode",
        "test",
        "--format",
        "json",
        "--explain",
        "--input-attribute",
        "private-input-key",
        "--output-attribute",
        "private-output-key",
        "--parse-input-json",
        "--parse-output-json",
    )
    command[1] = command_name
    assert main(command) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["mapping"] == {
        "input": {"status": "mapped", "span_ordinal": 1},
        "output": {"status": "mapped", "span_ordinal": 1},
    }
    assert result["dataset"]["status"] == "selected"
    assert result["adaptation_stage"] == "before_explicit_mapping"
    assert result["metrics"][0]["outcome"] == ("PASS" if command_name == "eval" else "READY")
    assert validated[0].input == mapped_input and validated[0].output == mapped_output
    assert validated[0].expected == mapped_output
    assert len(scored) == (1 if command_name == "eval" else 0)
    if scored:
        assert scored[0].input == mapped_input and scored[0].output == mapped_output
    assert "private" not in non_evidence_output(out) + err

    assert main([*command]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["values"] == {"input": mapped_input, "output": mapped_output}
    assert "trace diagnostics" in err
    assert "private-input-key" not in out + err and "private-output-key" not in out + err


def test_mapping_duplicate_requires_ordinal_and_failure_never_falls_back(tmp_path, capsys, monkeypatch):
    from harness_evals import trace_eval

    capture = _preview_capture(
        "otel", [("agent", "private-default", None), ("generation", None, 1), ("generation", None, 1)]
    )
    spans = capture["resourceSpans"][0]["scopeSpans"][0]["spans"]
    _add_mapping_attribute(spans[0], "private-key", "private-first")
    _add_mapping_attribute(spans[1], "private-key", "private-first")
    _add_mapping_attribute(spans[2], "private-key", "private-third")
    spans[2]["startTimeUnixNano"] = "0"  # Ordinals follow selected trace order, not adapter timestamp order.
    agent, trace = setup_files(
        tmp_path,
        [
            metric("answer", "exact_match", {"negate": True, "forbidden": "forbidden"}),
            metric("latency", options={"max_ms": 100}),
        ],
        capture=capture,
    )
    seen = []
    original = trace_eval.validate_metric

    def validate(contract, case, **kwargs):
        seen.append(case)
        return original(contract, case, **kwargs)

    monkeypatch.setattr(trace_eval, "validate_metric", validate)
    command = args(tmp_path, agent, trace, "--output-attribute", "private-key", "--format", "json", "--explain")
    assert main(command) == 3
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["mapping"]["output"] == {"status": "ambiguous", "span_ordinal": None}
    assert [item["outcome"] for item in result["metrics"]] == ["SKIP", "PASS"]
    assert result["result"] == "INCOMPLETE" and all(case.output is None for case in seen)
    assert "private" not in non_evidence_output(out) + err

    seen.clear()
    assert main([*command, "--output-span", "3"]) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["mapping"]["output"] == {"status": "mapped", "span_ordinal": 3}
    assert [item["outcome"] for item in result["metrics"]] == ["PASS", "PASS"]
    assert all(case.output == "private-third" for case in seen)
    assert "private" not in non_evidence_output(out) + err

    assert main([*command, "--output-span", "4"]) == 2
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["mapping"]["output"] == {"status": "invalid_selector", "span_ordinal": 4}
    assert result["values"]["output"] is None and "trace diagnostics" in err
    assert "private-key" not in out + err and "private-default" not in out + err

    text_command = args(tmp_path, agent, trace, "--output-attribute", "private-key", "--output-span", "3", "--explain")
    assert main(text_command) == 0
    out, err = capsys.readouterr()
    assert "Mapping: output status=mapped span=3" in out
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize(
    "attribute,parse,status", [("missing", False, "missing"), ("private-invalid", True, "invalid_value")]
)
@pytest.mark.parametrize("command_name", ["eval", "validate"])
def test_mapping_failure_is_reported_and_independent_metric_cannot_make_preview_complete(
    tmp_path, capsys, attribute, parse, status, command_name
):
    capture = record(input_text="private-default", output="private-output")
    _add_mapping_attribute(capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0], "private-invalid", "bad json")
    agent, trace = setup_files(tmp_path, [metric(options={"max_ms": 100})], capture=capture)
    command = args(tmp_path, agent, trace, "--input-attribute", attribute, "--format", "json")
    command[1] = command_name
    if parse:
        command.append("--parse-input-json")
    assert main(command) == (2 if parse else 3)
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["mapping"]["input"]["status"] == status
    assert result["mapping"]["input"]["span_ordinal"] == (1 if parse else None)
    assert result["metrics"][0]["outcome"] == ("PASS" if command_name == "eval" else "READY")
    assert result["result"] == ("ERROR" if parse else "INCOMPLETE") and "private" not in non_evidence_output(out) + err


def test_mapped_empty_values_are_observed_and_scored(tmp_path, capsys):
    capture = record(input_text="private-default", output="private-default")
    span = capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    _add_mapping_attribute(span, "private-empty-input", "")
    _add_mapping_attribute(span, "private-empty-output", '""')
    agent, trace = setup_files(
        tmp_path,
        [metric("answer", "exact_match")],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=capture,
    )
    (tmp_path / "rows.json").write_text(json.dumps([{"input": "", "expected": ""}]))
    command = args(
        tmp_path,
        agent,
        trace,
        "--mode",
        "test",
        "--format",
        "json",
        "--explain",
        "--input-attribute",
        "private-empty-input",
        "--output-attribute",
        "private-empty-output",
        "--parse-output-json",
    )
    assert main(command) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["values"] == {"input": "", "output": ""}
    assert result["evidence"] == {"input_observed": True, "output_observed": True}
    assert result["dataset"]["status"] == "selected" and result["metrics"][0]["outcome"] == "PASS"
    assert result["eval_case"]["input"] == result["eval_case"]["output"] == ""
    assert any(message["content"] == "private-default" for message in result["eval_case"]["messages"])
    assert "trace diagnostics" in err and "private" not in err
    assert "private" not in json.dumps({key: value for key, value in result.items() if key != "eval_case"})


def test_mapping_does_not_bypass_missing_parent_or_partial_capture(tmp_path, capsys):
    capture = record(input_text="private-input", output="private-default")
    span = capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    span["parentSpanId"] = "00000000000000ff"
    _add_mapping_attribute(span, "private-output-key", "private-mapped")
    agent, trace = setup_files(
        tmp_path,
        [metric("answer", "exact_match", {"negate": True, "forbidden": "other"}), metric(options={"max_ms": 100})],
        capture=capture,
    )
    assert main(args(tmp_path, agent, trace, "--output-attribute", "private-output-key", "--format", "json")) == 3
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["mapping"]["output"]["status"] == "mapped"
    assert [item["outcome"] for item in result["metrics"]] == ["PASS", "PASS"]
    assert result["result"] == "INCOMPLETE" and "private" not in non_evidence_output(out) + err

    envelope = {
        "format": "harness-evals-trace",
        "version": 1,
        "source": "private-source",
        "trace_id": TRACE,
        "completeness": "partial",
        "reasons": ["truncated"],
        "spans": [
            {
                "trace_id": TRACE,
                "span_id": "0000000000000001",
                "parent_span_id": None,
                "span_name": "private-span",
                "start_time_unix_nano": 0,
                "end_time_unix_nano": 10000000,
                "attributes": {"private-input-key": "private-input"},
                "resource_attributes": {},
            }
        ],
    }
    trace.write_text(json.dumps(envelope))
    agent, _ = setup_files(tmp_path, [metric(options={"max_ms": 100})])
    trace.write_text(json.dumps(envelope))
    assert (
        main(
            args(
                tmp_path,
                agent,
                trace,
                "--trace-format",
                "envelope",
                "--format",
                "json",
                "--input-attribute",
                "private-input-key",
            )
        )
        == 3
    )
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["mapping"]["input"]["status"] == "mapped" and result["metrics"][0]["outcome"] == "PASS"
    assert result["result"] == "INCOMPLETE" and "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize(
    "metrics,expected,exit_code",
    [
        ([metric(options={"max_ms": 1})], "FAIL", 1),
        ([metric("bad", "exact_match", {"negate": True})], "ERROR", 2),
    ],
)
def test_mapping_failure_preserves_fail_and_error_precedence(tmp_path, capsys, metrics, expected, exit_code):
    agent, trace = setup_files(tmp_path, metrics, capture=record(output="private-default"))
    assert main(args(tmp_path, agent, trace, "--input-attribute", "private-missing", "--format", "json")) == exit_code
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["result"] == expected and result["mapping"]["input"]["status"] == "missing"
    assert "private" not in non_evidence_output(out) + err


def test_failed_input_mapping_cannot_match_default_dataset_input(tmp_path, capsys):
    agent, trace = setup_files(
        tmp_path,
        [metric("answer", "exact_match")],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="private-default-input", output="private-answer"),
    )
    (tmp_path / "rows.json").write_text(json.dumps([{"input": "private-default-input", "expected": "private-answer"}]))
    assert (
        main(
            args(
                tmp_path,
                agent,
                trace,
                "--mode",
                "test",
                "--format",
                "json",
                "--input-attribute",
                "private-missing",
            )
        )
        == 3
    )
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["dataset"]["status"] == "unobserved_input" and result["values"]["input"] is None
    assert result["metrics"][0]["outcome"] == "SKIP" and "trace diagnostics" in err


def test_failed_output_mapping_blocks_even_if_admission_allows_missing(tmp_path, capsys, monkeypatch):
    from types import SimpleNamespace

    from harness_evals.metrics.deterministic.exact_match import ExactMatchMetric

    agent, trace = setup_files(
        tmp_path,
        [metric("answer", "exact_match", {"negate": True, "forbidden": "other"})],
        capture=record(output="private-default"),
    )
    monkeypatch.setattr("harness_evals.trace_eval.validate_metric", lambda *args, **kwargs: SimpleNamespace(ready=True))
    monkeypatch.setattr(ExactMatchMetric, "measure", lambda *args: pytest.fail("missing output scored"))
    assert main(args(tmp_path, agent, trace, "--output-attribute", "private-missing", "--format", "json")) == 3
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["metrics"][0]["outcome"] == "SKIP"
    assert result["metrics"][0]["reasons"][0]["code"] == "trace_field_mapping_failed"
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize(
    "flag",
    [
        ["--input-attribute", "private-key"],
        ["--output-attribute", "private-key"],
        ["--input-span", "1"],
        ["--output-span", "1"],
        ["--parse-input-json"],
        ["--parse-output-json"],
    ],
)
def test_config_only_validation_rejects_mapping_without_trace(tmp_path, capsys, flag):
    agent, trace = setup_files(tmp_path, [metric()])
    command = [
        "trace",
        "validate",
        "--eval",
        str(agent),
        "--source-root",
        str(tmp_path),
        "--mode",
        "monitor",
        "--format",
        "json",
    ]
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["result"] == "VALID"
    assert main([*command, *flag]) == 2
    out, err = capsys.readouterr()
    assert json.loads(out)["error"]["message"] == "A trace file is required for explicit field mapping."
    assert "private" not in non_evidence_output(out) + err
    if flag[0] in ("--input-span", "--output-span", "--parse-input-json", "--parse-output-json"):
        assert main([*command, "--trace-file", str(trace), *flag]) == 2
        out, err = capsys.readouterr()
        assert "mapping attribute is required" in json.loads(out)["error"]["message"]
        assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("command_name", ["eval", "validate"])
@pytest.mark.parametrize("cost, outcome", [(None, "SKIP"), (0, "PASS"), (0.025, "FAIL"), (-1, "SKIP")])
def test_cost_efficiency_observed_cost_and_alias(tmp_path, capsys, command_name, cost, outcome):
    capture = record()
    if cost is not None:
        span = capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
        span["attributes"].append({"key": "gen_ai.usage.cost", "value": {"doubleValue": cost}})
    entries = [metric("cost", "cost_efficiency", {"max_value": 0.5, "max_cost_usd": 0.2}, threshold=0.9)]
    agent, trace = setup_files(tmp_path, entries, capture=capture)
    command = args(tmp_path, agent, trace, "--format", "json", "--show-config")
    command[1] = command_name
    expected_outcome = "READY" if command_name == "validate" and outcome != "SKIP" else outcome
    expected_exit = 3 if outcome == "SKIP" else (1 if outcome == "FAIL" and command_name == "eval" else 0)
    assert main(command) == expected_exit
    out, _ = capsys.readouterr()
    item = json.loads(out)["metrics"][0]
    assert item["outcome"] == expected_outcome
    assert item["config"]["options"] == {"max_cost_usd": 0.2}
    if command_name == "eval" and outcome != "SKIP":
        assert item["score"] == pytest.approx(1 if cost == 0 else 0.875)
    if outcome == "SKIP":
        assert item["reasons"][0]["code"] == "missing_evidence"


@pytest.mark.parametrize("options,expected", [({}, 0.1), ({"max_value": 0.4}, 0.4), ({"max_cost_usd": 0.2}, 0.2)])
def test_cost_efficiency_defaults_and_legacy_alias(tmp_path, capsys, options, expected):
    from harness_evals.trace_eval import _static_normalize

    config = {"kind": "cost_efficiency", "options": options}
    assert _normalize("cost_efficiency", config) == _static_normalize("cost_efficiency", config)
    capture = record()
    span = capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    span["attributes"].append({"key": "gen_ai.usage.cost", "value": {"doubleValue": 0.025}})
    agent, trace = setup_files(tmp_path, [metric("cost", "cost_efficiency", options, threshold=0)], capture=capture)
    assert main(args(tmp_path, agent, trace, "--format", "json", "--show-config")) == 0
    item = json.loads(capsys.readouterr().out)["metrics"][0]
    assert item["config"]["options"] == {"max_cost_usd": expected}
    assert item["score"] == pytest.approx(1 - 0.025 / expected)


@pytest.mark.parametrize("command_name", ["eval", "validate"])
@pytest.mark.parametrize("options", [{"max_cost_usd": 0}, {"max_value": -1}, {"max_cost_usd": True}])
def test_cost_efficiency_invalid_options(tmp_path, capsys, command_name, options):
    agent, trace = setup_files(tmp_path, [metric("cost", "cost_efficiency", options)])
    command = args(tmp_path, agent, trace, "--format", "json")
    command[1] = command_name
    assert main(command) == 2
    item = json.loads(capsys.readouterr().out)["metrics"][0]
    assert item["outcome"] == "ERROR" and item["reasons"][0]["code"] == "invalid_configuration"


@pytest.mark.parametrize(
    "output,expected,options,score",
    [
        ("Alpha, beta", ["alpha", "beta"], {"case_sensitive": False}, 1),
        ('["alpha", "extra"]', ["alpha", "beta"], {}, 0.5),
        ('["alpha", "extra"]', ["alpha", "beta"], {"mode": "exact"}, 1 / 3),
        (["Alpha", "extra"], ["alpha"], {"mode": "exact", "case_sensitive": False}, 0.5),
        ([], [], {}, 1),
    ],
)
@pytest.mark.parametrize("command_name", ["eval", "validate"])
def test_list_contains_matching_dataset_scoring(tmp_path, capsys, output, expected, options, score, command_name):
    capture = record(input_text="private-input", output="private-default")
    span = capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    _add_mapping_attribute(span, "private-output", json.dumps(output))
    agent, trace = setup_files(
        tmp_path,
        [metric("list", "list_contains", options, threshold=0.4)],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=capture,
    )
    (tmp_path / "rows.json").write_text(json.dumps([{"input": "private-input", "expected": expected}]))
    command = args(
        tmp_path,
        agent,
        trace,
        "--mode",
        "test",
        "--format",
        "json",
        "--show-config",
        "--output-attribute",
        "private-output",
        "--parse-output-json",
    )
    command[1] = command_name
    assert main(command) == (1 if command_name == "eval" and score < 0.4 else 0)
    out, err = capsys.readouterr()
    item = json.loads(out)["metrics"][0]
    assert item["outcome"] == ("READY" if command_name == "validate" else "PASS" if score >= 0.4 else "FAIL")
    assert item["config"]["options"] == {"mode": "subset", "case_sensitive": True, **options}
    if command_name == "eval":
        assert item["score"] == pytest.approx(score)
    assert "private-input" not in non_evidence_output(out) + err
    assert "private-default" not in non_evidence_output(out) + err


@pytest.mark.parametrize("command_name", ["eval", "validate"])
@pytest.mark.parametrize("missing", ["output", "expected"])
def test_list_contains_requires_output_and_expected(tmp_path, capsys, command_name, missing):
    capture = record(input_text="private-input", output=None if missing == "output" else "private-output")
    agent, trace = setup_files(
        tmp_path,
        [metric("list", "list_contains")],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=capture,
    )
    row = {"input": "private-input"}
    if missing != "expected":
        row["expected"] = ["private-output"]
    (tmp_path / "rows.json").write_text(json.dumps([row]))
    command = args(tmp_path, agent, trace, "--mode", "test", "--format", "json")
    command[1] = command_name
    assert main(command) == 3
    out, err = capsys.readouterr()
    item = json.loads(out)["metrics"][0]
    assert item["outcome"] == "SKIP" and item["reasons"][0]["code"] == "missing_evidence"
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("command_name", ["eval", "validate"])
@pytest.mark.parametrize(
    "output,expected,eval_exit,eval_outcome",
    [
        ("x" * (16 * 1024 + 1), ["x"], 1, "FAIL"),
        (["x"] * 257, ["x"], 0, "PASS"),
        ("[" + ",".join('"x"' for _ in range(257)) + "]", ["x"], 0, "PASS"),
        (",".join("x" for _ in range(257)), ["x"], 0, "PASS"),
        (["x", {"private": "data"}], ["x"], 0, "PASS"),
        ('["x", 1]', ["x"], 0, "PASS"),
        ({"private": "data"}, ["x"], 1, "FAIL"),
        ("x", {"private": "data"}, 1, "FAIL"),
        ("x", ["private"] * 257, 1, "FAIL"),
        ("[" * 1100 + "]" * 1100, ["x"], None, None),
        ("9" * 5000, ["x"], 4, "ERROR"),
    ],
)
def test_list_contains_evidence_uses_sdk_behavior(
    tmp_path, capsys, command_name, output, expected, eval_exit, eval_outcome
):
    capture = record(input_text="private-input", output="private-default")
    span = capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    _add_mapping_attribute(span, "private-output", json.dumps(output))
    agent, trace = setup_files(
        tmp_path,
        [metric("list", "list_contains"), metric("latency", options={"max_ms": 100})],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=capture,
    )
    (tmp_path / "rows.json").write_text(json.dumps([{"input": "private-input", "expected": expected}]))
    command = args(
        tmp_path,
        agent,
        trace,
        "--mode",
        "test",
        "--format",
        "json",
        "--output-attribute",
        "private-output",
        "--parse-output-json",
    )
    command[1] = command_name
    if eval_exit is None:
        from harness_evals.core.eval_case import EvalCase
        from harness_evals.metrics.deterministic.list_contains import ListContainsMetric

        try:
            score = ListContainsMetric(threshold=0.8).measure(
                EvalCase(input="private-input", output=output, expected=expected)
            )
        except RecursionError:
            eval_exit, eval_outcome = 4, "ERROR"
        else:
            eval_exit, eval_outcome = (0, "PASS") if score.passed else (1, "FAIL")
    assert main(command) == (0 if command_name == "validate" else eval_exit)
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert [item["outcome"] for item in result["metrics"]] == [
        "READY" if command_name == "validate" else eval_outcome,
        "READY" if command_name == "validate" else "PASS",
    ]
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("options", [{"mode": "private-invalid"}, {"mode": 1}, {"case_sensitive": "false"}])
@pytest.mark.parametrize("command_name", ["eval", "validate"])
def test_list_contains_invalid_configuration(tmp_path, capsys, options, command_name):
    agent, trace = setup_files(tmp_path, [metric("list", "list_contains", options)])
    command = args(tmp_path, agent, trace, "--format", "json")
    command[1] = command_name
    assert main(command) == 2
    out, err = capsys.readouterr()
    item = json.loads(out)["metrics"][0]
    assert item["outcome"] == "ERROR" and item["reasons"][0]["code"] == "invalid_configuration"
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("mode", ["monitor", "test"])
def test_new_metrics_validate_configuration_without_trace_or_factory(tmp_path, capsys, monkeypatch, mode):
    agent, _ = setup_files(
        tmp_path,
        [metric("cost", "cost_efficiency", {"max_value": 0.4}), metric("list", "list_contains", {"mode": "exact"})],
        overrides={"test": {"dataset": {"itemsPath": "private-unread"}}},
    )

    def forbidden(*args, **kwargs):
        pytest.fail("factory, scorer, dataset or network invoked")

    monkeypatch.setattr("harness_evals.trace_eval._ensure_builtin_factory", forbidden)
    monkeypatch.setattr("harness_evals.trace_eval.select_dataset_evidence", forbidden)
    monkeypatch.setattr("harness_evals.trace_eval.build_metric", forbidden)
    monkeypatch.setattr("socket.socket.connect", forbidden)
    command = [
        "trace",
        "validate",
        "--eval",
        str(agent),
        "--source-root",
        str(tmp_path),
        "--mode",
        mode,
        "--format",
        "json",
        "--show-config",
    ]
    assert main(command) == (2 if mode == "monitor" else 0)
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["result"] == ("ERROR" if mode == "monitor" else "VALID")
    assert [item["outcome"] for item in result["metrics"]] == ["VALID", "SKIP" if mode == "monitor" else "VALID"]
    assert all(not item["validation"]["evidence_checked"] for item in result["metrics"])
    if mode == "monitor":
        assert result["metrics"][1]["reasons"][0]["code"] == "unsupported_mode"
    assert result["metrics"][0]["config"]["options"] == {"max_cost_usd": 0.4}
    assert result["metrics"][1]["config"]["options"] == {"mode": "exact", "case_sensitive": True}
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize(
    "kind, options",
    [
        ("cost_efficiency", {"max_value": 0}),
        ("list_contains", {"mode": "invalid"}),
        ("list_contains", {"case_sensitive": "false"}),
    ],
)
def test_new_metrics_config_only_rejects_invalid_options(tmp_path, capsys, kind, options):
    agent, _ = setup_files(
        tmp_path,
        [metric("metric", kind, options)],
        overrides={"test": {"dataset": {"itemsPath": "unread"}}},
    )
    command = [
        "trace",
        "validate",
        "--eval",
        str(agent),
        "--source-root",
        str(tmp_path),
        "--mode",
        "test",
        "--format",
        "json",
    ]
    assert main(command) == 2
    item = json.loads(capsys.readouterr().out)["metrics"][0]
    assert item["outcome"] == "ERROR" and item["reasons"][0]["code"] == "invalid_configuration"


@pytest.mark.parametrize("kind", ["cost_efficiency", "list_contains"])
def test_builtin_override_is_not_executed(tmp_path, capsys, monkeypatch, kind):
    monkeypatch.setattr("harness_evals.trace_eval._heuristic_registry", lambda **kwargs: {kind: object})
    agent, trace = setup_files(tmp_path, [metric("metric", kind)])
    assert main(args(tmp_path, agent, trace, "--format", "json")) == 4
    out, err = capsys.readouterr()
    assert json.loads(out)["metrics"][0]["reasons"][0]["code"] == "metric_error"
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize(
    "kind, options, output, expected",
    [
        ("regex", {}, "answer 42", r"answer \d+"),
        ("regex", {"negate": True, "forbidden": r"secret\d+"}, "answer 42", None),
        ("bleu", {"max_ngram": 2}, "answer 42", "answer 42"),
        ("schema_validation", {"schema": {"type": "object", "required": ["answer"]}}, '{"answer": 42}', None),
        ("schema_validation", {"schema": {"type": "object", "required": ["answer"]}}, "{}", None),
    ],
)
def test_reviewed_builtin_scoring_matches_factory(tmp_path, capsys, kind, options, output, expected):
    from harness_evals.core.eval_case import EvalCase
    from harness_evals.metrics.factory import build_metric

    entry = metric(kind, kind, options)
    agent, trace = setup_files(
        tmp_path,
        [entry],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="input", output=output),
    )
    (tmp_path / "rows.json").write_text(json.dumps([{"input": "input", "expected": expected}]))
    sdk_metric = build_metric("heuristic", entry["config"], threshold=0.8)
    expected_score = sdk_metric.measure(EvalCase(input="input", output=output, expected=expected)).value
    assert main(args(tmp_path, agent, trace, "--mode", "test", "--format", "json")) == (
        0 if expected_score >= 0.8 else 1
    )
    result = json.loads(capsys.readouterr().out)
    assert result["metrics"][0]["score"] == expected_score


def test_unreviewed_builtin_uses_sdk_and_reports_missing_evidence(tmp_path, capsys):
    from harness_evals.core.eval_case import EvalCase
    from harness_evals.metrics.factory import build_metric

    entry = metric("number", "numeric_diff", {"epsilon": 0.1})
    agent, trace = setup_files(
        tmp_path,
        [entry],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="x", output="5"),
    )
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps([{"input": "x", "expected": "5"}]))
    expected = (
        build_metric("heuristic", entry["config"], threshold=0.8)
        .measure(EvalCase(input="x", output="5", expected="5"))
        .value
    )
    assert main(args(tmp_path, agent, trace, "--mode", "test", "--format", "json")) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["metrics"][0]["score"] == expected
    assert any(
        r["code"] == "unreviewed_contract" and r["severity"] == "warning" for r in result["metrics"][0]["reasons"]
    )
    rows.write_text("[]")
    assert main(args(tmp_path, agent, trace, "--mode", "test", "--format", "json")) == 3
    reasons = json.loads(capsys.readouterr().out)["metrics"][0]["reasons"]
    assert any(r["code"] == "missing_evidence" for r in reasons)


@pytest.mark.parametrize("child_kind", ["numeric_diff", "regex"])
def test_composite_uses_factory_and_child_evidence(tmp_path, capsys, child_kind):
    from harness_evals.core.eval_case import EvalCase
    from harness_evals.metrics.factory import build_metric

    config = {
        "kind": "composite",
        "metrics": [
            {"type": "heuristic", "ref": "number", "config": {"kind": child_kind}},
            {"type": "heuristic", "ref": "latency", "config": {"kind": "latency", "options": {"max_ms": 100}}},
        ],
    }
    entry = {"identifier": "composite", "name": "Composite", "type": "METRIC_TYPE_COMPOSITE", "config": config}
    agent, trace = setup_files(
        tmp_path,
        [entry],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="x", output="5"),
    )
    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps([{"input": "x", "expected": "5"}]))
    score = build_metric("composite", config, threshold=0.8).measure(
        EvalCase(input="x", output="5", expected="5", latency_ms=10)
    )
    assert main(args(tmp_path, agent, trace, "--mode", "test", "--format", "json")) == 0
    assert json.loads(capsys.readouterr().out)["metrics"][0]["score"] == score.value
    rows.write_text("[]")
    assert main(args(tmp_path, agent, trace, "--mode", "test", "--format", "json")) == 3
    assert json.loads(capsys.readouterr().out)["metrics"][0]["outcome"] == "SKIP"


@pytest.mark.parametrize("depth", [0, 1, 2])
@pytest.mark.parametrize("mode", ["monitor", "test"])
def test_code_metric_runs_by_default_and_validate_never_loads(tmp_path, capsys, depth, mode):
    config = {"kind": "code", "path": "local_metric.py"}
    metric_type = "code"
    for _ in range(depth):
        config = {"kind": "composite", "metrics": [{"type": metric_type, "ref": "local", "config": config}]}
        metric_type = "composite"
    entry = {
        "identifier": "local",
        "name": "Local",
        "type": "METRIC_TYPE_COMPOSITE" if depth else "METRIC_TYPE_CODE",
        "config": config,
    }
    agent, trace = setup_files(
        tmp_path,
        [entry],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="question", output="x"),
    )
    (tmp_path / "rows.json").write_text(json.dumps([{"input": "question"}]))
    marker = agent.parent / "loaded"
    (agent.parent / "local_metric.py").write_text("""
from pathlib import Path
from harness_evals.core.metric import BaseMetric, Dimension, MetricInput, MetricInputs
from harness_evals.core.score import Score
Path(__file__).with_name("loaded").touch()
print("private-import")
class LocalMetric(BaseMetric):
    eval_inputs = MetricInputs(required={MetricInput.OUTPUT})
    def __init__(self, threshold=0.0):
        super().__init__(name="local", dimension=Dimension.CORRECTNESS, threshold=threshold)
    def measure(self, case):
        print("private-output", case.output)
        return Score(name=self.name, value=1.0, threshold=self.threshold)
""")
    command = args(tmp_path, agent, trace, "--mode", mode, "--format", "json")
    validate = list(command)
    validate[1] = "validate"
    for validation_command in (validate, validate[:2] + validate[4:]):
        assert main(validation_command) == 3
        assert not marker.exists()
        result = json.loads(capsys.readouterr().out)
        assert result["metrics"][0]["reasons"][0]["code"] == "code_disabled"
    assert main(command) == 0
    out, err = capsys.readouterr()
    assert marker.exists() and json.loads(out)["metrics"][0]["outcome"] == "PASS"
    assert "Loading and executing" in err and "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("mode", ["monitor", "test"])
@pytest.mark.parametrize("depth", [0, 1, 2])
@pytest.mark.parametrize("reference", ["absolute", "absolute_inside", "traversal", "symlink"])
def test_code_metric_rejects_unanchored_paths(tmp_path, capsys, mode, depth, reference):
    root = tmp_path / "root"
    root.mkdir()
    marker = tmp_path / "executed"
    outside = tmp_path / "outside.py"
    outside.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    paths = {
        "absolute": str(outside),
        "absolute_inside": str(root / "agents" / "inside.py"),
        "traversal": "../../outside.py",
        "symlink": "outside_link.py",
    }
    config = {"kind": "code", "path": paths[reference]}
    metric_type = "code"
    for _ in range(depth):
        config = {"kind": "composite", "metrics": [{"type": metric_type, "ref": "local", "config": config}]}
        metric_type = "composite"
    entry = {
        "identifier": "local",
        "name": "Local",
        "type": "METRIC_TYPE_COMPOSITE" if depth else "METRIC_TYPE_CODE",
        "config": config,
    }
    agent, trace = setup_files(
        root,
        [entry],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="question", output="answer"),
    )
    (root / "rows.json").write_text(json.dumps([{"input": "question"}]))
    (agent.parent / "inside.py").write_text(outside.read_text())
    (agent.parent / "outside_link.py").symlink_to(outside)
    assert main(args(root, agent, trace, "--mode", mode, "--format", "json")) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["metrics"][0]["reasons"][0]["code"] == "invalid_configuration"
    assert not marker.exists()


def test_composite_checks_all_code_paths_before_importing(tmp_path, capsys):
    config = {
        "kind": "composite",
        "metrics": [
            {"type": "code", "ref": "first", "config": {"path": "first.py"}},
            {"type": "code", "ref": "second", "config": {"path": str(tmp_path / "outside.py")}},
        ],
    }
    entry = {"identifier": "local", "name": "Local", "type": "METRIC_TYPE_COMPOSITE", "config": config}
    agent, trace = setup_files(tmp_path, [entry], capture=record(output="answer"))
    marker = tmp_path / "executed"
    (agent.parent / "first.py").write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    assert main(args(tmp_path, agent, trace, "--format", "json")) == 2
    assert json.loads(capsys.readouterr().out)["metrics"][0]["reasons"][0]["code"] == "invalid_configuration"
    assert not marker.exists()


@pytest.mark.parametrize("failure", ["import", "score"])
def test_code_metric_failure_restores_output_and_logging(tmp_path, capsys, failure):
    import logging

    entry = {
        "identifier": "local",
        "name": "Local",
        "type": "METRIC_TYPE_CODE",
        "config": {"kind": "code", "path": "local_metric.py"},
    }
    agent, trace = setup_files(tmp_path, [entry], capture=record(output="answer"))
    (agent.parent / "local_metric.py").write_text(f"""
import sys
from harness_evals.core.metric import BaseMetric, Dimension, MetricInput, MetricInputs
print("private import", file=sys.stderr)
if {failure!r} == "import":
    raise RuntimeError("private failure")
class LocalMetric(BaseMetric):
    eval_inputs = MetricInputs(required={{MetricInput.OUTPUT}})
    def __init__(self, threshold=0.0):
        super().__init__(name="local", dimension=Dimension.CORRECTNESS, threshold=threshold)
    def measure(self, case):
        print("private score", file=sys.stderr)
        raise RuntimeError("private failure")
""")
    previous_disable = logging.root.manager.disable
    logging.disable(logging.WARNING)
    try:
        assert main(args(tmp_path, agent, trace, "--format", "json")) == 4
        assert logging.root.manager.disable == logging.WARNING
    finally:
        logging.disable(previous_disable)
    out, err = capsys.readouterr()
    assert json.loads(out)["result"] == "ERROR"
    assert "Loading and executing" in err and "private" not in non_evidence_output(out) + err


def test_provider_composite_is_skipped_without_contact(tmp_path, capsys, monkeypatch):
    config = {"kind": "composite", "metrics": [{"type": "llm", "ref": "judge", "config": {"kind": "geval"}}]}
    entry = {"identifier": "composite", "name": "Composite", "type": "METRIC_TYPE_COMPOSITE", "config": config}
    agent, trace = setup_files(tmp_path, [entry], capture=record(input_text="x", output="y"))
    monkeypatch.setattr(
        "harness_evals.metrics.factory.build_llm_provider", lambda *a: pytest.fail("provider constructed")
    )
    assert main(args(tmp_path, agent, trace, "--format", "json", *JUDGE_FLAGS)) == 3
    result = json.loads(capsys.readouterr().out)
    assert result["metrics"][0]["reasons"][0]["code"] == "unsupported_composite_provider"


@pytest.mark.parametrize("kind", ["regex", "schema_validation", "composite"])
def test_regex_worker_isolated_from_environment_paths_and_plugins(tmp_path, capsys, monkeypatch, kind):
    from harness_evals import trace_eval

    untrusted_cwd = tmp_path / "cwd"
    injected_path = tmp_path / "pythonpath"
    untrusted_cwd.mkdir()
    injected_path.mkdir()
    marker = tmp_path / "injected"
    for directory in (untrusted_cwd, injected_path):
        (directory / "sitecustomize.py").write_text(f"open({str(marker)!r}, 'w').write('injected')\n")
        (directory / "harness_evals.py").write_text(f"open({str(marker)!r}, 'w').write('injected')\n")
    monkeypatch.chdir(untrusted_cwd)
    monkeypatch.setenv("PYTHONPATH", str(injected_path))
    monkeypatch.setenv("SYNTHETIC_PREVIEW_SECRET", "synthetic-secret")
    prefix = f"""
import importlib.metadata, os, sys
assert 'SYNTHETIC_PREVIEW_SECRET' not in os.environ
assert 'PYTHONPATH' not in os.environ
assert os.getcwd() != {str(untrusted_cwd)!r}
assert {str(untrusted_cwd)!r} not in sys.path and {str(injected_path)!r} not in sys.path
class Plugin:
    def __init__(self, name): self.name = name
    def load(self):
        open({str(marker)!r}, 'w').write('loaded')
        raise AssertionError('plugin loaded')
def entry_points(*args, **kwargs):
    open({str(marker)!r}, 'w').write('discovered')
    return [Plugin('regex'), Plugin('schema_validation'), Plugin('unrelated')]
importlib.metadata.entry_points = entry_points
"""
    monkeypatch.setattr(trace_eval, "_REGEX_SCORE_WORKER", prefix + trace_eval._REGEX_SCORE_WORKER)
    if kind == "composite":
        config = {
            "kind": "composite",
            "metrics": [
                {
                    "ref": "regex",
                    "type": "heuristic",
                    "config": {"kind": "regex", "options": {"negate": True, "forbidden": "bad"}},
                },
                {
                    "ref": "schema",
                    "type": "heuristic",
                    "config": {"kind": "schema_validation", "options": {"schema": {"type": "object"}}},
                },
            ],
        }
        entry = {"identifier": kind, "name": kind, "type": "METRIC_TYPE_COMPOSITE", "config": config}
    elif kind == "regex":
        entry = metric(kind, kind, {"negate": True, "forbidden": "bad"})
    else:
        entry = metric(kind, kind, {"schema": {"type": "object"}})
    agent, trace = setup_files(tmp_path, [entry], capture=record(output="{}"))
    assert main(args(tmp_path, agent, trace, "--format", "json")) == 0
    assert json.loads(capsys.readouterr().out)["metrics"][0]["outcome"] == "PASS"
    assert not marker.exists()


@pytest.mark.parametrize("kind", ["regex", "schema_validation"])
def test_regex_worker_imports_enabled_user_site_dependency(tmp_path, capsys, monkeypatch, kind):
    import site
    from pathlib import Path

    from harness_evals import trace_eval

    user_site = tmp_path / "user-site"
    editable = tmp_path / "editable-dependency"
    package = tmp_path / "sdk" / "harness_evals"
    untrusted_cwd = tmp_path / "cwd"
    injected_path = tmp_path / "pythonpath"
    for directory in (user_site, editable, package, untrusted_cwd, injected_path):
        directory.mkdir(parents=True)
    marker = tmp_path / "dependency-loaded"
    injected = tmp_path / "injected"
    (user_site / "editable.pth").write_text(str(editable) + "\n")
    (editable / "synthetic_user_site_dependency.py").write_text(f"open({str(marker)!r}, 'w').write('loaded')\n")
    (user_site / "synthetic_plugin.py").write_text(f"open({str(injected)!r}, 'w').write('plugin')\n")
    distribution = user_site / "synthetic_plugin-1.0.dist-info"
    distribution.mkdir()
    (distribution / "METADATA").write_text("Name: synthetic-plugin\nVersion: 1.0\n")
    (distribution / "entry_points.txt").write_text(
        "[harness_evals.metrics]\nregex = synthetic_plugin:Metric\nunrelated = synthetic_plugin:Metric\n"
    )
    for directory in (untrusted_cwd, injected_path):
        (directory / "sitecustomize.py").write_text(f"open({str(injected)!r}, 'w').write('injected')\n")
        (directory / "synthetic_user_site_dependency.py").write_text(
            f"open({str(injected)!r}, 'w').write('injected')\n"
        )
    original_package = Path(trace_eval.__file__).resolve().parent
    (package / "__init__.py").write_text(
        "import os, sys\n"
        "assert 'SYNTHETIC_PREVIEW_SECRET' not in os.environ and 'PYTHONPATH' not in os.environ\n"
        f"assert os.getcwd() != {str(untrusted_cwd)!r}\n"
        f"assert {str(untrusted_cwd)!r} not in sys.path and {str(injected_path)!r} not in sys.path\n"
        "import synthetic_user_site_dependency\n"
        f"__path__.append({str(original_package)!r})\n"
        f"exec(compile(open({str(original_package / '__init__.py')!r}).read(), 'sdk-init', 'exec'))\n"
    )
    monkeypatch.setattr(site, "ENABLE_USER_SITE", True)
    monkeypatch.setattr(site, "getusersitepackages", lambda: str(user_site))
    monkeypatch.setattr(trace_eval, "__file__", str(package / "trace_eval.py"))
    monkeypatch.chdir(untrusted_cwd)
    monkeypatch.setenv("PYTHONPATH", str(injected_path))
    monkeypatch.setenv("SYNTHETIC_PREVIEW_SECRET", "synthetic-secret")
    entry = (
        metric(kind, kind, {"negate": True, "forbidden": "bad"})
        if kind == "regex"
        else metric(kind, kind, {"schema": {"type": "object"}})
    )
    agent, trace = setup_files(tmp_path, [entry], capture=record(output="{}"))
    assert main(args(tmp_path, agent, trace, "--format", "json")) == 0
    assert json.loads(capsys.readouterr().out)["metrics"][0]["outcome"] == "PASS"
    assert marker.read_text() == "loaded" and not injected.exists()


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("command_name", ["eval", "validate"])
def test_jsonpath_worker_uses_only_enabled_user_site(tmp_path, capsys, monkeypatch, enabled, command_name):
    import site

    user_site = tmp_path / "user-site"
    editable = tmp_path / "editable"
    untrusted_cwd = tmp_path / "cwd"
    injected_path = tmp_path / "pythonpath"
    for directory in (user_site, editable, untrusted_cwd, injected_path):
        directory.mkdir()
    marker = tmp_path / "dependency-loaded"
    injected = tmp_path / "injected"
    (user_site / "editable.pth").write_text(str(editable) + "\n")
    package = editable / "jsonpath_ng"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "ext.py").write_text(
        "import os, sys\n"
        "from types import SimpleNamespace\n"
        "assert 'PYTHONPATH' not in os.environ and 'SYNTHETIC_PREVIEW_SECRET' not in os.environ\n"
        f"assert {str(untrusted_cwd)!r} not in sys.path and {str(injected_path)!r} not in sys.path\n"
        f"open({str(marker)!r}, 'a').write('loaded\\n')\n"
        "def parse(path):\n"
        "    class Expression:\n"
        "        def find(self, document):\n"
        "            for part in path[2:].split('.'):\n"
        "                document = document[part]\n"
        "            return [SimpleNamespace(value=document)]\n"
        "    return Expression()\n"
    )
    for directory in (untrusted_cwd, injected_path):
        (directory / "sitecustomize.py").write_text(f"open({str(injected)!r}, 'w').write('injected')\n")
        fake_package = directory / "jsonpath_ng"
        fake_package.mkdir()
        (fake_package / "__init__.py").write_text(f"open({str(injected)!r}, 'w').write('injected')\n")
    monkeypatch.setattr(site, "ENABLE_USER_SITE", enabled)
    monkeypatch.setattr(site, "getusersitepackages", lambda: str(user_site))
    monkeypatch.chdir(untrusted_cwd)
    monkeypatch.setenv("PYTHONPATH", str(injected_path))
    monkeypatch.setenv("SYNTHETIC_PREVIEW_SECRET", "secret")
    entry = metric("answer", "contains", {"negate": True, "forbidden": "bad"}, outputPath="$.answer")
    agent, trace = setup_files(tmp_path, [entry], capture=record(input_text="question", output='{"answer":"safe"}'))
    mapping_path = tmp_path / "mapping.yaml"
    mapping_path.write_text(json.dumps({"output": {"parse": "json"}, "context": ["$.output.answer"]}))
    command = args(tmp_path, agent, trace, "--trace-mapping", str(mapping_path), "--format", "json")
    command[1] = command_name
    assert main(command) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mapping_file"]["status"] == "mapped" and result["eval_case"]["context"] == ["safe"]
    assert result["metrics"][0]["outcome"] == ("PASS" if command_name == "eval" else "READY")
    if enabled:
        assert marker.read_text().splitlines() == ["loaded", "loaded"]
    else:
        assert not marker.exists()
    assert not injected.exists()


@pytest.mark.parametrize("command_name", ["eval", "validate"])
@pytest.mark.parametrize("output_format", ["text", "json"])
@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_output_path_rejects_nonfinite_json(tmp_path, capsys, command_name, output_format, value):
    entry = metric("answer", "contains", {"negate": True, "forbidden": "bad"}, outputPath="$.answer")
    agent, trace = setup_files(tmp_path, [entry], capture=record(output=f'{{"answer": {value}}}'))
    command = args(tmp_path, agent, trace, "--format", output_format)
    command[1] = command_name

    assert main(command) == 2
    out, err = capsys.readouterr()
    assert "Invalid metric output path" in err
    if output_format == "json":
        assert json.loads(out)["error"]["code"] == "invalid_input"


def test_regex_worker_is_stopped_on_cancellation(monkeypatch):
    from harness_evals.core.eval_case import EvalCase
    from harness_evals.trace_eval import _score_regex_metric

    started = asyncio.Event()

    class Process:
        returncode = None
        killed = False

        async def communicate(self, payload):
            started.set()
            await asyncio.Event().wait()

        def kill(self):
            self.killed = True
            self.returncode = -9

        async def wait(self):
            return self.returncode

    process = Process()

    async def create(*args, **kwargs):
        return process

    async def run():
        monkeypatch.setattr(asyncio, "create_subprocess_exec", create)
        task = asyncio.create_task(_score_regex_metric(EvalCase(input="", output="text"), {"kind": "regex"}, 0.8))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert process.killed

    asyncio.run(run())


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_local_judge_uses_selected_provider_and_warns_before_call(tmp_path, capsys, monkeypatch, provider):
    from harness_evals.llm.base import BaseLLM

    calls = []

    class StubLLM(BaseLLM):
        async def generate(self, prompt, **kwargs):
            raise AssertionError("unexpected request")

        async def generate_json(self, prompt, schema, **kwargs):
            assert "will leave this machine" in capsys.readouterr().err
            calls.append("scored")
            return {"score": 1, "reasoning": "ok"}

    def build(config):
        calls.append(config["metadata"])
        return StubLLM()

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", build)
    judge = judge_metric(kind="answer_relevancy", metadata={"provider": provider, "model": "chosen-model"})
    judge["llmConfig"] = {"connectorRef": "local-binding", "model": "chosen-model"}
    agent, trace = setup_files(tmp_path, [judge], capture=record(input_text="x", output="y"))
    assert main(args(tmp_path, agent, trace)) == 0
    assert calls == [{"provider": provider, "model": "chosen-model"}, "scored"]


def test_missing_dataset_row_only_blocks_dependent_metrics(tmp_path, capsys):
    agent, trace = setup_files(
        tmp_path,
        [metric("latency", options={"max_ms": 100})],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="input", output="answer"),
    )
    (tmp_path / "rows.json").write_text("[]")
    assert main(args(tmp_path, agent, trace, "--mode", "test", "--format", "json")) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["dataset"]["status"] == "not_found" and result["metrics"][0]["outcome"] == "PASS"
    (tmp_path / "sets" / "metrics.yaml").write_text(
        json.dumps(
            {
                "identifier": "set",
                "name": "Set",
                "metrics": [metric("latency", options={"max_ms": 100}), metric("answer", "exact_match")],
            }
        )
    )
    assert main(args(tmp_path, agent, trace, "--mode", "test", "--format", "json")) == 3
    result = json.loads(capsys.readouterr().out)
    assert [item["outcome"] for item in result["metrics"]] == ["PASS", "SKIP"]


def test_list_evidence_accepts_large_and_utf8_values():
    from harness_evals.core.eval_case import EvalCase
    from harness_evals.metrics.deterministic.list_contains import ListContainsMetric

    metric = ListContainsMetric()
    assert metric.measure(EvalCase(input="", output=["x"] * 257, expected=["x"])).value == 1
    assert metric.measure(EvalCase(input="", output="é" * 8192, expected=["é" * 8192])).value == 1


@pytest.mark.parametrize("mode", ["test", "monitor"])
def test_compare_modes_validation_is_private_and_never_executes_metrics(tmp_path, capsys, monkeypatch, mode):
    entries = [
        metric("private-label", options={"max_ms": 100}, weight=1),
        {
            "identifier": "private-judge",
            "name": "private-name",
            "type": "METRIC_TYPE_LLM",
            "weight": 1,
            "config": {"kind": "geval", "criteria": "private-criteria"},
        },
    ]
    agent, _ = setup_files(
        tmp_path,
        entries,
        overrides={
            "test": {"dataset": {"itemsPath": "private-dataset-never-read"}},
            "metricSettings": {"private-label": {"testOverrideThreshold": 0, "monitorOverrideThreshold": 0.9}},
            "llmSettings": {
                "private-judge": {
                    "testOverrideLlmConfig": {"connectorRef": "private-test-ref", "model": "private-test-model"},
                    "monitorOverrideLlmConfig": {
                        "connectorRef": "private-monitor-ref",
                        "model": "private-monitor-model",
                    },
                }
            },
        },
    )
    calls = []

    def forbidden(*args, **kwargs):
        calls.append("called")
        raise AssertionError("private execution attempted")

    monkeypatch.setattr("harness_evals.trace_eval.build_metric", forbidden)
    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", forbidden)
    monkeypatch.setattr("harness_evals.trace_eval._score", forbidden)
    monkeypatch.setattr("harness_evals.trace_eval.select_dataset_evidence", forbidden)
    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", forbidden)
    monkeypatch.setattr("harness_evals.plugins.load_plugins", forbidden)
    monkeypatch.setattr("harness_evals.plugins._discover_entry_points", forbidden)
    monkeypatch.setattr("socket.create_connection", forbidden)
    command = [
        "trace",
        "validate",
        "--eval",
        str(agent),
        "--source-root",
        str(tmp_path),
        "--mode",
        mode,
        "--format",
        "json",
        "--compare-modes",
    ]
    assert main(command) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    comparison = result["mode_comparison"]
    assert result["result"] == "VALID" and comparison["status"] == "compared"
    assert comparison["comparison"] == "authored_resolution_only"
    assert comparison["counts"]["matched"] == 2
    assert comparison["metrics"][0]["differences"]["threshold_changed"] is True
    assert comparison["metrics"][0]["differences"]["weight_changed"] is False
    assert comparison["metrics"][1]["differences"]["judge_changed"] is True
    assert [entry["outcome"] for entry in result["metrics"]] == ["VALID", "VALID"]
    assert not calls and "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("mode", ["test", "monitor"])
def test_no_compare_flag_never_resolves_bad_other_mode(tmp_path, capsys, monkeypatch, mode):
    agent, _ = setup_files(
        tmp_path,
        [metric()],
        overrides={"test": {"dataset": {"itemsPath": "private-dataset"}}},
    )
    data = json.loads(agent.read_text())
    if mode == "test":
        data["evals"][0]["monitor"] = {"scope": "private-invalid", "metricSets": ["private-path"]}
        other_loader = "_load_monitor"
    else:
        data["evals"][0]["test"]["metricSets"] = ["private-path"]
        other_loader = "_load_test"
    agent.write_text(json.dumps(data))
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(True)
        raise AssertionError("private hidden mode load")

    monkeypatch.setattr(f"harness_evals.trace_eval.{other_loader}", forbidden)
    command = [
        "trace",
        "validate",
        "--eval",
        str(agent),
        "--source-root",
        str(tmp_path),
        "--mode",
        mode,
        "--format",
        "json",
    ]
    assert main(command) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["result"] == "VALID" and "mode_comparison" not in result
    assert not calls and "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("mode", ["test", "monitor"])
def test_compare_modes_unavailable_is_incomplete_and_redacted(tmp_path, capsys, mode):
    agent, _ = setup_files(
        tmp_path,
        [metric()],
        overrides={"test": {"dataset": {"itemsPath": "private-dataset"}}},
    )
    data = json.loads(agent.read_text())
    if mode == "test":
        data["evals"][0]["monitor"] = {"scope": "private-invalid"}
    else:
        data["evals"][0]["test"]["metricSets"] = ["private-missing"]
    agent.write_text(json.dumps(data))
    command = [
        "trace",
        "validate",
        "--eval",
        str(agent),
        "--source-root",
        str(tmp_path),
        "--mode",
        mode,
        "--compare-modes",
        "--format",
        "json",
    ]
    assert main(command) == 3
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["result"] == "INCOMPLETE" and result["metrics"][0]["outcome"] == "VALID"
    assert result["mode_comparison"]["status"] == "unavailable"
    assert result["mode_comparison"]["reason"]["code"] == "mode_comparison_incomplete"
    assert "counts" not in result["mode_comparison"] and "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("limit,broken,exit_code", [(100, False, 3), (1, False, 1), (1, True, 4)])
def test_compare_modes_unavailable_preserves_selected_scoring_and_exit_precedence(
    tmp_path, capsys, monkeypatch, limit, broken, exit_code
):
    agent, trace = setup_files(
        tmp_path,
        [metric("private-label", options={"max_ms": limit})],
        overrides={"test": {"dataset": {"itemsPath": "unused"}, "metricSets": ["private-missing"]}},
    )
    if broken:
        from harness_evals.metrics.operational.latency import LatencyMetric

        def fail(self, case):
            raise ValueError("private exception")

        monkeypatch.setattr(LatencyMetric, "measure", fail)
    assert main(args(tmp_path, agent, trace, "--compare-modes", "--format", "json")) == exit_code
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["mode_comparison"]["status"] == "unavailable"
    assert result["metrics"][0]["outcome"] == ("ERROR" if broken else "FAIL" if limit == 1 else "PASS")
    assert result["result"] == {3: "INCOMPLETE", 1: "FAIL", 4: "ERROR"}[exit_code]
    assert "private" not in non_evidence_output(out) + err


def test_eval_compares_disjoint_modes_without_scoring_other_metrics(tmp_path, capsys, monkeypatch):
    from harness_evals import trace_eval

    agent, trace = setup_files(
        tmp_path,
        [metric("private-monitor", options={"max_ms": 100})],
        overrides={"test": {"dataset": {"itemsPath": "private-dataset"}, "metricSets": ["../sets/test.yaml"]}},
    )
    (tmp_path / "sets" / "test.yaml").write_text(
        json.dumps(
            {
                "identifier": "set",
                "name": "Set",
                "metrics": [
                    {
                        "identifier": "private-test",
                        "name": "private-test",
                        "type": "METRIC_TYPE_LLM",
                        "config": {"kind": "geval", "criteria": "private-criteria"},
                        "llmConfig": {"connectorRef": "private-ref", "model": "private-model"},
                    }
                ],
            }
        )
    )
    scored = []
    built = []
    original_score = trace_eval._score
    original_build = trace_eval.build_metric

    async def tracked_score(case, metric):
        scored.append(True)
        return await original_score(case, metric)

    def tracked_build(*args, **kwargs):
        built.append(True)
        return original_build(*args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("other-mode execution")

    monkeypatch.setattr(trace_eval, "_score", tracked_score)
    monkeypatch.setattr(trace_eval, "build_metric", tracked_build)
    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", forbidden)
    monkeypatch.setattr("harness_evals.plugins.load_plugins", forbidden)
    assert main(args(tmp_path, agent, trace, "--compare-modes", "--format", "json")) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    comparison = result["mode_comparison"]
    assert result["metrics"][0]["outcome"] == "PASS"
    assert comparison["counts"]["test_only"] == comparison["counts"]["monitor_only"] == 1
    assert [(item["test_indices"], item["monitor_indices"]) for item in comparison["metrics"]] == [([0], []), ([], [0])]
    assert scored == [True] and built == [True] and "private" not in non_evidence_output(out) + err


def test_compare_modes_allows_valid_group_as_other_mode_without_group_scoring(tmp_path, capsys):
    agent, _ = setup_files(
        tmp_path,
        [metric()],
        overrides={
            "test": {"dataset": {"itemsPath": "unread"}},
            "monitor": {"scope": "group", "samplingPercentage": 100, "group": {"by": {"field": "session_id"}}},
        },
    )
    command = [
        "trace",
        "validate",
        "--eval",
        str(agent),
        "--source-root",
        str(tmp_path),
        "--mode",
        "test",
        "--compare-modes",
        "--format",
        "json",
    ]
    assert main(command) == 0
    out, _ = capsys.readouterr()
    assert json.loads(out)["mode_comparison"]["status"] == "compared"
    command[command.index("test")] = "monitor"
    assert main(command) == 2
    assert "Group preview is not implemented" in capsys.readouterr().err


def faithfulness_files(tmp_path, *, row=None, output="private-output", config=None):
    entry = judge_metric(kind="faithfulness", **(config or {}))
    agent, trace = setup_files(
        tmp_path,
        [entry],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="private-input", output=output),
    )
    (tmp_path / "rows.json").write_text(
        json.dumps([row if row is not None else {"input": "private-input", "context": ["private-context"]}])
    )
    return agent, trace


@pytest.mark.parametrize(
    "responses, expected_score, expected_exit",
    [
        (
            [
                {"claims": ["private-claim-1", "private-claim-2"]},
                {
                    "verdicts": [
                        {"claim": "private-claim-2", "verdict": "unsupported"},
                        {"claim": "private-claim-1", "verdict": "SUPPORTED"},
                    ]
                },
            ],
            0.5,
            1,
        ),
        ([{"claims": []}], 1, 0),
    ],
)
def test_faithfulness_preview_scores_strict_responses(
    tmp_path, capsys, caplog, monkeypatch, responses, expected_score, expected_exit
):
    from harness_evals.llm.base import BaseLLM

    calls = []
    warning = []

    class StubGateway(BaseLLM):
        async def generate(self, prompt, **kwargs):
            pytest.fail("unexpected generation")

        async def generate_json(self, prompt, schema, **kwargs):
            if not calls:
                warning.append(capsys.readouterr().err)
                assert "private-output" in prompt
            else:
                assert "private-context" in prompt and "private-claim-1" in prompt
            calls.append(schema["required"][0])
            return responses[len(calls) - 1]

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda model: StubGateway())
    agent, trace = faithfulness_files(tmp_path)
    assert main(args(tmp_path, agent, trace, "--mode", "test", *JUDGE_FLAGS, "--format", "json")) == expected_exit
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["metrics"][0]["score"] == expected_score
    assert result["metrics"][0]["outcome"] == ("PASS" if expected_exit == 0 else "FAIL")
    assert calls == (["claims"] if len(responses) == 1 else ["claims", "verdicts"])
    assert "output, context and configured judge settings will leave" in warning[0]
    assert "private" not in non_evidence_output(out) + err + caplog.text


@pytest.mark.parametrize("context", [None, [], {}, [123], "private-invalid"])
@pytest.mark.parametrize("command", ["eval", "validate"])
def test_faithfulness_missing_or_invalid_context_skips_without_provider(
    tmp_path, capsys, monkeypatch, context, command
):
    row = {"input": "private-input"}
    if context is not None:
        row["context"] = context
    agent, trace = faithfulness_files(tmp_path, row=row)
    monkeypatch.setattr(
        "harness_evals.metrics.factory.build_llm_provider", lambda *a: pytest.fail("provider constructed")
    )
    flags = JUDGE_FLAGS if command == "eval" else ()
    cmd = args(tmp_path, agent, trace, "--mode", "test", *flags, "--format", "json")
    cmd[1] = command
    invalid = isinstance(context, str) or (isinstance(context, list) and any(not isinstance(v, str) for v in context))
    assert main(cmd) == (2 if invalid else 3)
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["metrics"][0]["outcome"] == "SKIP"
    assert result["result"] == ("ERROR" if invalid else "INCOMPLETE")
    assert "will leave" not in err and "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("output", [None, ""])
def test_faithfulness_missing_output_skips_but_observed_empty_is_ready(tmp_path, capsys, monkeypatch, output):
    from harness_evals.llm.base import BaseLLM

    calls = []

    class StubGateway(BaseLLM):
        async def generate(self, prompt, **kwargs):
            pytest.fail("unexpected generation")

        async def generate_json(self, prompt, schema, **kwargs):
            calls.append(True)
            return {"claims": []}

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda model: StubGateway())
    agent, trace = faithfulness_files(tmp_path, output=output)
    assert main(args(tmp_path, agent, trace, "--mode", "test", *JUDGE_FLAGS)) == (3 if output is None else 0)
    out, err = capsys.readouterr()
    assert ("kind=faithfulness SKIP" if output is None else "kind=faithfulness PASS") in out
    assert len(calls) == (0 if output is None else 1)
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("command", ["eval", "validate"])
@pytest.mark.parametrize("format_name", ["text", "json"])
def test_faithfulness_monitor_is_excluded_by_reviewed_contract(tmp_path, capsys, monkeypatch, command, format_name):
    agent, trace = faithfulness_files(tmp_path)
    monkeypatch.setattr(
        "harness_evals.metrics.factory.build_llm_provider", lambda *a: pytest.fail("provider constructed")
    )
    flags = JUDGE_FLAGS if command == "eval" else ()
    cmd = args(tmp_path, agent, trace, *flags, "--format", format_name)
    cmd[1] = command
    assert main(cmd) == 2
    out, err = capsys.readouterr()
    if format_name == "json":
        result = json.loads(out)
        assert result["metrics"][0]["outcome"] == "SKIP"
        assert any(item["code"] == "unsupported_mode" for item in result["metrics"][0]["reasons"])
    else:
        assert "kind=faithfulness SKIP" in out and "does not support this evaluation mode" in out
    assert "will leave" not in err and "private" not in non_evidence_output(out) + err


def test_faithfulness_validation_checks_readiness_without_scoring(tmp_path, capsys, monkeypatch):
    agent, trace = faithfulness_files(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("scorer, factory, plugin or network invoked")

    monkeypatch.setattr("harness_evals.trace_eval.build_metric", forbidden)
    monkeypatch.setattr("harness_evals.trace_eval._ensure_builtin_factory", forbidden)
    monkeypatch.setattr("harness_evals.plugins._discover_entry_points", forbidden)
    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", forbidden)
    monkeypatch.setattr("socket.socket.connect", forbidden)
    cmd = [
        "trace",
        "validate",
        "--eval",
        str(agent),
        "--source-root",
        str(tmp_path),
        "--mode",
        "test",
        "--format",
        "json",
    ]
    assert main(cmd) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["result"] == "VALID" and result["metrics"][0]["outcome"] == "VALID"
    assert not result["metrics"][0]["validation"]["evidence_checked"]
    assert main([*cmd, "--trace-file", str(trace)]) == 0
    out, err2 = capsys.readouterr()
    result = json.loads(out)
    assert result["result"] == "READY" and result["metrics"][0]["validation"]["ready"]
    assert "private" not in non_evidence_output(out) + err + err2


@pytest.mark.parametrize(
    "config",
    [
        {"options": {"private-option": "private-value"}},
        {"criteria": "private-criteria"},
        {"llm_config": {"connector_ref": "private-ref", "model": "local-model", "extra": "private-value"}},
    ],
)
def test_faithfulness_rejects_unreviewed_options_before_provider(tmp_path, capsys, monkeypatch, config):
    agent, trace = faithfulness_files(tmp_path, config=config)
    monkeypatch.setattr(
        "harness_evals.metrics.factory.build_llm_provider", lambda *a: pytest.fail("provider constructed")
    )
    assert main(args(tmp_path, agent, trace, "--mode", "test", *JUDGE_FLAGS)) == 2
    out, err = capsys.readouterr()
    assert "kind=faithfulness ERROR" in out and "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize(
    "responses,expected_exit,expected_calls",
    [
        ([{}], 0, 1),
        ([{"claims": None}], 0, 1),
        ([{"claims": "private"}], 4, 2),
        ([{"claims": [""]}], 4, 2),
        ([{"claims": ["private", 1]}], 4, 2),
        ([{"claims": ["private", "private"]}], 4, 2),
        ([{"claims": ["x" * 4097]}], 4, 2),
        ([{"claims": [str(i) for i in range(129)]}], 4, 2),
        ([{"claims": ["private"]}, {}], 0, 2),
        ([{"claims": ["private"]}, {"verdicts": None}], 4, 2),
        ([{"claims": ["private"]}, {"verdicts": []}], 0, 2),
        ([{"claims": ["private"]}, {"verdicts": [{"claim": "private"}]}], 0, 2),
        ([{"claims": ["private"]}, {"verdicts": [{"claim": "private", "verdict": "yes"}]}], 0, 2),
        ([{"claims": ["private"]}, {"verdicts": [{"claim": "other", "verdict": "supported"}]}], 0, 2),
        (
            [
                {"claims": ["private", "second"]},
                {
                    "verdicts": [
                        {"claim": "private", "verdict": "supported"},
                        {"claim": "private", "verdict": "supported"},
                    ]
                },
            ],
            0,
            2,
        ),
        ([{"claims": ["private"]}, {"verdicts": [{"claim": "private", "verdict": float("nan")}]}], 4, 2),
    ],
)
def test_faithfulness_responses_follow_sdk_behavior(
    tmp_path, capsys, caplog, monkeypatch, responses, expected_exit, expected_calls
):
    from harness_evals.llm.base import BaseLLM

    calls = []

    class StubGateway(BaseLLM):
        async def generate(self, prompt, **kwargs):
            pytest.fail("unexpected generation")

        async def generate_json(self, prompt, schema, **kwargs):
            calls.append(True)
            return responses[len(calls) - 1]

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda model: StubGateway())
    agent, trace = faithfulness_files(tmp_path)
    path = tmp_path / "sets" / "metrics.yaml"
    data = json.loads(path.read_text())
    data["metrics"][0]["threshold"] = 0
    path.write_text(json.dumps(data))
    assert main(args(tmp_path, agent, trace, "--mode", "test", *JUDGE_FLAGS, "--format", "json")) == expected_exit
    out, err = capsys.readouterr()
    result = json.loads(out)
    expected = "PASS" if expected_exit == 0 else "ERROR"
    assert result["result"] == expected and result["metrics"][0]["outcome"] == expected
    if expected_exit:
        assert result["metrics"][0]["reasons"][0]["code"] == "metric_execution_failed"
    assert len(calls) == expected_calls
    assert "private" not in non_evidence_output(out) + err + caplog.text


def test_test_mode_kindless_judge_defaults_to_geval(tmp_path, capsys, monkeypatch):
    from harness_evals.llm.base import BaseLLM

    entry = judge_metric(criteria="private-criteria")
    del entry["config"]["kind"]
    agent, trace = setup_files(
        tmp_path,
        [entry],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="private-input", output="private-output"),
    )
    (tmp_path / "rows.json").write_text(json.dumps([{"input": "private-input"}]))
    calls = []

    class StubGateway(BaseLLM):
        async def generate(self, prompt, **kwargs):
            pytest.fail("unexpected generation")

        async def generate_json(self, prompt, schema, **kwargs):
            calls.append(True)
            assert "private-criteria" in prompt and schema["required"] == ["reasoning", "score"]
            return {"score": 1, "reasoning": "private-reason"}

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda model: StubGateway())
    command = args(tmp_path, agent, trace, "--mode", "test", "--format", "json")
    assert main(command) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["metrics"][0]["kind"] == "geval" and result["metrics"][0]["outcome"] == "PASS"
    assert calls == [True] and "expected evidence will leave" in err
    assert "private" not in non_evidence_output(out) + err
    command[1] = "validate"
    assert main(command) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["metrics"][0]["outcome"] == "READY" and calls == [True]
    assert "private" not in non_evidence_output(out) + err
    assert main(args(tmp_path, agent, trace, *JUDGE_FLAGS)) == 2
    out, err = capsys.readouterr()
    assert calls == [True] and "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize(
    "config",
    [
        {"rubric": {"1": "private-rubric"}},
        {"rubric": None},
        {"kind": "private-unknown"},
        {"kind": ""},
        {"kind": None},
    ],
)
def test_test_mode_never_defaults_explicit_kind_or_rubric(tmp_path, capsys, monkeypatch, config):
    entry = judge_metric()
    entry["config"] = config
    agent, trace = setup_files(
        tmp_path,
        [entry],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="private-input", output="private-output"),
    )
    (tmp_path / "rows.json").write_text(json.dumps([{"input": "private-input"}]))
    monkeypatch.setattr(
        "harness_evals.metrics.factory.build_llm_provider", lambda *a: pytest.fail("provider constructed")
    )
    assert main(args(tmp_path, agent, trace, "--mode", "test", *JUDGE_FLAGS, "--format", "json")) == 2
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["metrics"][0]["kind"] == "unsupported" and result["metrics"][0]["outcome"] == "SKIP"
    assert "private" not in non_evidence_output(out) + err


def test_faithfulness_missing_provider_and_registry_mismatch_never_call_provider(tmp_path, capsys, monkeypatch):
    agent, trace = faithfulness_files(tmp_path)
    monkeypatch.setattr(
        "harness_evals.metrics.factory.build_llm_provider", lambda *a: pytest.fail("provider constructed")
    )
    monkeypatch.setattr("harness_evals.trace_eval._llm_metric_registry", lambda **kwargs: {})
    assert main(args(tmp_path, agent, trace, "--mode", "test", *JUDGE_FLAGS)) == 4
    out, err = capsys.readouterr()
    assert "reviewed built-in" in out and "private" not in non_evidence_output(out) + err


def test_faithfulness_cancellation_is_not_swallowed(tmp_path, capsys, monkeypatch):
    from harness_evals.llm.base import BaseLLM

    class CancelledGateway(BaseLLM):
        async def generate(self, prompt, **kwargs):
            pytest.fail("unexpected generation")

        async def generate_json(self, prompt, schema, **kwargs):
            raise asyncio.CancelledError()

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda model: CancelledGateway())
    agent, trace = faithfulness_files(tmp_path)
    with pytest.raises(asyncio.CancelledError):
        main(args(tmp_path, agent, trace, "--mode", "test", *JUDGE_FLAGS))
    out, err = capsys.readouterr()
    assert "Result: ERROR" not in out and "will leave" in err and "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("kind", ["geval", "faithfulness"])
@pytest.mark.parametrize("format_name", ["text", "json"])
def test_show_config_discloses_local_judge_binding_only_on_request(tmp_path, capsys, monkeypatch, kind, format_name):
    from harness_evals.llm.base import BaseLLM

    class StubGateway(BaseLLM):
        async def generate(self, prompt, **kwargs):
            pytest.fail("unexpected generation")

        async def generate_json(self, prompt, schema, **kwargs):
            return {"claims": []} if kind == "faithfulness" else {"score": 1, "reasoning": "private-reason"}

    agent, trace = faithfulness_files(tmp_path)
    path = tmp_path / "sets" / "metrics.yaml"
    data = json.loads(path.read_text())
    data["metrics"][0]["config"]["kind"] = kind
    path.write_text(json.dumps(data))
    models = []

    def provider(model):
        models.append(model)
        return StubGateway()

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", provider)
    cmd = args(tmp_path, agent, trace, "--mode", "test", "--format", format_name)
    assert main(cmd) == 0
    out, err = capsys.readouterr()
    assert "private-judge-label" not in non_evidence_output(out) + err
    assert main([*cmd, "--show-config"]) == 0
    out, err = capsys.readouterr()
    if format_name == "json":
        assert json.loads(out)["metrics"][0]["config"]["label"] == "private-judge-label"
    else:
        assert '"label": "private-judge-label"' in out
    assert "--show-config" in err
    assert len(models) == 2


_MAPPING_YAML = """\
input:
  pattern: 'Extract incident fields from this description:\\s*"(?P<description>.*)"\\s*Rules:'
output:
  parse: json
  to_entries: {key: fieldId, value: suggestedValue}
context:
  - $.input.description
expected:
  match_dataset_on: input
"""
_MAPPING_PROMPT = 'Extract incident fields from this description:\n"private incident\nsecond line"\nRules: be concise'
_MAPPING_OUTPUT = '{"title":"private title","severity":"high"}'


def mapping_files(tmp_path, entries, *, rows=None, prompt=_MAPPING_PROMPT, output=_MAPPING_OUTPUT):
    agent, trace = setup_files(
        tmp_path,
        entries,
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text=prompt, output=output),
    )
    mapping_path = tmp_path / "private-map.yaml"
    mapping_path.write_text(_MAPPING_YAML)
    (tmp_path / "rows.json").write_text(
        json.dumps(rows if rows is not None else [{"input": {"description": "private incident\nsecond line"}}])
    )
    return agent, trace, mapping_path


@pytest.mark.parametrize("mode", ["monitor", "test"])
@pytest.mark.parametrize("command", ["eval", "validate"])
def test_mapping_file_composes_attributes_before_transform(tmp_path, capsys, monkeypatch, mode, command):
    from harness_evals import trace_eval

    agent, trace, mapping_path = mapping_files(tmp_path, [metric(options={"max_ms": 100})])
    raw = json.loads(trace.read_text())
    attrs = raw["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]
    for attr in attrs:
        if attr["key"] == "gen_ai.input.messages":
            attr["value"]["stringValue"] = json.dumps([{"role": "user", "content": "private wrong input"}])
        if attr["key"] == "gen_ai.output.messages":
            attr["value"]["stringValue"] = json.dumps([{"role": "assistant", "content": "private wrong output"}])
    attrs.extend(
        [
            {"key": "custom.prompt", "value": {"stringValue": _MAPPING_PROMPT}},
            {"key": "custom.answer", "value": {"stringValue": _MAPPING_OUTPUT}},
        ]
    )
    trace.write_text(json.dumps(raw) + "\n")
    seen = []
    original = trace_eval.validate_metric

    def validate(contract, case, **kwargs):
        seen.append(case)
        return original(contract, case, **kwargs)

    monkeypatch.setattr(trace_eval, "validate_metric", validate)
    monkeypatch.chdir(tmp_path)
    cmd = args(
        tmp_path,
        agent,
        trace,
        "--mode",
        mode,
        "--format",
        "json",
        "--explain",
        "--trace-mapping",
        mapping_path.name,
        "--input-attribute",
        "custom.prompt",
        "--output-attribute",
        "custom.answer",
        "--parse-output-json",
    )
    cmd[1] = command
    assert main(cmd) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["mapping_file"] == {"status": "mapped", "provenance": "mapping_file"}
    assert result["adaptation_stage"] == "before_explicit_mapping"
    assert result["mapping"]["input"]["status"] == result["mapping"]["output"]["status"] == "mapped"
    assert seen[0].input == {"description": "private incident\nsecond line"}
    assert seen[0].output == [
        {"fieldId": "title", "suggestedValue": "private title"},
        {"fieldId": "severity", "suggestedValue": "high"},
    ]
    assert seen[0].context == ["private incident\nsecond line"]
    if mode == "test":
        assert result["dataset"]["status"] == "selected" and result["dataset"]["context_status"] == "missing"
    assert "private" not in non_evidence_output(out) + err and "custom.prompt" not in out + err
    assert main([*cmd]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["values"] == {"input": seen[-1].input, "output": seen[-1].output}
    assert "trace diagnostics" in err and "private" in out


@pytest.mark.parametrize("row_context", ["absent", None, [], ["private-row-context"]])
def test_mapping_context_respects_dataset_presence(tmp_path, capsys, monkeypatch, row_context):
    from harness_evals import trace_eval

    row = {"input": {"description": "private incident\nsecond line"}, "expected": "private-expected"}
    if row_context != "absent":
        row["context"] = row_context
    agent, trace, path = mapping_files(tmp_path, [metric(options={"max_ms": 100})], rows=[row])
    seen = []
    original = trace_eval.validate_metric

    def validate(contract, case, **kwargs):
        seen.append(case)
        return original(contract, case, **kwargs)

    monkeypatch.setattr(trace_eval, "validate_metric", validate)
    assert main(args(tmp_path, agent, trace, "--mode", "test", "--trace-mapping", str(path), "--format", "json")) == 0
    out, err = capsys.readouterr()
    assert seen[0].context == (["private incident\nsecond line"] if row_context == "absent" else row_context)
    assert seen[0].expected == "private-expected"
    assert json.loads(out)["dataset"]["context_status"] == (
        "missing" if row_context == "absent" else "null" if row_context is None else "present"
    )
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("dataset_status", ["selected", "not_found", "ambiguous", "input_mismatch"])
def test_mapping_derived_context_enables_offline_faithfulness(tmp_path, capsys, monkeypatch, dataset_status):
    from harness_evals.llm.base import BaseLLM

    matches = dataset_status in {"selected", "ambiguous"}
    rows = [{"id": "private-row", "input": {"description": "private incident\nsecond line" if matches else "other"}}]
    if dataset_status == "ambiguous":
        rows.append({"id": "private-row-two", "input": rows[0]["input"]})
    agent, trace, path = mapping_files(tmp_path, [judge_metric(kind="faithfulness")], rows=rows)
    calls = []

    class StubGateway(BaseLLM):
        async def generate(self, prompt, **kwargs):
            pytest.fail("unexpected generation")

        async def generate_json(self, prompt, schema, **kwargs):
            calls.append(schema["required"][0])
            if len(calls) == 1:
                assert "private title" in prompt
                return {"claims": ["private claim"]}
            assert "private incident\nsecond line" in prompt
            return {"verdicts": [{"claim": "private claim", "verdict": "supported"}]}

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda model: StubGateway())
    cmd = args(tmp_path, agent, trace, "--mode", "test", "--trace-mapping", str(path), "--format", "json", *JUDGE_FLAGS)
    if dataset_status == "input_mismatch":
        cmd.extend(["--dataset-row-id", "private-row"])
    assert main(cmd) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["metrics"][0]["outcome"] == "PASS" and result["dataset"]["status"] == dataset_status
    assert calls == ["claims", "verdicts"]
    assert "output, context and configured judge settings will leave" in err
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("failure", ["no_match", "ambiguous", "invalid_output", "timeout"])
def test_mapping_file_failure_clears_values_but_preserves_independent_scores(tmp_path, capsys, failure):
    entries = [
        metric("latency", options={"max_ms": 1}),
        metric("answer", "exact_match", {"negate": True, "forbidden": "bad"}),
    ]
    prompt = _MAPPING_PROMPT
    output = _MAPPING_OUTPUT
    if failure == "no_match":
        prompt = "private unmatched"
    elif failure == "ambiguous":
        prompt = "private private"
    elif failure == "invalid_output":
        output = "private invalid json"
    elif failure == "timeout":
        prompt = "a" * 5000 + "!private"
    agent, trace, path = mapping_files(tmp_path, entries, prompt=prompt, output=output)
    if failure == "ambiguous":
        path.write_text(
            _MAPPING_YAML.replace(
                'Extract incident fields from this description:\\s*"(?P<description>.*)"\\s*Rules:',
                "(?P<description>private)",
            )
        )
    elif failure == "timeout":
        path.write_text(
            _MAPPING_YAML.replace(
                'Extract incident fields from this description:\\s*"(?P<description>.*)"\\s*Rules:',
                "(?P<description>(a+)+)$",
            )
        )
    cmd = args(tmp_path, agent, trace, "--trace-mapping", str(path), "--format", "json", "--explain")
    exit_code = {"no_match": 1, "ambiguous": 1, "invalid_output": 2, "timeout": 4}[failure]
    assert main(cmd) == exit_code
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["result"] == ("FAIL" if exit_code == 1 else "ERROR") and result["mapping_file"]["status"] == failure
    assert [item["outcome"] for item in result["metrics"]] == ["FAIL", "SKIP"]
    assert result["values"] == {"input": None, "output": None}
    assert result["eval_case"]["input"] is None and result["eval_case"]["output"] is None
    assert result["eval_case"]["expected"] is None and result["eval_case"]["context"] is None
    assert any("private" in (message["content"] or "") for message in result["eval_case"]["messages"])
    assert "private" not in json.dumps({key: value for key, value in result.items() if key != "eval_case"}) + err


def test_mapping_failure_cannot_select_raw_input_dataset(tmp_path, capsys, monkeypatch):
    agent, trace, path = mapping_files(
        tmp_path,
        [metric("answer", "exact_match"), metric("latency", options={"max_ms": 100})],
        output="private malformed json",
        rows=[{"input": _MAPPING_PROMPT, "expected": "private expected", "context": ["private context"]}],
    )
    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda *a: pytest.fail("judge constructed"))
    cmd = args(tmp_path, agent, trace, "--mode", "test", "--trace-mapping", str(path), "--format", "json")
    assert main(cmd) == 2
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["mapping_file"]["status"] == "invalid_output"
    assert result["dataset"]["status"] == "unobserved_input"
    assert [item["outcome"] for item in result["metrics"]] == ["SKIP", "PASS"]
    assert "private" not in non_evidence_output(out) + err


def test_mapping_file_cannot_bypass_missing_parents(tmp_path, capsys):
    agent, trace, path = mapping_files(
        tmp_path,
        [metric(options={"max_ms": 100}), metric("answer", "exact_match", {"negate": True, "forbidden": "bad"})],
    )
    raw = json.loads(trace.read_text())
    span = raw["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    span["parentSpanId"] = "f" * 16
    span["attributes"].extend(
        [
            {"key": "custom.prompt", "value": {"stringValue": _MAPPING_PROMPT}},
            {"key": "custom.answer", "value": {"stringValue": _MAPPING_OUTPUT}},
        ]
    )
    trace.write_text(json.dumps(raw) + "\n")
    cmd = args(
        tmp_path,
        agent,
        trace,
        "--trace-mapping",
        str(path),
        "--input-attribute",
        "custom.prompt",
        "--output-attribute",
        "custom.answer",
        "--format",
        "json",
    )
    assert main(cmd) == 3
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["mapping_file"]["status"] == "mapped"
    assert [item["outcome"] for item in result["metrics"]] == ["PASS", "PASS"]
    assert any(reason["code"] == "missing_parent" for reason in result["reasons"])
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("mode", ["monitor", "test"])
def test_config_only_validation_never_reads_mapping(tmp_path, capsys, monkeypatch, mode):
    agent, _, _ = mapping_files(tmp_path, [metric()])
    monkeypatch.setattr("harness_evals.trace_eval.map_trace_from_file", lambda *a, **kw: pytest.fail("mapping read"))
    command = [
        "trace",
        "validate",
        "--eval",
        str(agent),
        "--source-root",
        str(tmp_path),
        "--mode",
        mode,
        "--format",
        "json",
    ]
    assert main(command) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["result"] == "VALID" and "private" not in non_evidence_output(out) + err


def test_mapping_path_outside_root_and_symlink_are_rejected(tmp_path, capsys):
    agent, trace, path = mapping_files(tmp_path, [metric()])
    outside = tmp_path.parent / (tmp_path.name + "-private-map.yaml")
    outside.write_text(_MAPPING_YAML)
    (tmp_path / "escape.yaml").symlink_to(outside)
    for reference in (str(outside), str(tmp_path / "escape.yaml")):
        cmd = args(tmp_path, agent, trace, "--trace-mapping", reference, "--format", "json")
        assert main(cmd) == 2
        out, err = capsys.readouterr()
        result = json.loads(out)
        if result["error"] is not None:
            assert result["error"]["code"] == "invalid_input"
        else:
            assert result["mapping_file"]["status"] == "invalid_reference"
        assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("command", ["eval", "validate"])
@pytest.mark.parametrize("format_name", ["json", "text"])
@pytest.mark.parametrize("context", [["  "], ["\t", "\n"]])
def test_faithfulness_whitespace_context_is_not_ready(tmp_path, capsys, monkeypatch, command, format_name, context):
    agent, trace = faithfulness_files(tmp_path, row={"input": "private-input", "context": context})
    monkeypatch.setattr(
        "harness_evals.metrics.factory.build_llm_provider", lambda *a: pytest.fail("provider constructed")
    )
    flags = JUDGE_FLAGS if command == "eval" else ()
    cmd = args(tmp_path, agent, trace, "--mode", "test", "--format", format_name, *flags)
    cmd[1] = command
    assert main(cmd) == 3
    out, err = capsys.readouterr()
    if format_name == "json":
        result = json.loads(out)
        assert result["result"] == "INCOMPLETE" and result["metrics"][0]["outcome"] == "SKIP"
        assert result["metrics"][0]["reasons"][0]["code"] == "missing_evidence"
        if command == "validate":
            assert not result["metrics"][0]["validation"]["ready"]
    else:
        assert "kind=faithfulness SKIP" in out and "Result: INCOMPLETE" in out
    assert "private" not in non_evidence_output(out) + err and "will leave" not in err


@pytest.mark.parametrize("command", ["eval", "validate"])
@pytest.mark.parametrize("format_name", ["json", "text"])
def test_dataset_missing_file_differs_from_no_matching_row(tmp_path, capsys, command, format_name):
    agent, trace = setup_files(
        tmp_path,
        [metric("latency", options={"max_ms": 1})],
        overrides={"test": {"dataset": {"itemsPath": "../private-rows.json"}}},
        capture=record(input_text="private-input", output="private-output"),
    )
    cmd = args(tmp_path, agent, trace, "--mode", "test", "--format", format_name)
    cmd[1] = command
    assert main(cmd) == 4
    out, err = capsys.readouterr()
    if format_name == "json":
        result = json.loads(out)
        assert result["dataset"]["status"] == "read_error"
        assert any(r["code"] == "dataset_artifact_unavailable" for r in result["reasons"])
    else:
        assert "Unable to read the dataset file" in out and "Result: ERROR" in out
    assert "private" not in non_evidence_output(out) + err
    (tmp_path / "private-rows.json").write_text('[{"input":"other"}]')
    assert main(cmd) == (1 if command == "eval" else 0)
    out, err = capsys.readouterr()
    if format_name == "json":
        result = json.loads(out)
        assert result["dataset"]["status"] == "not_found"
        assert result["result"] == ("FAIL" if command == "eval" else "READY")
    else:
        assert "Dataset evidence: not_found" in err
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("command", ["eval", "validate"])
@pytest.mark.parametrize("format_name", ["json", "text"])
@pytest.mark.parametrize(
    "status,exit_code", [("invalid_mapping", 2), ("invalid_pattern", 2), ("timeout", 4), ("worker_error", 4)]
)
def test_mapping_errors_keep_independent_metric_outcomes(
    tmp_path, capsys, monkeypatch, command, format_name, status, exit_code
):
    from harness_evals.agent_config._mapping_file import MappingFileResult

    agent, trace, path = mapping_files(
        tmp_path, [metric("fail", options={"max_ms": 1}), metric("invalid", options={"max_ms": 0})]
    )
    monkeypatch.setattr("harness_evals.trace_eval.map_trace_from_file", lambda *a, **kw: MappingFileResult(status))
    cmd = args(tmp_path, agent, trace, "--trace-mapping", str(path), "--format", format_name)
    cmd[1] = command
    assert main(cmd) == exit_code
    out, err = capsys.readouterr()
    if format_name == "json":
        result = json.loads(out)
        assert result["mapping_file"]["status"] == status and result["result"] == "ERROR"
        assert [m["outcome"] for m in result["metrics"]] == ["FAIL" if command == "eval" else "READY", "ERROR"]
        assert result["metrics"][1]["reasons"][0]["code"] == "invalid_configuration"
    else:
        assert f"Mapping file: status={status}" in out and "kind=latency ERROR" in out
    assert "private" not in non_evidence_output(out) + err


def test_execution_error_beats_invalid_metric_and_failed_metric(tmp_path, capsys, monkeypatch):
    from harness_evals.metrics.operational.latency import LatencyMetric

    agent, trace = setup_files(
        tmp_path, [metric("bad", options={"max_ms": 0}), metric("broken"), metric("fail", options={"max_ms": 1})]
    )
    original = LatencyMetric.measure

    def measure(self, case):
        if self.name == "broken":
            raise ValueError("private runtime failure")
        return original(self, case)

    monkeypatch.setattr(LatencyMetric, "measure", measure)
    assert main(args(tmp_path, agent, trace, "--format", "json")) == 4
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert [m["outcome"] for m in result["metrics"]] == ["ERROR", "ERROR", "FAIL"]
    assert [m["reasons"][0]["code"] for m in result["metrics"]] == [
        "invalid_configuration",
        "metric_execution_failed",
        "threshold_not_met",
    ]
    assert "private" not in non_evidence_output(out) + err


def test_disabled_judge_still_rejects_malformed_configuration(tmp_path, capsys, monkeypatch):
    agent, trace = setup_files(tmp_path, [judge_metric(criteria=123)], capture=record(input_text="x", output="y"))
    monkeypatch.setattr(
        "harness_evals.metrics.factory.build_llm_provider", lambda *a: pytest.fail("provider constructed")
    )
    assert main(args(tmp_path, agent, trace, "--format", "json")) == 2
    out, err = capsys.readouterr()
    assert json.loads(out)["metrics"][0]["reasons"][0]["code"] == "invalid_configuration"
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("command", ["eval", "validate"])
def test_mapping_artifact_missing_and_invalid_pattern_with_missing_evidence(tmp_path, capsys, command):
    agent, trace, path = mapping_files(tmp_path, [metric(options={"max_ms": 100})], prompt=None)
    cmd = args(tmp_path, agent, trace, "--trace-mapping", str(path), "--format", "json")
    cmd[1] = command
    path.write_text(
        _MAPPING_YAML.replace('Extract incident fields from this description:\\s*"(?P<description>.*)"\\s*Rules:', "(")
    )
    assert main(cmd) == 2
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["mapping_file"]["status"] == "invalid_pattern"
    assert result["metrics"][0]["outcome"] == ("PASS" if command == "eval" else "READY")
    assert "private" not in non_evidence_output(out) + err
    path.unlink()
    assert main(cmd) == 4
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["mapping_file"]["status"] == "read_error"
    assert any(r["code"] == "mapping_artifact_unavailable" for r in result["reasons"])
    assert "private" not in non_evidence_output(out) + err


def test_faithfulness_context_with_usable_text_still_scores(tmp_path, capsys, monkeypatch):
    from harness_evals.llm.base import BaseLLM

    class Gateway(BaseLLM):
        async def generate(self, prompt, **kwargs):
            pytest.fail("unexpected generation")

        async def generate_json(self, prompt, schema, **kwargs):
            return {"claims": []}

    agent, trace = faithfulness_files(tmp_path, row={"input": "private-input", "context": ["  ", "private-context"]})
    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda model: Gateway())
    assert main(args(tmp_path, agent, trace, "--mode", "test", *JUDGE_FLAGS, "--format", "json")) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["metrics"][0]["outcome"] == "PASS"
    assert "private" not in non_evidence_output(out) + err


def test_provider_construction_error_beats_invalid_config(tmp_path, capsys, monkeypatch):
    agent, trace = setup_files(
        tmp_path,
        [judge_metric(), metric("invalid", options={"max_ms": 0})],
        capture=record(input_text="private-input", output="private-output"),
    )

    def failed_provider(model):
        raise ValueError("private authentication failure")

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", failed_provider)
    assert main(args(tmp_path, agent, trace, *JUDGE_FLAGS, "--format", "json")) == 4
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert [m["reasons"][0]["code"] for m in result["metrics"]] == ["metric_error", "invalid_configuration"]
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("artifact", ["dataset", "mapping"])
@pytest.mark.parametrize("command", ["eval", "validate"])
def test_artifact_read_permission_failure_is_execution_error(tmp_path, capsys, monkeypatch, artifact, command):
    from harness_evals.agent_config._dataset_evidence import _Failure

    agent, trace, path = mapping_files(tmp_path, [metric(options={"max_ms": 1})])

    def unreadable(*args, **kwargs):
        raise _Failure("read_error")

    if artifact == "dataset":
        monkeypatch.setattr("harness_evals.agent_config._dataset_evidence._read_regular", unreadable)
        extra = ["--mode", "test"]
    else:
        monkeypatch.setattr("harness_evals.agent_config._mapping_file._read_regular", unreadable)
        extra = ["--trace-mapping", str(path)]
    cmd = args(tmp_path, agent, trace, "--format", "json", *extra)
    cmd[1] = command
    assert main(cmd) == 4
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["dataset" if artifact == "dataset" else "mapping_file"]["status"] == "read_error"
    assert result["metrics"][0]["outcome"] == ("FAIL" if command == "eval" else "READY")
    assert "private" not in non_evidence_output(out) + err


def test_dataset_unsupported_format_and_escape_are_input_errors(tmp_path, capsys):
    agent, trace = setup_files(
        tmp_path,
        [metric(options={"max_ms": 100})],
        overrides={"test": {"dataset": {"itemsPath": "../private-rows.csv"}}},
        capture=record(input_text="private-input"),
    )
    (tmp_path / "private-rows.csv").write_text("private")
    cmd = args(tmp_path, agent, trace, "--mode", "test", "--format", "json")
    assert main(cmd) == 2
    out, err = capsys.readouterr()
    assert json.loads(out)["dataset"]["status"] == "unsupported_format"
    assert "private" not in non_evidence_output(out) + err
    config = json.loads(agent.read_text())
    config["evals"][0]["test"]["dataset"]["itemsPath"] = "../../private-outside.json"
    agent.write_text(json.dumps(config))
    assert main(cmd) == 2
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["dataset"]["status"] == "invalid_reference"
    assert not any(r["code"] == "dataset_artifact_unavailable" for r in result["reasons"])
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("command", ["eval", "validate"])
def test_missing_configuration_and_metric_set_are_execution_errors(tmp_path, capsys, command):
    agent, trace = setup_files(tmp_path, [metric()])
    cmd = args(tmp_path, agent, trace, "--format", "json")
    cmd[1] = command
    config = json.loads(agent.read_text())
    config["evals"][0]["metricSets"] = ["../sets/private-missing.yaml"]
    agent.write_text(json.dumps(config))
    assert main(cmd) == 4
    out, err = capsys.readouterr()
    assert json.loads(out)["error"]["code"] == "artifact_read_error"
    assert "private" not in non_evidence_output(out) + err
    cmd[cmd.index(str(agent))] = str(tmp_path / "private-missing.yaml")
    assert main(cmd) == 4
    out, err = capsys.readouterr()
    assert json.loads(out)["error"]["code"] == "artifact_read_error"
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize("command", ["eval", "validate"])
def test_root_swap_between_config_and_dataset_uses_original_root(tmp_path, capsys, monkeypatch, command):
    from harness_evals import trace_eval
    from harness_evals.agent_config import _dataset_evidence

    root = tmp_path / "root"
    root.mkdir()
    agent, trace = setup_files(
        root,
        [metric("exact", "exact_match")],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="question", output="safe"),
    )
    (root / "rows.json").write_text(json.dumps([{"input": "question", "expected": "safe"}]))
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "rows.json").write_text(json.dumps([{"input": "question", "expected": "outside-secret"}]))
    capture = tmp_path / "capture.jsonl"
    capture.write_bytes(trace.read_bytes())
    original_load = trace_eval._load_test
    original_open = trace_eval._open_root
    roots = []

    def open_root(path):
        result = original_open(path)
        roots.append(result[1])
        return result

    def swap(*args, **kwargs):
        result = original_load(*args, **kwargs)
        root.rename(tmp_path / "original")
        root.symlink_to(outside, target_is_directory=True)
        return result

    monkeypatch.setattr(trace_eval, "_open_root", open_root)
    monkeypatch.setattr(_dataset_evidence, "_open_root", lambda *_: pytest.fail("root reopened"))
    monkeypatch.setattr(trace_eval, "_load_test", swap)
    cmd = args(root, agent, capture, "--mode", "test", "--format", "json")
    cmd[1] = command
    assert main(cmd) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["dataset"]["status"] == "selected"
    assert result["metrics"][0]["outcome"] == ("PASS" if command == "eval" else "READY")
    assert "outside-secret" not in out + err and len(roots) == 1
    with pytest.raises(OSError):
        os.fstat(roots[0])


@pytest.mark.parametrize("command", ["eval", "validate"])
def test_root_swap_between_config_and_mapping_uses_original_root(tmp_path, capsys, monkeypatch, command):
    from harness_evals import trace_eval
    from harness_evals.agent_config import _mapping_file

    root = tmp_path / "root"
    root.mkdir()
    agent, trace, mapping_path = mapping_files(root, [metric(options={"max_ms": 100})])
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / mapping_path.name).write_text("input: outside-secret")
    capture = tmp_path / "capture.jsonl"
    capture.write_bytes(trace.read_bytes())
    original_load = trace_eval._load_monitor

    def swap(*args, **kwargs):
        result = original_load(*args, **kwargs)
        root.rename(tmp_path / "original")
        root.symlink_to(outside, target_is_directory=True)
        return result

    monkeypatch.setattr(_mapping_file, "_open_root", lambda *_: pytest.fail("root reopened"))
    monkeypatch.setattr(trace_eval, "_load_monitor", swap)
    cmd = args(root, agent, capture, "--trace-mapping", str(mapping_path), "--format", "json")
    cmd[1] = command
    assert main(cmd) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["mapping_file"]["status"] == "mapped"
    assert "outside-secret" not in out + err


@pytest.mark.parametrize("command", ["eval", "validate"])
def test_metric_set_symlink_swap_after_selection_is_rejected(tmp_path, capsys, monkeypatch, command):
    from harness_evals.agent_config import _dataset_evidence as evidence

    agent, trace = setup_files(tmp_path, [metric()])
    target = tmp_path / "sets" / "metrics.yaml"
    outside = tmp_path.parent / (tmp_path.name + "-outside-metric.yaml")
    outside.write_text('{"outside-secret": true}')
    original = evidence._anchored_path

    def swap(root, path, root_fd):
        result = original(root, path, root_fd)
        if result == target:
            target.rename(target.with_name("saved.yaml"))
            target.symlink_to(outside)
        return result

    monkeypatch.setattr(evidence, "_anchored_path", swap)
    cmd = args(tmp_path, agent, trace, "--format", "json")
    cmd[1] = command
    assert main(cmd) == 4
    out, err = capsys.readouterr()
    assert json.loads(out)["error"]["code"] == "artifact_read_error"
    assert "outside-secret" not in out + err


@pytest.mark.parametrize("cancel", [False, True])
def test_root_descriptor_closed_on_error_and_cancellation(tmp_path, monkeypatch, cancel):
    from harness_evals import trace_eval

    agent, trace = setup_files(tmp_path, [metric()])
    original = trace_eval._open_root
    descriptors = []

    def open_root(path):
        result = original(path)
        descriptors.append(result[1])
        return result

    def interrupt(*args, **kwargs):
        if cancel:
            raise asyncio.CancelledError()
        raise trace_eval._PreviewInputError("Invalid configuration.")

    monkeypatch.setattr(trace_eval, "_open_root", open_root)
    monkeypatch.setattr(trace_eval, "_load_monitor", interrupt)
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            main(args(tmp_path, agent, trace))
    else:
        assert main(args(tmp_path, agent, trace)) == 2
    assert len(descriptors) == 1
    with pytest.raises(OSError):
        os.fstat(descriptors[0])


def test_root_and_config_descriptors_closed_on_read_cancellation(tmp_path, monkeypatch):
    from harness_evals import trace_eval

    agent, trace = setup_files(tmp_path, [metric()])
    original_root = trace_eval._open_root
    original_file = trace_eval._open_regular
    descriptors = []

    def open_root(path):
        result = original_root(path)
        descriptors.append(result[1])
        return result

    def open_file(*args, **kwargs):
        result = original_file(*args, **kwargs)
        descriptors.append(result)
        return result

    def interrupt(*args, **kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(trace_eval, "_open_root", open_root)
    monkeypatch.setattr(trace_eval, "_open_regular", open_file)
    monkeypatch.setattr(trace_eval, "_read_regular", interrupt)
    with pytest.raises(asyncio.CancelledError):
        main(args(tmp_path, agent, trace))
    assert len(descriptors) == 2
    for descriptor in descriptors:
        with pytest.raises(OSError):
            os.fstat(descriptor)


def test_invalid_config_yaml_is_a_redacted_input_error(tmp_path, capsys):
    agent, trace = setup_files(tmp_path, [metric()])
    agent.write_text("private-key: [")
    assert main(args(tmp_path, agent, trace, "--format", "json")) == 2
    out, err = capsys.readouterr()
    assert json.loads(out)["error"]["code"] == "invalid_input"
    assert "private" not in non_evidence_output(out) + err
