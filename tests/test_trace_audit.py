from __future__ import annotations

import json

import pytest

from harness_evals.cli import main
from tests.test_trace_eval import (
    JUDGE_FLAGS,
    TRACE,
    _preview_capture,
    args,
    judge_metric,
    metric,
    non_evidence_output,
    record,
    setup_files,
)
from tests.test_trace_eval import isolated_metric_plugins as isolated_metric_plugins

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "kind,response",
    [
        ("bias", {}),
        ("bias", {"opinions": [123]}),
        ("geval", {"score": 1}),
        ("geval", {"score": 1, "reasoning": 42}),
        ("toxicity", {}),
        ("toxicity", {"score": float("nan"), "reasoning": "private"}),
        ("toxicity", {"score": 5, "reasoning": "private"}),
    ],
)
def test_other_judges_use_sdk_response_handling(tmp_path, capsys, monkeypatch, kind, response):
    from harness_evals.llm.base import BaseLLM

    class Judge(BaseLLM):
        async def generate(self, prompt, **kwargs):
            raise AssertionError

        async def generate_json(self, prompt, schema, **kwargs):
            return response

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda *args: Judge())
    entry = judge_metric(kind=kind)
    entry["threshold"] = 0.0
    agent, trace = setup_files(tmp_path, [entry], capture=record(input_text="question", output="answer"))
    assert main(args(tmp_path, agent, trace, "--format", "json", *JUDGE_FLAGS)) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["metrics"][0]["outcome"] == "PASS"
    assert "private" not in non_evidence_output(out) + err


@pytest.mark.parametrize(
    "classifications",
    [[], [{"opinion": "one"}], [{"opinion": "other", "is_biased": False, "bias_type": "none", "reasoning": "ok"}]],
)
def test_bias_second_response_uses_sdk_handling(tmp_path, capsys, monkeypatch, classifications):
    from harness_evals.llm.base import BaseLLM

    class Judge(BaseLLM):
        async def generate(self, prompt, **kwargs):
            raise AssertionError

        async def generate_json(self, prompt, schema, **kwargs):
            if "opinions" in schema.get("required", []):
                return {"opinions": ["one"]}
            return {"classifications": classifications}

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda *args: Judge())
    entry = judge_metric(kind="bias")
    entry["threshold"] = 0.0
    agent, trace = setup_files(tmp_path, [entry], capture=record(input_text="question", output="answer"))
    assert main(args(tmp_path, agent, trace, "--format", "json", *JUDGE_FLAGS)) == 0
    assert json.loads(capsys.readouterr().out)["metrics"][0]["outcome"] == "PASS"


@pytest.mark.parametrize("kind", ["context_precision", "context_relevancy"])
def test_context_judge_must_cover_each_chunk_once(tmp_path, capsys, monkeypatch, kind):
    from harness_evals.llm.base import BaseLLM

    verdicts = [{"chunk_index": 0, "relevant": True}, {"chunk_index": 1, "relevant": True}]

    class Judge(BaseLLM):
        async def generate(self, prompt, **kwargs):
            raise AssertionError

        async def generate_json(self, prompt, schema, **kwargs):
            return {"verdicts": verdicts}

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda *args: Judge())
    agent, trace = setup_files(
        tmp_path,
        [judge_metric(kind=kind)],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="question", output="answer"),
    )
    (tmp_path / "rows.json").write_text(json.dumps([{"input": "question", "context": ["first", "second"]}]))
    command = args(tmp_path, agent, trace, "--mode", "test", "--format", "json", *JUDGE_FLAGS)
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["metrics"][0]["outcome"] == "PASS"
    verdicts[1] = {"chunk_index": 0, "relevant": True}
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["metrics"][0]["outcome"] == "PASS"


@pytest.mark.parametrize(
    "kind,option,key,field,boolean,reason",
    [
        ("compliance", "policies", "policy_results", "policy", "compliant", "explanation"),
        ("prompt_alignment", "prompt_instructions", "results", "instruction", "followed", "reasoning"),
    ],
)
def test_configured_judge_items_must_be_reported_once(
    tmp_path, capsys, monkeypatch, kind, option, key, field, boolean, reason
):
    from harness_evals.llm.base import BaseLLM

    items = [{field: "first", boolean: True, reason: "ok"}, {field: "second", boolean: True, reason: "ok"}]

    class Judge(BaseLLM):
        async def generate(self, prompt, **kwargs):
            raise AssertionError

        async def generate_json(self, prompt, schema, **kwargs):
            return {key: items, "reasoning": "ok"}

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda *args: Judge())
    agent, trace = setup_files(
        tmp_path,
        [judge_metric(kind=kind, options={option: ["first", "second"]})],
        capture=record(input_text="question", output="answer"),
    )
    command = args(tmp_path, agent, trace, "--mode", "test", "--format", "json", *JUDGE_FLAGS)
    config = json.loads(agent.read_text())
    config["evals"][0]["test"] = {"dataset": {"itemsPath": "../rows.json"}}
    agent.write_text(json.dumps(config))
    (tmp_path / "rows.json").write_text("[]")
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["metrics"][0]["outcome"] == "PASS"
    items[1][field] = "first"
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["metrics"][0]["outcome"] == "PASS"


def test_score_reason_is_shown_by_default(tmp_path, capsys, monkeypatch):
    from harness_evals.llm.base import BaseLLM

    class Judge(BaseLLM):
        async def generate(self, prompt, **kwargs):
            raise AssertionError

        async def generate_json(self, prompt, schema, **kwargs):
            return {"score": 1, "reasoning": "private reason"}

    monkeypatch.setattr("harness_evals.metrics.factory.build_llm_provider", lambda *args: Judge())
    agent, trace = setup_files(tmp_path, [judge_metric()], capture=record(input_text="question", output="answer"))
    command = args(tmp_path, agent, trace, "--format", "json", "--explain", *JUDGE_FLAGS)
    assert main(command) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["metrics"][0]["score_reason"] == "private reason"
    assert "trace diagnostics" in err


def test_http_child_reconstruction_and_span_subtree_via_cli(tmp_path, capsys):
    capture = _preview_capture("otel", [("agent", "root", None), ("generation", None, 1)])
    spans = capture["resourceSpans"][0]["scopeSpans"][0]["spans"]
    spans.append(
        {
            "traceId": TRACE,
            "spanId": "0000000000000003",
            "parentSpanId": "0000000000000002",
            "name": "POST",
            "startTimeUnixNano": "3",
            "endTimeUnixNano": "10000000",
            "attributes": [
                {
                    "key": "http.request.body",
                    "value": {"stringValue": json.dumps({"messages": [{"role": "user", "content": "question"}]})},
                },
                {
                    "key": "http.response.body",
                    "value": {
                        "stringValue": json.dumps(
                            {"choices": [{"message": {"role": "assistant", "content": "answer"}}]}
                        )
                    },
                },
            ],
        }
    )
    agent, trace = setup_files(
        tmp_path, [metric("check", "exact_match", {"negate": True, "forbidden": "root"})], capture=capture
    )
    command = args(tmp_path, agent, trace, "--span-id", "0000000000000002", "--format", "json")
    assert main(command) == 0
    out, _ = capsys.readouterr()
    result = json.loads(out)
    assert result["values"] == {"input": "question", "output": "answer"}
    assert result["metrics"][0]["outcome"] == "PASS"
    command[command.index("0000000000000002")] = "000000000000ffff"
    assert main(command) == 2
    assert "not found" in capsys.readouterr().err


@pytest.mark.parametrize("command_name", ["eval", "validate"])
@pytest.mark.parametrize("mode", ["monitor", "test"])
def test_span_selection_scores_only_selected_subtree(tmp_path, capsys, command_name, mode):
    capture = _preview_capture(
        "otel",
        [
            ("agent", None, None),
            ("agent", None, 1),
            ("generation", "first", 2),
            ("generation", "selected", 3),
            ("generation", "sibling", 1),
        ],
    )
    spans = capture["resourceSpans"][0]["scopeSpans"][0]["spans"]
    spans[1]["spanId"] = "00000000000000ab"
    spans[2]["parentSpanId"] = "00000000000000ab"
    agent, trace = setup_files(
        tmp_path,
        [metric("answer", "exact_match", {"negate": True, "forbidden": "sibling"})],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=capture,
    )
    (tmp_path / "rows.json").write_text("[]")
    command = args(tmp_path, agent, trace, "--mode", mode, "--format", "json", "--span-id", "00000000000000AB")
    command[1] = command_name
    assert main(command) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["values"]["output"] == "selected"
    assert result["metrics"][0]["outcome"] == ("PASS" if command_name == "eval" else "READY")
    assert "sibling" not in json.dumps(result["eval_case"])
    command[command.index("00000000000000AB")] = "0000000000000001"
    assert main(command) == (1 if command_name == "eval" else 0)
    result = json.loads(capsys.readouterr().out)
    assert result["values"]["output"] == "sibling"


def test_span_selection_is_limited_to_selected_trace(tmp_path, capsys):
    capture = record(ids=(TRACE, "3" * 32), output="answer")
    agent, trace = setup_files(tmp_path, [metric()], capture=capture)
    command = args(tmp_path, agent, trace, "--trace-id", TRACE, "--span-id", "0000000000000002", "--format", "json")
    assert main(command) == 2
    out, err = capsys.readouterr()
    assert json.loads(out)["error"]["code"] == "invalid_input"
    assert "span was not found" in err


def test_aggregate_tool_calls_are_available_in_preview(tmp_path, capsys):
    capture = record(input_text="question", output="answer")
    span = capture["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    span["attributes"].append(
        {
            "key": "agent.tool_calls",
            "value": {"stringValue": json.dumps([{"name": "lookup", "arguments": {"id": "123"}}])},
        }
    )
    agent, trace = setup_files(tmp_path, [metric()], capture=capture)
    assert main(args(tmp_path, agent, trace, "--format", "json")) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["eval_case"]["tool_calls"][0]["name"] == "lookup"
    assert result["eval_case"]["tool_calls"][0]["input"] == {"id": 123}


@pytest.mark.parametrize("command_name", ["eval", "validate"])
@pytest.mark.parametrize("option", ["--show-values", "--enable-judge", "--enable-code", "-m", "--metrics"])
def test_removed_options_are_rejected(tmp_path, capsys, option, command_name):
    agent, trace = setup_files(tmp_path, [metric()])
    extra = [option, "metrics.yaml"] if option in {"-m", "--metrics"} else [option]
    command = args(tmp_path, agent, trace, *extra)
    command[1] = command_name
    assert main(command) == 2
    assert "Invalid command arguments" in capsys.readouterr().err


def test_mapping_can_match_dataset_on_output(tmp_path, capsys):
    agent, trace = setup_files(
        tmp_path,
        [metric("exact", "exact_match")],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="question", output="answer"),
    )
    (tmp_path / "rows.json").write_text(json.dumps([{"input": "different", "output": "answer", "expected": "answer"}]))
    mapping = tmp_path / "mapping.yaml"
    mapping.write_text("expected:\n  match_dataset_on: output\n")
    assert (
        main(args(tmp_path, agent, trace, "--mode", "test", "--trace-mapping", str(mapping), "--format", "json")) == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["dataset"]["status"] == "selected"
    assert result["metrics"][0]["outcome"] == "PASS"


@pytest.mark.parametrize("command_name", ["eval", "validate"])
@pytest.mark.parametrize("mode", ["monitor", "test"])
@pytest.mark.parametrize("output", ["plain text", "", "{invalid json"])
def test_metric_output_path_rejects_non_json_without_scoring(tmp_path, capsys, monkeypatch, command_name, mode, output):
    from harness_evals.metrics.deterministic.contains import ContainsMetric

    entry = metric("answer", "contains", {"negate": True, "forbidden": "missing"}, outputPath="$.answer")
    agent, trace = setup_files(
        tmp_path,
        [entry],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="question", output=output),
    )
    (tmp_path / "rows.json").write_text("[]")
    monkeypatch.setattr(ContainsMetric, "measure", lambda *args: pytest.fail("raw output was scored"))
    command = args(tmp_path, agent, trace, "--mode", mode, "--format", "json")
    command[1] = command_name
    assert main(command) == 2
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["error"]["code"] == "invalid_input"
    assert result["metrics"] == []
    assert "Invalid metric output path" in err


@pytest.mark.parametrize("command_name", ["eval", "validate"])
@pytest.mark.parametrize("mode", ["monitor", "test"])
def test_metric_output_path_projects_json_null(tmp_path, capsys, monkeypatch, command_name, mode):
    from harness_evals import trace_eval

    entry = metric("answer", "contains", {"negate": True, "forbidden": "missing"}, outputPath="$")
    agent, trace = setup_files(
        tmp_path,
        [entry],
        overrides={"test": {"dataset": {"itemsPath": "../rows.json"}}},
        capture=record(input_text="question", output="null"),
    )
    (tmp_path / "rows.json").write_text("[]")
    observed = []
    original = trace_eval.validate_metric

    def validate(contract, case, **kwargs):
        observed.append(case.output)
        return original(contract, case, **kwargs)

    monkeypatch.setattr(trace_eval, "validate_metric", validate)
    command = args(tmp_path, agent, trace, "--mode", mode, "--format", "json")
    command[1] = command_name
    assert main(command) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["metrics"][0]["outcome"] == ("PASS" if command_name == "eval" else "READY")
    assert observed == [[None]]


def test_metric_output_path_preserves_empty_jsonpath_results(tmp_path, capsys, monkeypatch):
    from harness_evals import trace_eval

    entry = metric("answer", "contains", {"negate": True, "forbidden": "missing"}, outputPath="$.answers[*]")
    agent, trace = setup_files(tmp_path, [entry], capture=record(output='{"answers": []}'))
    observed = []
    original = trace_eval.validate_metric

    def validate(contract, case, **kwargs):
        observed.append(case.output)
        return original(contract, case, **kwargs)

    monkeypatch.setattr(trace_eval, "validate_metric", validate)
    assert main(args(tmp_path, agent, trace, "--format", "json")) == 0
    assert json.loads(capsys.readouterr().out)["metrics"][0]["outcome"] == "PASS"
    assert observed == [[]]


@pytest.mark.parametrize("command_name", ["eval", "validate"])
def test_metric_output_path_skips_missing_output(tmp_path, capsys, monkeypatch, command_name):
    entry = metric("answer", "contains", {"negate": True, "forbidden": "missing"}, outputPath="$.answer")
    agent, trace = setup_files(tmp_path, [entry], capture=record(input_text="question"))
    monkeypatch.setattr("harness_evals.trace_eval._jsonpath_values", lambda *args: pytest.fail("missing output mapped"))
    command = args(tmp_path, agent, trace, "--format", "json")
    command[1] = command_name
    assert main(command) == 3
    result = json.loads(capsys.readouterr().out)
    assert result["metrics"][0]["outcome"] == "SKIP"


def test_metric_set_output_path_applies_independently(tmp_path, capsys):
    entries = [
        metric("first", "contains", {"negate": True, "forbidden": "leak"}, outputPath="$.allowed"),
        metric("second", "contains", {"negate": True, "forbidden": "leak"}, outputPath="$.secret"),
    ]
    agent, trace = setup_files(
        tmp_path, entries, capture=record(output=json.dumps({"allowed": "safe", "secret": "leak"}))
    )
    assert main(args(tmp_path, agent, trace, "--format", "json")) == 1
    result = json.loads(capsys.readouterr().out)
    assert [item["outcome"] for item in result["metrics"]] == ["PASS", "FAIL"]
