from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from google.protobuf import json_format

from harness_evals import evaluate
from harness_evals.agent_config import _dataset_evidence as evidence
from harness_evals.agent_config import agent_evaluation_configuration_pb2 as pb
from harness_evals.cli import main
from harness_evals.core.eval_case import EvalCase
from harness_evals.core.golden import Golden
from harness_evals.core.types import ToolCall
from harness_evals.datasets.io import save_dataset
from harness_evals.metrics.agent.tool_argument_match import ToolArgumentMatchMetric
from harness_evals.metrics.agent.tool_correctness import ToolCorrectnessMetric

pytestmark = pytest.mark.unit


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "agent.yaml"
    path.write_text("agent", encoding="utf-8")
    return path


def _select(
    source: Path,
    filename: str,
    observed: object = "question",
    *,
    input_observed: bool = True,
    row_id: str | None = None,
) -> evidence.DatasetEvidence:
    return evidence.select_dataset_evidence(
        source.parent,
        source,
        pb.Dataset(items_path=filename),
        observed,
        input_observed=input_observed,
        row_id=row_id,
    )


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_authored_dataset_shapes_and_presence(source: Path, suffix: str) -> None:
    rows = [
        {"id": "private-id", "input": "question", "expected": "", "context": [], "tags": ["x"]},
        {"id": "struct", "input": {"content": "q"}, "expected": {}, "context": {}, "expectedTools": []},
        {"input": "missing"},
        {"id": "null", "input": "null", "expected": None, "context": None},
    ]
    payload = json.dumps(rows) if suffix == "json" else "\n".join(map(json.dumps, rows))
    (source.parent / f"data.{suffix}").write_text(payload, encoding="utf-8")
    result = _select(source, f"data.{suffix}")
    assert (result.status, result.format, result.row_index) == ("selected", suffix, 1)
    assert result.item == rows[0]
    assert "private-id" not in repr(result) and "question" not in repr(result)
    assert _select(source, f"data.{suffix}", {"content": "q"}).item == rows[1]
    missing = _select(source, f"data.{suffix}", "missing").item
    assert missing is not None and "expected" not in missing and "context" not in missing and "id" not in missing
    null = _select(source, f"data.{suffix}", "null").item
    assert null is not None and "expected" in null and "context" in null
    assert null["expected"] is None and null["context"] is None


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_select_dataset_saved_with_golden_tags(source: Path, suffix: str) -> None:
    golden = Golden(
        id="selected",
        input="question",
        expected="answer",
        tags={"": "", "category": "support", "unicode": "日本語"},
    )
    other = Golden(input="other", tags={"unrelated": "value"})
    save_dataset([other, golden], str(source.parent / f"data.{suffix}"), format=suffix)

    for row_id in (None, "selected"):
        result = _select(source, f"data.{suffix}", row_id=row_id)
        assert (result.status, result.format, result.row_index) == ("selected", suffix, 2)
        assert result.item == golden.to_dict()


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
@pytest.mark.parametrize(
    "tools_key,calls_key", [("expected_tools", "expected_tool_calls"), ("expectedTools", "expectedToolCalls")]
)
def test_selected_tool_expectations_use_sdk_types(source: Path, suffix: str, tools_key: str, calls_key: str) -> None:
    row = {
        "input": "question",
        tools_key: ["search", "search"],
        calls_key: [
            {"name": "search", "input": {}, "output": ""},
            {"name": "search", "arguments": {"q": ["a"]}, "result": {"items": []}},
            {"name": "missing-arguments"},
        ],
    }
    payload = json.dumps([row]) if suffix == "json" else json.dumps(row)
    (source.parent / f"data.{suffix}").write_text(payload, encoding="utf-8")
    selected = _select(source, f"data.{suffix}")
    converted = evidence.dataset_tool_expectations(selected)
    assert not converted.invalid_tool_calls
    expectations = converted.values
    assert expectations == {
        "expected_tools": ["search", "search"],
        "expected_tool_calls": [
            ToolCall(name="search", input={}, output=""),
            ToolCall(name="search", input={"q": ["a"]}, output={"items": []}),
            ToolCall(name="missing-arguments", input=None, output=None),
        ],
    }
    calls = expectations["expected_tool_calls"]
    assert calls is not None and isinstance(calls[1], ToolCall)
    assert calls[1].input is not None
    calls[1].input["q"].append("changed")
    assert selected.item == row


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_saved_golden_tool_expectations_can_score(source: Path, suffix: str) -> None:
    golden = Golden(
        input="question",
        expected_tools=["search"],
        expected_tool_calls=[ToolCall(name="search", input={"q": "hello"})],
    )
    save_dataset([golden], str(source.parent / f"data.{suffix}"), format=suffix)
    selected = _select(source, f"data.{suffix}")
    case = EvalCase(
        input="question",
        output="answer",
        tool_calls=[ToolCall(name="search", input={"q": "hello"})],
        **evidence.dataset_tool_expectations(selected).values,
    )
    metrics = [ToolCorrectnessMetric(), ToolArgumentMatchMetric()]
    assert [score.value for score in evaluate(case, metrics)] == [1.0, 1.0]
    assert case.tool_calls is not None
    case.tool_calls[0].input = {"q": "wrong"}
    assert [score.value for score in evaluate(case, metrics)] == [1.0, 0.0]


@pytest.mark.parametrize(
    "authored,expected",
    [
        ({}, {}),
        ({"expected_tools": None, "expected_tool_calls": None}, {"expected_tools": None, "expected_tool_calls": None}),
        ({"expectedTools": [], "expectedToolCalls": []}, {"expected_tools": [], "expected_tool_calls": []}),
        ({"expected_tool_calls": [{"name": "x"}]}, {"expected_tool_calls": [ToolCall(name="x")]}),
        ({"expected_tools": ["x"]}, {"expected_tools": ["x"]}),
    ],
)
def test_tool_expectations_preserve_missing_null_and_empty(source: Path, authored: dict, expected: dict) -> None:
    (source.parent / "data.json").write_text(json.dumps([{"input": "question", **authored}]), encoding="utf-8")
    converted = evidence.dataset_tool_expectations(_select(source, "data.json"))
    assert not converted.invalid_tool_calls and converted.values == expected


def test_empty_expectations_score_differently_from_absent(source: Path) -> None:
    rows = [
        {"input": "missing"},
        {"input": "empty", "expectedTools": [], "expectedToolCalls": []},
    ]
    (source.parent / "data.json").write_text(json.dumps(rows), encoding="utf-8")
    metrics = [ToolCorrectnessMetric(), ToolArgumentMatchMetric()]
    for value, expected in (("missing", [0.0, 0.0]), ("empty", [1.0, 1.0])):
        case = EvalCase(
            input=value,
            output="",
            tool_calls=[],
            **evidence.dataset_tool_expectations(_select(source, "data.json", value)).values,
        )
        assert [score.value for score in evaluate(case, metrics)] == expected


def test_tool_expectations_require_unique_input_agreement(source: Path) -> None:
    rows = [
        {"id": "one", "input": "question", "expected_tools": ["a"]},
        {"id": "two", "input": "question", "expected_tool_calls": [{"name": "b"}]},
    ]
    (source.parent / "data.json").write_text(json.dumps(rows), encoding="utf-8")
    for result in (
        _select(source, "data.json"),
        _select(source, "data.json", "other", row_id="one"),
        _select(source, "data.json", input_observed=False),
    ):
        assert result.item is None and evidence.dataset_tool_expectations(result) == evidence.DatasetToolExpectations()
    assert evidence.dataset_tool_expectations(_select(source, "data.json", row_id="two")).values == {
        "expected_tool_calls": [ToolCall(name="b")]
    }
    assert evidence.dataset_tool_expectations(evidence.DatasetEvidence("ambiguous", item=rows[0])) == (
        evidence.DatasetToolExpectations()
    )


@pytest.mark.parametrize(
    "call",
    [
        {},
        {"name": None},
        {"name": 1},
        {"name": "x", "input": []},
        {"name": "x", "arguments": "{}"},
        {"name": "x", "output": []},
        {"name": "x", "result": 1},
        {"name": "x", "input": [], "arguments": {}},
        {"name": "x", "input": None, "arguments": []},
        {"name": "x", "output": [], "result": "valid"},
    ],
)
@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_invalid_selected_tool_call_is_reported_without_losing_other_evidence(
    source: Path, call: dict, suffix: str
) -> None:
    rows = [
        {
            "input": "question",
            "expected": "private-answer",
            "expectedTools": ["private-tool-name"],
            "expectedToolCalls": [{"name": "valid"}, call],
        }
    ]
    payload = json.dumps(rows) if suffix == "json" else "\n".join(map(json.dumps, rows))
    (source.parent / f"data.{suffix}").write_text(payload, encoding="utf-8")
    result = _select(source, f"data.{suffix}")
    assert result.status == "selected" and result.item == rows[0]
    converted = evidence.dataset_tool_expectations(result)
    assert converted.invalid_tool_calls and converted.values == {"expected_tools": ["private-tool-name"]}
    assert "private-answer" not in repr(converted) and "private-tool-name" not in repr(converted)


@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_irrelevant_unselected_tool_calls_do_not_block_selection(source: Path, suffix: str) -> None:
    rows = [
        {"id": "selected", "input": "question", "expectedToolCalls": [{"name": "ok", "input": {}}]},
        {
            "id": "irrelevant",
            "input": "other",
            "expectedToolCalls": [
                {},
                {"name": 1, "input": []},
                {"name": "conflicting", "input": None, "arguments": {"q": "other"}, "output": "", "result": "x"},
            ],
        },
    ]
    payload = json.dumps(rows) if suffix == "json" else "\n".join(map(json.dumps, rows))
    (source.parent / f"data.{suffix}").write_text(payload, encoding="utf-8")
    for row_id in (None, "selected"):
        result = _select(source, f"data.{suffix}", row_id=row_id)
        converted = evidence.dataset_tool_expectations(result)
        assert result.status == "selected" and not converted.invalid_tool_calls
        assert converted.values == {"expected_tool_calls": [ToolCall(name="ok", input={})]}
    assert evidence.dataset_tool_expectations(_select(source, f"data.{suffix}", "other")).invalid_tool_calls


@pytest.mark.parametrize(
    "call",
    [
        {"name": "x", "input": {}, "arguments": {"ignored": 1}, "output": "", "result": "ignored"},
        {"name": "x", "input": None, "arguments": {"fallback": 1}, "output": None, "result": {"fallback": 2}},
        {"name": "x", "input": {"native": 1}, "arguments": [], "output": {}, "result": []},
        {"name": "x", "input": None, "arguments": None, "output": None, "result": None, "extra": "ignored"},
    ],
)
@pytest.mark.parametrize("suffix", ["json", "jsonl"])
def test_tool_call_aliases_follow_sdk_precedence(source: Path, call: dict, suffix: str) -> None:
    rows = [{"input": "question", "expected_tool_calls": [call]}]
    payload = json.dumps(rows) if suffix == "json" else "\n".join(map(json.dumps, rows))
    (source.parent / f"data.{suffix}").write_text(payload, encoding="utf-8")
    converted = evidence.dataset_tool_expectations(_select(source, f"data.{suffix}"))
    assert not converted.invalid_tool_calls
    assert converted.values == {"expected_tool_calls": [ToolCall.from_dict(call)]}


@pytest.mark.parametrize(
    "call,expected_exit",
    [
        ({"name": "lookup", "input": {"q": "v"}, "arguments": {"q": "ignored"}}, 0),
        ({"name": "lookup", "input": None, "arguments": {"q": "v"}}, 0),
        ({"name": "lookup", "input": None, "arguments": []}, 2),
    ],
)
def test_tool_call_aliases_and_invalid_calls_through_trace_cli(
    source: Path, capsys: pytest.CaptureFixture[str], call: dict, expected_exit: int
) -> None:
    agent = {
        "apiVersion": "harness.ai.evals.config/v1alpha1",
        "kind": "AgentEvaluationConfiguration",
        "agent": {"identifier": "agent", "name": "Agent"},
        "evals": [
            {
                "identifier": "chosen",
                "name": "Chosen",
                "metricSets": ["metrics.json"],
                "test": {"dataset": {"itemsPath": "rows.json"}},
            }
        ],
    }
    metrics = {
        "identifier": "set",
        "name": "Set",
        "metrics": [
            {
                "identifier": "arguments",
                "name": "Arguments",
                "type": "METRIC_TYPE_HEURISTIC",
                "config": {"kind": "tool_argument_match"},
            },
            {
                "identifier": "latency",
                "name": "Latency",
                "type": "METRIC_TYPE_HEURISTIC",
                "config": {"kind": "latency", "options": {"max_ms": 100}},
            },
        ],
    }
    trace_id = "1" * 32
    trace = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": trace_id,
                                "spanId": "0000000000000001",
                                "startTimeUnixNano": "0",
                                "endTimeUnixNano": "10000000",
                                "attributes": [
                                    {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
                                    {
                                        "key": "gen_ai.input.messages",
                                        "value": {"stringValue": json.dumps([{"role": "user", "content": "question"}])},
                                    },
                                    {
                                        "key": "gen_ai.output.messages",
                                        "value": {
                                            "stringValue": json.dumps([{"role": "assistant", "content": "answer"}])
                                        },
                                    },
                                ],
                            },
                            {
                                "traceId": trace_id,
                                "spanId": "0000000000000002",
                                "parentSpanId": "0000000000000001",
                                "startTimeUnixNano": "1",
                                "endTimeUnixNano": "2",
                                "attributes": [
                                    {"key": "gen_ai.operation.name", "value": {"stringValue": "execute_tool"}},
                                    {"key": "gen_ai.tool.name", "value": {"stringValue": "lookup"}},
                                    {
                                        "key": "langfuse.observation.input",
                                        "value": {"stringValue": json.dumps({"q": "v"})},
                                    },
                                ],
                            },
                        ]
                    }
                ]
            }
        ]
    }
    source.write_text(json.dumps(agent), encoding="utf-8")
    (source.parent / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (source.parent / "trace.jsonl").write_text(json.dumps(trace) + "\n", encoding="utf-8")
    (source.parent / "rows.json").write_text(
        json.dumps(
            [
                {"input": "question", "expected_tool_calls": [call]},
                {"input": "other", "expected_tool_calls": [{}]},
            ]
        ),
        encoding="utf-8",
    )
    assert (
        main(
            [
                "trace",
                "eval",
                "--eval",
                str(source),
                "--source-root",
                str(source.parent),
                "--trace-file",
                str(source.parent / "trace.jsonl"),
                "--mode",
                "test",
                "--format",
                "json",
            ]
        )
        == expected_exit
    )
    output = json.loads(capsys.readouterr().out)
    assert output["dataset"]["status"] == "selected"
    assert [metric["outcome"] for metric in output["metrics"]] == ["PASS" if expected_exit == 0 else "SKIP", "PASS"]
    if expected_exit:
        assert "dataset_invalid_tool_calls" in [reason["code"] for reason in output["metrics"][0]["reasons"]]


@pytest.mark.parametrize("tags", [[], {}, None, ["", "tag"], {"": "", "tag": "value"}])
def test_tags_accept_supported_types(source: Path, tags: object) -> None:
    row = {"input": "question", "tags": tags}
    (source.parent / "data.json").write_text(json.dumps([row]), encoding="utf-8")
    result = _select(source, "data.json")
    assert result.status == "selected" and result.item == row


@pytest.mark.parametrize("tags", ["tag", 1, True, ["tag", 1], {"tag": 1}, {"tag": None}, {"tag": ["value"]}])
def test_invalid_tags_reject_dataset(source: Path, tags: object) -> None:
    rows = [{"input": "question"}, {"input": "other", "tags": tags}]
    (source.parent / "data.json").write_text(json.dumps(rows), encoding="utf-8")
    result = _select(source, "data.json")
    assert result.status == "invalid_dataset" and result.item is None


def test_proto_dataset_item_struct_fields_and_presence(source: Path) -> None:
    raw = {
        "id": "proto",
        "input": {"content": "q"},
        "expected": {},
        "context": {},
        "expectedTools": ["search"],
        "expectedToolCalls": [{"name": "search", "input": {}}],
    }
    proto = json_format.ParseDict(raw, pb.DatasetItem())
    assert proto.HasField("input") and proto.HasField("expected") and proto.HasField("context")
    assert not pb.DatasetItem().HasField("expected") and not pb.DatasetItem().HasField("context")
    (source.parent / "data.json").write_text(json.dumps([raw]), encoding="utf-8")
    result = _select(source, "data.json", {"content": "q"})
    assert result.item == raw
    converted = evidence.dataset_tool_expectations(result)
    assert not converted.invalid_tool_calls
    assert converted.values == {
        "expected_tools": ["search"],
        "expected_tool_calls": [ToolCall(name="search", input={})],
    }


def test_selection_requires_unique_agreement(source: Path) -> None:
    rows = [
        {"id": "one", "input": "question", "expected": "first"},
        {"id": "two", "input": "question", "expected": "second"},
        {"id": "three", "input": "different", "context": ["secret"]},
    ]
    (source.parent / "data.json").write_text(json.dumps(rows), encoding="utf-8")
    assert _select(source, "data.json").status == "ambiguous"
    assert _select(source, "data.json", row_id="two").item == rows[1]
    mismatch = _select(source, "data.json", row_id="three")
    assert mismatch.status == "input_mismatch" and mismatch.item is None
    assert _select(source, "data.json", row_id="absent").status == "not_found"
    assert _select(source, "data.json", "absent").status == "not_found"
    assert _select(source, "data.json", row_id="").status == "invalid_selector"
    assert _select(source, "data.json", row_id="x" * 1025).status == "not_found"
    assert _select(source, "data.json", input_observed=False, row_id="two").status == "unobserved_input"


def test_duplicate_id_is_globally_ambiguous(source: Path) -> None:
    rows = [{"id": "dup", "input": "other"}, {"id": "dup", "input": "question"}]
    (source.parent / "data.json").write_text(json.dumps(rows), encoding="utf-8")
    for row_id in (None, "dup", "missing"):
        result = _select(source, "data.json", row_id=row_id)
        assert result.status == "ambiguous" and result.item is None


@pytest.mark.parametrize(
    ("authored", "observed"),
    [
        ({"v": True}, {"v": 1}),
        ({"v": 1}, {"v": 1.0}),
        ({"v": [False]}, {"v": [0]}),
        ({"content": "question"}, "question"),
        ([], {}),
    ],
)
def test_input_comparison_is_recursively_type_sensitive(source: Path, authored: object, observed: object) -> None:
    (source.parent / "data.json").write_text(json.dumps([{"input": authored}]), encoding="utf-8")
    assert _select(source, "data.json", observed).status == "not_found"
    assert _select(source, "data.json", authored).status == "selected"


@pytest.mark.parametrize(
    "payload",
    [
        b'{"input":"question"}\n{"input":',
        b'{"input":"question", "input":"different"}',
        b'{"input":{"x":1,"x":2}}',
        b'{"input":"question","expected":NaN}',
        b'{"input":"question","expected":1e999}',
        b'{"input":"question","expected":"x","expected_output":"y"}',
        b'{"input":"question","expectedTools":[],"expected_tools":[]}',
        b'{"input":"question","expectedToolCalls":[],"expected_tool_calls":[]}',
        b'{"input":"question","expectedToolCalls":{}}',
        b'{"input":"question","expectedToolCalls":[{} , "x"]}',
        b'{"id":null,"input":"question"}',
        b'{"id":"","input":"question"}',
        b'{"id":12,"input":"question"}',
        b'{"expected":"question"}',
        b'{"input":"question","context":[1]}',
        b'{"input":"question","metadata":[]}',
        b'{"input":"question","expected":false}',
        b'{"input":"question","expected":"\\ud800"}',
        b'{"input":"question","surprise":"secret"}',
        b'{"input":"question","expected":"$file:secret"}',
        b'{"input":"question","context":{"x":"$data:secret"}}',
        b"\xff",
    ],
)
def test_invalid_jsonl_never_yields_partial_or_sensitive_evidence(source: Path, payload: bytes) -> None:
    (source.parent / "data.jsonl").write_bytes(payload)
    result = _select(source, "data.jsonl")
    assert result.status == "invalid_dataset" and result.item is None
    assert "secret" not in repr(result) and "question" not in repr(result)


def test_json_array_required_and_empty_lines_allowed(source: Path) -> None:
    (source.parent / "data.json").write_text('{"input":"question"}', encoding="utf-8")
    assert _select(source, "data.json").status == "invalid_dataset"
    (source.parent / "data.jsonl").write_text('\n  \n{"input":"question"}\n', encoding="utf-8")
    result = _select(source, "data.jsonl")
    assert result.status == "selected" and result.row_index == 1


def test_large_datasets_and_untrusted_observed_values(source: Path) -> None:
    path = source.parent / "data.json"
    large_input = "x" * (4 * 1024 * 1024 + 1)
    long_id = "i" * 1025
    path.write_text(json.dumps([{"id": long_id, "input": large_input}]), encoding="utf-8")
    assert _select(source, "data.json", large_input, row_id=long_id).status == "selected"
    path.write_text(json.dumps([{"input": str(i)} for i in range(10_001)]), encoding="utf-8")
    assert _select(source, "data.json", "10000").status == "selected"
    assert _select(source, "data.json", {"bad": float("nan")}).status == "invalid_input"
    assert _select(source, "data.json", object()).status == "invalid_input"
    (source.parent / "data.jsonl").write_text('\n\n{"input":"question"}\n', encoding="utf-8")
    assert _select(source, "data.jsonl").status == "selected"


def test_paths_are_local_and_symlink_escapes_are_rejected(source: Path, tmp_path: Path) -> None:
    outside = tmp_path.parent / (tmp_path.name + "-outside.json")
    outside.write_text('[{"input":"question"}]', encoding="utf-8")
    (tmp_path / "escape.json").symlink_to(outside)
    (tmp_path / "safe.json").write_text('[{"input":"question"}]', encoding="utf-8")
    (tmp_path / "inside.json").symlink_to(tmp_path / "safe.json")
    for reference in (
        str(outside),
        "../" + outside.name,
        "escape.json",
        "https://example.test/data.json",
        "missing.json",
    ):
        result = _select(source, reference)
        assert result.status == "invalid_reference" and result.item is None
        assert reference not in repr(result)
    assert _select(source, "inside.json").status == "selected"
    other_root = tmp_path / "other-root"
    other_root.mkdir()
    assert (
        evidence.select_dataset_evidence(
            other_root, source, pb.Dataset(items_path="safe.json"), "question", input_observed=True
        ).status
        == "invalid_reference"
    )
    (tmp_path / "data.txt").write_text("[]", encoding="utf-8")
    assert _select(source, "data.txt").status == "unsupported_format"
    assert _select(source, "safe.json", input_observed=False).status == "unobserved_input"
    if hasattr(os, "mkfifo"):
        os.mkfifo(tmp_path / "pipe.json")
        assert _select(source, "pipe.json").status == "invalid_reference"


@pytest.mark.parametrize("replacement", ["symlink", "regular"])
def test_file_swap_after_resolution_cannot_redirect(source: Path, tmp_path: Path, replacement: str) -> None:
    path = tmp_path / "data.json"
    path.write_text('[{"input":"question"}]', encoding="utf-8")
    outside = tmp_path.parent / (tmp_path.name + "-swapped.json")
    outside.write_text('[{"input":"question","expected":"secret"}]', encoding="utf-8")
    real_resolve = evidence._resolve_anchored_target

    def swap(*args: object, **kwargs: object) -> tuple[Path, int]:
        result = real_resolve(*args, **kwargs)
        path.unlink()
        if replacement == "symlink":
            path.symlink_to(outside)
        else:
            path.write_text('[{"input":"question","expected":"secret"}]', encoding="utf-8")
        return result

    with patch.object(evidence, "_resolve_anchored_target", side_effect=swap):
        result = _select(source, "data.json")
    assert result.status == "selected" and result.item == {"input": "question"}
    assert "secret" not in repr(result)


def test_nested_references_do_not_read_other_files(source: Path) -> None:
    (source.parent / "secret").write_text("private", encoding="utf-8")
    (source.parent / "data.json").write_text(
        json.dumps([{"input": "question", "expected": {"content": "$file:secret"}}]), encoding="utf-8"
    )
    with patch.object(evidence, "_read_regular", wraps=evidence._read_regular) as reader:
        result = _select(source, "data.json")
    assert result.status == "invalid_dataset" and result.item is None
    assert reader.call_count == 1


@pytest.mark.parametrize("replacement", ["symlink", "regular"])
def test_directory_swap_after_resolution_cannot_redirect(source: Path, tmp_path: Path, replacement: str) -> None:
    directory = tmp_path / "nested"
    directory.mkdir()
    (directory / "data.json").write_text('[{"input":"question"}]', encoding="utf-8")
    outside = tmp_path.parent / (tmp_path.name + "-outside-dir")
    outside.mkdir()
    (outside / "data.json").write_text('[{"input":"question","expected":"secret"}]', encoding="utf-8")
    real_resolve = evidence._resolve_anchored_target

    def swap(*args: object, **kwargs: object) -> tuple[Path, int]:
        result = real_resolve(*args, **kwargs)
        directory.rename(tmp_path / "original")
        if replacement == "symlink":
            directory.symlink_to(outside, target_is_directory=True)
        else:
            directory.mkdir()
            (directory / "data.json").write_text('[{"input":"question","expected":"secret"}]', encoding="utf-8")
        return result

    with patch.object(evidence, "_resolve_anchored_target", side_effect=swap):
        result = _select(source, "nested/data.json")
    assert result.status == "selected" and result.item == {"input": "question"}


def test_unobserved_input_does_not_access_dataset(source: Path) -> None:
    with patch.object(evidence, "_open_root", side_effect=AssertionError("unexpected I/O")):
        result = _select(source, "secret.json", input_observed=False, row_id="secret")
    assert result.status == "unobserved_input" and result.item is None
    assert "secret" not in repr(result)


def test_root_swap_after_resolution_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    source = root / "agent.yaml"
    source.write_text("agent", encoding="utf-8")
    (root / "data.json").write_text('[{"input":"question"}]', encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "agent.yaml").write_text("agent", encoding="utf-8")
    (outside / "data.json").write_text('[{"input":"question","expected":"secret"}]', encoding="utf-8")
    real_resolve = Path.resolve
    calls = 0

    def swap(path: Path, *args: object, **kwargs: object) -> Path:
        nonlocal calls
        resolved = real_resolve(path, *args, **kwargs)
        if path == root:
            calls += 1
            root.rename(tmp_path / "original")
            root.symlink_to(outside, target_is_directory=True)
        return resolved

    with patch.object(Path, "resolve", swap):
        result = _select(source, "data.json")
    assert calls == 1
    assert result.status == "read_error" and result.item is None
    assert "secret" not in repr(result)


@pytest.mark.parametrize("replacement", ["symlink", "regular"])
def test_root_swap_after_selection_reads_only_anchored_root(tmp_path: Path, replacement: str) -> None:
    root = tmp_path / "root"
    root.mkdir()
    source = root / "agent.yaml"
    source.write_text("agent", encoding="utf-8")
    (root / "data.json").write_text('[{"input":"question","expected":"original"}]', encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "data.json").write_text('[{"input":"question","expected":"secret"}]', encoding="utf-8")
    real_resolve = evidence._resolve_anchored_target

    def swap(*args: object, **kwargs: object) -> tuple[Path, int]:
        result = real_resolve(*args, **kwargs)
        root.rename(tmp_path / "original")
        if replacement == "symlink":
            root.symlink_to(outside, target_is_directory=True)
        else:
            root.mkdir()
            (root / "data.json").write_text('[{"input":"question","expected":"secret"}]', encoding="utf-8")
        return result

    with patch.object(evidence, "_resolve_anchored_target", side_effect=swap):
        result = _select(source, "data.json")
    assert result.status == "selected"
    assert result.item is not None and result.item["expected"] == "original"


@pytest.mark.parametrize("component", ["directory", "file"])
@pytest.mark.parametrize("replacement", ["symlink", "regular"])
def test_component_swap_between_check_and_open_fails_closed(tmp_path: Path, component: str, replacement: str) -> None:
    root = tmp_path / "root"
    directory = root / "nested"
    directory.mkdir(parents=True)
    target = directory / "data.yaml"
    target.write_bytes(b"original")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "data.yaml").write_bytes(b"secret")
    resolved_root, root_fd = evidence._open_root(root)
    real_open = os.open
    swapped = False

    def swap(path: object, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
        nonlocal swapped
        name = "nested" if component == "directory" else "data.yaml"
        if path == name and dir_fd is not None and not swapped:
            swapped = True
            victim = directory if component == "directory" else target
            victim.rename(victim.with_name(victim.name + ".old"))
            if replacement == "symlink":
                victim.symlink_to(outside if component == "directory" else outside / "data.yaml")
            elif component == "directory":
                victim.mkdir()
                (victim / "data.yaml").write_bytes(b"secret")
            else:
                victim.write_bytes(b"secret")
        return real_open(path, flags, mode, dir_fd=dir_fd)

    try:
        with (
            patch.object(evidence.os, "open", side_effect=swap),
            pytest.raises(evidence._Failure) as exc,
        ):
            evidence._read_regular(resolved_root, target, root_fd=root_fd)
        assert swapped and exc.value.status == "read_error"
    finally:
        os.close(root_fd)


def test_caller_root_fd_survives_root_swap(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    source = root / "agent.yaml"
    source.write_text("agent", encoding="utf-8")
    (root / "data.json").write_text('[{"input":"question","expected":"original"}]', encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "data.json").write_text('[{"input":"question","expected":"outside-secret"}]', encoding="utf-8")
    resolved_root, root_fd = evidence._open_root(root)
    try:
        root.rename(tmp_path / "original")
        root.symlink_to(outside, target_is_directory=True)
        with patch.object(evidence, "_open_root", side_effect=AssertionError("root reopened")):
            result = evidence.select_dataset_evidence(
                resolved_root,
                source,
                pb.Dataset(items_path="data.json"),
                "question",
                input_observed=True,
                root_fd=root_fd,
            )
        assert result.status == "selected" and result.item is not None and result.item["expected"] == "original"
        assert os.fstat(root_fd)
    finally:
        os.close(root_fd)


def test_anchored_symlink_parent_preserves_path_semantics(source: Path) -> None:
    nested = source.parent / "nested"
    (nested / "child").mkdir(parents=True)
    (nested / "data.json").write_text('[{"input":"question","expected":"correct"}]', encoding="utf-8")
    (source.parent / "data.json").write_text('[{"input":"question","expected":"wrong"}]', encoding="utf-8")
    (source.parent / "link").symlink_to(nested / "child", target_is_directory=True)
    result = _select(source, "link/../data.json")
    assert result.status == "selected" and result.item is not None and result.item["expected"] == "correct"


def test_safe_reader_accepts_a_pinned_yaml_selection(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    source = root / "agent.yaml"
    source.write_text("agent", encoding="utf-8")
    target = root / "config.yaml"
    target.write_bytes(b"original")
    resolved_root, root_fd = evidence._open_root(root)
    try:
        selected, file_fd = evidence._resolve_anchored_target(resolved_root, source, "config.yaml", root_fd)
        try:
            target.unlink()
            target.write_bytes(b"replacement")
            assert evidence._read_regular(resolved_root, selected, file_fd=file_fd) == b"original"
        finally:
            os.close(file_fd)
    finally:
        os.close(root_fd)


def test_safe_reader_reuses_root_and_keeps_errors_static(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    target = root / "config.yaml"
    target.write_bytes(b"hello")
    resolved_root, root_fd = evidence._open_root(root)
    try:
        assert evidence._read_regular(resolved_root, target, root_fd=root_fd) == b"hello"
        with pytest.raises(evidence._Failure) as exc:
            evidence._read_regular(resolved_root, root / ".." / "private", root_fd=root_fd)
        assert exc.value.status == "read_error"
        with (
            patch.object(evidence.os, "open", side_effect=PermissionError("permission denied")),
            pytest.raises(evidence._Failure) as exc,
        ):
            evidence._read_regular(resolved_root, target, root_fd=root_fd)
        assert exc.value.status == "read_error" and "PermissionError" in str(exc.value)
        assert evidence._read_regular(resolved_root, target, root_fd=root_fd) == b"hello"
    finally:
        os.close(root_fd)
