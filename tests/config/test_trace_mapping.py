from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from harness_evals.agent_config import _trace_mapping as mapping

pytestmark = pytest.mark.unit


def test_mapping_is_independent_and_no_mapping_preserves_defaults() -> None:
    spans = [{"attributes": {"input": "trace input", "output": "trace output"}}]
    result = mapping.map_selected_trace_fields(spans)
    assert result.input.status == result.output.status == "unmapped"
    assert result.input._value is result.output._value is None

    result = mapping.map_selected_trace_fields(spans, input_attribute="input")
    assert (result.input.status, result.input.span_ordinal, result.input._value) == ("mapped", 1, "trace input")
    assert result.output.status == "unmapped"
    result = mapping.map_selected_trace_fields(spans, output_attribute="output")
    assert result.input.status == "unmapped"
    assert (result.output.status, result.output.span_ordinal, result.output._value) == ("mapped", 1, "trace output")


def test_exact_selection_by_ordinal_and_unique_observation() -> None:
    spans = [
        {"attributes": {"payload.key": "same", "payload": {"key": "nested"}, "only": "first"}},
        {"attributes": {"payload.key": "same", "only_other": "second"}},
    ]
    result = mapping.map_selected_trace_fields(spans, "payload.key", "only_other")
    assert result.input.status == "ambiguous" and result.input.span_ordinal is None
    assert (result.output.status, result.output.span_ordinal, result.output._value) == ("mapped", 2, "second")
    result = mapping.map_selected_trace_fields(spans, "payload.key", "only", 2, 1)
    assert (result.input.status, result.input.span_ordinal, result.input._value) == ("mapped", 2, "same")
    assert (result.output.status, result.output.span_ordinal, result.output._value) == ("mapped", 1, "first")
    assert mapping.map_selected_trace_fields(spans, "$.payload.key").input.status == "missing"
    assert mapping.map_selected_trace_fields(spans, "only", input_span=2).input.status == "missing"


def test_missing_and_observed_empty_are_distinct() -> None:
    spans = [{"attributes": {"empty_string": "", "empty_list": [], "empty_object": {}, "": "empty key"}}]
    assert mapping.map_selected_trace_fields(spans, "absent").input.status == "missing"
    for key, expected in (("empty_string", ""), ("empty_list", []), ("empty_object", {}), ("", "empty key")):
        result = mapping.map_selected_trace_fields(spans, key).input
        assert (result.status, result.span_ordinal, result._value) == ("mapped", 1, expected)
    assert (
        mapping.map_selected_trace_fields(spans, "empty_string", parse_input_json=True).input.status == "invalid_value"
    )


@pytest.mark.parametrize("ordinal", [0, -1, 2, True, 1.0, "1"])
def test_invalid_ordinals_are_not_missing(ordinal: Any) -> None:
    result = mapping.map_selected_trace_fields([{"attributes": {"key": "value"}}], "key", input_span=ordinal)
    assert result.input.status == "invalid_selector" and result.input._value is None


def test_invalid_selectors_and_malformed_canonical_spans() -> None:
    spans = [{"attributes": {"key": "value"}}]
    assert mapping.map_selected_trace_fields(spans, 5).input.status == "invalid_selector"
    assert mapping.map_selected_trace_fields(spans, input_span=1).input.status == "invalid_selector"
    assert mapping.map_selected_trace_fields(spans, parse_input_json=True).input.status == "invalid_selector"
    assert mapping.map_selected_trace_fields(spans, "key", parse_input_json=1).input.status == "invalid_selector"
    for malformed in (None, {}, {"attributes": None}, {"attributes": '{"key":"value"}'}, []):
        result = mapping.map_selected_trace_fields([spans[0], malformed], "key")
        assert result.input.status == "invalid_span" and result.input._value is None
        selected = mapping.map_selected_trace_fields([spans[0], malformed], "key", input_span=1)
        assert selected.input.status == "mapped"
        assert (
            mapping.map_selected_trace_fields([spans[0], malformed], "key", input_span=2).input.status == "invalid_span"
        )
    assert mapping.map_selected_trace_fields(None, "key").input.status == "invalid_span"
    assert mapping.map_selected_trace_fields(None).input.status == "unmapped"
    assert mapping.map_selected_trace_fields([], "key").input.status == "missing"


def test_structured_values_are_validated_and_copied_without_mutation() -> None:
    value = {"messages": [{"role": "user", "content": "question"}], "options": [None, False, 1, 0.5]}
    spans = [{"attributes": {"request": value, "response": ["answer", {"nested": []}]}}]
    original = copy.deepcopy(spans)
    result = mapping.map_selected_trace_fields(spans, "request", "response", parse_input_json=True)
    assert result.input.status == result.output.status == "mapped"
    assert result.input._value == value and result.output._value == ["answer", {"nested": []}]
    assert result.input._value is not value and result.output._value is not spans[0]["attributes"]["response"]
    result.input._value["messages"][0]["content"] = "changed"
    result.output._value[1]["nested"].append("changed")
    assert spans == original


def test_json_decoding_is_opt_in_and_accepts_valid_root_shapes() -> None:
    raw = json.dumps({"messages": [{"role": "user", "content": "question"}], "meta": [None, True, 2]})
    spans = [{"attributes": {"request": raw, "response": '["answer", {}]', "text": '""'}}]
    assert mapping.map_selected_trace_fields(spans, "request").input._value == raw
    result = mapping.map_selected_trace_fields(
        spans, "request", "response", parse_input_json=True, parse_output_json=True
    )
    assert result.input._value == json.loads(raw) and result.output._value == ["answer", {}]
    assert mapping.map_selected_trace_fields(spans, "text", parse_input_json=True).input._value == ""


@pytest.mark.parametrize("value", [None, True, False, 0, 1.5, float("nan"), object(), ("a",), {1: "x"}, [float("inf")]])
def test_invalid_raw_roots_or_nested_values(value: Any) -> None:
    result = mapping.map_selected_trace_fields([{"attributes": {"private-key": value}}], "private-key").input
    assert (result.status, result.span_ordinal, result._value) == ("invalid_value", 1, None)
    assert "private-key" not in repr(result)


@pytest.mark.parametrize(
    "raw",
    [
        "null",
        "true",
        "1",
        "1.5",
        "NaN",
        "Infinity",
        "{",
        '{"key": 1, "key": 2}',
        '{"outer": {"key": 1, "key": 2}}',
        "[1, NaN]",
        "[1e999]",
        '"\\ud800"',
    ],
)
def test_invalid_json_is_rejected_without_leaking_payload(raw: str) -> None:
    result = mapping.map_selected_trace_fields(
        [{"attributes": {"private-key": raw}}], "private-key", parse_input_json=True
    )
    assert result.input.status == "invalid_value" and result.input._value is None
    assert repr(result) == repr(
        mapping.SelectedTraceFields(
            mapping.TraceFieldMapping("invalid_value", 1), mapping.TraceFieldMapping("unmapped")
        )
    )


def test_large_raw_and_decoded_values() -> None:
    large = "a" * (1024 * 1024 + 1)
    for value, parse in ((large, False), (json.dumps({"key": large}), True), ([1] * 100_001, False)):
        result = mapping.map_selected_trace_fields([{"attributes": {"x": value}}], "x", parse_input_json=parse)
        assert result.input.status == "mapped"
    for value in ([[["x"]]], '[[["x"]]]', [1, 2, 3, 4], "[1,2,3,4]", {"a": 1, "b": 2}):
        result = mapping.map_selected_trace_fields(
            [{"attributes": {"x": value}}], "x", parse_input_json=isinstance(value, str)
        )
        assert result.input.status == "mapped"


def test_cycles_and_deep_json_are_rejected() -> None:
    cyclic: list[Any] = []
    cyclic.append(cyclic)
    assert mapping.map_selected_trace_fields([{"attributes": {"x": cyclic}}], "x").input.status == "invalid_value"
    raw = "[" * 2000 + "]" * 2000
    result = mapping.map_selected_trace_fields([{"attributes": {"x": raw}}], "x", parse_input_json=True)
    assert result.input.status == "invalid_value" and result.input._value is None


def test_repr_and_status_never_expose_keys_or_values() -> None:
    spans = [{"attributes": {"private.selector": {"private.nested": "private.payload"}, "bad": '{"private":'}}]
    result = mapping.map_selected_trace_fields(spans, "private.selector", "bad", parse_output_json=True)
    assert result.input.status == "mapped" and result.output.status == "invalid_value"
    for text in (repr(result), repr(result.input), repr(result.output), result.input.status, result.output.status):
        assert "private.selector" not in text and "private.nested" not in text and "private.payload" not in text
        assert "bad" not in text and '{"private":' not in text
