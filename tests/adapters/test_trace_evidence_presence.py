"""Observed trace text is distinct from missing or unprojected placeholders."""

import copy
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any

import pytest

import harness_evals.adapters.trace as trace_adapter
from harness_evals.adapters.trace import (
    TraceEvidencePresence,
    spans_to_eval_case,
    spans_to_eval_case_with_evidence_presence,
)
from harness_evals.core.metric import MetricInput, MetricInputs
from harness_evals.metrics.deterministic.exact_match import ExactMatchMetric


def _span(operation: str, attrs: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"attributes": {"gen_ai.operation.name": operation, **(attrs or {})}}


def _message(role: str, content: Any) -> dict[str, Any]:
    return {"role": role, "content": content}


def _output_span(dialect: str, kind: str, output: str | None) -> dict[str, Any]:
    if dialect == "otel":
        attrs = {} if output is None else {"gen_ai.output.messages": [_message("assistant", output)]}
        return _span("invoke_agent" if kind == "agent" else "chat", attrs)
    attrs = {"langfuse.observation.type": "agent" if kind == "agent" else "generation"}
    if output is not None:
        attrs["langfuse.observation.output"] = output
    return {"attributes": attrs}


def _adapt(spans: list[dict[str, Any]], **kwargs: Any) -> tuple[Any, list[str], TraceEvidencePresence]:
    original = copy.deepcopy(spans)
    case, warnings, presence = spans_to_eval_case_with_evidence_presence(spans, **kwargs)
    assert (case, warnings) == spans_to_eval_case(spans, **kwargs)
    assert spans == original
    return case, warnings, presence


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("fields", [None, [MetricInput.INPUT, MetricInput.OUTPUT, MetricInput.MESSAGES]])
def test_public_float_ties_keep_fixed_legacy_order_and_presence(
    reverse: bool, fields: list[MetricInput] | None
) -> None:
    seconds = 1_720_000_000_000_000_000 / 1_000_000_000
    assert seconds == 1_720_000_000_000_000_100 / 1_000_000_000
    early = {
        **_span(
            "chat",
            {
                "gen_ai.input.messages": [_message("user", "early input")],
                "gen_ai.output.messages": [_message("assistant", "early output")],
            },
        ),
        "start_timestamp": seconds,
        "start_time_unix_nano": 1_720_000_000_000_000_000,
    }
    late = {
        **_span(
            "chat",
            {
                "gen_ai.input.messages": [_message("user", "late input")],
                "gen_ai.output.messages": [_message("assistant", "late output")],
            },
        ),
        "start_timestamp": seconds,
        "start_time_unix_nano": 1_720_000_000_000_000_100,
    }
    spans = [early, late] if reverse else [late, early]
    metrics = None if fields is None else [SimpleNamespace(eval_inputs=MetricInputs(required=fields))]

    case, warnings, presence = _adapt(spans, metrics=metrics)

    assert case.input == ("early input" if reverse else "late input")
    assert case.output == ("late output" if reverse else "early output")
    assert [(message.role, message.content) for message in case.messages] == (
        [("user", "early input"), ("assistant", "early output"), ("user", "late input"), ("assistant", "late output")]
        if reverse
        else [
            ("user", "late input"),
            ("assistant", "late output"),
            ("user", "early input"),
            ("assistant", "early output"),
        ]
    )
    assert warnings == []
    assert presence == TraceEvidencePresence(input=True, output=True)


def test_public_order_uses_float_start_timestamp_not_exact_nanoseconds() -> None:
    untimed = {
        **_span("chat", {"gen_ai.output.messages": [_message("assistant", "untimed")]}),
        "start_time_unix_nano": 9_000_000_000,
    }
    earlier = {
        **_span("chat", {"gen_ai.output.messages": [_message("assistant", "earlier")]}),
        "start_timestamp": -1,
        "start_time_unix_nano": 10_000_000_000,
    }
    later = {
        **_span("chat", {"gen_ai.output.messages": [_message("assistant", "later")]}),
        "start_timestamp": 1,
        "start_time_unix_nano": 1,
    }
    case, warnings, presence = _adapt([later, untimed, earlier])

    assert [message.content for message in case.messages] == ["earlier", "untimed", "later"]
    assert case.output == "later"
    assert warnings == []
    assert presence == TraceEvidencePresence(input=False, output=True)


@pytest.mark.parametrize("output", [None, ""])
@pytest.mark.parametrize("fields", [None, [MetricInput.OUTPUT], [MetricInput.INPUT]])
def test_public_presence_and_warnings_keep_legacy_projection(
    output: str | None, fields: list[MetricInput] | None
) -> None:
    span = _output_span("otel", "generation", output)
    span.update(start_timestamp=1_720_000_000.0, start_time_unix_nano=1_720_000_000_000_000_100)
    metrics = None if fields is None else [SimpleNamespace(eval_inputs=MetricInputs(required=fields))]

    case, warnings, presence = _adapt([span], metrics=metrics)

    output_requested = fields is None or MetricInput.OUTPUT in fields
    assert case.output == ""
    assert warnings == (
        ["No LLM output content found in trace spans. Metrics requiring output text may produce low-confidence scores."]
        if output_requested
        else []
    )
    assert presence == TraceEvidencePresence(
        input=False if fields is None or MetricInput.INPUT in fields else None,
        output=(output is not None) if output_requested else None,
    )


@pytest.mark.parametrize("value, expected", [("", True), ("hello", True), (None, False), (12, False), ({}, False)])
@pytest.mark.parametrize("field, role", [("input", "user"), ("output", "assistant")])
def test_canonical_message_content_presence(field: str, role: str, value: Any, expected: bool) -> None:
    operation = "invoke_agent" if field == "input" else "chat"
    span = _span(operation, {f"gen_ai.{field}.messages": [_message(role, value)]})

    case, warnings, presence = _adapt([span])

    assert getattr(presence, field) is expected
    assert getattr(case, field) == (value if isinstance(value, str) else "")
    assert bool(warnings) == (field == "input" or not value or not isinstance(value, str))


@pytest.mark.parametrize("field, role", [("input", "user"), ("output", "assistant")])
@pytest.mark.parametrize(
    "parts, expected",
    [
        ([{"type": "text", "text": ""}], True),
        ([{"type": "text", "content": ""}], True),
        ([{"text": ""}], True),
        ([{"type": "text", "text": {"text": ""}}], False),
        ([{"type": "text", "text": [""]}], False),
        ([{"type": "image", "text": ""}], False),
        ([{"type": "tool_call", "arguments": {"text": ""}}], False),
        ([], False),
    ],
)
def test_parts_only_count_supported_text(field: str, role: str, parts: list[Any], expected: bool) -> None:
    operation = "invoke_agent" if field == "input" else "chat"
    span = _span(operation, {f"gen_ai.{field}.messages": [{"role": role, "parts": parts}]})

    _, _, presence = _adapt([span])

    assert getattr(presence, field) is expected


@pytest.mark.parametrize("field, role", [("input", "user"), ("output", "assistant")])
@pytest.mark.parametrize("encode", [lambda messages: messages, json.dumps, repr])
@pytest.mark.parametrize("key_suffix", [".messages", "_messages"])
def test_canonical_encodings_and_aliases(field: str, role: str, encode: Any, key_suffix: str) -> None:
    operation = "invoke_agent" if field == "input" else "chat"
    span = _span(operation, {f"gen_ai.{field}{key_suffix}": encode([_message(role, "")])})
    span["attributes"] = json.dumps(span["attributes"])

    _, _, presence = _adapt([span])

    assert getattr(presence, field) is True


@pytest.mark.parametrize(
    "field, value, expected",
    [
        ("input", "", True),
        ("input", '""', True),
        ("input", {"query": ""}, True),
        ("input", {"user_message": ""}, True),
        ("input", {"prompt": ""}, True),
        ("input", {"messages": [_message("user", "")]}, True),
        ("input", {"query": {"text": ""}}, False),
        ("input", {"user_message": "", "prompt": {"text": "nested"}}, False),
        ("input", {"user_message": "", "query": 0}, False),
        ("input", {"user_message": "", "query": False}, False),
        ("input", [], False),
        ("input", "null", False),
        ("output", "", True),
        ("output", '""', True),
        ("output", {"role": "assistant", "content": ""}, True),
        ("output", {"messages": [_message("assistant", "")]}, True),
        ("output", {"content": ""}, False),
        ("output", {"role": "assistant", "content": {"text": ""}}, False),
        ("output", [], False),
        ("output", "null", False),
    ],
)
def test_langfuse_presence_is_limited_to_supported_shapes(field: str, value: Any, expected: bool) -> None:
    operation = "invoke_agent" if field == "input" else "chat"
    span = _span(operation, {f"langfuse.observation.{field}": value})

    _, _, presence = _adapt([span])

    assert getattr(presence, field) is expected


def test_canonical_sources_shadow_lower_priority_output_even_when_malformed() -> None:
    span = _span(
        "chat",
        {
            "gen_ai.output.messages": [_message("assistant", {"text": ""})],
            "gen_ai.output_messages": [_message("assistant", "")],
            "langfuse.observation.output": "",
        },
    )

    _, _, presence = _adapt([span])

    assert presence.output is False


@pytest.mark.parametrize("attributes", [None, [], 1, '"text"', "{malformed"])
def test_malformed_attributes_do_not_count_as_evidence(attributes: Any) -> None:
    span = {"span_type": "llm", "attributes": attributes}

    _, _, presence = _adapt([span])

    assert presence == TraceEvidencePresence(input=False, output=False)


@pytest.mark.parametrize("field", ["input", "output"])
def test_unsupported_message_records_keep_legacy_failure(field: str) -> None:
    span = _span("chat", {f"gen_ai.{field}.messages": [[{"content": ""}]]})

    with pytest.raises(AttributeError):
        spans_to_eval_case([span])
    with pytest.raises(AttributeError):
        spans_to_eval_case_with_evidence_presence([span])


@pytest.mark.parametrize(
    "span",
    [
        {"span_type": "llm", "attributes": {"gen_ai.output.messages": [_message("assistant", "")]}},
        {"attributes": {"langfuse.observation.type": "generation", "langfuse.observation.output": ""}},
    ],
)
def test_span_classification_dialects_use_same_presence_rules(span: dict[str, Any]) -> None:
    _, _, presence = _adapt([span])

    assert presence.output is True


def test_canonical_empty_output_shadows_langfuse_output() -> None:
    span = _span(
        "chat",
        {
            "gen_ai.output.messages": [_message("assistant", "")],
            "langfuse.observation.output": "nonempty fallback",
        },
    )

    case, _, presence = _adapt([span])

    assert case.output == ""
    assert presence.output is True


def test_message_parts_shadow_content_even_when_parts_have_no_text() -> None:
    span = _span(
        "chat",
        {"gen_ai.output.messages": [{"role": "assistant", "parts": [{"type": "image"}], "content": ""}]},
    )

    _, _, presence = _adapt([span])

    assert presence.output is False


def test_input_fallback_overrides_empty_canonical_text() -> None:
    span = _span(
        "invoke_agent",
        {"gen_ai.input.messages": [_message("user", "")], "langfuse.trace.input": {"query": "fallback"}},
    )

    case, _, presence = _adapt([span])

    assert case.input == "fallback"
    assert presence.input is True


def test_roles_and_span_types_do_not_fabricate_text() -> None:
    spans = [
        _span("invoke_agent", {"gen_ai.input.messages": [_message("assistant", "")]}),
        _span("chat", {"gen_ai.output.messages": [_message("user", "")]}),
        _span("execute_tool", {"gen_ai.input.messages": [_message("user", "")]}),
        _span("execute_tool", {"gen_ai.output.messages": [_message("assistant", "")]}),
    ]

    _, _, presence = _adapt(spans)

    assert presence == TraceEvidencePresence(input=False, output=False)


def test_empty_text_and_tool_intent_keep_legacy_message_representation() -> None:
    span = _span(
        "chat",
        {
            "gen_ai.output.messages": [
                {
                    "role": "assistant",
                    "parts": [
                        {"type": "text", "text": ""},
                        {"type": "tool_call", "name": "search", "arguments": {}},
                    ],
                }
            ]
        },
    )

    case, _, presence = _adapt([span])

    assert presence.output is True
    assert case.messages[0].content is None


@pytest.mark.parametrize("dialect", ["otel", "langfuse"])
@pytest.mark.parametrize("selective", [False, True])
def test_later_empty_output_preserves_legacy_answer(dialect: str, selective: bool) -> None:
    first = _output_span(dialect, "generation", "first answer")
    first["attributes"]["gen_ai.input.messages"] = [_message("user", "first")]
    later = _output_span(dialect, "generation", "")
    later["attributes"]["gen_ai.input.messages"] = [_message("user", "second")]
    spans = [_span("invoke_agent", {"gen_ai.input.messages": [_message("user", "")]}), first, later]
    metric = ExactMatchMetric()

    case, warnings, presence = _adapt(spans, metrics=[metric] if selective else None)

    assert case.output == "first answer"
    assert warnings == []
    assert presence.output is True
    if not selective:
        assert case.input == "first"
        assert presence.input is True
        assert [message.content for message in case.messages if message.role == "assistant"] == ["first answer", ""]
    case.expected = "first answer"
    assert metric.measure(case).passed


@pytest.mark.parametrize("dialect", ["otel", "langfuse"])
@pytest.mark.parametrize("selective", [False, True])
@pytest.mark.parametrize("root_output", ["root answer", "", None])
def test_root_only_output_is_presence_not_legacy_output(dialect: str, selective: bool, root_output: str | None) -> None:
    metric = SimpleNamespace(eval_inputs=MetricInputs(required=[MetricInput.OUTPUT]))
    case, warnings, presence = _adapt(
        [_output_span(dialect, "agent", root_output)], metrics=[metric] if selective else None
    )

    assert case.output == ""
    assert warnings == [
        "No LLM output content found in trace spans. Metrics requiring output text may produce low-confidence scores."
    ]
    assert presence.output is (root_output is not None)
    assert case.messages is None


@pytest.mark.parametrize("dialect", ["otel", "langfuse"])
@pytest.mark.parametrize("root_output", ["root answer", "", None])
@pytest.mark.parametrize("selective", [False, True])
def test_agent_output_does_not_override_descendant(dialect: str, root_output: str | None, selective: bool) -> None:
    root = {**_output_span(dialect, "agent", root_output), "span_id": "root", "start_timestamp": 1}
    middle = {
        **_output_span(dialect, "agent", None),
        "span_id": "middle",
        "parent_span_id": "root",
        "start_timestamp": 2,
    }
    child = {
        **_output_span(dialect, "generation", "child answer"),
        "span_id": "child",
        "parent_span_id": "middle",
        "start_timestamp": 3,
    }
    metric = SimpleNamespace(eval_inputs=MetricInputs(required=[MetricInput.OUTPUT]))
    case, warnings, presence = _adapt([child, middle, root], metrics=[metric] if selective else None)

    assert case.output == "child answer"
    assert warnings == []
    assert presence.output is True
    case.expected = "child answer"
    assert ExactMatchMetric().measure(case).passed
    if not selective:
        assert [message.content for message in case.messages] == ["child answer"]


def test_latest_llm_output_wins_regardless_of_agent_relationship() -> None:
    root = {
        **_span("invoke_agent", {"gen_ai.output.messages": [_message("assistant", "agent answer")]}),
        "span_id": "root",
        "start_timestamp": 1,
    }
    child = {
        **_span("chat", {"gen_ai.output.messages": [_message("assistant", "child answer")]}),
        "span_id": "child",
        "parent_span_id": "root",
        "start_timestamp": 3,
    }
    unrelated = {
        **_span("chat", {"gen_ai.output.messages": [_message("assistant", "earlier answer")]}),
        "span_id": "unrelated",
        "parent_span_id": "unknown",
        "start_timestamp": 2,
    }

    case, warnings, presence = _adapt([child, root, unrelated])
    assert case.output == "child answer"
    assert warnings == []
    assert presence.output is True


@pytest.mark.parametrize("ambiguity", ["duplicate", "cycle", "agent_cycle"])
def test_preview_output_fails_closed_on_ambiguous_graph(ambiguity: str) -> None:
    root = {**_output_span("otel", "agent", "root"), "span_id": "one"}
    other_kind = "agent" if ambiguity == "agent_cycle" else "generation"
    other = {**_output_span("otel", other_kind, "other"), "span_id": "two"}
    unrelated = {**_output_span("otel", "generation", "unrelated"), "span_id": "three"}
    if ambiguity == "duplicate":
        other["span_id"] = "one"
    else:
        root["parent_span_id"] = "two"
        other["parent_span_id"] = "one"

    assert trace_adapter._preview_output([root, other, unrelated]) is None


def test_malformed_root_output_does_not_break_legacy_parity() -> None:
    root = _span("invoke_agent", {"gen_ai.output.messages": [[{"content": "ignored"}]]})

    case, warnings, presence = _adapt([root])

    assert case.output == ""
    assert warnings
    assert presence.output is False


def test_missing_later_llm_output_does_not_overwrite_observed_output() -> None:
    case, _, presence = _adapt(
        [_span("chat", {"gen_ai.output.messages": [_message("assistant", "answer")]}), _span("chat")]
    )
    assert case.output == "answer"
    assert presence.output is True


def test_missing_and_empty_have_identical_legacy_warnings_but_distinct_presence() -> None:
    missing, missing_warnings, missing_presence = _adapt([_span("chat")])
    empty, empty_warnings, empty_presence = _adapt(
        [_span("chat", {"gen_ai.output.messages": [_message("assistant", "")]})]
    )

    assert missing.output == empty.output == ""
    assert missing_warnings == empty_warnings
    assert missing_presence.output is False
    assert empty_presence.output is True


@pytest.mark.parametrize(
    "fields, expected",
    [
        ([], TraceEvidencePresence(input=None, output=None)),
        ([MetricInput.INPUT], TraceEvidencePresence(input=True, output=None)),
        ([MetricInput.OUTPUT], TraceEvidencePresence(input=None, output=True)),
        ([MetricInput.MESSAGES], TraceEvidencePresence(input=None, output=None)),
        ([MetricInput.INPUT, MetricInput.OUTPUT], TraceEvidencePresence(input=True, output=True)),
    ],
)
def test_projection_limits_presence_and_preserves_case(
    fields: list[MetricInput], expected: TraceEvidencePresence
) -> None:
    spans = [
        _span(
            "chat",
            {"gen_ai.input.messages": [_message("user", "")], "gen_ai.output.messages": [_message("assistant", "")]},
        )
    ]
    metrics = [SimpleNamespace(eval_inputs=MetricInputs(required=fields))]

    _, _, presence = _adapt(spans, metrics=metrics)

    assert presence == expected


def test_optional_and_alternative_metric_inputs_are_projected() -> None:
    spans = [
        _span(
            "chat",
            {"gen_ai.input.messages": [_message("user", "")], "gen_ai.output.messages": [_message("assistant", "")]},
        )
    ]
    metric = SimpleNamespace(eval_inputs=MetricInputs(optional=[MetricInput.INPUT], any_of=[[MetricInput.OUTPUT]]))

    _, _, presence = _adapt(spans, metrics=[metric])

    assert presence == TraceEvidencePresence(input=True, output=True)


def test_empty_projection_does_not_read_content(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("unrequested content must not be read")

    monkeypatch.setattr(trace_adapter, "_extract_input_from_span", unexpected)
    monkeypatch.setattr(trace_adapter, "_extract_output_from_span", unexpected)
    _, _, presence = spans_to_eval_case_with_evidence_presence([_span("chat")], metrics=iter(()))
    assert presence == TraceEvidencePresence(input=None, output=None)


def test_legacy_and_unprojected_calls_do_not_read_root_output(monkeypatch: pytest.MonkeyPatch) -> None:
    root = _output_span("otel", "agent", "root answer")
    extract = trace_adapter._extract_output_from_span
    calls = []

    def record(span: dict[str, Any], **kwargs: Any) -> Any:
        calls.append(span)
        return extract(span, **kwargs)

    monkeypatch.setattr(trace_adapter, "_extract_output_from_span", record)
    output_metric = SimpleNamespace(eval_inputs=MetricInputs(required=[MetricInput.OUTPUT]))
    spans_to_eval_case([root], metrics=[output_metric])
    spans_to_eval_case_with_evidence_presence([root], metrics=[])
    assert calls == []
    _, _, presence = spans_to_eval_case_with_evidence_presence([root], metrics=[output_metric])
    assert len(calls) == 1
    assert presence.output is True


def test_empty_trace_and_one_shot_metric_iterable() -> None:
    metric = SimpleNamespace(eval_inputs=MetricInputs(required=[MetricInput.OUTPUT]))
    case, warnings, presence = spans_to_eval_case_with_evidence_presence([], metrics=iter([metric]))
    assert (case, warnings) == spans_to_eval_case([], metrics=[metric])
    assert presence == TraceEvidencePresence(input=None, output=False)


def test_metadata_and_logs_never_include_evidence_content(caplog: pytest.LogCaptureFixture) -> None:
    secret = "sensitive-test-payload"
    span = _span(
        "chat",
        {
            "gen_ai.input.messages": [_message("user", secret)],
            "gen_ai.output.messages": [_message("assistant", secret)],
        },
    )

    with caplog.at_level(logging.DEBUG, logger="harness_evals.adapters.trace"):
        _, warnings, presence = _adapt([span])

    assert secret not in repr(asdict(presence))
    assert secret not in repr(warnings)
    assert secret not in caplog.text


def test_aggregate_warning_never_echoes_unreadable_payload() -> None:
    payload = {"unreadable": "private aggregate payload"}
    span = _span("chat", {"custom.calls": [payload], "langfuse.observation.output": ""})

    _, warnings, presence = _adapt([span], aggregate_tool_call_attribute_keys=("custom.calls",))

    assert warnings
    assert repr(payload) not in repr(warnings)
    assert payload["unreadable"] not in repr(warnings)
    assert presence.output is True


def test_concurrent_calls_keep_presence_isolated() -> None:
    spans = [_span("chat"), _span("chat", {"langfuse.observation.output": ""})]
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(lambda span: spans_to_eval_case_with_evidence_presence([span])[2].output, spans * 20)
        )

    assert results == [False, True] * 20


def test_preview_explanation_tracks_nested_shadowed_roots_and_unrelated_selection() -> None:
    root = {**_output_span("otel", "agent", "root"), "span_id": "root", "start_time_unix_nano": 1}
    nested = {
        **_output_span("otel", "agent", "nested"),
        "span_id": "nested",
        "parent_span_id": "root",
        "start_time_unix_nano": 2,
    }
    child = {
        **_output_span("otel", "generation", "child"),
        "span_id": "child",
        "parent_span_id": "nested",
        "start_time_unix_nano": 4,
    }
    unrelated = {**_output_span("langfuse", "generation", "unrelated"), "span_id": "other", "start_time_unix_nano": 3}
    spans = [child, unrelated, nested, root]
    case, _, _ = trace_adapter._spans_to_preview_eval_case(spans)
    explanation = trace_adapter.explain_preview_trace_adaptation(spans, has_missing_parents=False)

    assert case.output == "unrelated"
    assert trace_adapter._preview_output(spans) == "unrelated"
    assert [(item["ordinal"], item["output"]["selection"]) for item in explanation["spans"]] == [
        (1, "superseded"),
        (2, "selected"),
        (3, "ineligible"),
        (4, "ineligible"),
    ]
    assert explanation["output"] == {
        "state": "present",
        "source": {"ordinal": 2, "path": "attributes.langfuse.observation.output"},
        "reason": None,
        "observed_count": 2,
    }


def test_preview_explanation_sort_ties_and_empty_shadowing() -> None:
    root = {**_output_span("otel", "agent", ""), "span_id": "root", "start_time_unix_nano": 10}
    child = {
        **_output_span("otel", "generation", "child"),
        "span_id": "child",
        "parent_span_id": "root",
        "start_time_unix_nano": 11,
    }
    unrelated = {**_output_span("otel", "generation", "last"), "span_id": "other", "start_time_unix_nano": 10}
    spans = [unrelated, root, child]
    explanation = trace_adapter.explain_preview_trace_adaptation(spans, has_missing_parents=False)
    assert [item["ordinal"] for item in explanation["spans"]] == [1, 2, 3]
    assert [item["output"]["selection"] for item in explanation["spans"]] == [
        "superseded",
        "ineligible",
        "selected",
    ]
    assert explanation["output"]["state"] == "present"
    assert trace_adapter._preview_output(spans) == "child"
    assert explanation["output"]["source"] == {"ordinal": 3, "path": "attributes.gen_ai.output.messages"}


@pytest.mark.parametrize(
    "input_value, later, expected_origin, expected_source",
    [
        (None, False, "missing", None),
        ("", False, "observed", {"ordinal": 1, "path": "attributes.gen_ai.input.messages"}),
        ("", True, "placeholder", None),
        ("secret-input", True, "observed", {"ordinal": 1, "path": "attributes.gen_ai.input.messages"}),
    ],
)
def test_preview_explanation_input_presence_and_placeholder(
    input_value: str | None, later: bool, expected_origin: str, expected_source: dict[str, Any] | None
) -> None:
    attrs = {} if input_value is None else {"gen_ai.input.messages": [_message("user", input_value)]}
    spans = [_span("chat", attrs)] + ([_span("chat")] if later else [])
    original = copy.deepcopy(spans)
    case, _, presence = trace_adapter._spans_to_preview_eval_case(spans)
    result = trace_adapter.explain_preview_trace_adaptation(spans, has_missing_parents=False)
    assert result["input"]["origin"] == expected_origin
    assert result["input"]["source"] == expected_source
    assert result["input"]["state"] == ("missing" if not presence.input else "present" if case.input else "empty")
    assert result["input"]["observed_count"] == (0 if input_value is None else 1)
    assert result["output"]["state"] == "missing"
    assert spans == original


def test_preview_explanation_uses_actual_attribute_precedence_and_safe_evidence() -> None:
    secret = "private-value-123"
    span = {
        **_span(
            "chat",
            {
                "gen_ai.input.messages": [_message("system", secret)],
                "gen_ai.input_messages": [_message("user", secret)],
                "langfuse.trace.input": {"prompt": secret},
                "gen_ai.output.messages": [],
                "gen_ai.output_messages": [_message("assistant", secret)],
                "gen_ai.usage.input_tokens": 0,
            },
        ),
        "span_id": secret,
        "trace_id": secret,
        "span_name": secret,
        "duration_ms": 0,
    }
    result = trace_adapter.explain_preview_trace_adaptation([span], has_missing_parents=False)
    assert result["input"]["source"] == {"ordinal": 1, "path": "attributes.langfuse.trace.input"}
    assert result["output"]["source"] == {"ordinal": 1, "path": "attributes.gen_ai.output_messages"}
    assert result["evidence"]["input_tokens"] == {"present": True}
    assert result["evidence"]["output_tokens"] == {"present": False}
    assert result["evidence"]["latency_ms"] == {"present": False}  # Untimed LLM duration is not trace latency.
    assert result["evidence"]["messages"]["count"] == 2
    assert secret not in json.dumps(result)


@pytest.mark.parametrize("problem", ["duplicate_span_id", "cycle", "missing_parents", "unreadable_output"])
def test_preview_explanation_fails_closed_without_false_output_attribution(problem: str) -> None:
    root = {**_output_span("otel", "agent", "private"), "span_id": "one"}
    child = {**_output_span("otel", "generation", "private"), "span_id": "two", "parent_span_id": "one"}
    if problem == "duplicate_span_id":
        child["span_id"] = "one"
    elif problem == "cycle":
        root["parent_span_id"] = "two"
    elif problem == "unreadable_output":
        child["attributes"]["gen_ai.output.messages"] = [[{"content": "private"}]]
    result = trace_adapter.explain_preview_trace_adaptation(
        [root, child], has_missing_parents=problem == "missing_parents"
    )
    if problem == "unreadable_output":
        assert result == {"schema_version": 1, "status": "unavailable", "reason": "adaptation_failed"}
        return
    assert result["output"] == {"state": "unavailable", "source": None, "reason": problem, "observed_count": None}
    assert all(item["output"]["selection"] == problem for item in result["spans"])
    assert "private" not in json.dumps(result)


def test_preview_explanation_suppresses_adaptation_errors() -> None:
    span = _span("chat", {"gen_ai.output.messages": [[{"content": "private"}]]})
    assert trace_adapter.explain_preview_trace_adaptation([span], has_missing_parents=False) == {
        "schema_version": 1,
        "status": "unavailable",
        "reason": "adaptation_failed",
    }


@pytest.mark.parametrize("root_output", [None, ""])
def test_preview_explanation_only_observed_agent_output_shadows_child(root_output: str | None) -> None:
    root = {**_output_span("otel", "agent", root_output), "span_id": "root"}
    child = {**_output_span("otel", "generation", "child"), "span_id": "child", "parent_span_id": "root"}
    result = trace_adapter.explain_preview_trace_adaptation([root, child], has_missing_parents=False)
    assert result["output"]["source"]["ordinal"] == 2
    assert [item["output"]["selection"] for item in result["spans"]] == ["ineligible", "selected"]


def test_preview_explanation_uses_shared_float_timestamp_order() -> None:
    early = {
        **_output_span("otel", "generation", "early"),
        "start_timestamp": 1720000000.0,
        "start_time_unix_nano": 1720000000000000000,
    }
    late = {
        **_output_span("otel", "generation", "late"),
        "start_timestamp": 1720000000.0,
        "start_time_unix_nano": 1720000000000000100,
    }
    result = trace_adapter.explain_preview_trace_adaptation([late, early], has_missing_parents=False)
    assert [item["ordinal"] for item in result["spans"]] == [1, 2]
    assert result["output"]["source"]["ordinal"] == 2
    assert trace_adapter._preview_output([late, early]) == "early"


def test_preview_explanation_reports_actual_projected_counts_without_values() -> None:
    span = _span(
        "chat",
        {
            "gen_ai.input.messages": [_message("user", "private-input")],
            "gen_ai.output.messages": [
                {
                    "role": "assistant",
                    "parts": [
                        {"type": "tool_call", "name": "private-tool", "arguments": {"credential": "private-argument"}},
                    ],
                }
            ],
        },
    )
    tool = _span("execute_tool", {"gen_ai.tool.name": "private-tool"})
    result = trace_adapter.explain_preview_trace_adaptation([span, tool], has_missing_parents=False)
    case, _, _ = trace_adapter._spans_to_preview_eval_case([span, tool])
    assert result["evidence"]["messages"] == {"present": True, "count": len(case.messages)}
    assert result["evidence"]["tool_calls"] == {"present": True, "count": len(case.tool_calls)}
    assert result["output"]["state"] == "missing"
    assert "private-" not in json.dumps(result)


def test_preview_explanation_empty_trace() -> None:
    result = trace_adapter.explain_preview_trace_adaptation([], has_missing_parents=False)
    assert result["spans"] == []
    assert result["input"]["state"] == result["output"]["state"] == "missing"
    assert result["evidence"]["messages"] == {"present": False, "count": 0}


def test_preview_explanation_rejects_unknown_parent_status() -> None:
    assert trace_adapter.explain_preview_trace_adaptation([], has_missing_parents=None) == {
        "schema_version": 1,
        "status": "unavailable",
        "reason": "invalid_missing_parent_status",
    }
