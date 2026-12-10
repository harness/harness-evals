"""Synthetic OTLP batches for the independent local trace reader."""

from __future__ import annotations

import itertools
import json
import os
import socket
import traceback
from pathlib import Path
from typing import Any

import pytest

from harness_evals.adapters.trace import (
    _preview_output,
    _spans_to_preview_eval_case,
    spans_to_eval_case,
    spans_to_eval_case_with_evidence_presence,
)
from harness_evals.importers.trace_file import (
    CONFLICTING_SPAN,
    INVALID_TIME_ORDER,
    MISSING_PARENT,
    TRUNCATED_RECORD,
    LocalTrace,
    TraceCompleteness,
    TraceFileCapture,
    TraceFileError,
    TraceSelectionError,
    decode_trace_envelope,
    decode_trace_jsonl,
    read_trace_file,
    select_trace,
)
from harness_evals.metrics.structural.schema_validation import SchemaValidationMetric

pytestmark = pytest.mark.unit

TRACE_A = "aa" + "0" * 29 + "1"
TRACE_B = "aa" + "0" * 29 + "2"
TRACE_C = "bb" + "0" * 29 + "3"
ROOT = "0000000000000001"
CHILD = "0000000000000002"
OTHER = "0000000000000003"


def kv(key: str, value: dict[str, Any]) -> dict[str, Any]:
    return {"key": key, "value": value}


def span(trace_id: str = TRACE_A, span_id: str = ROOT, **fields: Any) -> dict[str, Any]:
    return {"traceId": trace_id, "spanId": span_id, **fields}


def batch(*spans: dict[str, Any], resource: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": resource or []},
                "scopeSpans": [{"scope": {"name": "example-library"}, "spans": list(spans)}],
            }
        ]
    }


def jsonl(*records: dict[str, Any]) -> bytes:
    return b"".join(json.dumps(record, separators=(",", ":")).encode() + b"\n" for record in records)


def test_flatten_batches_and_adapt_typed_values(tmp_path: Path) -> None:
    root = span(
        TRACE_A.upper(),
        ROOT,
        parentSpanId="0" * 16,
        name="root",
        startTimeUnixNano="0",
        endTimeUnixNano="1000000000",
        status={"code": 2, "message": "private status"},
        events=[
            {
                "name": "message",
                "timeUnixNano": "0",
                "attributes": [kv("payload", {"stringValue": "private event"})],
            }
        ],
        attributes=[
            kv("gen_ai.operation.name", {"stringValue": "invoke_agent"}),
            kv("gen_ai.input.messages", {"stringValue": '[{"role":"user","content":"question"}]'}),
            kv("count", {"intValue": "-2"}),
            kv("flag", {"boolValue": False}),
            kv("ratio", {"doubleValue": 1.5}),
            kv("blob", {"bytesValue": "AQI="}),
            kv(
                "nested",
                {
                    "arrayValue": {
                        "values": [
                            {"stringValue": "x"},
                            {
                                "kvlistValue": {
                                    "values": [kv("empty", {"arrayValue": {}}), kv("bytes", {"bytesValue": "AP8="})]
                                }
                            },
                        ]
                    }
                },
            ),
        ],
    )
    child = span(
        span_id=CHILD,
        parentSpanId=ROOT.upper(),
        name="chat",
        startTimeUnixNano="100000000",
        endTimeUnixNano="600000000",
        attributes=[
            kv("gen_ai.operation.name", {"stringValue": "chat"}),
            kv("gen_ai.output.messages", {"stringValue": '[{"role":"assistant","content":"answer"}]'}),
            kv("gen_ai.usage.input_tokens", {"intValue": "0"}),
        ],
    )
    file_path = tmp_path / "capture.jsonl"
    file_path.write_bytes(
        jsonl(
            batch(
                root, span(TRACE_B, OTHER, endTimeUnixNano="5"), resource=[kv("service.name", {"stringValue": "svc"})]
            ),
            batch(child),
        )
    )
    capture = read_trace_file(file_path)
    assert list(capture.traces) == [TRACE_A, TRACE_B]
    trace = select_trace(capture, TRACE_A.upper())
    assert trace.is_complete is None
    assert not trace.has_missing_parents
    first, second = trace.spans
    assert first["parent_span_id"] is None
    assert second["parent_span_id"] == ROOT
    assert first["start_timestamp"] == 0
    assert first["end_timestamp"] == 1
    assert first["duration_ms"] == 1000
    assert first["service_name"] == "svc"
    assert first["scope_name"] == "example-library"
    assert first["status_code"] == 2
    assert first["status_message"] == "private status"
    assert first["events"] == [{"name": "message", "time_unix_nano": 0, "attributes": {"payload": "private event"}}]
    assert first["resource_attributes"] == {"service.name": "svc"}
    assert first["attributes"]["count"] == -2
    assert first["attributes"]["flag"] is False
    assert first["attributes"]["ratio"] == 1.5
    assert first["attributes"]["blob"] == b"\x01\x02"
    assert first["attributes"]["nested"] == ["x", {"empty": [], "bytes": b"\x00\xff"}]
    case, warnings = spans_to_eval_case(trace.spans)
    assert not warnings
    assert (case.input, case.output, case.input_tokens, case.latency_ms) == ("question", "answer", 0, 1000)
    assert case.metadata["service_name"] == "svc"


@pytest.mark.parametrize("reverse", [False, True])
def test_reader_to_preview_uses_shared_float_order(tmp_path: Path, reverse: bool) -> None:
    start = 1_720_000_000_000_000_000

    def turn(span_id: str, nanos: int, text: str) -> dict[str, Any]:
        return span(
            span_id=span_id,
            parentSpanId=ROOT,
            startTimeUnixNano=str(nanos),
            attributes=[
                kv("gen_ai.operation.name", {"stringValue": "chat"}),
                kv("gen_ai.output.messages", {"stringValue": json.dumps([{"role": "assistant", "content": text}])}),
            ],
        )

    # The later answer has the lower ID and identical float seconds.
    earlier = turn(OTHER, start, "earlier")
    later = turn(CHILD, start + 100, "later")
    target = tmp_path / "capture.jsonl"
    turns = [earlier, later]
    target.write_bytes(jsonl(batch(span(startTimeUnixNano=str(start - 1)), *(reversed(turns) if reverse else turns))))
    trace = select_trace(read_trace_file(target))
    rows = {row["span_id"]: row for row in trace.spans}
    assert rows[OTHER]["start_timestamp"] == rows[CHILD]["start_timestamp"]
    assert rows[OTHER]["start_time_unix_nano"] == start
    assert rows[CHILD]["start_time_unix_nano"] == start + 100
    legacy, legacy_warnings, legacy_presence = spans_to_eval_case_with_evidence_presence(trace.spans)
    assert (legacy, legacy_warnings) == spans_to_eval_case(trace.spans)
    assert legacy.output == ("earlier" if reverse else "later")
    assert [message.content for message in legacy.messages] == (
        ["later", "earlier"] if reverse else ["earlier", "later"]
    )
    assert not legacy_warnings and legacy_presence.output is True

    case, warnings, presence = _spans_to_preview_eval_case(trace.spans)
    assert not warnings
    assert case.output == _preview_output(trace.spans) == legacy.output
    assert [message.content for message in case.messages] == [message.content for message in legacy.messages]
    assert presence.output is True
    selected, warnings, selected_presence = _spans_to_preview_eval_case(
        trace.spans, metrics=[SchemaValidationMetric(schema={})]
    )
    assert not warnings
    assert selected.output == legacy.output and selected.messages is None
    assert selected_presence.output is True


def test_reader_equal_and_missing_timestamps_preserve_input_order() -> None:
    def turn(span_id: str, text: str, **fields: Any) -> dict[str, Any]:
        return span(
            span_id=span_id,
            parentSpanId=ROOT,
            attributes=[
                kv("gen_ai.operation.name", {"stringValue": "chat"}),
                kv("gen_ai.output.messages", {"stringValue": json.dumps([{"role": "assistant", "content": text}])}),
            ],
            **fields,
        )

    turns = [turn(OTHER, "higher", startTimeUnixNano="0"), turn(CHILD, "lower", startTimeUnixNano="0")]
    for order in (turns, list(reversed(turns))):
        trace = select_trace(decode_trace_jsonl(jsonl(batch(span(), *order))))
        case, _ = spans_to_eval_case(trace.spans)
        expected = ["higher", "lower"] if order[0]["spanId"] == OTHER else ["lower", "higher"]
        assert [message.content for message in case.messages] == expected
        assert case.output == expected[-1]

    # Missing times retain input order rather than acquiring an invented time.
    trace = select_trace(decode_trace_jsonl(jsonl(batch(span(), turn(OTHER, "higher"), turn(CHILD, "lower")))))
    case, _ = spans_to_eval_case(trace.spans)
    assert [message.content for message in case.messages] == ["higher", "lower"]
    assert case.output == "lower"


def test_missing_and_zero_times_and_parents_remain_distinct() -> None:
    capture = decode_trace_jsonl(
        jsonl(
            batch(
                span(startTimeUnixNano="0", endTimeUnixNano="0"),
                span(span_id=CHILD, parentSpanId=OTHER, startTimeUnixNano="1"),
                span(TRACE_B, OTHER, startTimeUnixNano="5", endTimeUnixNano="3"),
            )
        )
    )
    trace = capture.traces[TRACE_A]
    zero, unknown = trace.spans
    assert zero["duration_ms"] == 0
    assert unknown["duration_ms"] is None
    assert unknown["end_timestamp"] is None
    assert trace.max_end_unix_nano == 0
    assert trace.has_missing_parents and MISSING_PARENT in trace.warnings
    assert all(item.is_complete is None for item in capture.traces.values())
    invalid = capture.traces[TRACE_B]
    assert invalid.spans[0]["duration_ms"] is None
    assert INVALID_TIME_ORDER in invalid.warnings
    assert set(capture.warnings) == {MISSING_PARENT, INVALID_TIME_ORDER}


def test_duplicate_retries_and_conflicts_are_order_independent() -> None:
    first = span(name="private one", endTimeUnixNano="11", events=[{"name": "private event"}])
    same = span(TRACE_A.upper(), name="private one", endTimeUnixNano="11", events=[{"name": "private event"}])
    changed = span(name="private two", endTimeUnixNano="20", events=[{"name": "other private event"}])
    repeated = decode_trace_jsonl(jsonl(batch(first), batch(same)))
    assert len(repeated.traces[TRACE_A].spans) == 1
    assert repeated.warnings == ()
    results = [
        decode_trace_jsonl(jsonl(*(batch(item) for item in order)))
        for order in itertools.permutations([first, same, changed])
    ]
    for capture in results:
        assert capture.traces[TRACE_A].spans == results[0].traces[TRACE_A].spans
        assert capture.traces[TRACE_A].max_end_unix_nano == capture.traces[TRACE_A].spans[0]["end_time_unix_nano"]
        assert capture.warnings == (CONFLICTING_SPAN,)
        assert "private" not in repr(capture) + repr(capture.warnings)
    # Conflicting event observations must also be reported.
    unprojected = {**first, "events": [{"name": "changed event"}]}
    assert decode_trace_jsonl(jsonl(batch(first), batch(unprojected))).warnings == (CONFLICTING_SPAN,)


@pytest.mark.parametrize(
    ("retained_times", "discarded_times", "discarded_name", "expected_end", "invalid"),
    [
        ((0, 10), (0, 100), "discarded1", 10, False),
        ((0, 10), (200, 100), "discarded1", 10, False),
        ((0, 10), (200, 5), "discarded0", 10, False),
        ((200, 5), (0, 10), "discarded1", 8, True),
    ],
)
def test_deduplicated_rows_determine_time_summary_and_selection(
    retained_times: tuple[int, int],
    discarded_times: tuple[int, int],
    discarded_name: str,
    expected_end: int,
    invalid: bool,
) -> None:
    def timed(name: str, times: tuple[int, int]) -> dict[str, Any]:
        return span(name=name, startTimeUnixNano=str(times[0]), endTimeUnixNano=str(times[1]))

    records = [
        batch(timed("retained", retained_times)),
        batch(timed(discarded_name, discarded_times)),
        batch(span(span_id=CHILD, endTimeUnixNano="8")),
        batch(span(TRACE_B, endTimeUnixNano="50")),
    ]
    for order in itertools.permutations(records):
        capture = decode_trace_jsonl(jsonl(*order))
        trace = capture.traces[TRACE_A]
        assert next(row for row in trace.spans if row["span_id"] == ROOT)["span_name"] == "retained"
        assert trace.max_end_unix_nano == expected_end
        assert CONFLICTING_SPAN in trace.warnings
        assert (INVALID_TIME_ORDER in trace.warnings) is invalid
        assert (INVALID_TIME_ORDER in capture.warnings) is invalid
        assert select_trace(capture).trace_id == TRACE_B


def test_selection_uses_end_then_id_and_never_guesses() -> None:
    capture = decode_trace_jsonl(
        jsonl(
            batch(
                span(TRACE_A, ROOT, startTimeUnixNano="9999", endTimeUnixNano="4"),
                span(TRACE_B, ROOT, endTimeUnixNano="9"),
                span(TRACE_C, ROOT, endTimeUnixNano="9"),
            )
        )
    )
    assert select_trace(capture).trace_id == TRACE_C
    assert select_trace(capture, TRACE_A.upper()).trace_id == TRACE_A
    assert select_trace(capture, "BB").trace_id == TRACE_C
    with pytest.raises(TraceSelectionError, match="ambiguous"):
        select_trace(capture, "aa")
    with pytest.raises(TraceSelectionError, match="No trace"):
        select_trace(capture, "cc")
    for invalid in ("", "0x123", "f" * 33, "private selector"):
        with pytest.raises(TraceSelectionError, match="Invalid trace selector"):
            select_trace(capture, invalid)
    no_ends = decode_trace_jsonl(jsonl(batch(span(TRACE_A), span(TRACE_B))))
    assert select_trace(no_ends).trace_id == TRACE_B
    zero_end = decode_trace_jsonl(jsonl(batch(span(TRACE_A, endTimeUnixNano="0"), span(TRACE_B))))
    assert select_trace(zero_end).trace_id == TRACE_A
    with pytest.raises(TraceSelectionError, match="No traces"):
        select_trace(decode_trace_jsonl(b""))
    # Explicitly test precedence even for a caller-created capture with short IDs.
    short = LocalTrace("aa", [])
    longer = LocalTrace("aaa", [])
    assert select_trace(TraceFileCapture({"aa": short, "aaa": longer}), "aa") is short


@pytest.mark.parametrize(
    "payload",
    [
        b'{"resourceSpans": [}',
        b'{"resourceSpans": truX',
        b'{"resourceSpans": [1,]}',
        b'{"resourceSpans": "\\x"}',
        b'{"resourceSpans": "\\uZZZ',
        b'{"resourceSpans": NaN}',
        b'{"resourceSpans": [], "resourceSpans": []}',
        b'{"unexpected": "secret"}',
        b"[]",
        b"\xff",
    ],
)
def test_malformed_records_fail_even_at_eof(payload: bytes) -> None:
    for suffix in (b"", b"\n"):
        with pytest.raises(TraceFileError):
            decode_trace_jsonl(jsonl(batch(span())) + payload + suffix)
    with pytest.raises(TraceFileError):
        decode_trace_jsonl(payload + b"\n" + jsonl(batch(span())))


@pytest.mark.parametrize("data", [b"", b" ", b"\t\r\n  \n\t", b"\n\n"])
def test_blank_only_jsonl_is_empty(data: bytes) -> None:
    capture = decode_trace_jsonl(data)
    assert capture.traces == {}
    assert capture.warnings == ()


def test_blank_lines_between_and_after_records_are_ignored() -> None:
    first = jsonl(batch(span(TRACE_A)))
    second = jsonl(batch(span(TRACE_B)))
    for trailing in (b"\n \t\r\n", b"\n \t"):
        capture = decode_trace_jsonl(b" \n" + first + b"\t \n\n" + second + trailing)
        assert list(capture.traces) == [TRACE_A, TRACE_B]
        assert capture.warnings == ()
    assert decode_trace_jsonl(first + b" \n" + second.rstrip(b"\n")).traces.keys() == {TRACE_A, TRACE_B}
    partial = decode_trace_jsonl(first + b" \n" + b'{"resourceSpans":')
    assert partial.warnings == (TRUNCATED_RECORD,)
    with pytest.raises(TraceFileError, match="Invalid JSONL record"):
        decode_trace_jsonl(first + b" \n" + b'{"resourceSpans": ]}\n' + b"\t\n" + second)
    assert decode_trace_jsonl(first + b" \n").traces
    assert decode_trace_jsonl(b" " * 3).traces == {}


@pytest.mark.parametrize("trailing", [b"\n", b"\n\n", b"\n \t", b"\n \n\t"])
def test_truncated_record_followed_by_blank_lines_is_invalid(trailing: bytes) -> None:
    with pytest.raises(TraceFileError, match="Invalid JSONL record"):
        decode_trace_jsonl(jsonl(batch(span())) + b'{"resourceSpans":' + trailing)


def test_incomplete_tail_is_warning_only_and_interior_truncation_fails() -> None:
    full = json.dumps(batch(span(name='non-ascii \u00e9 with "quotes" and \\ slash'))).encode("utf-8")
    first = jsonl(batch(span(TRACE_B)))
    for length in range(1, len(full)):
        capture = decode_trace_jsonl(first + full[:length])
        assert list(capture.traces) == [TRACE_B]
        assert capture.warnings == (TRUNCATED_RECORD,)
    assert list(decode_trace_jsonl(first + full).traces) == [TRACE_A, TRACE_B]
    with pytest.raises(TraceFileError):
        decode_trace_jsonl(first + full[:-1] + b"\n" + first)
    with pytest.raises(TraceFileError):
        decode_trace_jsonl(first + full[:-1] + b"\n")
    # A cut UTF-8 code point inside a JSON string is also a partial record.
    assert decode_trace_jsonl(first + b'{"name":"\xc3').warnings == (TRUNCATED_RECORD,)
    with pytest.raises(TraceFileError):
        decode_trace_jsonl(first + b'{"name":"\xff')
    with pytest.raises(TraceFileError, match="Invalid JSONL record") as error:
        decode_trace_jsonl(first + b'{"x":{"a":1,"a":2},"name":"\xc3')
    assert "UnicodeDecodeError" not in "".join(traceback.format_exception(error.value))
    with pytest.raises(TraceFileError, match="Invalid JSONL record"):
        decode_trace_jsonl(first + b'{"number":' + b"9" * 5000 + b',"name":"\xc3')


def test_each_prefix_of_nested_typed_json_is_recoverable() -> None:
    record = batch(
        span(
            attributes=[
                kv("boolean", {"boolValue": True}),
                kv("float", {"doubleValue": 1e99}),
                kv("unicode", {"stringValue": "\u20ac"}),
                kv("nested", {"arrayValue": {"values": [{"intValue": "-1"}, {}]}}),
            ]
        )
    )
    raw = json.dumps(record, ensure_ascii=False).encode("utf-8")
    for length in range(1, len(raw)):
        assert decode_trace_jsonl(raw[:length]).warnings == (TRUNCATED_RECORD,)
    assert decode_trace_jsonl(raw).traces


def test_jsonl_and_file_accept_large_captures(tmp_path: Path) -> None:
    record = jsonl(batch(span()))
    data = b" " * (16 * 1024 * 1024 + 1) + record + b"\n" * 100_001
    target = tmp_path / "input.jsonl"
    target.write_bytes(data)
    assert select_trace(decode_trace_jsonl(data)).trace_id == TRACE_A
    assert select_trace(read_trace_file(target)).trace_id == TRACE_A
    assert decode_trace_jsonl(record + b'{"resourceSpans":').warnings == (TRUNCATED_RECORD,)
    assert decode_trace_jsonl(record + record).traces


def test_large_trace_read_across_chunk_boundary(tmp_path: Path) -> None:
    data = b" " * (64 * 1024) + jsonl(batch(span()))
    target = tmp_path / "trace.jsonl"
    target.write_bytes(data)
    assert select_trace(decode_trace_jsonl(data)).trace_id == TRACE_A
    assert select_trace(read_trace_file(target)).trace_id == TRACE_A


@pytest.mark.parametrize("where", ["span", "resource", "scope"])
def test_attribute_depth_limit_applies_to_all_otlp_attribute_sites(where: str) -> None:
    value = {"arrayValue": {"values": [{"kvlistValue": {"values": [kv("k", {"intValue": "0"})]}}]}}
    record = batch(span())
    group = record["resourceSpans"][0]
    scope = group["scopeSpans"][0]
    targets = {"span": scope["spans"][0], "resource": group["resource"], "scope": scope["scope"]}
    targets[where]["attributes"] = [kv("deep", value)]
    assert decode_trace_jsonl(jsonl(record)).traces


@pytest.mark.parametrize(
    "fields",
    [
        {"traceId": "0" * 32},
        {"traceId": "not-a-trace-id"},
        {"spanId": "0" * 16},
        {"parentSpanId": "z" * 16},
        {"startTimeUnixNano": True},
        {"endTimeUnixNano": "18446744073709551616"},
        {"attributes": [kv("k", {"intValue": "1.5"})]},
        {"attributes": [kv("k", {"doubleValue": "NaN"})]},
        {"attributes": [kv("k", {"bytesValue": "not base64!"})]},
        {"attributes": [kv("k", {"boolValue": 1})]},
        {"attributes": [kv("k", {"stringValue": "a"}), kv("k", {"stringValue": "b"})]},
    ],
)
def test_invalid_telemetry_is_rejected(fields: dict[str, Any]) -> None:
    with pytest.raises(TraceFileError):
        decode_trace_jsonl(jsonl(batch({**span(), **fields})))


def test_diagnostics_and_tracebacks_do_not_disclose_payload_or_path(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    private = "sensitive-telemetry-marker"
    target = tmp_path / private
    target.write_bytes(jsonl(batch(span(name=private))) + ('{"' + private + '": ]}').encode())
    with pytest.raises(TraceFileError) as error:
        read_trace_file(target)
    assert private not in "".join(traceback.format_exception(error.value))
    with pytest.raises(TraceFileError) as error:
        read_trace_file(tmp_path / (private + "-missing"))
    assert private not in "".join(traceback.format_exception(error.value))
    with pytest.raises(TraceFileError, match="Unable to read") as error:
        read_trace_file(private + "\0")
    assert private not in "".join(traceback.format_exception(error.value))
    capture = decode_trace_jsonl(jsonl(batch(span(name=private)), batch(span(name=private + "x"))))
    with pytest.raises(TraceSelectionError) as error:
        select_trace(capture, private)
    assert private not in str(error.value)
    assert private not in repr(capture) + repr(capture.traces[TRACE_A]) + repr(capture.warnings) + caplog.text
    assert TRACE_A not in repr(capture.traces[TRACE_A])


def test_explicit_file_only_and_pure_decoding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "trace.jsonl"
    data = jsonl(batch(span()))
    target.write_bytes(data)
    assert read_trace_file(target).traces
    with pytest.raises(TraceFileError, match="regular file"):
        read_trace_file(tmp_path)
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "fifo"
        os.mkfifo(fifo)
        with pytest.raises(TraceFileError, match="regular file"):
            read_trace_file(fifo)

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("unexpected I/O")

    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(os, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    assert select_trace(decode_trace_jsonl(data)).trace_id == TRACE_A


def envelope_row(span_id: str = ROOT, **fields: Any) -> dict[str, Any]:
    return {
        "trace_id": TRACE_A,
        "span_id": span_id,
        "parent_span_id": None,
        "span_name": "root",
        "start_time_unix_nano": 0,
        "end_time_unix_nano": 1_000_000,
        "attributes": {},
        "resource_attributes": {"service.name": "service"},
        **fields,
    }


def envelope(**fields: Any) -> dict[str, Any]:
    return {
        "format": "harness-evals-trace",
        "version": 1,
        "source": "local-sdk",
        "trace_id": TRACE_A,
        "completeness": "full",
        "reasons": [],
        "spans": [envelope_row()],
        **fields,
    }


def envelope_bytes(value: dict[str, Any]) -> bytes:
    return json.dumps(value, indent=2).encode()


@pytest.mark.parametrize(
    ("state", "reasons", "expected"),
    [("full", [], True), ("partial", ["truncated"], False), ("unknown", [], None)],
)
def test_envelope_completeness_and_adapter_rows(
    tmp_path: Path, state: str, reasons: list[str], expected: bool | None
) -> None:
    row = envelope_row(
        trace_id=TRACE_A.upper(),
        attributes={"gen_ai.input.messages": [{"role": "user", "content": "question"}], "nested": [0, False, None]},
        scope_name="library",
        events=[{"name": "event", "time_unix_nano": 0, "attributes": {"key": [1, 2]}}],
    )
    data = envelope_bytes(envelope(completeness=state, reasons=reasons, spans=[row]))
    target = tmp_path / "trace.json"
    target.write_bytes(data)
    capture = read_trace_file(target)
    assert capture == decode_trace_envelope(data)
    trace = select_trace(capture, TRACE_A.upper())
    assert select_trace(capture, "AA") is trace
    assert select_trace(capture) is trace
    assert trace.is_complete is expected
    assert trace.completeness == TraceCompleteness(state)
    assert trace.completeness_reasons == tuple(reasons)
    assert trace.source == "local-sdk"
    assert trace.max_end_unix_nano == 1_000_000
    assert trace.spans[0]["duration_ms"] == 1
    assert trace.spans[0]["service_name"] == "service"
    case, _ = spans_to_eval_case(trace.spans)
    assert case.input == "question"
    assert case.metadata["service_name"] == "service"
    assert select_trace(decode_trace_jsonl(jsonl(batch(span())))).completeness is TraceCompleteness.UNKNOWN
    with pytest.raises(TraceSelectionError, match="No trace"):
        select_trace(capture, "bb")


@pytest.mark.parametrize("format_index", [0, 3, 6])
def test_envelope_unordered_fields_and_escaped_marker(tmp_path: Path, format_index: int) -> None:
    fields = list(envelope().items())
    marker = fields.pop(0)
    fields.insert(format_index, marker)
    data = envelope_bytes(dict(fields)).replace(b'"format"', b'"for\\u006dat"')
    target = tmp_path / "trace.json"
    target.write_bytes(data)
    assert select_trace(read_trace_file(target)).completeness is TraceCompleteness.FULL
    assert read_trace_file(target) == decode_trace_envelope(data)


@pytest.mark.parametrize("times", [(10, 10), (None, None), (1_720_000_000_000_000_100, 1_720_000_000_000_000_000)])
@pytest.mark.parametrize("reverse", [False, True])
def test_envelope_and_jsonl_preserve_span_order_and_preview_times(
    times: tuple[int | None, int | None], reverse: bool
) -> None:
    ids = [OTHER, CHILD]
    texts = ["higher", "lower"]
    attrs = [
        {"gen_ai.operation.name": "chat", "gen_ai.output.messages": [{"role": "assistant", "content": text}]}
        for text in texts
    ]
    envelope_rows = [
        envelope_row(span_id, parent_span_id=ROOT, start_time_unix_nano=time, end_time_unix_nano=None, attributes=attr)
        for span_id, time, attr in zip(ids, times, attrs, strict=True)
    ]
    otlp_rows = [
        span(
            span_id=span_id,
            parentSpanId=ROOT,
            startTimeUnixNano=None if time is None else str(time),
            attributes=[
                kv(key, {"stringValue": json.dumps(value) if isinstance(value, list) else value})
                for key, value in attr.items()
            ],
        )
        for span_id, time, attr in zip(ids, times, attrs, strict=True)
    ]
    if reverse:
        envelope_rows.reverse()
        otlp_rows.reverse()
    jsonl_trace = select_trace(decode_trace_jsonl(jsonl(batch(span(), *otlp_rows))))
    envelope_trace = select_trace(
        decode_trace_envelope(envelope_bytes(envelope(spans=[envelope_row(), *envelope_rows])))
    )
    expected_ids = [ROOT, *(reversed(ids) if reverse else ids)]
    assert [row["span_id"] for row in jsonl_trace.spans] == expected_ids
    assert [row["span_id"] for row in envelope_trace.spans] == expected_ids
    jsonl_case, _, _ = _spans_to_preview_eval_case(jsonl_trace.spans)
    envelope_case, _, _ = _spans_to_preview_eval_case(envelope_trace.spans)
    expected = list(reversed(texts)) if reverse else texts
    assert [message.content for message in jsonl_case.messages] == expected
    assert [message.content for message in envelope_case.messages] == expected
    assert jsonl_case.output == envelope_case.output == expected[-1]
    assert _preview_output(jsonl_trace.spans) == _preview_output(envelope_trace.spans) == expected[-1]


def test_envelope_missing_parent_and_assertion_consistency() -> None:
    row = envelope_row(parent_span_id=OTHER)
    with pytest.raises(TraceFileError, match="completeness"):
        decode_trace_envelope(envelope_bytes(envelope(spans=[row])))
    for state, reasons in (("partial", ["missing_spans"]), ("unknown", [])):
        trace = select_trace(
            decode_trace_envelope(envelope_bytes(envelope(completeness=state, reasons=reasons, spans=[row])))
        )
        assert trace.has_missing_parents and trace.warnings == (MISSING_PARENT,)
        assert trace.completeness == TraceCompleteness(state)


@pytest.mark.parametrize(
    "change",
    [
        {"version": 2},
        {"version": True},
        {"format": "unknown"},
        {"source": ""},
        {"trace_id": "0" * 32},
        {"completeness": "complete"},
        {"completeness": None},
        {"completeness": "partial", "reasons": []},
        {"reasons": ["truncated"]},
        {"completeness": "unknown", "reasons": ["missing_spans"]},
        {"completeness": "partial", "reasons": ["private reason"]},
        {"completeness": "partial", "reasons": ["truncated", "truncated"]},
        {"completeness": "partial", "reasons": [{}]},
        {"spans": []},
        {"spans": {}},
        {"extra": "secret"},
    ],
)
def test_envelope_invalid_metadata_rejected(change: dict[str, Any]) -> None:
    with pytest.raises(TraceFileError):
        decode_trace_envelope(envelope_bytes(envelope(**change)))


@pytest.mark.parametrize(
    "change",
    [
        {"trace_id": TRACE_B},
        {"span_id": "0" * 16},
        {"parent_span_id": ROOT},
        {"parent_span_id": ""},
        {"start_time_unix_nano": True},
        {"end_time_unix_nano": "1"},
        {"start_time_unix_nano": -1},
        {"end_time_unix_nano": 1 << 64},
        {"start_time_unix_nano": 2, "end_time_unix_nano": 1},
        {"span_name": None},
        {"attributes": []},
        {"attributes": {"a": float("inf")}},
        {"resource_attributes": None},
        {"resource_attributes": {"service.name": 5}},
        {"scope_name": 2},
        {"status_code": True},
        {"status_code": 3},
        {"events": [{}]},
        {"events": [{"name": "event", "time_unix_nano": -1, "attributes": {}}]},
        {"extra": "secret"},
    ],
)
def test_envelope_invalid_rows_rejected(change: dict[str, Any]) -> None:
    with pytest.raises(TraceFileError):
        decode_trace_envelope(envelope_bytes(envelope(spans=[envelope_row(**change)])))


def test_envelope_duplicates_cycles_and_strict_json() -> None:
    duplicate = envelope(spans=[envelope_row(), envelope_row(span_id=ROOT.upper())])
    with pytest.raises(TraceFileError, match="Duplicate"):
        decode_trace_envelope(envelope_bytes(duplicate))
    cycle = envelope(spans=[envelope_row(parent_span_id=CHILD), envelope_row(CHILD, parent_span_id=ROOT)])
    with pytest.raises(TraceFileError, match="ancestry"):
        decode_trace_envelope(envelope_bytes(cycle))
    for data in (
        b'{"format":"harness-evals-trace","format":"secret"}',
        envelope_bytes(envelope(spans=[envelope_row()])).replace(
            b'"attributes": {}', b'"attributes": {"x": 1, "x": 2}'
        ),
        envelope_bytes(envelope())[:-1],
        envelope_bytes(envelope(spans=[envelope_row(attributes={"value": 1})])).replace(
            b'"value": 1', b'"value": 1e400'
        ),
        b'{"format":"harness-evals-trace", "version": NaN}',
        b'{"format":"harness-evals-trace", "source": "\xff"}',
    ):
        with pytest.raises(TraceFileError):
            decode_trace_envelope(data)


def test_envelope_limits_and_detection(tmp_path: Path) -> None:
    data = envelope_bytes(
        envelope(source="x" * 129, spans=[envelope_row(attributes={"nested": [{"key": 1}]}), envelope_row(CHILD)])
    )
    target = tmp_path / "trace.json"
    target.write_bytes(data)
    assert read_trace_file(target).traces
    assert decode_trace_envelope(data).traces
    for site in ("resource_attributes", "attributes"):
        row = envelope_row(**{site: {"nested": [{"key": 1}]}})
        assert decode_trace_envelope(envelope_bytes(envelope(spans=[row]))).traces
    row = envelope_row(events=[{"name": "e", "time_unix_nano": None, "attributes": {"a": [[1]]}}])
    assert decode_trace_envelope(envelope_bytes(envelope(spans=[row]))).traces
    for payload in (envelope_bytes(envelope(version=2)), envelope_bytes(envelope())[:-1]):
        target.write_bytes(payload)
        with pytest.raises(TraceFileError):
            read_trace_file(target)


def test_envelope_detection_and_explicit_jsonl_disambiguation(tmp_path: Path) -> None:
    target = tmp_path / "trace.jsonl"
    record = {"format": "harness-evals-trace", **batch(span())}
    target.write_bytes(jsonl(record))
    with pytest.raises(TraceFileError):
        read_trace_file(target)
    trace = select_trace(read_trace_file(target, file_format="jsonl"))
    assert trace.trace_id == TRACE_A
    assert trace.completeness is TraceCompleteness.UNKNOWN
    # Even with a marker, multiple JSONL values must fall back to JSONL.
    target.write_bytes(jsonl(record, batch(span(TRACE_B))))
    assert set(read_trace_file(target).traces) == {TRACE_A, TRACE_B}
    with pytest.raises(TraceFileError):
        read_trace_file(target, file_format="envelope")
    target.write_bytes(jsonl(record) + b'{"resourceSpans":')
    capture = read_trace_file(target)
    assert set(capture.traces) == {TRACE_A}
    assert capture.warnings == (TRUNCATED_RECORD,)
    # The pre-release array format is not an envelope.
    target.write_bytes(json.dumps([envelope()]).encode())
    with pytest.raises(TraceFileError):
        read_trace_file(target, file_format="envelope")


def test_incomplete_and_malformed_envelope_detection(tmp_path: Path) -> None:
    target = tmp_path / "trace.json"
    for payload in (
        b'{"version": 1, "format": "harness-evals-trace", "spans": [',
        b'{"version": 1, "format": "harness-evals-trace", "spans": ]}',
        b'{"format": "harness-evals-trace", "source": "\xff',
    ):
        target.write_bytes(payload)
        with pytest.raises(TraceFileError):
            read_trace_file(target)
        with pytest.raises(TraceFileError):
            read_trace_file(target, file_format="envelope")
    # Before the discriminator, the incomplete object is indistinguishable
    # from a truncated OTLP record; explicit format removes that ambiguity.
    target.write_bytes(b'{"version": 1, "format": "harness-evals-trac')
    assert read_trace_file(target).warnings == (TRUNCATED_RECORD,)
    with pytest.raises(TraceFileError):
        read_trace_file(target, file_format="envelope")
    # A nested or quoted marker must not be mistaken for a top-level marker.
    target.write_bytes(b'{"resourceSpans": [], "nested": {"format":"harness-evals-trace"}, "x":')
    assert read_trace_file(target).warnings == (TRUNCATED_RECORD,)
    with pytest.raises(TraceFileError, match="format selector"):
        read_trace_file(target, file_format="invalid")  # type: ignore[arg-type]


def test_envelope_diagnostics_never_expose_payload(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    secret = "private-envelope-secret"
    data = envelope_bytes(envelope(source=secret, spans=[envelope_row(span_name=secret, attributes={secret: secret})]))
    trace = select_trace(decode_trace_envelope(data))
    assert secret not in repr(trace) + repr(TraceFileCapture({TRACE_A: trace}))
    target = tmp_path / secret
    target.write_bytes(data[:-1])
    with pytest.raises(TraceFileError) as error:
        read_trace_file(target)
    assert secret not in "".join(traceback.format_exception(error.value)) + caplog.text
    with pytest.raises(TraceFileError) as error:
        decode_trace_envelope(envelope_bytes(envelope(completeness="partial", reasons=[secret])))
    assert secret not in "".join(traceback.format_exception(error.value))
