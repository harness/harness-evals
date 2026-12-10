"""Reading and selection of local trace artifacts.

JSONL records are OTLP TracesData/export requests in protobuf JSON form. The
alternative is the single-trace versioned envelope described by
:func:`decode_trace_envelope`. This module does not invoke scorers or providers.
Returned rows and the envelope source contain sensitive caller-owned data.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import os
import re
import stat
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal

_UINT64_MAX = (1 << 64) - 1
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_HEX = re.compile(r"[0-9a-f]+\Z")
_INTEGER = re.compile(r"-?(?:0|[1-9][0-9]*)\Z")
_ENVELOPE_REASONS = frozenset({"truncated", "missing_spans", "capture_incomplete"})

TRUNCATED_RECORD = "An incomplete final JSONL record was ignored."
CONFLICTING_SPAN = "Conflicting observations of a span were deduplicated deterministically."
MISSING_PARENT = "A span references a parent not present in the capture."
INVALID_TIME_ORDER = "A span ends before it starts; its duration is unknown."


class TraceFileError(ValueError):
    """A safe, payload-free file, format, or limit error."""


class TraceFileReadError(TraceFileError):
    """A trace artifact could not be read from local storage."""


class TraceSelectionError(LookupError):
    """A safe, payload-free trace selection error."""


class TraceCompleteness(str, Enum):
    """Producer assertion, not a guarantee inferred from observed spans."""

    FULL = "full"
    PARTIAL = "partial"
    UNKNOWN = "unknown"


@dataclass
class LocalTrace:
    """Adapter-ready rows and a producer completeness assertion.

    Callers must gate scoring on ``completeness``; in particular a partial
    capture must never produce a passing monitor result. Unknown is not full.
    ``is_complete`` retains the legacy tri-state interface.
    """

    trace_id: str = field(repr=False)
    spans: list[dict[str, Any]] = field(repr=False)
    max_end_unix_nano: int | None = None
    has_missing_parents: bool = False
    is_complete: bool | None = None
    warnings: tuple[str, ...] = ()
    source: str | None = field(default=None, repr=False)
    completeness_reasons: tuple[str, ...] = ()

    @property
    def completeness(self) -> TraceCompleteness:
        if self.is_complete is True:
            return TraceCompleteness.FULL
        if self.is_complete is False:
            return TraceCompleteness.PARTIAL
        return TraceCompleteness.UNKNOWN


@dataclass
class TraceFileCapture:
    """Decoded traces and static, payload-free capture warnings."""

    traces: dict[str, LocalTrace] = field(repr=False)
    warnings: tuple[str, ...] = ()


def _object(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TraceFileError("Invalid OTLP record structure.")
    return value


def _optional_object(value: Any) -> dict[str, Any]:
    return {} if value is None else _object(value)


def _list(value: Any) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise TraceFileError("Invalid OTLP record structure.")
    return value


def _integer(value: Any, minimum: int, maximum: int) -> int:
    if isinstance(value, str):
        if not _INTEGER.fullmatch(value) or len(value) > 20:
            raise TraceFileError("Invalid OTLP numeric value.")
        value = int(value)
    if type(value) is not int or not minimum <= value <= maximum:
        raise TraceFileError("Invalid OTLP numeric value.")
    return value


def _timestamp(value: Any) -> int | None:
    return None if value is None else _integer(value, 0, _UINT64_MAX)


def _identifier(value: Any, length: int, *, optional: bool = False) -> str | None:
    if optional and (value is None or value == ""):
        return None
    if not isinstance(value, str) or len(value) != length:
        raise TraceFileError("Invalid OTLP identifier.")
    value = value.lower()
    if not _HEX.fullmatch(value):
        raise TraceFileError("Invalid OTLP identifier.")
    if not value.strip("0"):
        if optional:
            return None
        raise TraceFileError("Invalid OTLP identifier.")
    return value


def _attributes(raw: Any) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for item in _list(raw):
        entry = _object(item)
        key = entry.get("key")
        if not isinstance(key, str) or key in result or "value" not in entry:
            raise TraceFileError("Invalid OTLP attributes.")
        result[key] = _any_value(entry["value"])
    return result


def _any_value(raw: Any) -> Any:
    value = _object(raw)
    if not value:
        return None
    if len(value) != 1:
        raise TraceFileError("Invalid OTLP attribute value.")
    kind, item = next(iter(value.items()))
    if kind == "stringValue" and isinstance(item, str):
        return item
    if kind == "boolValue" and type(item) is bool:
        return item
    if kind == "intValue":
        return _integer(item, _INT64_MIN, _INT64_MAX)
    if kind == "doubleValue" and not isinstance(item, bool) and isinstance(item, (int, float, str)):
        try:
            number = float(item)
        except (ValueError, OverflowError):
            raise TraceFileError("Invalid OTLP attribute value.") from None
        if math.isfinite(number):
            return number
    if kind == "bytesValue" and isinstance(item, str):
        try:
            return base64.b64decode(item, validate=True)
        except (ValueError, binascii.Error):
            raise TraceFileError("Invalid OTLP attribute value.") from None
    if kind == "arrayValue":
        return [_any_value(child) for child in _list(_object(item).get("values"))]
    if kind == "kvlistValue":
        return _attributes(_object(item).get("values"))
    raise TraceFileError("Invalid OTLP attribute value.")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise TraceFileError("Duplicate JSON object key.")
        result[key] = value
    return result


def _invalid_constant(_: str) -> None:
    raise TraceFileError("Invalid JSON value.")


def _incomplete_json(text: str, error: json.JSONDecodeError) -> bool:
    """Recognize EOF while parsing, not arbitrary invalid final JSON."""
    tail = text[error.pos :]
    if error.msg == "Unterminated string starting at":
        return True
    if error.msg == "Invalid \\uXXXX escape":
        return tail.startswith("u") and len(tail) <= 5 and all(c in "0123456789abcdefABCDEF" for c in tail[1:])
    if error.msg == "Expecting value":
        return not tail or tail in ("-", "t", "tr", "tru", "f", "fa", "fal", "fals", "n", "nu", "nul")
    if error.pos == len(text):
        return error.msg in (
            "Expecting ':' delimiter",
            "Expecting ',' delimiter",
            "Expecting property name enclosed in double quotes",
        )
    if error.msg == "Expecting ',' delimiter" and error.pos and text[error.pos - 1].isdigit():
        return tail in (".", "e", "E", "e+", "e-", "E+", "E-")
    return False


def _json_record(raw: bytes, *, final_unterminated: bool) -> dict[str, Any] | None:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        # Only a cut multibyte character inside an unfinished string is recoverable.
        if final_unterminated and error.reason == "unexpected end of data" and error.end == len(raw):
            prefix = raw[: error.start].decode("utf-8")
            try:
                json.loads(prefix, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
            except json.JSONDecodeError as prefix_error:
                if prefix_error.msg == "Unterminated string starting at":
                    return None
            except (ValueError, RecursionError):
                raise TraceFileError("Invalid JSONL record.") from None
        raise TraceFileError("Invalid JSONL encoding.") from None
    try:
        return _object(json.loads(text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant))
    except json.JSONDecodeError as error:
        if final_unterminated and _incomplete_json(text, error):
            return None
        raise TraceFileError("Invalid JSONL record.") from None
    except TraceFileError:
        raise
    except (ValueError, RecursionError):
        raise TraceFileError("Invalid JSONL record.") from None


def _digest(value: Any) -> bytes:
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode(
            "ascii"
        )
    except (ValueError, RecursionError):
        raise TraceFileError("Invalid OTLP record structure.") from None
    return hashlib.sha256(encoded).digest()


def _events(raw: Any) -> list[dict[str, Any]]:
    events = []
    for item in _list(raw):
        event = _object(item)
        name = event.get("name", "")
        if not isinstance(name, str):
            raise TraceFileError("Invalid OTLP record structure.")
        events.append(
            {
                "name": name,
                "time_unix_nano": _timestamp(event.get("timeUnixNano")),
                "attributes": _attributes(event.get("attributes")),
            }
        )
    return events


def _span_row(span: dict[str, Any], resource: dict[str, Any], scope: dict[str, Any]) -> dict[str, Any]:
    trace_id = _identifier(span.get("traceId"), 32)
    span_id = _identifier(span.get("spanId"), 16)
    parent_id = _identifier(span.get("parentSpanId"), 16, optional=True)
    start = _timestamp(span.get("startTimeUnixNano"))
    end = _timestamp(span.get("endTimeUnixNano"))
    name = span.get("name", "")
    scope_name = scope.get("name")
    if not isinstance(name, str) or (scope_name is not None and not isinstance(scope_name, str)):
        raise TraceFileError("Invalid OTLP record structure.")
    status = _optional_object(span.get("status"))
    status_message = status.get("message")
    if status_message is not None and not isinstance(status_message, str):
        raise TraceFileError("Invalid OTLP record structure.")
    return {
        "trace_id": trace_id,
        "span_id": span_id,
        "parent_span_id": parent_id,
        "span_name": name,
        "start_time_unix_nano": start,
        "end_time_unix_nano": end,
        "start_timestamp": None if start is None else start / 1_000_000_000,
        "end_timestamp": None if end is None else end / 1_000_000_000,
        "duration_ms": (end - start) / 1_000_000 if start is not None and end is not None and end >= start else None,
        "status_code": status.get("code"),
        "status_message": status_message,
        "events": _events(span.get("events")),
        "service_name": resource.get("service.name"),
        "scope_name": scope_name,
        "attributes": _attributes(span.get("attributes")),
        "resource_attributes": resource,
    }


def decode_trace_jsonl(data: bytes) -> TraceFileCapture:
    """Decode bytes without I/O. A cut final record is the only tolerated bad record.

    Deduplicated spans retain their first-observed position, so downstream
    stable timestamp sorting preserves input order for equal or missing times.
    """
    if not isinstance(data, bytes):
        raise TraceFileError("Trace file input must be bytes.")
    lines = data.split(b"\n")
    if lines[-1] == b"":
        lines.pop()

    # Entries retain one chosen row and its digest per trace/span identity. Hashing
    # full observations also detects conflicts in fields not exposed by the adapter.
    chosen: dict[str, dict[str, tuple[bytes, dict[str, Any]]]] = {}
    trace_warnings: dict[str, set[str]] = {}
    capture_warnings: set[str] = set()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        record = _json_record(line, final_unterminated=index == len(lines) - 1 and not data.endswith(b"\n"))
        if record is None:
            capture_warnings.add(TRUNCATED_RECORD)
            continue
        if record and "resourceSpans" not in record:
            raise TraceFileError("Invalid OTLP record structure.")
        for resource_group in _list(record.get("resourceSpans")):
            group = _object(resource_group)
            resource = _optional_object(group.get("resource"))
            resource_attrs = _attributes(resource.get("attributes"))
            resource_digest = _digest({key: val for key, val in group.items() if key != "scopeSpans"})
            for scope_group in _list(group.get("scopeSpans")):
                scoped = _object(scope_group)
                scope = _optional_object(scoped.get("scope"))
                # Scope attributes are validated even though they are not adapter fields.
                _attributes(scope.get("attributes"))
                scope_digest = _digest({key: val for key, val in scoped.items() if key != "spans"})
                for raw_span in _list(scoped.get("spans")):
                    span = _object(raw_span)
                    row = _span_row(span, resource_attrs, scope)
                    trace_id, span_id = row["trace_id"], row["span_id"]
                    normalized = dict(span)
                    normalized.update(traceId=trace_id, spanId=span_id, parentSpanId=row["parent_span_id"] or "")
                    digest = hashlib.sha256(resource_digest + scope_digest + _digest(normalized)).digest()
                    previous = chosen.setdefault(trace_id, {}).get(span_id)
                    warnings = trace_warnings.setdefault(trace_id, set())
                    if previous is None or digest < previous[0]:
                        chosen[trace_id][span_id] = (digest, row)
                    if previous is not None and digest != previous[0]:
                        warnings.add(CONFLICTING_SPAN)

    traces: dict[str, LocalTrace] = {}
    for trace_id in sorted(chosen):
        spans = [row for _, row in chosen[trace_id].values()]
        ids = set(chosen[trace_id])
        missing = any(row["parent_span_id"] and row["parent_span_id"] not in ids for row in spans)
        warnings = trace_warnings[trace_id]
        if missing:
            warnings.add(MISSING_PARENT)
        ends = [row["end_time_unix_nano"] for row in spans if row["end_time_unix_nano"] is not None]
        if any(
            row["start_time_unix_nano"] is not None
            and row["end_time_unix_nano"] is not None
            and row["end_time_unix_nano"] < row["start_time_unix_nano"]
            for row in spans
        ):
            warnings.add(INVALID_TIME_ORDER)
        capture_warnings.update(warnings)
        traces[trace_id] = LocalTrace(
            trace_id=trace_id,
            spans=spans,
            max_end_unix_nano=max(ends, default=None),
            has_missing_parents=missing,
            warnings=tuple(sorted(warnings)),
        )
    return TraceFileCapture(traces=traces, warnings=tuple(sorted(capture_warnings)))


def _envelope_json_value(value: Any) -> None:
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if isinstance(value, list):
        for child in value:
            _envelope_json_value(child)
        return
    if isinstance(value, dict):
        for child in value.values():
            _envelope_json_value(child)
        return
    raise TraceFileError("Invalid envelope attribute value.")


def _envelope_attributes(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TraceFileError("Invalid envelope attributes.")
    for child in value.values():
        _envelope_json_value(child)
    return value


def _envelope_timestamp(value: Any) -> int | None:
    if value is None:
        return None
    if type(value) is not int or not 0 <= value <= _UINT64_MAX:
        raise TraceFileError("Invalid envelope timestamp.")
    return value


def _envelope_span(raw: Any, trace_id: str) -> dict[str, Any]:
    required = {
        "trace_id",
        "span_id",
        "parent_span_id",
        "span_name",
        "start_time_unix_nano",
        "end_time_unix_nano",
        "attributes",
        "resource_attributes",
    }
    optional = {"scope_name", "status_code", "status_message", "events"}
    if not isinstance(raw, dict) or not required <= raw.keys() or raw.keys() - required - optional:
        raise TraceFileError("Invalid envelope span structure.")
    row_trace = _identifier(raw["trace_id"], 32)
    span_id = _identifier(raw["span_id"], 16)
    parent = raw["parent_span_id"]
    parent_id = None if parent is None else _identifier(parent, 16)
    if row_trace != trace_id or parent_id == span_id:
        raise TraceFileError("Inconsistent envelope span identity.")
    start = _envelope_timestamp(raw["start_time_unix_nano"])
    end = _envelope_timestamp(raw["end_time_unix_nano"])
    if start is not None and end is not None and end < start:
        raise TraceFileError("Invalid envelope timestamp order.")
    name, scope, message, status = (
        raw["span_name"],
        raw.get("scope_name"),
        raw.get("status_message"),
        raw.get("status_code"),
    )
    if not isinstance(name, str) or any(item is not None and not isinstance(item, str) for item in (scope, message)):
        raise TraceFileError("Invalid envelope span structure.")
    if status is not None and (type(status) is not int or status not in (0, 1, 2)):
        raise TraceFileError("Invalid envelope span structure.")
    attrs = _envelope_attributes(raw["attributes"])
    resource = _envelope_attributes(raw["resource_attributes"])
    service = resource.get("service.name")
    if service is not None and not isinstance(service, str):
        raise TraceFileError("Invalid envelope resource.")
    events = raw.get("events", [])
    if not isinstance(events, list):
        raise TraceFileError("Invalid envelope events.")
    for event in events:
        if not isinstance(event, dict) or event.keys() != {"name", "time_unix_nano", "attributes"}:
            raise TraceFileError("Invalid envelope event.")
        if not isinstance(event["name"], str):
            raise TraceFileError("Invalid envelope event.")
        _envelope_timestamp(event["time_unix_nano"])
        _envelope_attributes(event["attributes"])
    return {
        "trace_id": trace_id,
        "span_id": span_id,
        "parent_span_id": parent_id,
        "span_name": name,
        "start_time_unix_nano": start,
        "end_time_unix_nano": end,
        "start_timestamp": None if start is None else start / 1_000_000_000,
        "end_timestamp": None if end is None else end / 1_000_000_000,
        "duration_ms": (end - start) / 1_000_000 if start is not None and end is not None else None,
        "status_code": status,
        "status_message": message,
        "events": events,
        "service_name": service,
        "scope_name": scope,
        "attributes": attrs,
        "resource_attributes": resource,
    }


def decode_trace_envelope(data: bytes) -> TraceFileCapture:
    """Decode one version-1 JSON envelope, with no I/O or completeness inference.

    The top-level value is an object with unordered members, including
    ``format`` equal to "harness-evals-trace". The remaining required members
    are ``version`` (integer 1),
    ``source`` (nonempty string, at most 128 characters), ``trace_id`` (32 hex
    digits), ``completeness`` ("full", "partial", or "unknown"), ``reasons``
    and ``spans``. No other envelope members are accepted. Reasons are distinct
    static codes from "truncated", "missing_spans", and "capture_incomplete";
    partial requires at least one, while full and unknown require none.

    Spans are nonempty canonical objects with ``trace_id``, ``span_id`` (16 hex
    digits), nullable ``parent_span_id``, ``span_name``, nullable integer
    ``start_time_unix_nano`` and ``end_time_unix_nano``, and JSON-object
    ``attributes`` and ``resource_attributes``. Optional members are nullable
    ``scope_name``, ``status_code`` (0, 1, or 2), ``status_message``, and
    ``events``: a list of objects with ``name``, nullable ``time_unix_nano``,
    and ``attributes``. IDs are nonzero and case-insensitive, times are uint64,
    end cannot precede start, and attribute numbers must be finite. Derived
    seconds, duration and service name are added to the adapter-ready rows.
    Duplicate keys, span IDs, cycles and inconsistent trace IDs are rejected;
    a full assertion with missing parents is contradictory and is rejected.
    Rows retain input order; downstream preview sorting uses exact nanoseconds
    and stable input order on ties. Payloads and the source are sensitive
    and are never included in diagnostics.
    """
    if not isinstance(data, bytes):
        raise TraceFileError("Trace file input must be bytes.")
    try:
        envelope = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    except TraceFileError:
        raise
    except (ValueError, UnicodeDecodeError, RecursionError):
        raise TraceFileError("Invalid JSON envelope.") from None
    fields = {"format", "version", "source", "trace_id", "completeness", "reasons", "spans"}
    if not isinstance(envelope, dict) or envelope.keys() != fields:
        raise TraceFileError("Invalid envelope structure.")
    if envelope["format"] != "harness-evals-trace" or type(envelope["version"]) is not int or envelope["version"] != 1:
        raise TraceFileError("Unsupported trace envelope format or version.")
    source = envelope["source"]
    if not isinstance(source, str) or not source.strip():
        raise TraceFileError("Invalid envelope source.")
    trace_id = _identifier(envelope["trace_id"], 32)
    try:
        completeness = TraceCompleteness(envelope["completeness"])
    except (ValueError, TypeError):
        raise TraceFileError("Invalid envelope completeness.") from None
    reasons = envelope["reasons"]
    if (
        not isinstance(reasons, list)
        or len(reasons) > len(_ENVELOPE_REASONS)
        or any(not isinstance(reason, str) or reason not in _ENVELOPE_REASONS for reason in reasons)
        or len(set(reasons)) != len(reasons)
        or bool(reasons) != (completeness is TraceCompleteness.PARTIAL)
    ):
        raise TraceFileError("Invalid envelope completeness reasons.")
    raw_spans = envelope["spans"]
    if not isinstance(raw_spans, list) or not raw_spans:
        raise TraceFileError("Invalid envelope spans.")
    rows = [_envelope_span(raw, trace_id) for raw in raw_spans]
    by_id = {row["span_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise TraceFileError("Duplicate envelope span ID.")
    missing = any(row["parent_span_id"] is not None and row["parent_span_id"] not in by_id for row in rows)
    if missing and completeness is TraceCompleteness.FULL:
        raise TraceFileError("Inconsistent envelope completeness.")
    # Follow each parent chain once, rejecting cycles without requiring a root.
    visited: set[str] = set()
    for span_id in by_id:
        chain: set[str] = set()
        current = span_id
        while current in by_id and current not in visited:
            if current in chain:
                raise TraceFileError("Invalid envelope span ancestry.")
            chain.add(current)
            current = by_id[current]["parent_span_id"]
        visited.update(chain)
    warnings = (MISSING_PARENT,) if missing else ()
    ends = [row["end_time_unix_nano"] for row in rows if row["end_time_unix_nano"] is not None]
    trace = LocalTrace(
        trace_id=trace_id,
        spans=rows,
        max_end_unix_nano=max(ends, default=None),
        has_missing_parents=missing,
        is_complete={TraceCompleteness.FULL: True, TraceCompleteness.PARTIAL: False, TraceCompleteness.UNKNOWN: None}[
            completeness
        ],
        warnings=warnings,
        source=source,
        completeness_reasons=tuple(reasons),
    )
    return TraceFileCapture(traces={trace_id: trace}, warnings=warnings)


def _incomplete_envelope_marker(text: str, decoder: json.JSONDecoder) -> bool:
    """Find a complete top-level format member before an incomplete JSON value."""

    def skip_space(index: int) -> int:
        while index < len(text) and text[index] in " \t\r\n":
            index += 1
        return index

    index = skip_space(0)
    if index >= len(text) or text[index] != "{":
        return False
    index += 1
    while True:
        try:
            key, index = decoder.raw_decode(text, skip_space(index))
            if not isinstance(key, str):
                return False
            index = skip_space(index)
            if index >= len(text) or text[index] != ":":
                return False
            value, index = decoder.raw_decode(text, skip_space(index + 1))
            if key == "format" and value == "harness-evals-trace":
                return True
            index = skip_space(index)
            if index >= len(text) or text[index] != ",":
                return False
            index += 1
        except (ValueError, RecursionError):
            return False


def _is_envelope(data: bytes) -> bool:
    # This is only a discriminator. The selected decoder performs strict UTF-8,
    # duplicate-key, non-finite-value and shape checks before returning anything.
    text = data.decode("utf-8", errors="ignore")
    decoder = json.JSONDecoder()
    try:
        value, end = decoder.raw_decode(text, len(text) - len(text.lstrip()))
    except (ValueError, RecursionError):
        return _incomplete_envelope_marker(text, decoder)
    # A complete first value followed by anything else is handled as JSONL.
    return not text[end:].strip() and isinstance(value, dict) and value.get("format") == "harness-evals-trace"


def read_trace_file(
    path: str | Path,
    *,
    file_format: Literal["auto", "jsonl", "envelope"] = "auto",
) -> TraceFileCapture:
    """Read a file as JSONL or a versioned envelope.

    Auto detection recognizes a single complete object with the envelope format
    marker, or an incomplete object whose top-level marker was already parsed.
    Multiple top-level values use JSONL, including its truncated-tail behavior.
    An incomplete object before its marker is ambiguous; specify ``envelope``
    to reject it. An OTLP record with that marker is ambiguous too; specify
    ``jsonl`` to retain its legacy interpretation. No file suffix is consulted.
    """
    if file_format not in ("auto", "jsonl", "envelope"):
        raise TraceFileError("Invalid trace file format selector.")
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise TraceFileReadError("Trace file must be a regular file.")
            with os.fdopen(descriptor, "rb", closefd=False) as stream:
                data = stream.read()
        finally:
            os.close(descriptor)
    except TraceFileError:
        raise
    except (OSError, TypeError, ValueError) as error:
        detail = error.strerror if isinstance(error, OSError) and error.strerror else type(error).__name__
        raise TraceFileReadError(f"Unable to read trace file: {detail}") from None
    if file_format == "envelope" or (file_format == "auto" and _is_envelope(data)):
        return decode_trace_envelope(data)
    return decode_trace_jsonl(data)


def select_trace(capture: TraceFileCapture, trace_id: str | None = None) -> LocalTrace:
    """Select an exact ID, a unique hex prefix, or the latest observed end.

    A trace with no observed end sorts before one with an end. Ties, including
    all-missing ends, are resolved by the greatest canonical trace ID.
    """
    if trace_id is None:
        if not capture.traces:
            raise TraceSelectionError("No traces are available.")
        return max(
            capture.traces.values(),
            key=lambda trace: (trace.max_end_unix_nano if trace.max_end_unix_nano is not None else -1, trace.trace_id),
        )
    if not isinstance(trace_id, str) or not 1 <= len(trace_id) <= 32 or not _HEX.fullmatch(trace_id.lower()):
        raise TraceSelectionError("Invalid trace selector.")
    needle = trace_id.lower()
    exact = capture.traces.get(needle)
    if exact is not None:
        return exact
    matches = [trace for key, trace in capture.traces.items() if key.startswith(needle)]
    if not matches:
        raise TraceSelectionError("No trace matches the selector.")
    if len(matches) != 1:
        raise TraceSelectionError("Trace selector is ambiguous.")
    return matches[0]
