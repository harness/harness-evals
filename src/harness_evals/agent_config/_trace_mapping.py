"""Private, local-only mapping of exact canonical span attributes.

The caller supplies spans in the selected trace order. Results contain only
static statuses and one-based coordinates in their repr; ``_value`` is sensitive
and must not be logged or used unless the status is ``mapped``. An ``unmapped``
field must leave the adapter's default value and evidence presence untouched.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal

MappingStatus = Literal[
    "unmapped", "mapped", "missing", "ambiguous", "invalid_selector", "invalid_span", "invalid_value", "limit_exceeded"
]


@dataclass(frozen=True)
class TraceFieldMapping:
    """A field's safe status and coordinate, with its mapped value kept private."""

    status: MappingStatus
    span_ordinal: int | None = None
    _value: str | dict[str, Any] | list[Any] | None = field(default=None, repr=False)


@dataclass(frozen=True)
class SelectedTraceFields:
    """Independent input and output mapping outcomes."""

    input: TraceFieldMapping
    output: TraceFieldMapping


class _InvalidValue(Exception):
    pass


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _InvalidValue
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise _InvalidValue


def _validate_value(value: Any) -> None:
    """Validate the complete JSON-compatible tree, including keys."""
    if type(value) not in (str, dict, list):
        raise _InvalidValue
    pending = [(value, False)]
    active: set[int] = set()
    while pending:
        current, exiting = pending.pop()
        if type(current) in (dict, list):
            if exiting:
                active.remove(id(current))
                continue
            if id(current) in active:
                raise _InvalidValue
            active.add(id(current))
            pending.append((current, True))
        if type(current) is dict:
            for key, child in current.items():
                if type(key) is not str:
                    raise _InvalidValue
                pending.extend(((key, False), (child, False)))
        elif type(current) is list:
            pending.extend((child, False) for child in current)
        elif type(current) is str:
            try:
                current.encode("utf-8")
            except UnicodeError:
                raise _InvalidValue from None
        elif type(current) is float:
            if not math.isfinite(current):
                raise _InvalidValue
        elif current is not None and type(current) not in (bool, int):
            raise _InvalidValue


def _map_field(
    spans: list[dict[str, Any]], attribute: str | None, ordinal: int | None, parse_json: bool
) -> TraceFieldMapping:
    if type(parse_json) is not bool:
        return TraceFieldMapping("invalid_selector")
    if attribute is None:
        return TraceFieldMapping("invalid_selector" if ordinal is not None or parse_json else "unmapped")
    if type(attribute) is not str or (ordinal is not None and (type(ordinal) is not int or ordinal < 1)):
        return TraceFieldMapping("invalid_selector")
    if type(spans) not in (list, tuple):
        return TraceFieldMapping("invalid_span")
    if ordinal is not None and ordinal > len(spans):
        return TraceFieldMapping("invalid_selector")

    selected = ((ordinal, spans[ordinal - 1]),) if ordinal is not None else enumerate(spans, 1)
    found: tuple[int, Any] | None = None
    ambiguous = invalid_span = False
    for index, span in selected:
        if type(span) is not dict or type(span.get("attributes")) is not dict:
            invalid_span = True
            continue
        attributes = span["attributes"]
        if attribute in attributes:
            if found is not None:
                ambiguous = True
            else:
                found = (index, attributes[attribute])
    if invalid_span:
        return TraceFieldMapping("invalid_span")
    if ambiguous:
        return TraceFieldMapping("ambiguous")
    if found is None:
        return TraceFieldMapping("missing")
    index, value = found
    try:
        if parse_json and type(value) is str:
            try:
                value = json.loads(value, object_pairs_hook=_pairs, parse_constant=_reject_constant)
            except RecursionError:
                raise _InvalidValue from None
            except (ValueError, OverflowError):
                raise _InvalidValue from None
        _validate_value(value)
        return TraceFieldMapping("mapped", index, copy.deepcopy(value))
    except (_InvalidValue, RecursionError):
        return TraceFieldMapping("invalid_value", index)


def map_selected_trace_fields(
    spans: list[dict[str, Any]],
    input_attribute: str | None = None,
    output_attribute: str | None = None,
    input_span: int | None = None,
    output_span: int | None = None,
    parse_input_json: bool = False,
    parse_output_json: bool = False,
) -> SelectedTraceFields:
    """Map exact attribute names independently, without changing adapter defaults.

    Without an ordinal a name must occur in exactly one span, even when values
    agree. JSON parsing is opt-in for strings; nested JSON null, booleans and
    numbers are valid, but the mapped root must be a string, object or array.
    An ordinal or parse flag without an attribute is an invalid selector.
    """
    return SelectedTraceFields(
        input=_map_field(spans, input_attribute, input_span, parse_input_json),
        output=_map_field(spans, output_attribute, output_span, parse_output_json),
    )
