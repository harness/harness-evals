"""Trace and eval-run curation — promote EvalCases, JsonSink logs, or OTel spans into Goldens."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from harness_evals.adapters.trace import spans_to_eval_case
from harness_evals.conversation.golden import ConversationGolden, ConversationMode
from harness_evals.core.eval_case import EvalCase
from harness_evals.core.golden import Golden
from harness_evals.core.score import Score
from harness_evals.core.types import Message, ToolCall
from harness_evals.importers.trace_batch import traces_from_json
from harness_evals.metrics.safety.pii import _DEFAULT_EXCLUDE_PATTERNS, _PII_PATTERNS, _passes_luhn, _redact

_CREDENTIAL_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bBearer\s+[A-Za-z0-9._\-~+/]+=*", re.IGNORECASE), "Bearer [REDACTED]"),
    (re.compile(r"\b(?:sk|pk)-[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"), "[REDACTED_JWT]"),
)
_EXCLUDE_COMPILED = tuple(re.compile(p) for p in _DEFAULT_EXCLUDE_PATTERNS)


def scrub_sensitive_text(value: Any) -> Any:
    """Recursively redact PII (emails, SSNs, phones, Luhn credit cards) and bearer/API tokens."""
    if isinstance(value, str):
        text = value
        protected: list[str] = []

        def _stash(match: re.Match[str]) -> str:
            idx = len(protected)
            protected.append(match.group(0))
            return f"\x00PII_SAFE_{idx}\x00"

        for exc_pat in _EXCLUDE_COMPILED:
            text = exc_pat.sub(_stash, text)

        for pattern, replacement in _CREDENTIAL_PATTERNS:
            text = pattern.sub(replacement, text)
        for pii_type, pattern in _PII_PATTERNS.items():
            if pii_type == "credit_card":
                text = pattern.sub(
                    lambda m: (
                        _redact(m.group(0), "credit_card")
                        if _passes_luhn(re.sub(r"\D", "", m.group(0)))
                        else m.group(0)
                    ),
                    text,
                )
            else:
                text = pattern.sub(lambda m, pt=pii_type: _redact(m.group(0), pt), text)

        for idx, original in enumerate(protected):
            text = text.replace(f"\x00PII_SAFE_{idx}\x00", original)
        return text
    if isinstance(value, list):
        return [scrub_sensitive_text(item) for item in value]
    if isinstance(value, dict):
        return {k: scrub_sensitive_text(v) for k, v in value.items()}
    return value


def _scrub_tool_calls(calls: list[ToolCall] | None) -> list[ToolCall] | None:
    if calls is None:
        return None
    return [
        ToolCall(
            name=tc.name,
            input=scrub_sensitive_text(tc.input),
            output=scrub_sensitive_text(tc.output),
        )
        for tc in calls
    ]


def _scrub_messages(messages: list[Message] | None) -> list[Message] | None:
    if messages is None:
        return None
    return [
        Message(
            role=m.role,
            content=scrub_sensitive_text(m.content) if m.content is not None else None,
            tool_calls=_scrub_tool_calls(m.tool_calls),
            retrieval_context=scrub_sensitive_text(m.retrieval_context) if m.retrieval_context is not None else None,
            latency_ms=m.latency_ms,
            input_tokens=m.input_tokens,
            output_tokens=m.output_tokens,
            metadata=scrub_sensitive_text(m.metadata) if m.metadata is not None else None,
        )
        for m in messages
    ]


def _resolve_case_id(case: EvalCase) -> str | None:
    meta = case.metadata or {}
    for key in ("golden_id", "trace_id", "id"):
        val = meta.get(key)
        if isinstance(val, str) and val:
            return val
    return None


def eval_case_to_golden(
    case: EvalCase,
    *,
    use_output_as_expected: bool = True,
    scrub_pii: bool = False,
    include_tool_expectations: bool = True,
    extra_metadata: dict[str, Any] | None = None,
) -> Golden:
    """Convert an :class:`EvalCase` into an authored :class:`Golden`."""
    inp = scrub_sensitive_text(case.input) if scrub_pii else case.input
    expected = case.expected if case.expected is not None else (case.output if use_output_as_expected else None)
    if scrub_pii and expected is not None:
        expected = scrub_sensitive_text(expected)
    ctx = (scrub_sensitive_text(case.context) if scrub_pii else list(case.context)) if case.context else None

    expected_tools = case.expected_tools
    if expected_tools is None and include_tool_expectations and use_output_as_expected and case.tool_calls:
        expected_tools = [tc.name for tc in case.tool_calls]

    expected_tool_calls = case.expected_tool_calls
    if scrub_pii and expected_tool_calls is not None:
        expected_tool_calls = _scrub_tool_calls(expected_tool_calls)

    merged_meta: dict[str, Any] | None = None
    if extra_metadata:
        merged_meta = scrub_sensitive_text(dict(extra_metadata)) if scrub_pii else dict(extra_metadata)

    return Golden(
        id=_resolve_case_id(case),
        input=inp,
        expected=expected,
        context=ctx,
        expected_tools=expected_tools,
        expected_tool_calls=expected_tool_calls,
        metadata=merged_meta,
        tags=dict(case.tags) if case.tags else None,
    )


def eval_case_to_conversation_golden(
    case: EvalCase,
    *,
    mode: ConversationMode = ConversationMode.REPLAY,
    expected_outcome: str = "Complete the user's request accurately.",
    scrub_pii: bool = False,
) -> ConversationGolden:
    """Convert a multi-turn :class:`EvalCase` into a :class:`ConversationGolden`."""
    messages = _scrub_messages(case.messages) if scrub_pii else list(case.messages or [])
    first_user = next((m.content for m in messages if m.role == "user" and m.content), None)
    raw_scenario = case.meta("scenario") or first_user or str(case.input)
    scenario = scrub_sensitive_text(raw_scenario) if scrub_pii else str(raw_scenario)

    turns = [m for m in messages if m.role == "user"] if mode == ConversationMode.SCRIPTED else messages

    expected = scrub_sensitive_text(case.expected) if (scrub_pii and case.expected is not None) else case.expected
    return ConversationGolden(
        id=_resolve_case_id(case),
        scenario=scenario,
        expected_outcome=expected_outcome,
        turns=turns if turns else None,
        initial_prompt=first_user if (mode == ConversationMode.SCRIPTED and not turns) else None,
        expected=expected,
        expected_tool_calls=_scrub_tool_calls(case.expected_tool_calls) if scrub_pii else case.expected_tool_calls,
        mode=mode,
        tags=dict(case.tags) if case.tags else None,
    )


def _row_failed(scores_raw: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    failed = False
    reasons: list[str] = []
    for s_dict in scores_raw:
        if not isinstance(s_dict, dict):
            continue
        meta = s_dict.get("metadata") or {}
        if meta.get("metric_error") is True:
            continue
        score = Score(
            name=str(s_dict.get("name", "metric")),
            value=float(s_dict.get("value", 0.0)),
            threshold=float(s_dict.get("threshold", 1.0)),
            reason=s_dict.get("reason"),
        )
        if not score.passed:
            failed = True
            reasons.append(f"{score.name}: {score.reason or f'{score.value:.2f} < {score.threshold:.2f}'}")
    return failed, reasons


def curate_from_file(
    source_path: str | Path,
    *,
    only_failed: bool = False,
    scrub_pii: bool = False,
    conversation: bool = False,
    use_output_as_expected: bool | None = None,
) -> list[Golden] | list[ConversationGolden]:
    """Load a JsonSink JSONL, serialized EvalCase JSONL, or OTel span JSON file into Goldens."""
    path = Path(source_path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    effective_use_output = (not only_failed) if use_output_as_expected is None else use_output_as_expected

    # 1. Try JSON array / OTLP / span-bundle JSON first when file starts with '[' or '{"resourceSpans"' / '{"spans"'
    if text.startswith("[") or '"resourceSpans"' in text[:200] or '"spans"' in text[:200]:
        try:
            parsed = json.loads(text)
            is_span_payload = (isinstance(parsed, dict) and ("resourceSpans" in parsed or "spans" in parsed)) or (
                isinstance(parsed, list) and parsed and isinstance(parsed[0], dict) and "span_id" in parsed[0]
            )
            if is_span_payload:
                span_traces = traces_from_json(parsed)
                cases: list[EvalCase] = []
                for trace in span_traces:
                    ec, _ = spans_to_eval_case(trace.spans)
                    if trace.trace_id:
                        ec.metadata = {**(ec.metadata or {}), "trace_id": trace.trace_id}
                    cases.append(ec)
                if conversation:
                    return [eval_case_to_conversation_golden(c, scrub_pii=scrub_pii) for c in cases]
                return [
                    eval_case_to_golden(c, use_output_as_expected=effective_use_output, scrub_pii=scrub_pii)
                    for c in cases
                ]
        except json.JSONDecodeError:
            pass

    # 2. JSONL records (JsonSink output or EvalCase JSONL)
    goldens_out: list[Any] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("record_type") == "summary":
            continue

        extra_meta: dict[str, Any] = {}
        row_use_output = effective_use_output
        if "scores" in row and isinstance(row["scores"], list):
            did_fail, fail_reasons = _row_failed(row["scores"])
            if only_failed and not did_fail:
                continue
            nested = row.get("eval_case")
            if isinstance(nested, dict):
                case = EvalCase.from_dict(nested)
            else:
                has_output = "output" in row and row["output"] is not None
                row_use_output = effective_use_output and has_output
                case = EvalCase.from_dict(
                    {
                        "input": row.get("input", ""),
                        "output": row.get("output", ""),
                        "messages": row.get("messages"),
                        "tags": row.get("tags"),
                        "metadata": row.get("debug"),
                    }
                )
            if row.get("id") and not _resolve_case_id(case):
                case.metadata = {**(case.metadata or {}), "golden_id": str(row["id"])}
            if row.get("tags") and not case.tags:
                case.tags = dict(row["tags"])
            if did_fail:
                if row.get("output") is not None:
                    extra_meta["failed_output"] = row["output"]
                if fail_reasons:
                    extra_meta["failed_reasons"] = fail_reasons
        else:
            if only_failed:
                continue
            case = EvalCase.from_dict(row)

        if conversation:
            goldens_out.append(eval_case_to_conversation_golden(case, scrub_pii=scrub_pii))
        else:
            goldens_out.append(
                eval_case_to_golden(
                    case,
                    use_output_as_expected=row_use_output,
                    scrub_pii=scrub_pii,
                    extra_metadata=extra_meta or None,
                )
            )

    return goldens_out
