"""Tests for trace and eval-run to Golden curation utilities."""

from __future__ import annotations

import json

import pytest

from harness_evals.conversation.golden import ConversationGolden, ConversationMode
from harness_evals.core.eval_case import EvalCase
from harness_evals.core.score import Score
from harness_evals.core.types import Message, ToolCall
from harness_evals.datasets.curate import (
    curate_from_file,
    eval_case_to_conversation_golden,
    eval_case_to_golden,
    scrub_sensitive_text,
)
from harness_evals.sinks.json_sink import JsonSink


@pytest.mark.unit
class TestEvalCaseCuration:
    def test_eval_case_to_golden_promotes_passing_trace(self) -> None:
        ec = EvalCase(
            input="Deploy nginx",
            output={"kind": "Deployment", "name": "nginx"},
            context=["k8s spec v1"],
            tool_calls=[ToolCall(name="validate_manifest", input={"kind": "Deployment"}, output="ok")],
            tags={"module": "cd"},
            metadata={"trace_id": "tr-123"},
        )
        golden = eval_case_to_golden(ec, use_output_as_expected=True)

        assert golden.id == "tr-123"
        assert golden.input == "Deploy nginx"
        assert golden.expected == {"kind": "Deployment", "name": "nginx"}
        assert golden.context == ["k8s spec v1"]
        assert golden.expected_tools == ["validate_manifest"]
        assert golden.tags == {"module": "cd"}

    def test_scrub_pii_redacts_emails_ssns_and_api_keys(self) -> None:
        raw = {
            "prompt": "Email alice@example.com with SSN 123-45-6789 using Bearer sk-secretkey1234567890abcd",
        }
        scrubbed = scrub_sensitive_text(raw)
        text = scrubbed["prompt"]
        assert "alice@example.com" not in text
        assert "123-45-6789" not in text
        assert "sk-secretkey1234567890abcd" not in text

    def test_eval_case_to_conversation_golden_replay_and_scripted(self) -> None:
        ec = EvalCase(
            input="Help me",
            output="Done",
            messages=[
                Message(role="user", content="Reset my password"),
                Message(role="assistant", content="Sent reset link"),
                Message(role="user", content="Thanks!"),
                Message(role="assistant", content="You are welcome"),
            ],
            metadata={"golden_id": "conv-1"},
        )
        replay = eval_case_to_conversation_golden(ec, mode=ConversationMode.REPLAY)
        assert isinstance(replay, ConversationGolden)
        assert replay.id == "conv-1"
        assert replay.mode == ConversationMode.REPLAY
        assert len(replay.turns or []) == 4

        scripted = eval_case_to_conversation_golden(ec, mode=ConversationMode.SCRIPTED)
        assert scripted.mode == ConversationMode.SCRIPTED
        assert [m.role for m in (scripted.turns or [])] == ["user", "user"]

    def test_curate_from_json_sink_only_failed_skips_passing_and_summary(self, tmp_path) -> None:
        sink_path = tmp_path / "results.jsonl"
        sink = JsonSink(str(sink_path), include_eval_case=True, omit_messages=True, overwrite=True)

        pass_case = EvalCase(input="2+2", output="4", expected="4", metadata={"golden_id": "pass-1"})
        fail_case = EvalCase(
            input="3+3 for bob@example.com",
            output="7",
            expected="6",
            metadata={"golden_id": "fail-1"},
        )
        sink.write([Score(name="exact_match", value=1.0, threshold=1.0)], pass_case)
        sink.write([Score(name="exact_match", value=0.0, threshold=1.0, reason="7 != 6")], fail_case)
        sink.finalize()

        goldens = curate_from_file(sink_path, only_failed=True, scrub_pii=True)
        assert len(goldens) == 1
        g = goldens[0]
        assert g.id == "fail-1"
        assert "bob@example.com" not in str(g.input)
        assert g.expected == "6"
        assert g.metadata is not None
        assert g.metadata["failed_output"] == "7"

    def test_curate_from_otel_spans_json(self, tmp_path) -> None:
        trace_file = tmp_path / "spans.json"
        spans = [
            {
                "trace_id": "otel-trace-42",
                "span_id": "root-1",
                "parent_span_id": "",
                "name": "invoke_agent",
                "start_timestamp": "2026-10-01T12:00:00Z",
                "end_timestamp": "2026-10-01T12:00:02Z",
                "attributes": {
                    "gen_ai.operation.name": "invoke_agent",
                    "gen_ai.input.messages": json.dumps(
                        [{"role": "user", "parts": [{"type": "text", "text": "ping"}]}]
                    ),
                },
            },
            {
                "trace_id": "otel-trace-42",
                "span_id": "llm-1",
                "parent_span_id": "root-1",
                "name": "chat",
                "start_timestamp": "2026-10-01T12:00:01Z",
                "end_timestamp": "2026-10-01T12:00:02Z",
                "attributes": {
                    "gen_ai.operation.name": "chat",
                    "gen_ai.output.messages": json.dumps(
                        [{"role": "assistant", "parts": [{"type": "text", "text": "pong"}]}]
                    ),
                },
            },
        ]
        trace_file.write_text(json.dumps(spans), encoding="utf-8")

        goldens = curate_from_file(trace_file)
        assert len(goldens) == 1
        assert goldens[0].input == "ping"
        assert goldens[0].expected == "pong"

    def test_curate_json_sink_without_include_eval_case_leaves_expected_none_and_preserves_tool_ids(
        self, tmp_path
    ) -> None:
        sink_path = tmp_path / "minimal_sink.jsonl"
        sink = JsonSink(str(sink_path), include_eval_case=False, overwrite=True)
        ec = EvalCase(input="Run toolu_018005551234abcd for user@example.com", output="real_out")
        sink.write([Score(name="m", value=1.0, threshold=1.0)], ec)
        sink.finalize()

        goldens = curate_from_file(sink_path, scrub_pii=True)
        assert len(goldens) == 1
        assert goldens[0].expected is None  # must not fabricate ""
        assert "toolu_018005551234abcd" in str(goldens[0].input)
        assert "user@example.com" not in str(goldens[0].input)
