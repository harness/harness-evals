import json

import pytest

from harness_evals.cli import main

pytestmark = pytest.mark.unit


TRACE_ID = "1" * 32
SPAN_ID = "2" * 16


def test_trace_list_reports_counts_without_payloads(tmp_path, capsys):
    capture = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": TRACE_ID,
                                "spanId": SPAN_ID,
                                "name": "private-span",
                                "attributes": [{"key": "input", "value": {"stringValue": "private-prompt"}}],
                            }
                        ]
                    }
                ]
            }
        ]
    }
    path = tmp_path / "capture.jsonl"
    path.write_text(json.dumps(capture) + '\n{"resourceSpans": [')
    assert main(["trace", "list", "--trace-file", str(path)]) == 0
    stdout, stderr = capsys.readouterr()
    assert TRACE_ID in stdout and "unknown" in stdout
    assert "incomplete final" in stderr
    assert "private" not in stdout + stderr


def test_trace_json_errors_are_parseable_and_redacted(tmp_path, capsys):
    missing = tmp_path / "private-config"
    command = ["trace", "validate", "--eval", str(missing), "--mode", "monitor", "--format", "json"]
    assert main(command) == 4
    stdout, stderr = capsys.readouterr()
    result = json.loads(stdout)
    assert result["schema_version"] == 1 and result["result"] == "ERROR" and result["exit_code"] == 4
    assert result["error"]["code"] == "artifact_read_error"
    assert "private" not in stdout + stderr

    for flag in ("--format", "--for", "--f"):
        assert main(["trace", "eval", flag, "json", "--mode", "private-invalid"]) == 2
        stdout, stderr = capsys.readouterr()
        assert json.loads(stdout)["error"]["code"] == "invalid_arguments"
        assert "private" not in stdout + stderr
    assert main(["trace", "eval", "--mode", "private-invalid"]) == 2
    stdout, stderr = capsys.readouterr()
    assert not stdout and "private" not in stderr


@pytest.mark.parametrize(
    "verbose", ["--v", "--ver", "--verb", "--verbose", "--verb=private-value", "--verbose=private-value"]
)
@pytest.mark.parametrize("command", ["eval", "validate"])
@pytest.mark.parametrize("json_format", [False, True])
def test_verbose_abbreviations_preserve_trace_argument_redaction(verbose, command, json_format, capsys):
    args = [verbose, "trace", command, "--eval", "private-path", "--mode", "private-invalid"]
    if json_format:
        args.extend(["--for", "json"])
    assert main(args) == 2
    out, err = capsys.readouterr()
    assert "private" not in out + err
    assert "Invalid command arguments" in err
    if json_format:
        assert json.loads(out)["error"]["code"] == "invalid_arguments"
    else:
        assert not out


def test_repeated_verbose_flags_preserve_trace_argument_redaction(capsys):
    assert main(["--verb", "--v", "trace", "validate", "--eval", "private", "--mode", "private", "--format=json"]) == 2
    out, err = capsys.readouterr()
    assert json.loads(out)["error"]["code"] == "invalid_arguments"
    assert "private" not in out + err


def test_explicit_envelope_rejects_truncated_object_before_marker(tmp_path, capsys):
    path = tmp_path / "capture"
    path.write_text('{"spans": [')
    assert main(["trace", "list", "--trace-file", str(path), "--trace-format", "envelope"]) == 2
    stdout, stderr = capsys.readouterr()
    assert not stdout and "envelope" in stderr and str(path) not in stderr


def test_trace_list_distinguishes_unreadable_and_invalid_files(tmp_path, capsys):
    absent = tmp_path / "private-file"
    assert main(["trace", "list", "--trace-file", str(absent)]) == 4
    stdout, stderr = capsys.readouterr()
    assert not stdout and "private-file" not in stderr
    absent.write_text('{"secret": "private-value"}\n')
    assert main(["trace", "list", "--trace-file", str(absent)]) == 2
    stdout, stderr = capsys.readouterr()
    assert not stdout and "private" not in stderr


@pytest.mark.parametrize("flag", ["--input-span", "--output-span"])
@pytest.mark.parametrize("value", ["0", "-1", "private-invalid"])
def test_mapping_invalid_span_arguments_are_redacted(flag, value, capsys):
    command = ["trace", "eval", "--trace-file", "capture", "--eval", "config", "--mode", "monitor", flag, value]
    assert main(command) == 2
    stdout, stderr = capsys.readouterr()
    assert not stdout and "Invalid command arguments" in stderr and "private-invalid" not in stderr
    assert main([*command, "--format", "json"]) == 2
    stdout, stderr = capsys.readouterr()
    assert json.loads(stdout)["error"]["code"] == "invalid_arguments"
    assert "private-invalid" not in stdout + stderr


@pytest.mark.parametrize(
    ("api_version", "supported"),
    [("harness.ai.evals.config/v1alpha1", True), ("ai.harness.io/v1alpha1", False), ("private-version", False)],
)
def test_compare_modes_text_and_json_output(tmp_path, capsys, api_version, supported):
    agent = tmp_path / "agent.json"
    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        json.dumps(
            {
                "identifier": "set",
                "name": "Set",
                "metrics": [
                    {
                        "identifier": "private-label",
                        "name": "private-name",
                        "type": "METRIC_TYPE_HEURISTIC",
                        "config": {"kind": "latency", "options": {"max_ms": 100}},
                    }
                ],
            }
        )
    )
    agent.write_text(
        json.dumps(
            {
                "apiVersion": api_version,
                "kind": "AgentEvaluationConfiguration",
                "agent": {"identifier": "agent", "name": "Agent"},
                "evals": [
                    {
                        "identifier": "eval",
                        "name": "Eval",
                        "metricSets": ["metrics.json"],
                        "test": {"dataset": {"itemsPath": "private-dataset"}},
                        "monitor": {"scope": "trace", "samplingPercentage": 100},
                        "metricSettings": {
                            "private-label": {"testOverrideThreshold": 0, "monitorOverrideThreshold": 0.9}
                        },
                    }
                ],
            }
        )
    )
    if not supported:
        for mode in ("test", "monitor"):
            assert main(["trace", "validate", "--eval", str(agent), "--mode", mode, "--format", "json"]) == 2
            out, err = capsys.readouterr()
            assert json.loads(out)["error"]["code"] == "invalid_input"
            assert api_version not in out + err
        return

    command = ["trace", "validate", "--eval", str(agent), "--mode", "monitor", "--compare-modes"]
    assert main(command) == 0
    out, err = capsys.readouterr()
    assert "Mode comparison (authored resolution only; not hosted parity)" in out
    assert '"threshold_changed": true' in out and "private" not in out + err
    assert main([*command, "--format", "json"]) == 0
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["mode_comparison"]["metrics"][0]["differences"]["threshold_changed"] is True
    assert result["mode_comparison"]["metrics"][0]["test_indices"] == [0]
    assert "private" not in out + err


def test_trace_list_accepts_large_file(tmp_path, capsys):
    path = tmp_path / "capture.jsonl"
    path.write_bytes(b" " * (16 * 1024 * 1024 + 1) + b'{"resourceSpans": []}\n')
    assert main(["trace", "list", "--trace-file", str(path)]) == 2
    assert "No traces" in capsys.readouterr().err


def test_capture_invokes_collector_without_byte_limit(monkeypatch):
    from harness_evals import trace_capture

    seen = {}

    def capture(output, **options):
        seen.update(options)
        return 0

    monkeypatch.setattr(trace_capture, "run_capture", capture)
    assert main(["trace", "capture", "--output", "capture.jsonl"]) == 0
    assert "max_bytes" not in seen


@pytest.mark.parametrize("mode", ["monitor", "test"])
def test_trace_mapping_requires_trace_even_for_configuration_validation(mode, capsys):
    command = [
        "trace",
        "validate",
        "--eval",
        "private-eval",
        "--mode",
        mode,
        "--trace-mapping",
        "private-mapping",
        "--format",
        "json",
    ]
    assert main(command) == 2
    out, err = capsys.readouterr()
    result = json.loads(out)
    assert result["error"]["code"] == "invalid_input" and "trace file is required" in err
    assert "private" not in out + err
