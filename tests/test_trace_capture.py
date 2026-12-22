"""Local capture lifecycle tests; no Docker daemon is required."""

from __future__ import annotations

import csv
import io
import json
import os
import socket
import subprocess
from pathlib import Path

import pytest
import yaml

from harness_evals import trace_capture
from harness_evals.cli import main
from harness_evals.importers.trace_file import TraceFileError, read_trace_file

pytestmark = pytest.mark.unit
TRACE_ID = "1" * 32
SPAN_ID = "2" * 16
_REAL_PORTS_AVAILABLE = trace_capture._ports_available


def _record() -> str:
    return (
        json.dumps(
            {
                "resourceSpans": [
                    {"scopeSpans": [{"spans": [{"traceId": TRACE_ID, "spanId": SPAN_ID, "name": "sensitive-payload"}]}]}
                ]
            }
        )
        + "\n"
    )


class FakeDocker:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.calls: list[tuple[str, ...]] = []
        self.fail: str | None = None
        self.stop_error = False
        self.inspections = 0
        self.stop_writes = False
        self.stop_append = ""
        self.config: Path | None = None
        self.owner = ""

    def __call__(self, *args: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
        self.calls.append(args)
        command = args[0]
        if command == "create":
            mounts = [next(csv.reader(io.StringIO(args[i + 1]))) for i, arg in enumerate(args) if arg == "--mount"]
            self.config = Path(mounts[1][1].removeprefix("src="))
            assert self.config.exists()
            assert Path(mounts[0][1].removeprefix("src=")) == self.path
            self.owner = args[args.index("--label") + 1].split("=", 1)[1]
        if command == "stop":
            assert self.config is not None and self.config.exists()
            if self.stop_error:
                raise subprocess.TimeoutExpired("private-path", 1)
            if self.stop_writes:
                self.path.write_text(_record())
            if self.stop_append:
                with self.path.open("a") as stream:
                    stream.write(self.stop_append)
        if command == "inspect":
            if "Labels" in args[2]:
                return subprocess.CompletedProcess(args, 0, self.owner, "sensitive-docker-error")
            self.inspections += 1
            if self.fail == "inspect" or (self.fail == "unexpected" and self.inspections > 1):
                return subprocess.CompletedProcess(args, 1, "sensitive-path", "sensitive-docker-error")
            return subprocess.CompletedProcess(args, 0, "true", "sensitive-docker-error")
        code = int(command == self.fail)
        return subprocess.CompletedProcess(args, code, "sensitive-path", "sensitive-docker-error")


@pytest.fixture
def fake_docker(monkeypatch, tmp_path):
    path = tmp_path / "sensitive-path,capture.jsonl"
    docker = FakeDocker(path)
    monkeypatch.setattr(trace_capture.shutil, "which", lambda _: "/docker")
    monkeypatch.setattr(trace_capture, "_ports_available", lambda *args: True)
    monkeypatch.setattr(trace_capture, "_docker", docker)
    return docker


def _interrupt_after_start(monkeypatch):
    def sleep(seconds):
        if seconds == 0.5:
            raise KeyboardInterrupt

    monkeypatch.setattr(trace_capture.time, "sleep", sleep)


def test_cli_wiring(monkeypatch):
    calls = []
    monkeypatch.setattr(trace_capture, "run_capture", lambda *a, **kw: calls.append((a, kw)) or 0)
    assert main(["trace", "capture", "--output", "new", "--http-port", "1234", "--grpc-port", "5678"]) == 0
    assert calls == [(("new",), {"http_port": 1234, "grpc_port": 5678})]
    assert main(["trace", "capture", "--output", "new"]) == 0
    assert calls[-1][1] == {"http_port": 4318, "grpc_port": 4317}


@pytest.mark.parametrize(
    "output",
    [
        None,
        "relative traces.jsonl",
        '/tmp/"quoted": # value\nexporters: {evil: true}',
        "null",
        "雪\\trace.jsonl",
        "${env:PRIVATE}/$file",
    ],
)
def test_print_config_is_usable_without_local_access(output, tmp_path, monkeypatch, capsys):
    existing = tmp_path / "existing.jsonl"
    existing.write_text("unchanged")
    before = list(tmp_path.iterdir())

    def forbidden(*args, **kwargs):
        pytest.fail("print-config must not access Docker, ports, or files")

    with monkeypatch.context() as patch:
        patch.chdir(tmp_path)
        patch.setattr(trace_capture.shutil, "which", forbidden)
        patch.setattr(trace_capture, "_docker", forbidden)
        patch.setattr(trace_capture, "_ports_available", forbidden)
        patch.setattr(trace_capture.socket, "socket", forbidden)
        patch.setattr(trace_capture.tempfile, "TemporaryDirectory", forbidden)
        patch.setattr(trace_capture.os, "open", forbidden)
        patch.setattr(Path, "write_text", forbidden)
        args = ["trace", "capture", "--print-config"]
        if output is not None:
            args += ["--output", output, "--http-port", "1234", "--grpc-port", "5678"]
        assert main(args) == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    config = yaml.safe_load(captured.out)
    assert set(config) == {"receivers", "exporters", "service"}
    protocols = config["receivers"]["otlp"]["protocols"]
    assert protocols == {
        "grpc": {"endpoint": f"127.0.0.1:{4317 if output is None else 5678}"},
        "http": {"endpoint": f"127.0.0.1:{4318 if output is None else 1234}"},
    }
    exporter = config["exporters"]["file/traces"]
    # The collector resolves $$ to a literal $, rather than expanding environment variables.
    assert exporter == {
        "path": ("traces.jsonl" if output is None else output).replace("$", "$$"),
        "format": "json",
        "append": True,
        "flush_interval": "1s",
    }
    assert config["service"]["pipelines"]["traces"] == {"receivers": ["otlp"], "exporters": ["file/traces"]}
    assert list(tmp_path.iterdir()) == before and existing.read_text() == "unchanged"


def test_print_config_accepts_existing_output_without_touching_it(tmp_path, monkeypatch, capsys):
    path = tmp_path / "capture.jsonl"
    path.write_text("unchanged")
    monkeypatch.setattr(trace_capture, "run_capture", lambda *a, **kw: pytest.fail("capture must not run"))
    assert main(["trace", "capture", "--print-config", "--output", str(path)]) == 0
    assert yaml.safe_load(capsys.readouterr().out)["exporters"]["file/traces"]["path"] == str(path)
    assert path.read_text() == "unchanged"


@pytest.mark.parametrize(
    "args, exits",
    [
        (["--http-port", "0"], False),
        (["--grpc-port", "65536"], False),
        (["--http-port", "4317"], False),
        (["--grpc-port", "-1"], False),
        (["--http-port", "sensitive-port"], True),
        (["--sensitive-option"], True),
        (["--output", ""], False),
        (["--output", "private\0path"], False),
    ],
)
def test_print_config_rejects_invalid_arguments_safely(args, exits, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid print-config must not access local resources")

    monkeypatch.setattr(trace_capture.shutil, "which", forbidden)
    monkeypatch.setattr(trace_capture, "_ports_available", forbidden)
    monkeypatch.setattr(trace_capture, "_docker", forbidden)
    if exits:
        with pytest.raises(SystemExit) as exc:
            main(["trace", "capture", "--print-config", *args])
        assert exc.value.code == 2
    else:
        assert main(["trace", "capture", "--print-config", *args]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "error" in captured.err.lower()
    assert "sensitive" not in captured.err and "private" not in captured.err


@pytest.mark.parametrize("print_config", [False, True])
def test_unexpected_capture_errors_are_sanitized_even_when_verbose(print_config, monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise RuntimeError("sensitive-path")

    monkeypatch.setattr(trace_capture, "print_capture_config" if print_config else "run_capture", fail)
    args = ["--verb", "trace", "capture", "--output", "private-path"]
    if print_config:
        args.append("--print-config")
    assert main(args) == 2
    out, err = capsys.readouterr()
    assert not out and "error" in err.lower()
    assert "private" not in err and "sensitive" not in err


def test_capture_without_output_retains_argparse_error(monkeypatch, capsys):
    monkeypatch.setattr(trace_capture, "run_capture", lambda *a, **kw: pytest.fail("capture must require output"))
    with pytest.raises(SystemExit) as exc:
        main(["trace", "capture"])
    assert exc.value.code == 2
    assert "error" in capsys.readouterr().err.lower()


def test_graceful_stop_flush_and_minimal_mounts(fake_docker, monkeypatch, capsys):
    docker = fake_docker
    docker.stop_writes = True
    _interrupt_after_start(monkeypatch)
    assert trace_capture.run_capture(str(docker.path), http_port=14318, grpc_port=14317) == 130
    assert [call[0] for call in docker.calls] == ["create", "start", "inspect", "stop", "rm"]
    create = docker.calls[0]
    assert create[-1] == trace_capture.COLLECTOR_IMAGE
    assert "127.0.0.1:14317:4317" in create and "127.0.0.1:14318:4318" in create
    assert "--env" not in create and "-e" not in create
    assert create.count("--mount") == 2
    assert docker.config is not None and not docker.config.exists()
    if os.name == "posix":
        assert docker.path.stat().st_mode & 0o777 == 0o600
    out, err = capsys.readouterr()
    assert TRACE_ID in out and "completeness unknown" in out
    assert "sensitive" not in out + err and str(docker.path) not in out + err
    assert docker.path.read_text() == _record()


@pytest.mark.parametrize("http,grpc", [(0, 1), (65536, 1), (4317, 4317), (1, -1)])
def test_invalid_ports_do_not_create_output(fake_docker, http, grpc):
    assert trace_capture.run_capture(str(fake_docker.path), http_port=http, grpc_port=grpc) == 2
    assert not fake_docker.path.exists() and not fake_docker.calls


def test_removed_byte_limit_flag_does_not_access_resources(fake_docker):
    with pytest.raises(SystemExit) as error:
        main(["trace", "capture", "--output", str(fake_docker.path), "--max-bytes", "10"])
    assert error.value.code == 2
    assert not fake_docker.path.exists() and not fake_docker.calls


def test_non_numeric_port_is_safe(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["trace", "capture", "--output", "private-path", "--http-port", "sensitive-value"])
    assert exc.value.code == 2
    assert "sensitive-value" not in capsys.readouterr().err


def test_occupied_port_is_rejected(fake_docker, monkeypatch):
    monkeypatch.setattr(trace_capture, "_ports_available", _REAL_PORTS_AVAILABLE)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        other = 4317 if port != 4317 else 4318
        assert trace_capture.run_capture(str(fake_docker.path), http_port=port, grpc_port=other) == 2
    assert not fake_docker.path.exists() and not fake_docker.calls


@pytest.mark.parametrize("symlink", [False, True])
def test_existing_output_is_untouched(fake_docker, tmp_path, symlink, capsys):
    target = tmp_path / "existing"
    target.write_text("sensitive-content")
    if symlink:
        fake_docker.path.symlink_to(target)
    else:
        fake_docker.path.write_text("sensitive-content")
    assert trace_capture.run_capture(str(fake_docker.path)) == 2
    assert target.read_text() == "sensitive-content"
    assert fake_docker.path.read_text() == "sensitive-content"
    assert "sensitive" not in capsys.readouterr().err
    assert not fake_docker.calls


@pytest.mark.parametrize("option", [["--append"], ["--overwrite"], ["--image", "collector:test"]])
@pytest.mark.parametrize("print_config", [False, True])
def test_capture_rejects_unneeded_collector_options(fake_docker, option, print_config):
    fake_docker.path.write_text("unchanged")
    command = ["trace", "capture", "-o", str(fake_docker.path), *option]
    if print_config:
        command.append("--print-config")
    with pytest.raises(SystemExit) as exc:
        main(command)
    assert exc.value.code == 2
    assert fake_docker.path.read_text() == "unchanged"
    assert not fake_docker.calls


def test_output_permission_error_is_safe(fake_docker, monkeypatch, capsys):
    def denied(*args, **kwargs):
        raise PermissionError("sensitive-path")

    monkeypatch.setattr(trace_capture.os, "open", denied)
    assert trace_capture.run_capture(str(fake_docker.path)) == 4
    assert "sensitive" not in capsys.readouterr().err and not fake_docker.calls


def test_missing_docker_is_safe(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(trace_capture.shutil, "which", lambda _: None)
    path = tmp_path / "capture"
    assert trace_capture.run_capture(str(path)) == 3
    assert "Docker" in capsys.readouterr().err and not path.exists()


@pytest.mark.parametrize("failure", ["create", "start", "inspect", "unexpected"])
def test_docker_errors_preserve_output_and_clean_owned_container(fake_docker, failure, monkeypatch, capsys):
    fake_docker.fail = failure
    monkeypatch.setattr(trace_capture.time, "sleep", lambda _: None)
    assert trace_capture.run_capture(str(fake_docker.path)) == 3
    assert fake_docker.path.exists()
    assert fake_docker.calls[-1][0] == "rm"
    assert fake_docker.config is not None and not fake_docker.config.exists()
    out, err = capsys.readouterr()
    assert "sensitive" not in out + err


def test_unchanged_file_is_not_reparsed(fake_docker, monkeypatch):
    calls = []
    original = trace_capture.read_trace_file
    monkeypatch.setattr(trace_capture, "read_trace_file", lambda *a, **kw: calls.append(1) or original(*a, **kw))
    polls = 0

    def sleep(seconds):
        nonlocal polls
        if seconds == 0.5:
            polls += 1
            if polls == 4:
                raise KeyboardInterrupt

    monkeypatch.setattr(trace_capture.time, "sleep", sleep)
    assert trace_capture.run_capture(str(fake_docker.path)) == 130
    assert len(calls) == 2  # Once while running, once after the final flush.


def test_startup_interrupt_cleans_up(fake_docker, monkeypatch):
    def interrupt(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(trace_capture.time, "sleep", interrupt)
    assert trace_capture.run_capture(str(fake_docker.path)) == 130
    assert [call[0] for call in fake_docker.calls] == ["create", "start", "stop", "rm"]
    assert fake_docker.path.exists()
    assert fake_docker.config is not None and not fake_docker.config.exists()


def test_interrupt_during_create_removes_only_owned_container(fake_docker, monkeypatch):
    original = fake_docker.__call__

    def docker(*args, **kwargs):
        result = original(*args, **kwargs)
        if args[0] == "create":
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(trace_capture, "_docker", docker)
    assert trace_capture.run_capture(str(fake_docker.path)) == 130
    assert [call[0] for call in fake_docker.calls] == ["create", "inspect", "stop", "rm"]
    assert fake_docker.path.exists()
    assert fake_docker.config is not None and not fake_docker.config.exists()


def test_stop_timeout_still_removes_container(fake_docker, monkeypatch, capsys):
    fake_docker.stop_error = True
    _interrupt_after_start(monkeypatch)
    assert trace_capture.run_capture(str(fake_docker.path)) == 3
    assert fake_docker.calls[-1][0] == "rm" and fake_docker.path.exists()
    assert "private-path" not in capsys.readouterr().err


def test_unowned_container_is_never_removed(fake_docker, monkeypatch):
    original = fake_docker.__call__

    def docker(*args, **kwargs):
        if args[0] == "inspect" and "Labels" in args[2]:
            return subprocess.CompletedProcess(args, 0, "unrelated-owner", "")
        return original(*args, **kwargs)

    fake_docker.fail = "create"
    monkeypatch.setattr(trace_capture, "_docker", docker)
    assert trace_capture.run_capture(str(fake_docker.path)) == 3
    assert all(call[0] != "rm" for call in fake_docker.calls)


@pytest.mark.parametrize("error", [TraceFileError("sensitive-payload"), OSError("sensitive-path")])
def test_reader_error_stops_and_preserves_capture(fake_docker, monkeypatch, capsys, error):
    fake_docker.path.parent.mkdir(exist_ok=True)

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(trace_capture, "read_trace_file", fail)
    monkeypatch.setattr(trace_capture.time, "sleep", lambda _: None)
    assert trace_capture.run_capture(str(fake_docker.path)) == 4
    assert fake_docker.path.exists() and fake_docker.calls[-1][0] == "rm"
    out, err = capsys.readouterr()
    assert "sensitive" not in out + err


@pytest.mark.parametrize("kind", ["records", "spans"])
def test_record_and_span_ceilings_stop_capture(fake_docker, monkeypatch, kind):
    polls = 0

    def sleep(seconds):
        nonlocal polls
        if seconds == 0.5:
            polls += 1
            if polls == 2:
                raise KeyboardInterrupt
            if kind == "records":
                fake_docker.path.write_text(_record() * 3)
            else:
                record = json.loads(_record())
                spans = record["resourceSpans"][0]["scopeSpans"][0]["spans"]
                spans.extend([dict(spans[0]), dict(spans[0])])
                fake_docker.path.write_text(json.dumps(record) + "\n")

    monkeypatch.setattr(trace_capture.time, "sleep", sleep)
    assert trace_capture.run_capture(str(fake_docker.path)) == 130
    assert fake_docker.path.stat().st_size and fake_docker.calls[-1][0] == "rm"


def test_selected_byte_limit_applies_to_capture_and_final_read(fake_docker, monkeypatch, capsys):
    record = _record()
    polls = 0

    def sleep(seconds):
        nonlocal polls
        if seconds == 0.5:
            polls += 1
            if polls == 2:
                raise KeyboardInterrupt
            fake_docker.path.write_text(record)

    monkeypatch.setattr(trace_capture.time, "sleep", sleep)
    assert trace_capture.run_capture(str(fake_docker.path)) == 130
    assert polls == 2 and fake_docker.path.read_text() == record
    assert TRACE_ID in capsys.readouterr().out
    assert TRACE_ID in read_trace_file(fake_docker.path).traces


@pytest.mark.parametrize("cross_during_flush", [False, True])
def test_byte_limit_stops_capture_without_losing_data(fake_docker, monkeypatch, capsys, cross_during_flush):
    record = _record()
    if cross_during_flush:
        fake_docker.stop_append = record
    polls = 0

    def sleep(seconds):
        nonlocal polls
        if seconds == 0.5:
            polls += 1
            if polls == 2:
                raise KeyboardInterrupt
            fake_docker.path.write_text(record if cross_during_flush else record * 2)

    monkeypatch.setattr(trace_capture.time, "sleep", sleep)
    assert trace_capture.run_capture(str(fake_docker.path)) == 130
    assert fake_docker.path.read_text() == record * 2 and fake_docker.calls[-1][0] == "rm"
    assert TRACE_ID in read_trace_file(fake_docker.path).traces
    out, err = capsys.readouterr()
    assert "sensitive" not in out + err


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("HARNESS_EVALS_DOCKER_SMOKE") != "1", reason="Requires an opt-in Docker daemon")
@pytest.mark.parametrize("transport", ["http", "grpc"])
def test_synthetic_instrumented_app_capture_and_score(tmp_path, capsys, transport):
    """Exercise both real collector receivers without external services or user data."""
    import signal
    import sys
    import time

    pytest.importorskip("opentelemetry.sdk.trace")
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    pytest.importorskip("opentelemetry.exporter.otlp.proto.grpc.trace_exporter")
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter as GrpcExporter
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter as HttpExporter
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    def available_port():
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    http_port, grpc_port = available_port(), available_port()
    while grpc_port == http_port:
        grpc_port = available_port()
    capture = tmp_path / "captured.jsonl"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "harness_evals.cli",
            "trace",
            "capture",
            "--output",
            str(capture),
            "--http-port",
            str(http_port),
            "--grpc-port",
            str(grpc_port),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline:
            if process.poll() is not None:
                pytest.fail("Synthetic collector exited before becoming ready")
            try:
                with socket.create_connection(("127.0.0.1", http_port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.fail("Synthetic collector did not become ready")
        endpoint = f"http://127.0.0.1:{http_port}/v1/traces" if transport == "http" else f"127.0.0.1:{grpc_port}"
        exporter = (
            HttpExporter(endpoint=endpoint, timeout=5)
            if transport == "http"
            else GrpcExporter(endpoint=endpoint, insecure=True, timeout=5)
        )
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("synthetic-smoke")
        with tracer.start_as_current_span("invoke_agent") as span:
            trace_id = f"{span.get_span_context().trace_id:032x}"
            span.set_attribute("gen_ai.operation.name", "invoke_agent")
            span.set_attribute("gen_ai.input.messages", json.dumps([{"role": "user", "content": "synthetic question"}]))
            with tracer.start_as_current_span("execute_tool") as tool:
                tool.set_attribute("gen_ai.operation.name", "execute_tool")
                tool.set_attribute("gen_ai.tool.name", "synthetic_tool")
                tool.set_attribute(
                    "gen_ai.input.messages",
                    json.dumps(
                        [
                            {
                                "role": "assistant",
                                "parts": [
                                    {
                                        "type": "tool_call",
                                        "name": "synthetic_tool",
                                        "arguments": {"query": "synthetic question"},
                                    }
                                ],
                            }
                        ]
                    ),
                )
                tool.set_attribute(
                    "gen_ai.output.messages",
                    json.dumps(
                        [
                            {
                                "role": "tool",
                                "parts": [{"type": "tool_call_response", "id": "call-1", "result": "synthetic result"}],
                            }
                        ]
                    ),
                )
            with tracer.start_as_current_span("chat") as chat:
                chat.set_attribute("gen_ai.operation.name", "chat")
                chat.set_attribute(
                    "gen_ai.output.messages", json.dumps([{"role": "assistant", "content": "synthetic answer"}])
                )
        provider.shutdown()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and (not capture.exists() or not capture.stat().st_size):
            if process.poll() is not None:
                pytest.fail("Synthetic collector stopped before writing")
            time.sleep(0.1)
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=30) == 130
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)

    config = {
        "apiVersion": "harness.ai.evals.config/v1alpha1",
        "kind": "AgentEvaluationConfiguration",
        "agent": {"identifier": "synthetic", "name": "Synthetic"},
        "evals": [
            {
                "identifier": "eval",
                "name": "Eval",
                "metricSets": ["metrics.yaml"],
                "monitor": {"scope": "trace", "samplingPercentage": 100},
            }
        ],
    }
    metrics = {
        "identifier": "metrics",
        "name": "Metrics",
        "metrics": [
            {
                "identifier": "response",
                "name": "Response",
                "type": "METRIC_TYPE_HEURISTIC",
                "config": {"kind": "contains", "options": {"negate": True, "forbidden": "not-present"}},
            }
        ],
    }
    (tmp_path / "agent.yaml").write_text(json.dumps(config))
    (tmp_path / "metrics.yaml").write_text(json.dumps(metrics))
    assert main(["trace", "list", "--trace-file", str(capture)]) == 0
    assert trace_id in capsys.readouterr().out
    assert (
        main(
            [
                "trace",
                "eval",
                "--trace-file",
                str(capture),
                "--trace-id",
                trace_id,
                "--eval",
                str(tmp_path / "agent.yaml"),
                "--mode",
                "monitor",
                "--explain",
                "--format",
                "json",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["result"] == "PASS"
    assert result["eval_case"]["input"] == "synthetic question"
    assert result["eval_case"]["output"] == "synthetic answer"
    assert result["eval_case"]["tool_calls"] == [
        {"name": "synthetic_tool", "input": {"query": "synthetic question"}, "output": "synthetic result"}
    ]
    assert {item["classification"] for item in result["adaptation"]["spans"]} >= {
        "agent_root",
        "llm_turn",
        "tool_call",
    }
