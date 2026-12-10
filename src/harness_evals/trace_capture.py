"""Capture local OTLP traces with an optional Docker collector."""

from __future__ import annotations

import contextlib
import csv
import io
import os
import shutil
import signal
import socket
import stat as stat_module
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import yaml

from harness_evals.importers.trace_file import TRUNCATED_RECORD, TraceFileError, TraceFileReadError, read_trace_file

COLLECTOR_IMAGE = (
    "otel/opentelemetry-collector-contrib:0.163.2@"
    "sha256:7f22d2a6748110ffb6a59bc0df448bccbf501cdb667d610ede4c61d3863d5849"
)
_LABEL = "harness-evals.capture"
_CONFIG = """\
receivers:
  otlp:
    protocols:
      grpc:
        endpoint: 0.0.0.0:4317
      http:
        endpoint: 0.0.0.0:4318
exporters:
  file/traces:
    path: /capture/traces.jsonl
    format: json
    append: true
    flush_interval: 1s
service:
  telemetry:
    logs:
      level: warn
  pipelines:
    traces:
      receivers: [otlp]
      exporters: [file/traces]
"""


def _valid_ports(http_port: int, grpc_port: int) -> bool:
    return 1 <= http_port <= 65535 and 1 <= grpc_port <= 65535 and http_port != grpc_port


def print_capture_config(output: str | None, *, http_port: int = 4318, grpc_port: int = 4317) -> int:
    """Print a standalone collector configuration without accessing local resources."""
    if not _valid_ports(http_port, grpc_port):
        print("Error: choose distinct HTTP and gRPC ports between 1 and 65535.", file=sys.stderr)
        return 2
    path = "traces.jsonl" if output is None else output
    if not path or "\0" in path:
        print("Error: choose a valid collector output path.", file=sys.stderr)
        return 2
    config = {
        "receivers": {
            "otlp": {
                "protocols": {
                    "grpc": {"endpoint": f"127.0.0.1:{grpc_port}"},
                    "http": {"endpoint": f"127.0.0.1:{http_port}"},
                }
            }
        },
        "exporters": {
            # The collector expands environment references even in quoted YAML.
            "file/traces": {"path": path.replace("$", "$$"), "format": "json", "append": True, "flush_interval": "1s"}
        },
        "service": {
            "telemetry": {"logs": {"level": "warn"}},
            "pipelines": {"traces": {"receivers": ["otlp"], "exporters": ["file/traces"]}},
        },
    }
    try:
        sys.stdout.write(yaml.safe_dump(config, sort_keys=False, allow_unicode=False))
    except (OSError, UnicodeError, ValueError, yaml.YAMLError):
        print("Error: unable to print collector configuration.", file=sys.stderr)
        return 2
    return 0


def _docker(*args: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    # The Docker client may use its normal connection configuration; no host
    # environment variables are forwarded into the collector container.
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout, check=False)


def _mount(source: Path, destination: str, *, readonly: bool = False) -> str:
    """Encode Docker's CSV mount syntax, including paths containing commas."""
    stream = io.StringIO(newline="")
    csv.writer(stream, lineterminator="").writerow(
        ["type=bind", f"src={source}", f"dst={destination}", *(["readonly"] if readonly else [])]
    )
    return stream.getvalue()


def _ports_available(http_port: int, grpc_port: int) -> bool:
    sockets: list[socket.socket] = []
    try:
        for port in (http_port, grpc_port):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sockets.append(sock)
            sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        for sock in sockets:
            sock.close()


def _report_traces(path: Path, seen: set[str], *, final: bool = False) -> None:
    capture = read_trace_file(path)
    for trace_id in capture.traces:
        if trace_id not in seen:
            print(f"Observed trace ID: {trace_id} (completeness unknown)", flush=True)
            seen.add(trace_id)
    if final and TRUNCATED_RECORD in capture.warnings:
        print("Warning: an incomplete final record was ignored; the capture is preserved.", file=sys.stderr)


def _report_read_error(error: Exception) -> None:
    if isinstance(error, TraceFileReadError):
        detail = f": {error}"
    elif isinstance(error, OSError):
        detail = f": {error.strerror or type(error).__name__}"
    else:
        detail = ""
    print(f"Error: unable to read capture{detail}. Capture is preserved.", file=sys.stderr)


def run_capture(
    output: str,
    *,
    http_port: int = 4318,
    grpc_port: int = 4317,
) -> int:
    """Run until interrupted; return 2 for input, 3 for Docker, 4 for file errors."""
    if not _valid_ports(http_port, grpc_port):
        print("Error: choose distinct HTTP and gRPC ports between 1 and 65535.", file=sys.stderr)
        return 2
    if shutil.which("docker") is None:
        print(
            "Error: Docker is required for capture; install and start Docker, or use your own collector.",
            file=sys.stderr,
        )
        return 3
    if not _ports_available(http_port, grpc_port):
        print("Error: an OTLP port is unavailable on 127.0.0.1; choose different ports.", file=sys.stderr)
        return 2

    try:
        path = Path(output).absolute()
        flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags, 0o600)
        try:
            if not stat_module.S_ISREG(os.fstat(descriptor).st_mode):
                raise OSError("output is not a regular file")
        finally:
            os.close(descriptor)
    except FileExistsError:
        print("Error: output already exists; choose a new file. Existing files are never modified.", file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        detail = error.strerror if isinstance(error, OSError) and error.strerror else type(error).__name__
        print(f"Error: unable to create output: {detail}", file=sys.stderr)
        return 4

    name = f"harness-evals-capture-{uuid.uuid4().hex}"
    token = uuid.uuid4().hex
    created = False
    attempted = False
    result = 0
    seen: set[str] = set()
    directory = None
    try:
        directory = tempfile.TemporaryDirectory(prefix="harness-evals-collector-")
        config = Path(directory.name) / "config.yaml"
        config.write_text(_CONFIG, encoding="utf-8")
        # The container reads the file as the invoking user on POSIX.
        os.chmod(config, 0o600)
        user = ["--user", f"{os.getuid()}:{os.getgid()}"] if hasattr(os, "getuid") else []
        attempted = True
        create = _docker(
            "create",
            "--name",
            name,
            "--label",
            f"{_LABEL}={token}",
            *user,
            "-p",
            f"127.0.0.1:{grpc_port}:4317",
            "-p",
            f"127.0.0.1:{http_port}:4318",
            "--mount",
            _mount(path, "/capture/traces.jsonl"),
            "--mount",
            _mount(config, "/etc/otelcol-contrib/config.yaml", readonly=True),
            COLLECTOR_IMAGE,
            timeout=300,
        )
        if create.returncode != 0:
            print("Error: Docker could not create the collector; check Docker and image access.", file=sys.stderr)
            result = 3
        else:
            created = True
            if _docker("start", name).returncode != 0:
                print(
                    "Error: Docker could not start the collector; check Docker, port availability, and file sharing.",
                    file=sys.stderr,
                )
                result = 3
            else:
                time.sleep(1)
                state = _docker("inspect", "-f", "{{.State.Running}}", name)
                if state.returncode != 0 or state.stdout.strip() != "true":
                    print(
                        "Error: collector did not remain running; check Docker and file permissions.", file=sys.stderr
                    )
                    result = 3
                else:
                    print(f"Capturing OTLP on 127.0.0.1: HTTP {http_port}, gRPC {grpc_port}.", flush=True)
                    print("Press Ctrl-C to stop and flush. Trace completeness is unknown.", flush=True)
                    last_change = None
                    try:
                        while True:
                            time.sleep(0.5)
                            stat = path.stat()
                            change = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
                            if change != last_change:
                                _report_traces(path, seen)
                                last_change = change
                            state = _docker("inspect", "-f", "{{.State.Running}}", name)
                            if state.returncode != 0 or state.stdout.strip() != "true":
                                print(
                                    "Error: collector stopped unexpectedly; check Docker and file permissions.",
                                    file=sys.stderr,
                                )
                                result = 3
                                break
                    except KeyboardInterrupt:
                        print("Stopping collector and flushing traces...", flush=True)
                        result = 130
                    except (OSError, TraceFileError) as error:
                        _report_read_error(error)
                        result = 4
    except KeyboardInterrupt:
        print("Capture interrupted; the output is preserved.", file=sys.stderr)
        result = 130
    except (OSError, subprocess.SubprocessError):
        print(
            "Error: Docker or local file access failed; check Docker and permissions. Capture is preserved.",
            file=sys.stderr,
        )
        result = 3
    except Exception:
        # Never expose paths, Docker output, telemetry, or exception text.
        print("Error: capture failed; check Docker and local file permissions. Capture is preserved.", file=sys.stderr)
        result = 3
    finally:
        # A second Ctrl-C must not interrupt the bounded stop/remove sequence.
        previous_handler = None
        # Signals can only be configured from the main thread.
        with contextlib.suppress(ValueError):
            previous_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            if attempted:
                try:
                    # Never remove an unrelated container if creation failed.
                    if not created:
                        owner = _docker("inspect", "-f", '{{index .Config.Labels "harness-evals.capture"}}', name)
                        created = owner.returncode == 0 and owner.stdout.strip() == token
                        if owner.returncode != 0:
                            print(f"Check Docker for possible leftover container {name}.", file=sys.stderr)
                except (OSError, subprocess.SubprocessError):
                    print(f"Error: check Docker for possible leftover container {name}.", file=sys.stderr)
                    result = 3
                if created:
                    try:
                        stopped = _docker("stop", "-t", "15", name, timeout=30)
                        if stopped.returncode == 0:
                            try:
                                _report_traces(path, seen, final=True)
                            except Exception as error:
                                _report_read_error(error)
                                result = 4
                        elif result in (0, 130):
                            print(
                                "Error: collector could not be stopped gracefully; capture may be incomplete.",
                                file=sys.stderr,
                            )
                            result = 3
                    except (OSError, subprocess.SubprocessError):
                        print(
                            "Error: collector could not be stopped gracefully; capture may be incomplete.",
                            file=sys.stderr,
                        )
                        result = 3
                    try:
                        removed = _docker("rm", "-f", name)
                        if removed.returncode != 0:
                            raise subprocess.SubprocessError
                    except (OSError, subprocess.SubprocessError):
                        print(
                            f"Error: collector cleanup failed; remove container {name} using Docker.", file=sys.stderr
                        )
                        result = 3
        finally:
            if directory is not None:
                try:
                    directory.cleanup()
                except OSError:
                    print("Error: temporary collector configuration could not be removed.", file=sys.stderr)
                    result = 3
            if previous_handler is not None:
                signal.signal(signal.SIGINT, previous_handler)
    return result
