"""Local-only trace mapping.

This module does not select datasets, execute plugins, or perform network I/O.
Payloads and authored mapping values are private; only static statuses are safe
for diagnostics. A mapping failure never returns partial evidence.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import site
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from harness_evals.agent_config._dataset_evidence import _Failure as _FileFailure
from harness_evals.agent_config._dataset_evidence import _open_root, _read_regular, _resolve_anchored_target
from harness_evals.agent_config._trace_mapping import _InvalidValue, _pairs, _reject_constant
from harness_evals.agent_config._trace_mapping import _validate_value as _validate_json
from harness_evals.agent_config.loader import AgentConfigError, load_config_yaml

# Only this constant program is executed, under isolated Python without site
# initialization. No authored data is placed in argv, environment, or stderr.
_WORKER = r"""
import json, re, sys

def respond(status, value=None):
    data = json.dumps({"status": status, "value": value}, ensure_ascii=True).encode("ascii")
    sys.stdout.buffer.write(data)

try:
    request = json.load(sys.stdin)
    try:
        pattern = re.compile(request["pattern"], re.DOTALL)
    except (re.error, OverflowError, ValueError, RecursionError):
        respond("invalid_pattern")
    else:
        if not pattern.groupindex:
            respond("invalid_pattern")
        else:
            matches = pattern.finditer(request["input"])
            first = next(matches, None)
            if first is None:
                respond("no_match")
            elif next(matches, None) is not None:
                respond("ambiguous")
            else:
                respond("mapped", first.groupdict())
except BaseException:
    respond("worker_error")
"""

MappingFileStatus = Literal[
    "mapped",
    "invalid_reference",
    "read_error",
    "invalid_mapping",
    "invalid_pattern",
    "missing_input",
    "missing_output",
    "invalid_input",
    "invalid_output",
    "no_match",
    "ambiguous",
    "missing_context",
    "limit_exceeded",
    "timeout",
    "worker_error",
]


@dataclass(frozen=True)
class MappingFileResult:
    """All evidence is private; check status before consuming any value.

    ``context`` is None when not configured and [] when explicitly empty.
    Dataset matching is a request only; callers independently select unique evidence.
    """

    status: MappingFileStatus
    error: str | None = field(default=None, repr=False)
    provenance: Literal["mapping_file"] = "mapping_file"
    input: Any = field(default=None, repr=False)
    output: Any = field(default=None, repr=False)
    context: list[str] | None = field(default=None, repr=False)
    match_dataset_on_input: bool = False
    match_dataset_on: str | None = None


class _MappingFailure(Exception):
    def __init__(self, status: MappingFileStatus) -> None:
        self.status = status


def _schema(doc: dict[str, Any]) -> tuple[str | None, str | None, str | None, bool, list[str] | None, str | None]:
    if doc.keys() - {"input", "output", "context", "expected"}:
        raise _MappingFailure("invalid_mapping")
    inp, out = doc.get("input") or {}, doc.get("output") or {}
    if type(inp) is not dict or inp.keys() - {"pattern"}:
        raise _MappingFailure("invalid_mapping")
    pattern = inp.get("pattern")
    if pattern is not None and (type(pattern) is not str or not pattern):
        raise _MappingFailure("invalid_mapping")
    if type(out) is not dict or out.keys() - {"parse", "to_entries"} or out.get("parse") not in (None, "json"):
        raise _MappingFailure("invalid_mapping")
    entries = out.get("to_entries")
    key = value = None
    if entries is not None:
        if type(entries) is not dict or entries.keys() != {"key", "value"}:
            raise _MappingFailure("invalid_mapping")
        key, value = entries["key"], entries["value"]
        if type(key) is not str or type(value) is not str or not key or not value or key == value:
            raise _MappingFailure("invalid_mapping")
    paths = doc.get("context")
    if isinstance(paths, str):
        paths = [paths]
    if paths is not None:
        if type(paths) is not list:
            raise _MappingFailure("invalid_mapping")
        for path in paths:
            if type(path) is not str or not path:
                raise _MappingFailure("invalid_mapping")
    expected = doc.get("expected") or {}
    if type(expected) is not dict or expected.keys() - {"match_dataset_on"}:
        raise _MappingFailure("invalid_mapping")
    match = expected.get("match_dataset_on")
    if match is not None and (type(match) is not str or match not in {"input", "output"}):
        raise _MappingFailure("invalid_mapping")
    return pattern, key, value, out.get("parse") == "json", paths, match


def _regex(pattern: str, text: str) -> dict[str, Any]:
    request = json.dumps({"pattern": pattern, "input": text}, ensure_ascii=True).encode("ascii")
    worker_env = {}
    # Windows may need SystemRoot for loading system assemblies. Never inherit
    # the rest of the caller's environment.
    if sys.platform == "win32" and os.environ.get("SYSTEMROOT"):
        worker_env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    try:
        process = subprocess.Popen(
            [sys.executable, "-I", "-S", "-c", _WORKER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=worker_env,
            close_fds=True,
        )
    except (OSError, ValueError):
        raise _MappingFailure("worker_error") from None
    try:
        try:
            response, _ = process.communicate(request, timeout=0.75)
        except subprocess.TimeoutExpired:
            raise _MappingFailure("timeout") from None
        except (OSError, ValueError):
            raise _MappingFailure("worker_error") from None
    finally:
        # Also reap on cancellation (KeyboardInterrupt, asyncio cancellation, etc.).
        if process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
        process.wait()
    if process.returncode != 0:
        raise _MappingFailure("worker_error")
    try:
        result = json.loads(response)
        status = result["status"]
        if status in {"invalid_pattern", "limit_exceeded", "no_match", "ambiguous", "worker_error"}:
            raise _MappingFailure(status)
        if status != "mapped" or type(result["value"]) is not dict:
            raise _MappingFailure("worker_error")
        return result["value"]
    except (ValueError, KeyError, TypeError, RecursionError):
        raise _MappingFailure("worker_error") from None


def _bounded_json(value: Any) -> None:
    try:
        _validate_json(value)
        json.dumps(value, ensure_ascii=True, allow_nan=False)
    except (_InvalidValue, ValueError, TypeError, OverflowError, RecursionError):
        raise _MappingFailure("invalid_output") from None


def _output(value: Any, key: str | None, entry_value: str | None, *, parse_json: bool) -> Any:
    if parse_json and type(value) is str:
        try:
            value = json.loads(value, object_pairs_hook=_pairs, parse_constant=_reject_constant)
        except (ValueError, _InvalidValue, OverflowError, RecursionError):
            raise _MappingFailure("invalid_output") from None
    _bounded_json(value)
    if key is None or type(value) is not dict:
        return copy.deepcopy(value)
    entries = [{key: name, entry_value: child} for name, child in value.items()]
    _bounded_json(entries)
    return copy.deepcopy(entries)


def _jsonpath_values(paths: list[str], document: Any) -> list[Any]:
    program = r"""
import json, site, sys
if sys.argv[1]:
    existing = set(sys.path)
    site.addsitedir(sys.argv[1])
    added = [path for path in sys.path if path not in existing]
    sys.path[:] = [path for path in sys.path if path in existing]
    system_sites = set(site.getsitepackages())
    position = next((i for i, path in enumerate(sys.path) if path in system_sites), len(sys.path))
    sys.path[position:position] = added
from jsonpath_ng.ext import parse
try:
    request = json.load(sys.stdin)
    result = []
    for path in request["paths"]:
        for match in parse(path).find(request["document"]):
            result.append(match.value)
    print(json.dumps({"status": "mapped", "values": result}, ensure_ascii=True))
except Exception:
    sys.exit(1)
"""
    try:
        request = json.dumps({"paths": paths, "document": document}, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError):
        raise _MappingFailure("invalid_output") from None
    user_site = (site.getusersitepackages() or "") if site.ENABLE_USER_SITE else ""
    try:
        process = subprocess.run(
            [sys.executable, "-I", "-c", program, user_site],
            input=request,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={},
            timeout=2,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise _MappingFailure("timeout") from None
    except (OSError, ValueError):
        raise _MappingFailure("worker_error") from None
    if process.returncode != 0:
        raise _MappingFailure("invalid_mapping")
    try:
        response = json.loads(process.stdout)
        if response.get("status") == "limit_exceeded":
            raise _MappingFailure("limit_exceeded")
        if response.get("status") != "mapped" or not isinstance(response.get("values"), list):
            raise _MappingFailure("worker_error")
        return response["values"]
    except (ValueError, RecursionError):
        raise _MappingFailure("worker_error") from None


def _context(paths: list[str] | None, mapped_input: Any, output: Any) -> list[str] | None:
    if paths is None:
        return None
    values = _jsonpath_values(paths, {"input": mapped_input, "output": output})
    return [value if isinstance(value, str) else json.dumps(value, ensure_ascii=True) for value in values]


def map_trace_from_file(
    root: Path,
    declaring_file: Path,
    reference: str,
    adapted_input: Any,
    adapted_output: Any,
    *,
    input_observed: bool,
    output_observed: bool,
    root_fd: int | None = None,
) -> MappingFileResult:
    """Map already-adapted evidence using one source-root-relative file.

    Presence flags must be exactly True for any evidence being transformed.
    A configured input pattern requires a string; output parsing accepts JSON.
    This synchronous call starts a child process and can block up to its
    wall timeout. This is not an OS sandbox. With
    ``root_fd``, ``root`` and ``declaring_file`` must be canonical paths
    established under that descriptor; the caller retains ownership of it.
    """
    owned_root = root_fd is None
    if owned_root:
        try:
            root, root_fd = _open_root(root)
        except _FileFailure as failure:
            return MappingFileResult("read_error", error=str(failure))
    assert root_fd is not None
    try:
        try:
            target, file_fd = _resolve_anchored_target(
                root,
                declaring_file,
                reference,
                root_fd,
                missing_is_read_error=not owned_root,
                source_is_canonical=not owned_root,
            )
            try:
                content = _read_regular(root, target, root_fd=root_fd, file_fd=file_fd)
            finally:
                os.close(file_fd)
        except _FileFailure as failure:
            status = failure.status if failure.status == "invalid_reference" else "read_error"
            return MappingFileResult(status, error=str(failure) if status == "read_error" else None)
    finally:
        if owned_root and root_fd != -1:
            os.close(root_fd)
    try:
        try:
            doc = load_config_yaml(content.decode("utf-8"))
        except (AgentConfigError, UnicodeError):
            raise _MappingFailure("invalid_mapping") from None
        pattern, key, value, parse_json, paths, match_dataset = _schema(doc)
        mapped_input = adapted_input if input_observed is True else None
        mapped_output = adapted_output if output_observed is True else None
        if pattern is not None:
            if mapped_input is None:
                raise _MappingFailure("missing_input")
            if type(mapped_input) is not str:
                raise _MappingFailure("invalid_input")
            mapped_input = _regex(pattern, mapped_input)
        if parse_json or key is not None:
            if mapped_output is None:
                raise _MappingFailure("missing_output")
            mapped_output = _output(mapped_output, key, value, parse_json=parse_json)
        context = _context(paths, mapped_input, mapped_output)
        return MappingFileResult(
            "mapped",
            input=mapped_input,
            output=mapped_output,
            context=context,
            match_dataset_on_input=match_dataset == "input",
            match_dataset_on=match_dataset,
        )
    except _MappingFailure as failure:
        return MappingFileResult(failure.status)
