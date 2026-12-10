from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from harness_evals.agent_config import _mapping_file as mapping
from harness_evals.agent_config import agent_evaluation_configuration_pb2 as pb
from harness_evals.agent_config._dataset_evidence import select_dataset_evidence

pytestmark = pytest.mark.unit

_PATTERN = r'Extract incident fields from this description:\s*"(?P<description>.*)"\s*Rules:'
_PROMPT = 'Extract incident fields from this description:\n"private\nincident"\nRules: act'


@pytest.fixture
def source(tmp_path: Path) -> Path:
    source = tmp_path / "agent.yaml"
    source.write_text("agent", encoding="utf-8")
    _write(source, _document())
    return source


def _document() -> dict:
    return {
        "input": {"pattern": _PATTERN},
        "output": {"parse": "json", "to_entries": {"key": "fieldId", "value": "suggestedValue"}},
        "context": ["$.input.description"],
        "expected": {"match_dataset_on": "input"},
    }


def _write(source: Path, document: dict) -> None:
    (source.parent / "mapping.yaml").write_text(yaml.safe_dump(document), encoding="utf-8")


def _map(source: Path, input_value: object = _PROMPT, output: object = '{"title":"issue","severity":2}', **kw: object):
    options = {"input_observed": True, "output_observed": True} | kw
    return mapping.map_trace_from_file(source.parent, source, "mapping.yaml", input_value, output, **options)


@pytest.mark.parametrize("document", [float("nan"), float("inf"), b"not-json"])
def test_jsonpath_rejects_unserializable_document(document: object) -> None:
    with pytest.raises(mapping._MappingFailure) as error:
        mapping._jsonpath_values(["$.output"], {"output": document})
    assert error.value.status == "invalid_output"


def test_jsonpath_rejects_cyclic_document() -> None:
    document: list[object] = []
    document.append(document)
    with pytest.raises(mapping._MappingFailure) as error:
        mapping._jsonpath_values(["$"], document)
    assert error.value.status == "invalid_output"


def test_prototype_mapping_and_dataset_selection_are_separate(source: Path) -> None:
    result = _map(source)
    assert result.status == "mapped"
    assert result.provenance == "mapping_file" and result.match_dataset_on_input
    assert result.input == {"description": "private\nincident"}
    assert result.output == [
        {"fieldId": "title", "suggestedValue": "issue"},
        {"fieldId": "severity", "suggestedValue": 2},
    ]
    assert result.context == ["private\nincident"]
    assert "private" not in repr(result) and "issue" not in repr(result) and "fieldId" not in repr(result)
    rows = [{"id": "one", "input": result.input, "expected": "reference"}]
    (source.parent / "data.json").write_text(json.dumps(rows), encoding="utf-8")
    dataset = pb.Dataset(items_path="data.json")

    def select(value: object):
        return select_dataset_evidence(source.parent, source, dataset, value, input_observed=True)

    assert select(result.input).status == "selected"
    assert select({"description": "different"}).status == "not_found"
    rows.append({"id": "two", "input": result.input})
    (source.parent / "data.json").write_text(json.dumps(rows), encoding="utf-8")
    assert select(result.input).status == "ambiguous"


def test_already_parsed_object_is_copied_and_empty_values_are_observed(source: Path) -> None:
    output = {"title": {"nested": []}}
    result = _map(source, 'Extract incident fields from this description: "" Rules:', output)
    assert result.status == "mapped" and result.input == {"description": ""} and result.context == [""]
    output["title"]["nested"].append("changed")
    assert result.output == [{"fieldId": "title", "suggestedValue": {"nested": []}}]
    assert _map(source, output={}).output == []
    assert _map(source, output="{}").output == []
    assert _map(source, output="[]").output == []
    assert _map(source, input_value="").status == "no_match"
    assert _map(source, output="").status == "invalid_output"
    assert _map(source, input_observed=False).status == "missing_input"
    assert _map(source, output_observed=False).status == "missing_output"
    assert _map(source, input_value=None).status == "missing_input"
    assert _map(source, output=None).status == "missing_output"


def test_context_presence_and_missing_paths(source: Path) -> None:
    doc = _document()
    del doc["context"]
    del doc["expected"]
    _write(source, doc)
    result = _map(source)
    assert result.status == "mapped" and result.context is None and not result.match_dataset_on_input
    doc["context"] = []
    _write(source, doc)
    assert _map(source).context == []
    doc["context"] = ["$.input.no_such_field"]
    _write(source, doc)
    result = _map(source)
    assert result.status == "mapped" and result.context == []
    doc["context"] = ["$.input"]
    _write(source, doc)
    assert json.loads(_map(source).context[0]) == {"description": "private\nincident"}
    doc["input"]["pattern"] = r"\A(?P<description>x)?end\Z"
    doc["context"] = ["$.input.description"]
    _write(source, doc)
    assert _map(source, "end").context == ["null"]
    del doc["context"]
    _write(source, doc)
    assert _map(source, "end").input == {"description": None}


@pytest.mark.parametrize(
    ("path", "status", "context"),
    [
        ("$..input", "mapped", ['{"description": "private\\nincident"}']),
        ("$.input.*", "mapped", ["private\nincident"]),
        ("$.input[0]", "invalid_mapping", None),
        ("$.input.description[0]", "mapped", ["p"]),
        ("$.other.x", "mapped", []),
    ],
)
def test_jsonpath_context_selection(source: Path, path: str, status: str, context: list[str] | None) -> None:
    doc = _document()
    doc["context"] = [path]
    _write(source, doc)
    result = _map(source)
    assert result.status == status and result.context == context


@pytest.mark.parametrize(
    "change",
    [
        {"output": {"parse": "yaml", "to_entries": {"key": "k", "value": "v"}}},
        {"output": {"parse": "json", "to_entries": {"key": "same", "value": "same"}}},
        {"input": {"pattern": _PATTERN, "transform": "plugin"}},
        {"plugin": "secret"},
    ],
)
def test_unsupported_transforms_fail_closed(source: Path, change: dict) -> None:
    doc = _document() | change
    _write(source, doc)
    result = _map(source)
    assert result.status == "invalid_mapping" and result.input is None
    assert "secret" not in repr(result)


@pytest.mark.parametrize(
    ("pattern", "text", "status"),
    [
        ("(?P<secret>", "secret", "invalid_pattern"),
        ("plain", "plain", "invalid_pattern"),
        (r"(?P<x>yes)", "no", "no_match"),
        (r"(?P<x>yes)", "yes yes", "ambiguous"),
    ],
)
def test_regex_failure_has_no_fallback(source: Path, pattern: str, text: str, status: str) -> None:
    doc = _document()
    doc["input"]["pattern"] = pattern
    _write(source, doc)
    result = _map(source, text)
    assert result.status == status and result.input is None and result.output is None
    assert "secret" not in repr(result)


@pytest.mark.parametrize(
    "output",
    [
        "{",
        "null",
        "1",
        '{"x":NaN}',
        '{"x":1e999}',
        '{"x":1,"x":2}',
        '{"x":"\\ud800"}',
        {"x": float("inf")},
        {1: "x"},
        {"x": object()},
    ],
)
def test_invalid_json_never_returns_partial_values(source: Path, output: object) -> None:
    result = _map(source, output=output)
    assert result.status == "invalid_output" and result.input is None and result.output is None
    assert "private" not in repr(result)


def test_optional_mapping_transforms_and_extended_jsonpath(source: Path) -> None:
    _write(source, {"output": {"parse": "json"}, "context": "$.output.items[?(@.ok == true)].name"})
    result = _map(
        source, input_value="original", output='{"items":[{"ok":true,"name":"yes"},{"ok":false,"name":"no"}]}'
    )
    assert result.status == "mapped"
    assert result.input == "original"
    assert result.output == {"items": [{"ok": True, "name": "yes"}, {"ok": False, "name": "no"}]}
    assert result.context == ["yes"]
    _write(source, {"expected": {"match_dataset_on": "output"}, "context": None})
    result = _map(source, input_value="original", output="raw")
    assert result.status == "mapped" and result.match_dataset_on == "output"
    assert result.input == "original" and result.output == "raw" and result.context is None


def test_large_mappings_and_invalid_yaml(source: Path) -> None:
    value = "x" * (256 * 1024 + 1)
    _write(source, {"input": {"pattern": r"\A(?P<value>.*)\Z"}, "output": {"parse": "json"}})
    result = _map(source, value, json.dumps({"x": "a" * (1024 * 1024 + 1)}))
    assert result.status == "mapped" and result.input == {"value": value}
    assert len(result.output["x"]) == 1024 * 1024 + 1
    _write(source, {"output": {"to_entries": {"key": "k", "value": "v"}}})
    assert len(_map(source, output={str(i): 1 for i in range(4097)}).output) == 4097
    for content in (b"input: [", b"input: secret\ninput: other", b"\xff"):
        (source.parent / "mapping.yaml").write_bytes(content)
        result = _map(source)
        assert result.status == "invalid_mapping" and "secret" not in repr(result)


def test_path_escapes_and_regular_file_guard(source: Path, tmp_path: Path) -> None:
    outside = tmp_path.parent / (tmp_path.name + "-outside.yaml")
    outside.write_text(yaml.safe_dump(_document()), encoding="utf-8")
    (tmp_path / "escape.yaml").symlink_to(outside)
    for reference in (str(outside), "../" + outside.name, "escape.yaml", "https://example.test/secret", "missing"):
        result = mapping.map_trace_from_file(
            tmp_path, source, reference, _PROMPT, "{}", input_observed=True, output_observed=True
        )
        assert result.status == "invalid_reference" and reference not in repr(result)
    (tmp_path / "safe.yaml").symlink_to(tmp_path / "mapping.yaml")
    result = mapping.map_trace_from_file(
        tmp_path, source, "safe.yaml", _PROMPT, "{}", input_observed=True, output_observed=True
    )
    assert result.status == "mapped"
    with patch.object(mapping, "_read_regular", side_effect=mapping._FileFailure("read_error")):
        assert _map(source).status == "read_error"


def test_file_swap_after_resolution_uses_pinned_file(source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    outside = source.parent.parent / (source.parent.name + "-race.yaml")
    outside.write_text(yaml.safe_dump(_document()), encoding="utf-8")
    original = mapping._read_regular

    def swap(root: Path, target: Path, **kwargs: int) -> bytes:
        target.rename(target.with_name("saved.yaml"))
        target.symlink_to(outside)
        return original(root, target, **kwargs)

    monkeypatch.setattr(mapping, "_read_regular", swap)
    assert _map(source).status == "mapped"


def test_caller_root_fd_survives_root_swap(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    source = root / "agent.yaml"
    source.write_text("agent", encoding="utf-8")
    _write(source, _document())
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "mapping.yaml").write_text("input: outside-secret", encoding="utf-8")
    resolved_root, root_fd = mapping._open_root(root)
    try:
        root.rename(tmp_path / "original")
        root.symlink_to(outside, target_is_directory=True)
        with patch.object(mapping, "_open_root", side_effect=AssertionError("root reopened")):
            result = mapping.map_trace_from_file(
                resolved_root,
                source,
                "mapping.yaml",
                _PROMPT,
                "{}",
                input_observed=True,
                output_observed=True,
                root_fd=root_fd,
            )
        assert result.status == "mapped" and result.input == {"description": "private\nincident"}
        assert os.fstat(root_fd)
    finally:
        os.close(root_fd)


def test_regex_timeout_and_no_secret_in_diagnostics(source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    doc = _document()
    doc["input"]["pattern"] = r"(?P<private>(a+)+)$"
    _write(source, doc)
    original = subprocess.Popen
    children = []

    def track(*args, **kwargs):
        child = original(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(mapping.subprocess, "Popen", track)
    result = _map(source, "a" * 5000 + "!private")
    assert result.status == "timeout" and result.input is None
    assert children[0].poll() is not None
    assert "private" not in repr(result)


def test_named_groups_and_context_are_not_size_limited(source: Path) -> None:
    doc = _document()
    doc["input"]["pattern"] = "".join(f"(?P<g{i}>)" for i in range(65))
    doc["context"] = []
    _write(source, doc)
    assert _map(source, "").status == "mapped"
    doc["input"]["pattern"] = r"\A(?=(?P<x>.*))(?P<y>.*)\Z"
    _write(source, doc)
    assert _map(source, "a" * (256 * 1024 + 1)).status == "mapped"
    doc["input"]["pattern"] = r"\A(?P<x>.*)\Z"
    doc["context"] = ["$.input.x"] * 17
    _write(source, doc)
    assert _map(source, "a" * (256 * 1024 + 1)).status == "mapped"


def test_missing_nofollow_file_primitives_use_portable_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "mapping.yaml"
    target.write_bytes(b"mapping")
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    assert mapping._read_regular(tmp_path, target) == b"mapping"


def test_worker_failure_returns_only_static_status(source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args, **kwargs):
        raise OSError("private process error")

    monkeypatch.setattr(mapping.subprocess, "Popen", fail)
    result = _map(source)
    assert result.status == "worker_error" and "private" not in repr(result)


def test_worker_has_no_private_argv_or_inherited_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAPPING_TEST_SECRET", "private-environment-secret")
    worker = """import json, os, sys
json.load(sys.stdin)
sys.stdout.write(json.dumps({"status": "mapped", "value": {"description": os.getenv("MAPPING_TEST_SECRET", "absent")}}))
"""
    monkeypatch.setattr(mapping, "_WORKER", worker)
    original = subprocess.Popen
    seen = []

    def checked(*args, **kwargs):
        seen.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(mapping.subprocess, "Popen", checked)
    result = mapping._regex(_PATTERN, _PROMPT)
    assert result == {"description": "absent"}
    worker_env = seen[0][1]["env"]
    assert set(worker_env) <= ({"SYSTEMROOT"} if sys.platform == "win32" else set())
    assert "MAPPING_TEST_SECRET" not in worker_env and seen[0][1]["close_fds"] is True
    argv = seen[0][0][0]
    assert argv[:4] == [sys.executable, "-I", "-S", "-c"]
    assert all("private" not in str(arg) and "incident" not in str(arg) for arg in argv[1:])


def test_worker_is_killed_and_waited_on_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    class Process:
        killed = False
        waited = False

        def communicate(self, *args, **kwargs):
            raise KeyboardInterrupt

        def poll(self):
            return None

        def kill(self):
            self.killed = True

        def wait(self):
            self.waited = True

    process = Process()
    monkeypatch.setattr(mapping.subprocess, "Popen", lambda *args, **kwargs: process)
    with pytest.raises(KeyboardInterrupt):
        mapping._regex(_PATTERN, _PROMPT)
    assert process.killed and process.waited


@pytest.mark.parametrize("without_resource", [False, True])
def test_worker_runs_and_times_out_without_platform_resource_limits(
    monkeypatch: pytest.MonkeyPatch, without_resource: bool
) -> None:
    if without_resource:
        # A fresh isolated interpreter sees the same ImportError as Windows.
        worker = mapping._WORKER.replace(
            "        import resource", "        sys.modules['resource'] = None\n        import resource"
        )
        monkeypatch.setattr(mapping, "_WORKER", worker)
    assert mapping._regex(r"\A(?P<description>.*)\Z", "ok") == {"description": "ok"}
    original = subprocess.Popen
    children = []

    def track(*args, **kwargs):
        child = original(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(mapping.subprocess, "Popen", track)
    with pytest.raises(mapping._MappingFailure) as failure:
        mapping._regex(r"(?P<x>(a+)+)$", "a" * 5000 + "!")
    assert failure.value.status == "timeout"
    assert children[0].poll() is not None
