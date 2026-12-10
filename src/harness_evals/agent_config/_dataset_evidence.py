"""Private, local-only dataset evidence selection for trace previews.

Rows are caller-owned sensitive data. Diagnostics and provenance never contain
file names, selectors, authored keys, or payload values. This is deliberately
stricter than the general dataset loaders: no fallback IDs, external references,
partial files, or silently skipped rows are accepted.
"""

from __future__ import annotations

import json
import math
import os
import stat
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any, Literal
from urllib.parse import urlsplit

from harness_evals.agent_config import agent_evaluation_configuration_pb2 as pb
from harness_evals.core.types import ToolCall

_OPEN_SUPPORTS_DIR_FD = os.open in os.supports_dir_fd

DatasetEvidenceStatus = Literal[
    "selected",
    "unobserved_input",
    "invalid_input",
    "invalid_selector",
    "invalid_reference",
    "read_error",
    "unsupported_format",
    "invalid_dataset",
    "limit_exceeded",
    "not_found",
    "input_mismatch",
    "ambiguous",
]


@dataclass(frozen=True)
class DatasetEvidence:
    """Safe status and coordinates; ``item`` is sensitive, unmodified authored data.

    Check key presence on ``item`` to distinguish absent values from explicit
    null or empty values. The row index is one-based, excluding blank JSONL lines.
    """

    status: DatasetEvidenceStatus
    format: Literal["json", "jsonl"] | None = None
    row_index: int | None = None
    item: dict[str, Any] | None = field(default=None, repr=False)
    error: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class DatasetToolExpectations:
    values: dict[str, list[str] | list[ToolCall] | None] = field(default_factory=dict, repr=False)
    invalid_tool_calls: bool = False


class _Failure(Exception):
    def __init__(self, status: DatasetEvidenceStatus, detail: str | None = None) -> None:
        super().__init__(detail or status)
        self.status = status


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _Failure("invalid_dataset")
        result[key] = value
    return result


def _invalid_constant(_value: str) -> None:
    raise _Failure("invalid_dataset")


def _check_json(value: Any, *, references: bool) -> None:
    pending = [value]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if type(current) in (dict, list):
            if id(current) in seen:
                continue
            seen.add(id(current))
        if type(current) is dict:
            if any(type(key) is not str for key in current):
                raise _Failure("invalid_dataset")
            pending.extend(current.keys())
            pending.extend(current.values())
        elif type(current) is list:
            pending.extend(current)
        elif type(current) is str:
            try:
                current.encode("utf-8")
            except UnicodeError:
                raise _Failure("invalid_dataset") from None
            if references and current.startswith(("$file:", "$data:")):
                raise _Failure("invalid_dataset")
        elif type(current) is float:
            if not math.isfinite(current):
                raise _Failure("invalid_dataset")
        elif current is not None and type(current) not in (bool, int):
            raise _Failure("invalid_dataset")


def _file_error(error: Exception) -> str:
    return error.strerror if isinstance(error, OSError) and error.strerror else type(error).__name__


def _same_file(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)


def _supports_anchored_open() -> bool:
    return all(hasattr(os, name) for name in ("O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK")) and _OPEN_SUPPORTS_DIR_FD


def _open_root(root: Path) -> tuple[Path, int]:
    """Capture a canonical root and an owned directory fd, or fail closed.

    Call before resolving any references. The caller must close the returned fd.
    """
    try:
        if not _supports_anchored_open():
            resolved = root.resolve(strict=True)
            if not resolved.is_dir():
                raise _Failure("read_error", f"Not a directory: {root}")
            return resolved, -1
        identity = os.stat(root)
        if not stat.S_ISDIR(identity.st_mode):
            raise _Failure("read_error")
        resolved_root = root.resolve(strict=True)
        descriptor = os.open(resolved_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if not _same_file(identity, os.fstat(descriptor)):
                raise _Failure("read_error")
        except BaseException:
            os.close(descriptor)
            raise
        return resolved_root, descriptor
    except (OSError, ValueError, RuntimeError, TypeError, NotImplementedError) as error:
        raise _Failure("read_error", _file_error(error)) from None


def _anchored_path(root: Path, target: Path, root_fd: int) -> Path:
    """Resolve in-root symlinks using only the captured directory descriptor."""
    if root_fd == -1:
        try:
            resolved = target.resolve(strict=True)
            if not resolved.is_relative_to(root) or not resolved.is_file():
                raise _Failure("invalid_reference")
            return resolved
        except (OSError, RuntimeError, ValueError) as error:
            raise _Failure("read_error", _file_error(error)) from None
    links = 0
    while True:
        try:
            parts = target.relative_to(root).parts
        except ValueError:
            raise _Failure("invalid_reference") from None
        if not parts:
            raise _Failure("invalid_reference")
        directories = [os.dup(root_fd)]
        names: list[str] = []
        try:
            for index, part in enumerate(parts):
                if part == "..":
                    if not names:
                        raise _Failure("invalid_reference")
                    names.pop()
                    os.close(directories.pop())
                    continue
                directory = directories[-1]
                identity = os.stat(part, dir_fd=directory, follow_symlinks=False)
                if stat.S_ISLNK(identity.st_mode):
                    links += 1
                    if links > 40:
                        raise _Failure("invalid_reference")
                    link = os.readlink(part, dir_fd=directory)
                    if not _same_file(identity, os.stat(part, dir_fd=directory, follow_symlinks=False)):
                        raise _Failure("read_error")
                    base = root.joinpath(*names)
                    target = (Path(link) if os.path.isabs(link) else base / link).joinpath(*parts[index + 1 :])
                    break
                if index < len(parts) - 1:
                    if not stat.S_ISDIR(identity.st_mode):
                        raise _Failure("invalid_reference")
                    next_directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                    try:
                        if not _same_file(identity, os.fstat(next_directory)):
                            raise _Failure("read_error")
                    except BaseException:
                        os.close(next_directory)
                        raise
                    directories.append(next_directory)
                    names.append(part)
                elif stat.S_ISREG(identity.st_mode):
                    return root.joinpath(*names, part)
                else:
                    raise _Failure("invalid_reference")
            else:
                raise _Failure("invalid_reference")
        finally:
            for descriptor in reversed(directories):
                os.close(descriptor)


def _resolve_anchored_target(
    root: Path,
    declaring_file: Path,
    reference: str,
    root_fd: int,
    *,
    missing_is_read_error: bool = False,
    source_is_canonical: bool = False,
) -> tuple[Path, int]:
    """Resolve and pin a relative file; the caller owns the returned file fd."""
    try:
        if (
            not isinstance(reference, str)
            or not reference
            or "\\" in reference
            or "\x00" in reference
            or Path(reference).is_absolute()
            or PureWindowsPath(reference).drive
            or urlsplit(reference).scheme
        ):
            raise _Failure("invalid_reference")
        source = declaring_file if source_is_canonical else declaring_file.resolve(strict=True)
        if not source.is_absolute() or ".." in source.parts or not source.is_relative_to(root):
            raise _Failure("invalid_reference")
        if not source_is_canonical and not source.is_file():
            raise _Failure("invalid_reference")
        target = _anchored_path(root, source.parent / reference, root_fd)
        return target, _open_regular(root, target, root_fd)
    except FileNotFoundError as error:
        raise _Failure("read_error" if missing_is_read_error else "invalid_reference", _file_error(error)) from None
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError, NotImplementedError) as error:
        raise _Failure("read_error" if missing_is_read_error else "invalid_reference", _file_error(error)) from None


def _open_regular(root: Path, target: Path, root_fd: int) -> int:
    """Select a regular file by anchored, verified opens; return an owned fd."""
    if root_fd == -1:
        try:
            resolved = target.resolve(strict=True)
            if not resolved.is_relative_to(root) or not resolved.is_file():
                raise _Failure("invalid_reference")
            return os.open(resolved, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        except (OSError, ValueError, RuntimeError) as error:
            raise _Failure("read_error", _file_error(error)) from None
    try:
        if not root.is_absolute() or ".." in root.parts:
            raise _Failure("read_error")
        parts = target.relative_to(root).parts
        if not parts or any(part in ("", ".", "..") for part in parts):
            raise _Failure("read_error")
        directory = os.dup(root_fd)
        try:
            if not stat.S_ISDIR(os.fstat(directory).st_mode):
                raise _Failure("read_error")
            for part in parts[:-1]:
                identity = os.stat(part, dir_fd=directory, follow_symlinks=False)
                if not stat.S_ISDIR(identity.st_mode):
                    raise _Failure("read_error")
                next_directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                try:
                    if not _same_file(identity, os.fstat(next_directory)):
                        raise _Failure("read_error")
                except BaseException:
                    os.close(next_directory)
                    raise
                os.close(directory)
                directory = next_directory
            identity = os.stat(parts[-1], dir_fd=directory, follow_symlinks=False)
            if not stat.S_ISREG(identity.st_mode):
                raise _Failure("read_error")
            descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            try:
                opened = os.fstat(descriptor)
                if not stat.S_ISREG(opened.st_mode) or not _same_file(identity, opened):
                    raise _Failure("read_error")
            except BaseException:
                os.close(descriptor)
                raise
            return descriptor
        finally:
            os.close(directory)
    except (OSError, ValueError, IndexError, RuntimeError, TypeError, AttributeError, NotImplementedError) as error:
        raise _Failure("read_error", _file_error(error)) from None


def _read_regular(root: Path, target: Path, *, root_fd: int | None = None, file_fd: int | None = None) -> bytes:
    """Read a regular file; supplied descriptors remain caller-owned.

    Pass the canonical root and fd from _open_root before resolving references.
    To pin a selection, pass the file fd returned by _resolve_anchored_target.
    The three-argument form captures the root only at read time.
    """
    owned_root = root_fd is None and file_fd is None
    if owned_root:
        root, root_fd = _open_root(root)
    owned_file = file_fd is None
    try:
        if owned_file:
            assert root_fd is not None
            file_fd = _open_regular(root, target, root_fd)
        assert file_fd is not None
        try:
            if not stat.S_ISREG(os.fstat(file_fd).st_mode):
                raise _Failure("read_error")
            with os.fdopen(file_fd, "rb", closefd=False) as stream:
                data = stream.read()
        except (OSError, ValueError, TypeError, OverflowError, NotImplementedError) as error:
            raise _Failure("read_error", _file_error(error)) from None
        return data
    finally:
        if owned_file and file_fd is not None:
            os.close(file_fd)
        if owned_root and root_fd is not None and root_fd != -1:
            os.close(root_fd)


def _loads(data: bytes) -> Any:
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_invalid_constant)
    except (UnicodeError, ValueError, RecursionError, OverflowError):
        raise _Failure("invalid_dataset") from None


_FIELDS = frozenset(
    {
        "id",
        "input",
        "expected",
        "expected_output",
        "context",
        "tags",
        "metadata",
        "expected_tools",
        "expectedTools",
        "expected_tool_calls",
        "expectedToolCalls",
        "comments",
        "sort_order",
        "sortOrder",
        "precomputed_output",
        "output",
    }
)
_ALIASES = (
    ("expected", "expected_output"),
    ("expected_tools", "expectedTools"),
    ("expected_tool_calls", "expectedToolCalls"),
    ("sort_order", "sortOrder"),
)


def _validate_rows(rows: Any) -> list[dict[str, Any]]:
    if type(rows) is not list:
        raise _Failure("invalid_dataset")
    _check_json(rows, references=True)
    ids: set[str] = set()
    duplicate = False
    for row in rows:
        if type(row) is not dict or row.keys() - _FIELDS or "input" not in row:
            raise _Failure("invalid_dataset")
        if type(row["input"]) not in (str, dict, list):
            raise _Failure("invalid_dataset")
        if any(left in row and right in row for left, right in _ALIASES):
            raise _Failure("invalid_dataset")
        for key in ("expected", "expected_output"):
            if key in row and row[key] is not None and type(row[key]) not in (str, dict, list):
                raise _Failure("invalid_dataset")
        if "id" in row:
            identifier = row["id"]
            if type(identifier) is not str or not identifier:
                raise _Failure("invalid_dataset")
            duplicate |= identifier in ids
            ids.add(identifier)
        if "context" in row and row["context"] is not None:
            context = row["context"]
            if type(context) is not dict and not (type(context) is list and all(type(v) is str for v in context)):
                raise _Failure("invalid_dataset")
        if "tags" in row and row["tags"] is not None:
            tags = row["tags"]
            if not (
                (type(tags) is dict and all(type(k) is str and type(v) is str for k, v in tags.items()))
                or (type(tags) is list and all(type(v) is str for v in tags))
            ):
                raise _Failure("invalid_dataset")
        for key in ("expected_tools", "expectedTools"):
            if (
                key in row
                and row[key] is not None
                and (type(row[key]) is not list or any(type(v) is not str for v in row[key]))
            ):
                raise _Failure("invalid_dataset")
        for key in ("expected_tool_calls", "expectedToolCalls"):
            if (
                key in row
                and row[key] is not None
                and (type(row[key]) is not list or any(type(v) is not dict for v in row[key]))
            ):
                raise _Failure("invalid_dataset")
        if "metadata" in row and row["metadata"] is not None and type(row["metadata"]) is not dict:
            raise _Failure("invalid_dataset")
        if "comments" in row and type(row["comments"]) is not str:
            raise _Failure("invalid_dataset")
        for key in ("sort_order", "sortOrder"):
            if key in row and (type(row[key]) is not int or not 0 <= row[key] < 2**32):
                raise _Failure("invalid_dataset")
    if duplicate:
        raise _Failure("ambiguous")
    return rows


def _same_json(left: Any, right: Any) -> bool:
    pending = [(left, right)]
    while pending:
        left, right = pending.pop()
        if type(left) is not type(right):
            return False
        if type(left) is dict:
            if left.keys() != right.keys():
                return False
            pending.extend((value, right[key]) for key, value in left.items())
        elif type(left) is list:
            if len(left) != len(right):
                return False
            pending.extend(zip(left, right, strict=True))
        elif left != right:
            return False
    return True


def select_dataset_evidence(
    root: Path,
    declaring_file: Path,
    dataset: pb.Dataset,
    observed_input: Any,
    *,
    input_observed: bool,
    row_id: str | None = None,
    match_field: str = "input",
    root_fd: int | None = None,
) -> DatasetEvidence:
    """Read one referenced local dataset and select only uniquely agreeing evidence.

    ``input_observed`` must be explicitly true even for an empty observed value.
    JSON is an array of rows; JSONL is one row per nonblank line. Duplicate IDs
    invalidate selection globally. No row data is returned on any failure.
    With ``root_fd``, ``root`` and ``declaring_file`` must be canonical paths
    established under that descriptor; the caller retains ownership of it.
    """
    if input_observed is not True:
        return DatasetEvidence("unobserved_input")
    if type(match_field) is not str or match_field not in {"input", "output"}:
        return DatasetEvidence("invalid_selector")
    if row_id is not None and (type(row_id) is not str or not row_id):
        return DatasetEvidence("invalid_selector")
    try:
        _check_json(observed_input, references=False)
    except _Failure:
        return DatasetEvidence("invalid_input")
    if not isinstance(dataset, pb.Dataset):
        return DatasetEvidence("invalid_reference")
    owned_root = root_fd is None
    if owned_root:
        try:
            root, root_fd = _open_root(root)
        except _Failure as failure:
            return DatasetEvidence("read_error", error=str(failure))
    assert root_fd is not None
    try:
        try:
            target, file_fd = _resolve_anchored_target(
                root,
                declaring_file,
                dataset.items_path,
                root_fd,
                missing_is_read_error=not owned_root,
                source_is_canonical=not owned_root,
            )
        except _Failure as failure:
            return DatasetEvidence(failure.status, error=str(failure) if failure.status == "read_error" else None)
        try:
            suffix = target.suffix.lower()
            if suffix not in (".json", ".jsonl"):
                return DatasetEvidence("unsupported_format")
            format_name: Literal["json", "jsonl"] = "json" if suffix == ".json" else "jsonl"
            try:
                data = _read_regular(root, target, root_fd=root_fd, file_fd=file_fd)
            except _Failure as failure:
                return DatasetEvidence(failure.status, format_name, error=str(failure))
        finally:
            os.close(file_fd)
    finally:
        if owned_root and root_fd != -1:
            os.close(root_fd)
    try:
        if format_name == "json":
            rows = _loads(data)
        else:
            lines = data.split(b"\n")
            if lines[-1] == b"":
                lines.pop()
            rows = [_loads(line) for line in lines if line.strip()]
        rows = _validate_rows(rows)
        if row_id is not None:
            candidates = [(index, row) for index, row in enumerate(rows, 1) if row.get("id") == row_id]
            if not candidates:
                return DatasetEvidence("not_found", format_name)
            index, row = candidates[0]
            if match_field not in row or not _same_json(row[match_field], observed_input):
                return DatasetEvidence("input_mismatch", format_name)
        else:
            candidates = [
                (index, row)
                for index, row in enumerate(rows, 1)
                if match_field in row and _same_json(row[match_field], observed_input)
            ]
            if not candidates:
                return DatasetEvidence("not_found", format_name)
            if len(candidates) != 1:
                return DatasetEvidence("ambiguous", format_name)
            index, row = candidates[0]
        return DatasetEvidence("selected", format_name, index, row)
    except _Failure as failure:
        return DatasetEvidence(failure.status, format_name)


def dataset_tool_expectations(selected: DatasetEvidence) -> DatasetToolExpectations:
    """Convert selected tool expectations; report invalid calls without authored values."""
    if selected.status != "selected" or selected.item is None:
        return DatasetToolExpectations()
    row = selected.item
    result: dict[str, list[str] | list[ToolCall] | None] = {}
    for canonical, alias in (("expected_tools", "expectedTools"), ("expected_tool_calls", "expectedToolCalls")):
        key = canonical if canonical in row else alias
        if key not in row:
            continue
        value = deepcopy(row[key])
        if canonical == "expected_tool_calls" and value is not None:
            try:
                calls = [ToolCall.from_dict(call) for call in value]
            except (KeyError, TypeError):
                return DatasetToolExpectations(result, invalid_tool_calls=True)
            if any(
                type(call.name) is not str
                or (call.input is not None and type(call.input) is not dict)
                or (call.output is not None and type(call.output) not in (str, dict))
                for call in calls
            ):
                return DatasetToolExpectations(result, invalid_tool_calls=True)
            value = calls
        result[canonical] = value
    return DatasetToolExpectations(result)
