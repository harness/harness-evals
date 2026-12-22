"""Local, fail-closed preview of selected trace monitor or test metrics."""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import ipaddress
import json
import logging
import math
import os
import posixpath
import site
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import asdict, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, get_args
from urllib.parse import urlsplit

from harness_evals._async_compat import _run_async
from harness_evals.adapters.trace import (
    SpanType,
    _preview_output,
    classify_span,
    explain_preview_trace_adaptation,
    extract_span_subtree,
    normalize_span,
    spans_to_eval_case_with_evidence_presence,
)
from harness_evals.agent_config import (
    AgentConfigError,
    decode_agent_configuration,
    decode_metric_set,
    load_config_yaml,
    resolve_metric_set_references,
    resolve_monitor_metrics,
    validate_selected_monitor_configuration,
)
from harness_evals.agent_config import agent_evaluation_configuration_pb2 as pb
from harness_evals.agent_config._compare_modes import compare_resolved_modes
from harness_evals.agent_config._dataset_evidence import (
    _anchored_path,
    _file_error,
    _open_regular,
    _open_root,
    _read_regular,
    _resolve_anchored_target,
    dataset_tool_expectations,
    select_dataset_evidence,
)
from harness_evals.agent_config._dataset_evidence import (
    _Failure as _FileFailure,
)
from harness_evals.agent_config._mapping_file import _jsonpath_values, map_trace_from_file
from harness_evals.agent_config._mapping_file import _MappingFailure as _MappingFileFailure
from harness_evals.agent_config._trace_mapping import map_selected_trace_fields
from harness_evals.agent_config.monitor_validation import (
    _AGENT_CONFIG_API_VERSION,
    MonitorValidationError,
    _check_known_fields,
    _selected_input,
)
from harness_evals.agent_config.test_metric_resolution import resolve_test_metrics
from harness_evals.applicability import applicability_for_inputs
from harness_evals.catalog import _build_registry
from harness_evals.core.metric import EvaluationMode, MetricInput, MetricInputs, OnlineScope
from harness_evals.core.runner import a_evaluate
from harness_evals.core.score import Score
from harness_evals.importers.trace_file import (
    CONFLICTING_SPAN,
    TRUNCATED_RECORD,
    TraceFileError,
    TraceFileReadError,
    TraceSelectionError,
    read_trace_file,
    select_trace,
)
from harness_evals.metrics.factory import (
    _LEGACY_HEURISTIC_OPTIONS,
    _heuristic_registry,
    _llm_metric_registry,
    build_metric,
    heuristic_options_schema,
    normalize_metric_config,
)
from harness_evals.validation import (
    ConfiguredMetricContract,
    EvidenceRequirement,
    ValidationContext,
    ValidationResult,
    describe_configured_metric,
    resolve_metric_contract,
    validate_metric,
)
from harness_evals.validation.contracts import _constructor_parameters
from harness_evals.validation.types import ReasonCode, ValidationReason

_CONTEXT = ValidationContext(mode=EvaluationMode.ONLINE, scope=OnlineScope.TRACE, available_resources=frozenset())
_TEST_CONTEXT = ValidationContext(mode=EvaluationMode.OFFLINE, available_resources=frozenset())


def _json_bytes(value: Any) -> str:
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


class _PreviewInputError(ValueError):
    pass


class _PreviewExecutionError(Exception):
    pass


def _yaml_file(root: Path, path: Path, root_fd: int, *, file_fd: int | None = None) -> dict[str, Any]:
    try:
        data = _read_regular(root, path, root_fd=root_fd, file_fd=file_fd)
        return load_config_yaml(data.decode("utf-8"))
    except _FileFailure as failure:
        raise _PreviewExecutionError(f"Unable to read configuration file: {failure}") from None
    except UnicodeError:
        raise _PreviewInputError("Invalid configuration file encoding.") from None
    except AgentConfigError:
        raise _PreviewInputError("Invalid configuration file.") from None


def _config_yaml(root: Path, source: Path, reference: str, root_fd: int) -> dict[str, Any]:
    try:
        target, file_fd = _resolve_anchored_target(
            root, source, reference, root_fd, missing_is_read_error=True, source_is_canonical=True
        )
    except _FileFailure as failure:
        if failure.status == "invalid_reference":
            raise _PreviewInputError("Configuration invalid: invalid_reference.") from None
        raise _PreviewExecutionError(f"Unable to read configuration file: {failure}") from None
    try:
        return _yaml_file(root, target, root_fd, file_fd=file_fd)
    finally:
        os.close(file_fd)


def _metric_set_for_preview(raw: dict[str, Any], output_paths: dict[str, str]) -> pb.MetricSet:
    entries = raw.get("metrics")
    if isinstance(entries, list):
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            path = entry.pop("outputPath", None)
            if path is not None:
                label = entry.get("identifier")
                if not isinstance(label, str) or not isinstance(path, str) or not path:
                    raise _PreviewInputError("Invalid metric output path.")
                output_paths[label] = path
    return decode_metric_set(raw)


def _load_monitor(
    root: Path,
    source: Path,
    root_fd: int,
    raw: dict[str, Any],
    evaluation_id: str | None,
    *,
    comparison_only: bool = False,
) -> tuple[str, tuple[Any, ...]]:
    try:
        agent_path = source.relative_to(root).as_posix()
        if evaluation_id is None:
            evals = raw.get("evals")
            if not isinstance(evals, list) or len(evals) != 1 or not isinstance(evals[0], dict):
                raise _PreviewInputError("Specify --eval-id when the file does not contain exactly one evaluation.")
            evaluation_id = evals[0].get("identifier")
            if not isinstance(evaluation_id, str) or not evaluation_id.strip():
                raise _PreviewInputError("The evaluation needs an identifier; specify --eval-id.")
        selected = decode_agent_configuration(_selected_input(raw, evaluation_id)).evals[0]
        if not comparison_only and selected.monitor.scope != pb.MONITOR_SCOPE_TRACE:
            raise _PreviewInputError("Only trace-scope monitors are supported; Group preview is not implemented.")
        refs = resolve_metric_set_references(selected, "monitor")
        if not refs or len(refs) > 100:
            raise _PreviewInputError("Select between 1 and 100 monitor metric-set references.")
        sets = {}
        ordered = []
        output_paths: dict[str, str] = {}
        for ref in refs:
            relative = posixpath.normpath(posixpath.join(posixpath.dirname(agent_path), ref))
            item = _metric_set_for_preview(_config_yaml(root, source, ref, root_fd), output_paths)
            sets[relative] = item
            ordered.append(item)
        validate_selected_monitor_configuration(
            raw, evaluation_id=evaluation_id, agent_path=agent_path, metric_sets=sets
        )
        return evaluation_id, tuple(
            replace(item, output_path=output_paths.get(item.label))
            for item in resolve_monitor_metrics(selected, ordered)
        )
    except OSError:
        raise _PreviewExecutionError("Unable to read configuration file.") from None
    except ValueError as exc:
        if isinstance(exc, _PreviewInputError):
            raise
        if isinstance(exc, MonitorValidationError):
            raise _PreviewInputError(f"Monitor configuration invalid: {exc.code} ({exc.path}).") from None
        if isinstance(exc, AgentConfigError):
            raise _PreviewInputError(f"Configuration invalid: {exc.code}.") from None
        raise _PreviewInputError("Unable to load the selected monitor configuration.") from None


def _load_test(
    root: Path, source: Path, root_fd: int, raw: dict[str, Any], evaluation_id: str | None
) -> tuple[tuple[Any, ...], pb.Dataset, Path, Path]:
    """Resolve selected test configuration without reading the dataset or monitor."""
    try:
        _check_known_fields(raw, pb.AgentEvaluationConfiguration, "configuration")
        evals = raw.get("evals")
        if not isinstance(evals, list):
            raise _PreviewInputError("Select exactly one evaluation.")
        if evaluation_id is None:
            if len(evals) != 1 or not isinstance(evals[0], dict):
                raise _PreviewInputError("Specify --eval-id when the file does not contain exactly one evaluation.")
            evaluation_id = evals[0].get("identifier")
        if not isinstance(evaluation_id, str) or not evaluation_id.strip():
            raise _PreviewInputError("The evaluation needs an identifier; specify --eval-id.")
        matches = [item for item in evals if isinstance(item, dict) and item.get("identifier") == evaluation_id]
        if len(matches) != 1:
            raise _PreviewInputError("Select exactly one evaluation.")
        ev = matches[0]
        _check_known_fields(ev, pb.Evaluation, "evals[]")
        test = ev.get("test")
        if not isinstance(test, dict):
            raise _PreviewInputError("An explicit test configuration is required.")
        # Ignore monitor-only settings and references, even if they are malformed.
        selected = {key: ev[key] for key in ("identifier", "name", "test") if key in ev}
        if not (test.get("metricSets") or test.get("metric_sets")):
            selected.update({key: ev[key] for key in ("metricSets", "metric_sets") if key in ev})
        for key in ("metricSettings", "metric_settings", "llmSettings", "llm_settings"):
            if key in ev:
                settings = ev[key]
                selected[key] = (
                    {
                        label: {
                            field: value
                            for field, value in item.items()
                            if field
                            not in (
                                "monitorOverrideThreshold",
                                "monitor_override_threshold",
                                "monitorOverrideLlmConfig",
                                "monitor_override_llm_config",
                            )
                        }
                        if isinstance(item, dict)
                        else item
                        for label, item in settings.items()
                    }
                    if isinstance(settings, dict)
                    else settings
                )
        agent = raw.get("agent")
        data = {key: raw[key] for key in ("apiVersion", "api_version", "kind") if key in raw}
        if isinstance(agent, dict):
            _check_known_fields(agent, pb.Agent, "agent")
            data["agent"] = {key: agent[key] for key in ("identifier", "name") if key in agent}
        data["evals"] = [selected]
        config = decode_agent_configuration(data)
        chosen = config.evals[0]
        if (
            config.api_version != _AGENT_CONFIG_API_VERSION
            or config.kind != "AgentEvaluationConfiguration"
            or not config.HasField("agent")
            or not config.agent.identifier
            or not config.agent.name
            or not chosen.name
            or not chosen.test.HasField("dataset")
            or not chosen.test.dataset.items_path.strip()
        ):
            raise _PreviewInputError("The selected test configuration is incomplete.")
        refs = resolve_metric_set_references(chosen, "test")
        if not refs or len(refs) > 100:
            raise _PreviewInputError("Select between 1 and 100 test metric-set references.")
        output_paths: dict[str, str] = {}
        sets = [_metric_set_for_preview(_config_yaml(root, source, ref, root_fd), output_paths) for ref in refs]
        metrics = tuple(
            replace(item, output_path=output_paths.get(item.label)) for item in resolve_test_metrics(chosen, sets)
        )
        if not metrics or any(not item.metrics for item in sets):
            raise _PreviewInputError("The selected test metric sets must contain metrics.")
        if any(item.type == "heuristic" and not item.config().get("kind") for item in metrics):
            raise _PreviewInputError("Heuristic metric configuration requires a kind.")
        return metrics, chosen.test.dataset, root, source
    except OSError:
        raise _PreviewExecutionError("Unable to read configuration file.") from None
    except ValueError as exc:
        if isinstance(exc, _PreviewInputError):
            raise
        raise _PreviewInputError("Unable to load the selected test configuration.") from None


def _mapping_reference(args: argparse.Namespace, root: Path, source: Path) -> tuple[Path, Path, str]:
    """Convert the cwd-selected path without following a replacement root."""
    try:
        target = Path(os.path.abspath(args.trace_mapping))
        root_argument = Path(os.path.abspath(args.source_root)) if args.source_root else root
        if target.is_relative_to(root_argument):
            target = root / target.relative_to(root_argument)
        if not target.is_relative_to(root):
            raise _PreviewInputError("Trace mapping must be inside the source root.")
        return root, source, os.path.relpath(target, source.parent).replace(os.sep, "/")
    except (OSError, ValueError, RuntimeError):
        raise _PreviewInputError("Trace mapping must be inside the source root.") from None


def _ensure_builtin_factory(kind: str, *, judge: bool = False) -> None:
    # Check the same plugin-free factory path used for construction.
    registry = _llm_metric_registry(builtins_only=True) if judge else _heuristic_registry(builtins_only=True)
    builtin = _build_registry().get(kind)
    if builtin is None or registry.get(kind) is not builtin:
        raise _PreviewExecutionError("The metric factory does not contain the reviewed built-in.")


def _normalize_integer_options(kind: str, options: dict[str, Any]) -> None:
    """Recover integral protobuf Struct numbers without accepting fractions or booleans."""
    cls = _build_registry().get(kind)
    if cls is None:
        return
    parameters = _constructor_parameters(cls)
    aliases = _LEGACY_HEURISTIC_OPTIONS.get(kind)
    for name, value in options.items():
        canonical = aliases[1] if aliases and name == aliases[0] else name
        annotation = parameters.get(canonical)
        types = set(get_args(annotation)) if get_args(annotation) else {annotation}
        if (
            types - {type(None)} == {int}
            and type(value) is float
            and math.isfinite(value)
            and value.is_integer()
            and abs(value) < 2**53
        ):
            options[name] = int(value)


def _normalize(kind: str, config: dict[str, Any]) -> dict[str, Any]:
    # Do not silently accept envelope fields whose hosted behavior this preview
    # has not reviewed. The threshold is resolved separately by the compiler.
    if set(config) - {"kind", "options", "threshold"}:
        raise _PreviewInputError("Unsupported metric configuration fields.")
    options = config.get("options")
    if options is not None and type(options) is not dict:
        raise _PreviewInputError("Metric options must be a mapping.")
    options = dict(options or {})
    _normalize_integer_options(kind, options)
    if "threshold" in options:
        raise _PreviewInputError("Put the metric threshold outside options.")
    schema = heuristic_options_schema(kind, builtins_only=True)
    if schema is None:
        raise _PreviewInputError("Metric options are not supported.")
    legacy = {"latency": "max_ms", "token_cost": "max_tokens", "cost_efficiency": "max_cost_usd"}.get(kind)
    if legacy and "max_value" in options:
        # Hosted normalization favors the canonical option on collision.
        if legacy in options:
            options.pop("max_value")
        elif kind == "token_cost" and (type(options["max_value"]) is not int or options["max_value"] < 100):
            raise _PreviewInputError("Ambiguous token_cost max_value; use max_tokens.")
    allowed = set(schema["properties"]) | ({"max_value"} if legacy else set())
    if set(options) - allowed:
        raise _PreviewInputError("Unsupported metric options.")
    return normalize_metric_config("heuristic", {**config, "options": options}, builtins_only=True)


def _gateway_url() -> str:
    from harness_evals.llm.harness_gateway import resolve_gateway_base_url

    direct = os.environ.get("LLM_GATEWAY_BASE_URL")
    raw = direct or os.environ.get("HARNESS_BASE_URL")
    if not raw:
        raise _PreviewExecutionError("Set LLM_GATEWAY_BASE_URL or HARNESS_BASE_URL for the intended gateway.")

    def validate(value: str) -> None:
        try:
            if any(ord(char) <= 32 or ord(char) == 127 or char in "\\\\?#" for char in value):
                raise ValueError
            parsed = urlsplit(value)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None:
                raise ValueError
            if parsed.password is not None or parsed.query or parsed.fragment:
                raise ValueError
            _ = parsed.port  # Reject malformed or out-of-range ports.
            if parsed.scheme == "http":
                try:
                    loopback = ipaddress.ip_address(parsed.hostname).is_loopback
                except ValueError:
                    loopback = parsed.hostname.lower() == "localhost"
                if not loopback:
                    raise ValueError
        except ValueError:
            raise _PreviewExecutionError("Invalid gateway URL; use HTTPS or HTTP on local loopback only.") from None

    validate(raw)
    url = direct.rstrip("/") if direct else resolve_gateway_base_url()
    if not url:
        raise _PreviewExecutionError("Set an intended gateway base URL.")
    validate(url)
    if not urlsplit(url).path.rstrip("/").endswith("/v1"):
        raise _PreviewExecutionError("Gateway base URL must end in /v1.")
    return url


def _judge_config(config: dict[str, Any]) -> tuple[dict[str, Any], str | None, str | None]:
    fields = {
        "kind",
        "options",
        "threshold",
        "llm_config",
        "criteria",
        "rubric",
        "prompt_instructions",
        "allowed_topics",
        "role_description",
        "metadata",
    }
    if set(config) - fields:
        raise _PreviewInputError("Unsupported judge configuration fields.")
    options = config.get("options", {})
    if type(options) is not dict or set(options) & (fields - {"kind", "options", "threshold", "llm_config"}) & set(
        config
    ):
        raise _PreviewInputError("Unsupported or duplicate judge options.")
    judge = config.get("llm_config")
    model = connector = None
    if "llm_config" in config:
        if type(judge) is not dict or set(judge) - {"connector_ref", "model"}:
            raise _PreviewInputError("Unsupported judge configuration.")
        connector = judge.get("connector_ref")
        if type(connector) is not str or not connector.strip():
            raise _PreviewInputError("Invalid judge configuration.")
        if "model" in judge:
            model = judge["model"]
            if type(model) is not str or not model.strip() or model != model.strip():
                raise _PreviewInputError("Invalid configured judge model.")
    factory_config = {key: value for key, value in config.items() if key not in {"threshold", "llm_config"}}
    metadata = factory_config.get("metadata", {})
    if not isinstance(metadata, dict):
        raise _PreviewInputError("Judge metadata must be a mapping.")
    metadata = dict(metadata)
    if model is not None:
        metadata["model"] = model
    if connector and "provider" not in metadata:
        metadata["provider"] = "harness_gateway"
    factory_config["metadata"] = metadata
    return factory_config, model, connector


@contextlib.contextmanager
def _quiet_metric_execution(has_code: bool) -> Iterator[None]:
    previous_disable = logging.root.manager.disable
    logging.disable(sys.maxsize)
    try:
        with contextlib.ExitStack() as stack:
            if has_code:
                output = stack.enter_context(open(os.devnull, "w"))
                stack.enter_context(contextlib.redirect_stdout(output))
                stack.enter_context(contextlib.redirect_stderr(output))
            yield
    finally:
        logging.disable(previous_disable)


async def _score(case: Any, metric: Any) -> Any:
    # a_evaluate represents all BaseExceptions as error scores. Capture
    # cancellation and interrupts separately so they are never swallowed.
    original = metric.a_measure
    interrupted: list[BaseException] = []

    async def measure(value: Any) -> Any:
        try:
            return await original(value)
        except BaseException as exc:
            if not isinstance(exc, Exception):
                interrupted.append(exc)
            raise

    metric.a_measure = measure
    scores = await a_evaluate(case, [metric])
    if interrupted:
        raise interrupted[0]
    return scores[0] if scores else None


# Regexes in metric and JSON Schema evidence can be pathological. Run the SDK
# scorer in a disposable process so timeouts and cancellation stop the work.
_REGEX_SCORE_WORKER = """
import asyncio, importlib.util, json, site, sys
if sys.argv[2]:
    existing = set(sys.path)
    site.addsitedir(sys.argv[2])
    added = [path for path in sys.path if path not in existing]
    sys.path[:] = [path for path in sys.path if path in existing]
    system_sites = set(site.getsitepackages())
    position = next((i for i, path in enumerate(sys.path) if path in system_sites), len(sys.path))
    sys.path[position:position] = added
# Load the same SDK as the parent without adding its parent directory to sys.path.
# This also supports source/editable installs without trusting PYTHONPATH or cwd.
spec = importlib.util.spec_from_file_location('harness_evals', sys.argv[1] + '/__init__.py',
                                              submodule_search_locations=[sys.argv[1]])
module = importlib.util.module_from_spec(spec)
sys.modules['harness_evals'] = module
spec.loader.exec_module(module)
from harness_evals.core.eval_case import EvalCase
from harness_evals.metrics.factory import build_metric
request = json.load(sys.stdin)
def check(metric_type, config):
    if metric_type == 'composite':
        for child in config['metrics']:
            check(child['type'], child['config'])
    elif metric_type != 'heuristic':
        raise ValueError('Only built-in heuristics are supported')
check(request['type'], request['config'])
metric = build_metric(request['type'], request['config'], threshold=request['threshold'],
                      allow_code_loading=False, builtins_only=True)
case = EvalCase.from_dict(request['case'])
score = asyncio.run(metric.a_measure(case))
print(json.dumps(None if score is None else score.value, allow_nan=False))
"""


async def _score_regex_metric(
    case: Any, config: dict[str, Any], threshold: float, *, metric_type: str = "heuristic"
) -> Score | None:
    case_data = {"input": case.input, "output": case.output, **case.to_dict()}
    payload = json.dumps(
        {"type": metric_type, "config": config, "threshold": threshold, "case": case_data},
        ensure_ascii=True,
        allow_nan=False,
        default=_json_bytes,
    ).encode("ascii")
    # -I ignores cwd and PYTHONPATH. Restore only the parent's enabled user
    # site; installed site packages and their .pth files are trusted.
    user_site = (site.getusersitepackages() or "") if site.ENABLE_USER_SITE else ""
    env = {"SYSTEMROOT": os.environ["SYSTEMROOT"]} if os.name == "nt" and "SYSTEMROOT" in os.environ else {}
    with tempfile.TemporaryDirectory(prefix="harness-evals-worker-") as cwd:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-c",
            _REGEX_SCORE_WORKER,
            str(Path(__file__).resolve().parent),
            user_site,
            cwd=cwd,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(payload), timeout=5)
        except BaseException:
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
            await process.wait()
            raise
    if process.returncode != 0:
        raise _PreviewExecutionError("Metric execution failed.")
    value = json.loads(stdout)
    return None if value is None else Score(name=config.get("kind", metric_type), value=value, threshold=threshold)


def _declared_contract(kind: str, inputs: MetricInputs) -> ConfiguredMetricContract:
    """Fallback to SDK declarations when there is no reviewed value contract."""
    applicability = applicability_for_inputs(inputs)
    unknown = inputs == MetricInputs.unknown()
    return ConfiguredMetricContract(
        kind=kind,
        inputs=inputs,
        requirements=EvidenceRequirement("all"),
        modes=frozenset(EvaluationMode) if unknown else applicability.modes,
        online_scopes=frozenset({OnlineScope.TRACE}) if unknown else applicability.online_scopes,
        reviewed=False,
    )


def _validate_declared(contract: ConfiguredMetricContract, case: Any, context: ValidationContext) -> ValidationResult:
    reasons = [ValidationReason(ReasonCode.UNREVIEWED_CONTRACT, severity="warning")]
    if context.mode not in contract.modes:
        reasons.append(ValidationReason(ReasonCode.UNSUPPORTED_MODE))
    if context.mode == EvaluationMode.ONLINE and context.scope not in contract.online_scopes:
        reasons.append(ValidationReason(ReasonCode.UNSUPPORTED_SCOPE))
    if case is not None and contract.inputs != MetricInputs.unknown():
        missing = any(getattr(case, field.value, None) is None for field in contract.inputs.required)
        if contract.inputs.any_of:
            missing |= not any(
                all(getattr(case, field.value, None) is not None for field in group) for group in contract.inputs.any_of
            )
        if missing:
            reasons.append(ValidationReason(ReasonCode.MISSING_EVIDENCE))
    eligible = all(reason.severity != "error" for reason in reasons)
    return ValidationResult(eligible=eligible, evidence_checked=case is not None, reasons=tuple(reasons))


def _composite_children(config: dict[str, Any]) -> list[dict[str, Any]]:
    children = config.get("metrics")
    if type(children) is not list or not children or any(type(child) is not dict for child in children):
        raise _PreviewInputError("Composite metric requires configured children.")
    result = []
    for child in children:
        result.append(child)
        if child.get("type") == "composite":
            nested = child.get("config")
            if type(nested) is not dict:
                raise _PreviewInputError("Invalid composite metric configuration.")
            result.extend(_composite_children(nested))
    return result


def _validate_code_reference(root: Path, source: Path, root_fd: int, config: Any) -> None:
    if not isinstance(config, dict) or not isinstance(config.get("path"), str) or not config["path"]:
        raise _PreviewInputError("Invalid code metric path.")
    path = config["path"]
    if ":" in path:
        return
    try:
        _, descriptor = _resolve_anchored_target(root, source, path, root_fd, source_is_canonical=True)
    except _FileFailure:
        raise _PreviewInputError("Code metric path must be a relative file within the source root.") from None
    os.close(descriptor)


def _static_normalize(kind: str, config: dict[str, Any]) -> dict[str, Any]:
    """Normalize legacy options without catalog or plugin discovery."""
    if set(config) - {"kind", "options", "threshold"}:
        raise _PreviewInputError("Unsupported metric configuration fields.")
    options = config.get("options")
    if options is not None and type(options) is not dict:
        raise _PreviewInputError("Metric options must be a mapping.")
    options = dict(options or {})
    _normalize_integer_options(kind, options)
    aliases = _LEGACY_HEURISTIC_OPTIONS.get(kind)
    if aliases and aliases[0] in options:
        old, new = aliases
        value = options.pop(old)
        if new not in options:
            if kind == "token_cost" and (type(value) is not int or value < 100):
                raise _PreviewInputError("Ambiguous token_cost max_value; use max_tokens.")
            options[new] = value
    return {**config, "options": options}


def _effective_options(kind: str, options: dict[str, Any]) -> dict[str, Any]:
    defaults: dict[str, dict[str, Any]] = {
        "latency": {"max_ms": 5000},
        "token_cost": {"max_tokens": 10000},
        "cost_efficiency": {"max_cost_usd": 0.1},
        "list_contains": {"mode": "subset", "case_sensitive": True},
        "contains": {"case_sensitive": True, "negate": False, "forbidden": None},
        "exact_match": {"case_sensitive": True, "negate": False, "forbidden": None},
        "geval": {"criteria": "Is the response accurate, relevant, and complete?", "evaluation_steps": []},
        "faithfulness": {},
    }
    effective = {**defaults.get(kind, {}), **options}
    if kind == "geval":
        for key in ("criteria", "evaluation_steps"):
            if effective[key] is None:
                effective[key] = defaults[kind][key]
    return effective


def _sdk_version() -> str:
    try:
        return version("harness-evals")
    except PackageNotFoundError:
        return "unknown"


class _PreviewReport:
    """Single versioned result."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.data: dict[str, Any] = {
            "schema_version": 1,
            "sdk_version": _sdk_version(),
            "command": args.trace_command,
            "mode": args.mode,
            "result": None,
            "metrics": [],
            "reasons": [],
            "error": None,
        }

    def text(self, message: str) -> None:
        if self.args.format == "text":
            print(message)

    def metric(
        self,
        index: int,
        selected: Any,
        kind: str,
        outcome: str,
        message: str = "",
        *,
        code: str | None = None,
        score: float | None = None,
        score_reason: str | None = None,
        reasons: list[dict[str, Any]] | None = None,
        contract: ConfiguredMetricContract | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        item: dict[str, Any] = {
            "index": index,
            "type": selected.type,
            "kind": kind,
            "outcome": outcome,
            "threshold": selected.threshold,
            "score": score,
            "reasons": reasons or [],
        }
        if code:
            item["reasons"].append({"code": code, "message": message, "severity": "error"})
        if score_reason is not None:
            item["score_reason"] = score_reason
        if self.args.explain and contract is not None:
            item["required_fields"] = sorted(field.value for field in contract.inputs.required)
        if self.args.show_config:
            item["config"] = {"label": selected.label, "options": options, "threshold": selected.threshold}
        self.data["metrics"].append(item)
        prefix = f"Metric {index} type={selected.type} kind={kind}"
        suffix = f" score={score:g}" if score is not None else (f": {message}" if message else "")
        self.text(f"{prefix} {outcome}{suffix}")
        if score_reason is not None:
            self.text(f"  Reason: {score_reason}")
        if self.args.format == "json" and outcome in {"SKIP", "ERROR"}:
            diagnostic = message or "; ".join(reason["message"] for reason in item["reasons"])
            print(f"{prefix} {outcome}: {diagnostic}", file=sys.stderr)
        if self.args.explain:
            fields = item.get("required_fields", [])
            codes = ",".join(reason["code"] for reason in item["reasons"])
            self.text(
                f"  threshold={selected.threshold:g} required={','.join(fields) or 'unknown'} reasons={codes or 'none'}"
            )
        if self.args.show_config:
            self.text(f"  config={json.dumps(item['config'], ensure_ascii=True, allow_nan=False)}")

    def finish(self, result: str, exit_code: int) -> int:
        self.data["result"] = result
        self.data["exit_code"] = exit_code
        if self.args.format == "json":
            print(json.dumps(self.data, ensure_ascii=True, allow_nan=False, default=_json_bytes))
        else:
            self.text(f"Result: {result}")
        return exit_code


def _coalesce_http_llm_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Recover OpenAI-compatible chat messages from HTTP child spans."""
    result = [normalize_span(span) for span in spans]
    for span in result:
        span["attributes"] = dict(span["attributes"])
    parents = {span.get("span_id"): span for span in result if classify_span(span) == SpanType.LLM_TURN}
    for span in result:
        parent = parents.get(span.get("parent_span_id"))
        if parent is None:
            continue
        attributes = span["attributes"]
        for source, destination, response in (
            ("http.request.body", "gen_ai.input.messages", False),
            ("http.response.body", "gen_ai.output.messages", True),
        ):
            if destination in parent["attributes"] or source not in attributes:
                continue
            body = attributes[source]
            if isinstance(body, str):
                try:
                    body = json.loads(body)
                except (ValueError, RecursionError):
                    continue
            if not isinstance(body, dict):
                continue
            messages = body.get("messages")
            if response:
                choices = body.get("choices")
                messages = (
                    [choices[0]["message"]]
                    if isinstance(choices, list)
                    and choices
                    and isinstance(choices[0], dict)
                    and isinstance(choices[0].get("message"), dict)
                    else None
                )
            if isinstance(messages, list):
                parent["attributes"][destination] = messages
    return result


def _preview(args: argparse.Namespace, report: _PreviewReport) -> int:
    mapping_requested = any(
        (
            args.input_attribute is not None,
            args.output_attribute is not None,
            args.input_span is not None,
            args.output_span is not None,
            args.parse_input_json,
            args.parse_output_json,
        )
    )
    if args.span_id is not None and not args.trace_file:
        raise _PreviewInputError("A trace file is required to select a span.")
    if (mapping_requested or args.trace_mapping is not None) and not args.trace_file:
        raise _PreviewInputError("A trace file is required for explicit field mapping.")
    if (args.input_attribute is None and (args.input_span is not None or args.parse_input_json)) or (
        args.output_attribute is None and (args.output_span is not None or args.parse_output_json)
    ):
        raise _PreviewInputError("A mapping attribute is required for its span or JSON option.")
    requested_source = Path(os.path.abspath(args.eval))
    requested_root = Path(os.path.abspath(args.source_root)) if args.source_root else requested_source.parent
    try:
        root, root_fd = _open_root(requested_root)
    except _FileFailure as error:
        raise _PreviewExecutionError(f"Unable to read configuration file: {error}") from None
    try:
        if requested_source.is_relative_to(requested_root):
            requested_source = root / requested_source.relative_to(requested_root)
        if not requested_source.is_relative_to(root):
            raise _PreviewInputError("Evaluation file must be inside the source root.")
        try:
            source = _anchored_path(root, requested_source, root_fd)
            file_fd = _open_regular(root, source, root_fd)
        except _FileFailure as failure:
            if failure.status == "invalid_reference":
                raise _PreviewInputError("Evaluation file must be inside the source root.") from None
            raise _PreviewExecutionError(f"Unable to read configuration file: {failure}") from None
        except (OSError, ValueError, RuntimeError, NotImplementedError) as error:
            raise _PreviewExecutionError(f"Unable to read configuration file: {_file_error(error)}") from None
        try:
            raw = _yaml_file(root, source, root_fd, file_fd=file_fd)
        finally:
            os.close(file_fd)
        return _preview_anchored(args, report, root, source, root_fd, raw)
    finally:
        if root_fd != -1:
            os.close(root_fd)


def _preview_anchored(
    args: argparse.Namespace, report: _PreviewReport, root: Path, source: Path, root_fd: int, raw: dict[str, Any]
) -> int:
    if args.mode == "monitor":
        if args.dataset_row_id is not None:
            raise _PreviewInputError("--dataset-row-id is only available in test mode.")
        _, metrics = _load_monitor(root, source, root_fd, raw, args.eval_id)
        context = _CONTEXT
    elif args.mode == "test":
        metrics, dataset, dataset_root, dataset_source = _load_test(root, source, root_fd, raw, args.eval_id)
        context = _TEST_CONTEXT
    else:
        raise _PreviewInputError("Unsupported preview mode.")
    mapping_file = _mapping_reference(args, root, source) if args.trace_mapping is not None else None
    validating = args.trace_command == "validate"
    if not args.trace_file and (args.trace_id is not None or args.latest or args.dataset_row_id is not None):
        raise _PreviewInputError("A trace file is required for trace or dataset selection.")
    comparison_incomplete = False
    if getattr(args, "compare_modes", False):
        try:
            if args.mode == "monitor":
                other_metrics, _, _, _ = _load_test(root, source, root_fd, raw, args.eval_id)
                comparison = compare_resolved_modes(other_metrics, metrics)
            else:
                _, other_metrics = _load_monitor(root, source, root_fd, raw, args.eval_id, comparison_only=True)
                comparison = compare_resolved_modes(metrics, other_metrics)
            comparison["status"] = "compared"
            comparison_incomplete = comparison["counts"]["ambiguous"] > 0 or any(
                item["differences"] is not None and item["differences"]["config_status"] != "compared"
                for item in comparison["metrics"]
            )
            if comparison_incomplete:
                comparison["status"] = "incomplete"
        except Exception:
            # Other-mode failures and their exceptions may contain authored content.
            comparison_incomplete = True
            comparison = {"comparison": "authored_resolution_only", "status": "unavailable"}
        if comparison_incomplete:
            reason = {
                "code": "mode_comparison_incomplete",
                "message": "The other mode could not be fully compared.",
            }
            comparison["reason"] = reason
            report.data["reasons"].append(reason)
        report.data["mode_comparison"] = comparison
        report.text(
            "Mode comparison (authored resolution only; not hosted parity): "
            + json.dumps(comparison, ensure_ascii=True, allow_nan=False)
        )
    capture = trace = case = None
    dataset_status = None
    unsupported_context = False
    invalid_tool_calls = False
    derived_context_present = False
    match_dataset_on = "input"
    file_mapping_failed = False
    input_error = execution_error = False
    failed_mapping_fields: set[MetricInput] = set()
    if args.trace_file:
        capture = read_trace_file(args.trace_file, file_format=args.trace_format)
        if args.trace_id is None and not args.latest and len(capture.traces) != 1:
            raise _PreviewInputError("Specify --trace-id or --latest unless the capture contains exactly one trace.")
        trace = select_trace(capture, args.trace_id)
        if args.span_id is not None:
            subtree = extract_span_subtree(trace.spans, args.span_id.lower())
            if not subtree:
                raise _PreviewInputError("Selected span was not found in the trace.")
            ids = {span.get("span_id") for span in subtree}
            missing = any(
                span.get("span_id") != args.span_id.lower()
                and span.get("parent_span_id")
                and span.get("parent_span_id") not in ids
                for span in subtree
            )
            trace = replace(trace, spans=subtree, has_missing_parents=missing)
        if trace.completeness.value == "partial":
            report.data["reasons"].append(
                {"code": "partial_capture", "message": "The producer reports a partial capture."}
            )
        if TRUNCATED_RECORD in capture.warnings:
            report.data["reasons"].append(
                {"code": "capture_truncated", "message": "The capture has a truncated final record."}
            )
        if trace.has_missing_parents:
            report.data["reasons"].append(
                {"code": "missing_parent", "message": "The selected trace has missing parent spans."}
            )
        if CONFLICTING_SPAN in trace.warnings:
            report.data["reasons"].append(
                {"code": "conflicting_span", "message": "The selected trace has conflicting span observations."}
            )
        for warning in sorted(
            set(trace.warnings) | ({TRUNCATED_RECORD} if TRUNCATED_RECORD in capture.warnings else set())
        ):
            print(f"Warning: {warning}", file=sys.stderr)
        spans = _coalesce_http_llm_spans(trace.spans)
        case, _, presence = spans_to_eval_case_with_evidence_presence(
            spans, aggregate_tool_call_attribute_keys=("agent.tool_calls",)
        )
        adaptation = explain_preview_trace_adaptation(spans, has_missing_parents=trace.has_missing_parents)
        input_observed = (
            presence.input is True
            and adaptation.get("status") == "ok"
            and adaptation.get("input", {}).get("origin") == "observed"
        )
        output = None if trace.has_missing_parents else _preview_output(spans)
        # A placeholder is not an observed empty string and cannot be matched or judged.
        case = replace(case, input=case.input if input_observed else None, output=output)
        mapped = map_selected_trace_fields(
            trace.spans,
            input_attribute=args.input_attribute,
            output_attribute=args.output_attribute,
            input_span=args.input_span,
            output_span=args.output_span,
            parse_input_json=args.parse_input_json,
            parse_output_json=args.parse_output_json,
        )
        mapping_provenance = {}
        for name, field, outcome, requested_ordinal in (
            ("input", MetricInput.INPUT, mapped.input, args.input_span),
            ("output", MetricInput.OUTPUT, mapped.output, args.output_span),
        ):
            if outcome.status == "unmapped":
                continue
            ordinal = outcome.span_ordinal if outcome.span_ordinal is not None else requested_ordinal
            mapping_provenance[name] = {"status": outcome.status, "span_ordinal": ordinal}
            success = outcome.status == "mapped"
            case = replace(case, **{name: outcome._value if success else None})
            if name == "input":
                input_observed = success
            if not success:
                failed_mapping_fields.add(field)
                if outcome.status not in {"missing", "ambiguous"}:
                    input_error = True
                report.data["reasons"].append(
                    {
                        "code": "trace_field_mapping_failed",
                        "message": "Explicit trace field mapping failed.",
                        "field": name,
                        "status": outcome.status,
                        "span_ordinal": ordinal,
                    }
                )
            if args.explain or not success:
                report.text(
                    f"Mapping: {name} status={outcome.status} span={ordinal if ordinal is not None else 'unknown'}"
                )
        if mapping_provenance:
            report.data["mapping"] = mapping_provenance
        if mapping_file is not None:
            root, source, reference = mapping_file
            file_result = map_trace_from_file(
                root,
                source,
                reference,
                case.input,
                case.output,
                input_observed=input_observed,
                output_observed=case.output is not None,
                root_fd=root_fd,
            )
            mapping_unavailable = file_result.status == "read_error"
            if mapping_unavailable:
                message = "Unable to read the mapping file" + (f": {file_result.error}" if file_result.error else ".")
                report.data["reasons"].append({"code": "mapping_artifact_unavailable", "message": message})
                report.text(message)
            # The helper checks regex syntax after checking evidence. Validate it
            # even when evidence is missing so malformed configuration cannot pass.
            if file_result.status in {"missing_input", "missing_output"}:
                probe = map_trace_from_file(
                    root, source, reference, "", "{}", input_observed=True, output_observed=True, root_fd=root_fd
                )
                if probe.status in {"invalid_pattern", "worker_error", "timeout"}:
                    file_result = probe
            report.data["mapping_file"] = {"status": file_result.status, "provenance": file_result.provenance}
            if file_result.status == "mapped":
                case = replace(case, input=file_result.input, output=file_result.output)
                if file_result.context is not None:
                    case = replace(case, context=file_result.context)
                    derived_context_present = True
                input_observed = case.input is not None
                match_dataset_on = file_result.match_dataset_on or "input"
            else:
                file_mapping_failed = True
                if mapping_unavailable or file_result.status in {"read_error", "timeout", "worker_error"}:
                    execution_error = True
                elif file_result.status not in {
                    "missing_input",
                    "missing_output",
                    "no_match",
                    "ambiguous",
                    "missing_context",
                }:
                    input_error = True
                failed_mapping_fields.update(
                    {MetricInput.INPUT, MetricInput.OUTPUT, MetricInput.CONTEXT, MetricInput.EXPECTED}
                )
                case = replace(case, input=None, output=None, context=None, expected=None)
                input_observed = False
                report.data["reasons"].append(
                    {
                        "code": "trace_mapping_file_failed",
                        "message": "Trace mapping file failed.",
                        "status": file_result.status,
                    }
                )
            if args.explain or file_mapping_failed:
                report.text(f"Mapping file: status={file_result.status} provenance={file_result.provenance}")
        if not case.output:
            print("Warning: Trace adaptation reported missing or empty evidence.", file=sys.stderr)
        if args.mode == "test":
            selected_row = select_dataset_evidence(
                dataset_root,
                dataset_source,
                dataset,
                case.input if match_dataset_on == "input" else case.output,
                input_observed=input_observed if match_dataset_on == "input" else case.output is not None,
                row_id=args.dataset_row_id,
                match_field=match_dataset_on,
                root_fd=root_fd,
            )
            if selected_row.status == "unobserved_input":
                # Inspect the required artifact without using a fabricated match.
                probe = select_dataset_evidence(
                    dataset_root,
                    dataset_source,
                    dataset,
                    "",
                    input_observed=True,
                    row_id=args.dataset_row_id,
                    match_field=match_dataset_on,
                    root_fd=root_fd,
                )
                if probe.status not in {"selected", "not_found", "ambiguous", "input_mismatch"}:
                    selected_row = probe
            dataset_unavailable = selected_row.status == "read_error"
            dataset_status = selected_row.status
            if dataset_unavailable:
                message = "Unable to read the dataset file" + (f": {selected_row.error}" if selected_row.error else ".")
                report.data["reasons"].append({"code": "dataset_artifact_unavailable", "message": message})
                report.text(message)
            if dataset_unavailable or dataset_status == "read_error":
                execution_error = True
            elif dataset_status not in {"selected", "unobserved_input", "not_found", "ambiguous", "input_mismatch"}:
                input_error = True
            expected_status = context_status = "not_checked"
            if selected_row.item is not None:
                row = selected_row.item
                expected_key = "expected" if "expected" in row else "expected_output"
                expected = row.get(expected_key)
                expected_status = "missing" if expected_key not in row else "null" if expected is None else "present"
                context_value = row.get("context")
                unsupported_context = type(context_value) is dict
                context_status = (
                    "missing"
                    if "context" not in row
                    else "null"
                    if context_value is None
                    else "unsupported"
                    if unsupported_context
                    else "present"
                )
                tool_expectations = dataset_tool_expectations(selected_row)
                invalid_tool_calls = tool_expectations.invalid_tool_calls
                case = replace(case, expected=expected, **tool_expectations.values)
                if "context" in row or not derived_context_present:
                    case = replace(case, context=context_value if type(context_value) is list else None)
            report.data["dataset"] = {
                "status": dataset_status,
                "format": selected_row.format,
                "row_index": selected_row.row_index,
                "expected_status": expected_status,
                "context_status": context_status,
            }
            print(
                f"Dataset evidence: {dataset_status}."
                + (" Dictionary context is unsupported." if unsupported_context else ""),
                file=sys.stderr,
            )
        completeness = trace.completeness.value
        report.data["trace"] = {
            "id": trace.trace_id,
            "completeness": completeness,
            "completeness_reasons": list(trace.completeness_reasons),
        }
        report.text(f"{args.mode.capitalize()} metric preview  Trace: {trace.trace_id}  Completeness: {completeness}")
        if args.explain:
            report.data["evidence"] = {
                "input_observed": case.input is not None,
                "output_observed": case.output is not None,
            }
            report.data["adaptation"] = adaptation
            if mapping_provenance or mapping_file is not None:
                report.data["adaptation_stage"] = "before_explicit_mapping"
            label = (
                "Adaptation before explicit mapping" if mapping_provenance or mapping_file is not None else "Adaptation"
            )
            report.text(f"{label}: {json.dumps(adaptation, ensure_ascii=True, allow_nan=False)}")
        values = {"input": case.input, "output": case.output}
        report.data["values"] = values
        report.data["eval_case"] = asdict(case)
        report.text(f"Values: {json.dumps(values, ensure_ascii=True, allow_nan=False, default=_json_bytes)}")
        report.text(
            f"Eval case: {json.dumps(report.data['eval_case'], ensure_ascii=True, allow_nan=False, default=_json_bytes)}"
        )
    else:
        report.text(f"{args.mode.capitalize()} metric configuration validation (no trace evidence)")
    if args.explain:
        report.text(f"SDK version: {report.data['sdk_version']}  Mode: {args.mode}")
    if args.mode == "test":
        report.text(
            "The agent was not invoked and full dataset execution was not performed; this is a single-trace preview."
        )
        report.data["reasons"].append(
            {
                "code": "test_execution_not_performed",
                "message": "The agent was not invoked and this is not a full test run.",
            }
        )
    outcomes: list[str] = []
    base_case = case
    for index, selected in enumerate(metrics, 1):
        case = base_case
        output_path = selected.output_path
        if output_path is not None and case is not None and case.output is not None:
            value = case.output
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except (ValueError, RecursionError):
                    raise _PreviewInputError("Invalid metric output path.") from None
            try:
                case = replace(case, output=_jsonpath_values([output_path], value))
            except _MappingFileFailure as error:
                if error.status in {"timeout", "worker_error"}:
                    raise _PreviewExecutionError("Unable to evaluate metric output path.") from None
                raise _PreviewInputError("Invalid metric output path.") from None
        config = selected.config()
        # The test factory defaults a kind-less, rubric-less LLM to GEval. Do
        # not reinterpret an explicitly supplied kind or rubric as this default.
        if args.mode == "test" and selected.type == "llm" and "kind" not in config and "rubric" not in config:
            config["kind"] = "geval"
        kind = selected.kind if args.mode == "monitor" else config.get("kind")
        is_judge = selected.type == "llm"
        is_composite = selected.type == "composite"
        is_code = selected.type == "code"
        safe_kind = (
            "composite"
            if is_composite
            else "code"
            if is_code
            else kind
            if isinstance(kind, str) and kind in _build_registry()
            else "unsupported"
        )
        if safe_kind == "unsupported":
            report.metric(
                index,
                selected,
                safe_kind,
                "SKIP",
                "This metric type or kind is not supported by the local preview.",
                code="unsupported_metric",
            )
            outcomes.append("SKIP")
            input_error = True
            continue
        contract = None
        options = None
        metric = None
        composite_regex = False
        try:
            authored_model = authored_connector = None
            children = _composite_children(config) if is_composite else []
            has_code = is_code or any(child.get("type") == "code" for child in children)
            if validating and has_code:
                report.metric(
                    index,
                    selected,
                    safe_kind,
                    "SKIP",
                    "Validation does not load or execute local code metrics.",
                    code="code_disabled",
                )
                outcomes.append("SKIP")
                continue
            if any(child.get("type") in {"llm", "ai_judge", "embedding", "decision"} for child in children):
                report.metric(
                    index,
                    selected,
                    safe_kind,
                    "SKIP",
                    "Provider-backed composite children cannot be previewed; select them individually.",
                    code="unsupported_composite_provider",
                )
                outcomes.append("SKIP")
                continue
            if is_composite:
                for child in children:
                    if child.get("type") == "heuristic":
                        child_config = child.get("config")
                        if type(child_config) is not dict or not isinstance(child_config.get("kind"), str):
                            raise _PreviewInputError("Invalid composite metric configuration.")
                        child_kind = child_config["kind"]
                        _ensure_builtin_factory(child_kind)
                        child["config"] = _static_normalize(child_kind, child_config)
                        child_options = child["config"]["options"]
                        child_contract = resolve_metric_contract(child_kind, {**child_options, "threshold": 0.0})
                        if any(reason.code == ReasonCode.INVALID_CONFIGURATION for reason in child_contract.reasons):
                            raise _PreviewInputError("Invalid composite child configuration.")
                        composite_regex |= child_kind in {"regex", "schema_validation"}
                if composite_regex and has_code:
                    raise _PreviewInputError(
                        "Composites combining code with regex or schema validation are not supported."
                    )
            if is_code or is_composite:
                if has_code:
                    if is_code:
                        _validate_code_reference(root, source, root_fd, config)
                    for child in children:
                        if child.get("type") == "code":
                            _validate_code_reference(root, source, root_fd, child.get("config"))
                    print(
                        "Warning: Loading and executing local code; it can access or transmit trace data.",
                        file=sys.stderr,
                        flush=True,
                    )
                with _quiet_metric_execution(has_code):
                    metric = build_metric(
                        selected.type,
                        config,
                        score_name=selected.label,
                        threshold=selected.threshold,
                        suite_path=source,
                        allow_code_loading=has_code,
                        builtins_only=True,
                    )
                contract = (
                    describe_configured_metric(metric)
                    if is_composite
                    else _declared_contract("code", metric.eval_inputs)
                )
                if not contract.reviewed and any(
                    reason.code == ReasonCode.UNREVIEWED_CONTRACT for reason in contract.reasons
                ):
                    contract = _declared_contract("composite", metric.eval_inputs)
                options = config
            elif is_judge:
                config, authored_model, authored_connector = _judge_config(config)
                options = dict(config.get("options", {}))
                _normalize_integer_options(kind, options)
                config["options"] = dict(options)
                options.update(
                    {key: value for key, value in config.items() if key not in {"kind", "options", "metadata"}}
                )
            else:
                config = _static_normalize(kind, config)
                options = config["options"]
                if options.get("negate") is True and selected.threshold <= 0:
                    raise _PreviewInputError("Negated metrics require a positive threshold.")
            if contract is None:
                contract = resolve_metric_contract(kind, {**options, "threshold": selected.threshold})
                if any(reason.code == ReasonCode.UNREVIEWED_CONTRACT for reason in contract.reasons):
                    inputs = _build_registry()[kind].eval_inputs
                    contract = _declared_contract(kind, inputs)
            if not validating and not (is_composite or is_code):
                _ensure_builtin_factory(kind, judge=is_judge)
                if not is_judge:
                    try:
                        config = _normalize(kind, config)
                        if not contract.reviewed and not contract.reasons:
                            with _quiet_metric_execution(False):
                                metric = build_metric(
                                    "heuristic",
                                    config,
                                    score_name=selected.label,
                                    threshold=selected.threshold,
                                    allow_code_loading=False,
                                    builtins_only=True,
                                )
                            contract = _declared_contract(kind, metric.eval_inputs)
                    except (TypeError, ValueError):
                        raise _PreviewInputError("Invalid metric configuration.") from None
            display_options = _effective_options(kind, options)
            judge_context = replace(context, available_resources=None) if is_judge else context
            result = (
                _validate_declared(contract, case, judge_context)
                if not contract.reviewed and not contract.reasons
                else validate_metric(contract, case, context=judge_context)
            )
            if invalid_tool_calls and MetricInput.EXPECTED_TOOL_CALLS in contract.inputs.fields:
                input_error = True
                message = "Dataset tool-call expectations are invalid."
                report.metric(
                    index,
                    selected,
                    safe_kind,
                    "SKIP",
                    message,
                    code="dataset_invalid_tool_calls",
                    reasons=[reason.to_dict() for reason in result.reasons],
                    contract=contract,
                    options=display_options,
                )
                if validating:
                    validation = result.to_dict()
                    validation["ready"] = False
                    validation["reasons"].append(
                        {
                            "code": "dataset_invalid_tool_calls",
                            "severity": "error",
                            "message": message,
                            "requirement_id": None,
                            "count": None,
                        }
                    )
                    report.data["metrics"][-1]["validation"] = validation
                outcomes.append("SKIP")
                continue
            if not (result.eligible if validating and case is None else result.ready):
                reasons = "; ".join(reason.message for reason in result.reasons)
                invalid = any(
                    reason.severity == "error"
                    and reason.code in {ReasonCode.INVALID_CONFIGURATION, ReasonCode.UNREVIEWED_CONTRACT}
                    for reason in result.reasons
                )
                unsupported = any(
                    reason.code
                    in {
                        ReasonCode.UNKNOWN_METRIC,
                        ReasonCode.UNSUPPORTED_MODE,
                        ReasonCode.UNSUPPORTED_SCOPE,
                        ReasonCode.UNSUPPORTED_EXECUTION,
                    }
                    for reason in result.reasons
                )
                input_error |= invalid or unsupported
                outcome = "ERROR" if invalid else "SKIP"
                reasons_data = [reason.to_dict() for reason in result.reasons]
                if args.mode == "test" and contract.inputs.required & {
                    MetricInput.EXPECTED,
                    MetricInput.CONTEXT,
                    MetricInput.EXPECTED_TOOLS,
                    MetricInput.EXPECTED_TOOL_CALLS,
                }:
                    if dataset_status and dataset_status != "selected":
                        reasons_data.append(
                            {
                                "code": f"dataset_{dataset_status}",
                                "severity": "error",
                                "message": "Matching dataset evidence is unavailable.",
                            }
                        )
                    elif unsupported_context and MetricInput.CONTEXT in contract.inputs.required:
                        reasons_data.append(
                            {
                                "code": "dataset_unsupported_context",
                                "severity": "error",
                                "message": "Dictionary context is unsupported.",
                            }
                        )
                report.metric(
                    index,
                    selected,
                    safe_kind,
                    outcome,
                    reasons or "Metric evidence is not ready.",
                    reasons=reasons_data,
                    contract=contract,
                    options=display_options,
                )
                if validating:
                    report.data["metrics"][-1]["validation"] = result.to_dict()
                outcomes.append(outcome)
                continue
            if (
                kind == "faithfulness"
                and case is not None
                and isinstance(case.context, list)
                and not any(isinstance(item, str) and item.strip() for item in case.context)
            ):
                report.metric(
                    index,
                    selected,
                    safe_kind,
                    "SKIP",
                    "Usable context was not observed.",
                    code="missing_evidence",
                    contract=contract,
                    options=display_options,
                )
                if validating:
                    validation = result.to_dict()
                    validation["ready"] = False
                    validation["reasons"].append(
                        {
                            "code": "missing_evidence",
                            "severity": "error",
                            "message": "Usable context was not observed.",
                            "requirement_id": None,
                            "count": None,
                        }
                    )
                    report.data["metrics"][-1]["validation"] = validation
                outcomes.append("SKIP")
                continue
            if (
                trace is not None
                and trace.has_missing_parents
                and args.output_attribute is None
                and (is_judge or MetricInput.OUTPUT in contract.inputs.fields)
            ):
                report.metric(
                    index,
                    selected,
                    safe_kind,
                    "SKIP",
                    "Output cannot be selected when parent spans are missing.",
                    code="missing_parent",
                    contract=contract,
                    options=display_options,
                )
                outcomes.append("SKIP")
                continue
            if failed_mapping_fields & contract.inputs.fields:
                report.metric(
                    index,
                    selected,
                    safe_kind,
                    "SKIP",
                    "Explicit trace field mapping failed for metric evidence.",
                    code="trace_field_mapping_failed",
                    contract=contract,
                    options=display_options,
                )
                outcomes.append("SKIP")
                continue
            if validating:
                outcome = "READY" if result.ready else "VALID"
                message = (
                    "Trace evidence is ready; no scoring was performed."
                    if result.ready
                    else "Configuration is eligible; evidence was not checked."
                )
                report.metric(
                    index,
                    selected,
                    safe_kind,
                    outcome,
                    message,
                    reasons=[reason.to_dict() for reason in result.reasons],
                    contract=contract,
                    options=display_options,
                )
                report.data["metrics"][-1]["validation"] = result.to_dict()
                outcomes.append(outcome)
                continue
            for reason in result.reasons:
                if reason.severity == "warning":
                    print(f"Warning: {reason.message}", file=sys.stderr)
            if is_judge:
                metadata = config["metadata"]
                if (
                    (
                        metadata.get("provider") in {"harness_gateway", "harness_llm_gateway"}
                        or metadata.get("use_llm_gateway")
                    )
                    and "base_url" not in metadata
                    and (os.environ.get("LLM_GATEWAY_BASE_URL") or os.environ.get("HARNESS_BASE_URL"))
                ):
                    metadata["base_url"] = _gateway_url()
                if authored_connector and not config["metadata"].get("model"):
                    raise _PreviewInputError(
                        "Set llmConfig.model in the YAML; connector references cannot be resolved locally."
                    )
                if set(contract.resources) - {"llm"}:
                    raise _PreviewInputError("This judge requires additional resources not supported by local preview.")
                with _quiet_metric_execution(False):
                    metric = build_metric(
                        "llm",
                        config,
                        score_name=kind,
                        threshold=selected.threshold,
                        allow_code_loading=False,
                        builtins_only=True,
                    )
                    if not contract.reviewed:
                        contract = _declared_contract(kind, metric.eval_inputs)
                        result = _validate_declared(contract, case, judge_context)
                        if not result.ready:
                            report.metric(
                                index,
                                selected,
                                safe_kind,
                                "SKIP",
                                "Required evidence was not observed.",
                                reasons=[reason.to_dict() for reason in result.reasons],
                                contract=contract,
                                options=display_options,
                            )
                            outcomes.append("SKIP")
                            continue
                    warning = (
                        "Warning: Judge output, context and configured judge settings will leave this machine via the selected provider."
                        if kind == "faithfulness"
                        else "Warning: Judge input, output, criteria, context and any matched expected evidence will leave this machine via the selected provider."
                    )
                    print(warning, file=sys.stderr, flush=True)
                    score = _run_async(_score(case, metric))
            else:
                with _quiet_metric_execution(has_code):
                    if is_composite and composite_regex:
                        score = _run_async(
                            _score_regex_metric(case, config, selected.threshold, metric_type="composite")
                        )
                    elif kind in {"regex", "schema_validation"} and not is_code:
                        score = _run_async(_score_regex_metric(case, config, selected.threshold))
                    elif metric is not None:
                        score = _run_async(_score(case, metric))
                    else:
                        metric = build_metric(
                            "heuristic",
                            config,
                            score_name=selected.label,
                            threshold=selected.threshold,
                            allow_code_loading=False,
                            builtins_only=True,
                        )
                        score = _run_async(_score(case, metric))
            if score is None:
                outcome, message, code = "SKIP", "Metric did not produce a score.", "no_score"
            elif score.metadata and score.metadata.get("metric_error"):
                outcome, message, code = "ERROR", "Metric execution failed.", "metric_execution_failed"
            elif not isinstance(score.value, (int, float)) or not math.isfinite(score.value):
                outcome, message, code = "ERROR", "Metric returned an invalid score.", "invalid_score"
            else:
                outcome = "PASS" if score.value >= selected.threshold else "FAIL"
                reasons_data = [reason.to_dict() for reason in result.reasons]
                if outcome == "FAIL":
                    reasons_data.append(
                        {
                            "code": "threshold_not_met",
                            "message": "Score is below the effective threshold.",
                            "severity": "error",
                        }
                    )
                report.metric(
                    index,
                    selected,
                    safe_kind,
                    outcome,
                    score=score.value,
                    score_reason=score.reason,
                    contract=contract,
                    options=display_options,
                    reasons=reasons_data,
                )
                outcomes.append(outcome)
                continue
            report.metric(
                index, selected, safe_kind, outcome, message, code=code, contract=contract, options=display_options
            )
            outcomes.append(outcome)
            execution_error |= outcome == "ERROR"
        except _PreviewInputError as exc:
            report.metric(
                index, selected, safe_kind, "ERROR", str(exc), code="invalid_configuration", contract=contract
            )
            outcomes.append("ERROR")
            input_error = True
        except _PreviewExecutionError as exc:
            report.metric(index, selected, safe_kind, "ERROR", str(exc), code="metric_error", contract=contract)
            outcomes.append("ERROR")
            execution_error = True
        except Exception:
            report.metric(
                index,
                selected,
                safe_kind,
                "ERROR",
                "Metric configuration or execution failed.",
                code="metric_error",
                contract=contract,
            )
            outcomes.append("ERROR")
            execution_error = True
    if execution_error:
        return report.finish("ERROR", 4)
    if input_error:
        return report.finish("ERROR", 2)
    if "FAIL" in outcomes:
        return report.finish("FAIL", 1)
    if (
        file_mapping_failed
        or bool(failed_mapping_fields)
        or comparison_incomplete
        or "SKIP" in outcomes
        or (
            capture is not None
            and (
                TRUNCATED_RECORD in capture.warnings
                or trace.has_missing_parents
                or CONFLICTING_SPAN in trace.warnings
                or trace.completeness.value == "partial"
            )
        )
    ):
        return report.finish("INCOMPLETE", 3)
    return report.finish(("READY" if case is not None else "VALID") if validating else "PASS", 0)


def run_trace_eval(args: argparse.Namespace) -> int:
    """Run a preview or validation, with a versioned JSON output option."""
    report = _PreviewReport(args)
    if args.trace_file:
        print("Warning: trace diagnostics may contain sensitive data.", file=sys.stderr)
    if args.show_config:
        print(
            "Warning: --show-config exposes potentially sensitive metric labels, options and local judge model.",
            file=sys.stderr,
        )
    try:
        return _preview(args, report)
    except TraceFileReadError as exc:
        message, code, exit_code = str(exc), "trace_read_error", 4
    except _PreviewExecutionError as exc:
        message, code, exit_code = str(exc), "artifact_read_error", 4
    except (TraceFileError, TraceSelectionError, _PreviewInputError) as exc:
        message, code, exit_code = str(exc), "invalid_input", 2
    except (KeyboardInterrupt, asyncio.CancelledError):
        raise
    except Exception:
        message, code, exit_code = "Unable to preview the selected evaluation.", "preview_error", 4
    print(f"Error: {message}", file=sys.stderr)
    if args.format == "json":
        report.data["error"] = {"code": code, "message": message}
        return report.finish("ERROR", exit_code)
    return exit_code
