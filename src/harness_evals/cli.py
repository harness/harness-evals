"""harness-evals CLI — run, import, list-metrics, discover."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import uuid
from pathlib import Path

from harness_evals.errors import BaselineRegressionError, HarnessEvalsError

logger = logging.getLogger(__name__)

_PROVIDER_ENV_VARS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}


class _TraceJSONArgumentError(Exception):
    pass


class _TraceJSONParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        # Argument errors can include user-supplied values; do not echo them.
        raise _TraceJSONArgumentError


class _TraceCaptureParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        # Preserve argparse's exit behavior without exposing supplied values.
        super().error("Invalid command arguments.")


def _trace_ordinal(value: str) -> int:
    try:
        ordinal = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("span ordinal must be a positive integer") from None
    if ordinal < 1:
        raise argparse.ArgumentTypeError("span ordinal must be a positive integer")
    return ordinal


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``harness-evals`` console script."""

    supplied = argv if argv is not None else sys.argv[1:]
    trace_args = supplied
    while trace_args:
        first_flag = trace_args[0].partition("=")[0]
        if len(first_flag) < 3 or not "--verbose".startswith(first_flag):
            break
        trace_args = trace_args[1:]
    trace_preview = len(trace_args) >= 2 and trace_args[:2] in (["trace", "eval"], ["trace", "validate"])
    trace_capture = trace_args[:2] == ["trace", "capture"]

    def requests_json(index: int, arg: str) -> bool:
        flag, separator, value = arg.partition("=")
        if not flag.startswith("--") or len(flag) < 3 or not "--format".startswith(flag):
            return False
        return value == "json" if separator else index + 1 < len(supplied) and supplied[index + 1] == "json"

    trace_json = trace_preview and any(requests_json(i, arg) for i, arg in enumerate(supplied))
    parser_class = (
        _TraceJSONParser if trace_preview else _TraceCaptureParser if trace_capture else argparse.ArgumentParser
    )
    parser = parser_class(prog="harness-evals", description="AI evaluation framework CLI")
    parser.add_argument("--verbose", action="store_true", help="Print full tracebacks on errors")
    sub = parser.add_subparsers(dest="command")

    # --- run ---
    run_parser = sub.add_parser("run", help="Run an eval from a YAML config")
    run_parser.add_argument("config", help="Path to eval YAML config file")
    run_parser.add_argument("--baseline", action="store_true", help="Enable baseline comparison")
    run_parser.add_argument("--update-baseline", action="store_true", help="Save current scores as new baseline")
    run_parser.add_argument("--fail-under", type=float, default=None, help="Exit non-zero if any metric mean < value")
    run_parser.add_argument("--validate", action="store_true", help="Parse and validate config without running")
    run_parser.add_argument(
        "--result-file",
        default=None,
        help="Override the JSON sink output path (timestamp suffix still applies when unique_per_run is set in the eval YAML)",
    )
    run_parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable stderr progress lines during eval runs",
    )
    run_parser.add_argument(
        "--log-level",
        choices=["debug", "info", "warning", "error", "critical"],
        default=None,
        help="Framework log level (overrides HARNESS_EVALS_LOG_LEVEL)",
    )
    run_parser.add_argument(
        "--golden-ids",
        default=None,
        help=(
            "Run only these dataset goldens (comma-separated ids; further restricts eval YAML "
            "golden_ids — errors if there is no overlap)"
        ),
    )
    run_parser.add_argument(
        "--modules",
        default=None,
        help=(
            "Run goldens whose tags.module matches (comma-separated, e.g. ci,ce,cd; further restricts "
            "eval YAML modules — errors if there is no overlap)"
        ),
    )
    run_parser.add_argument(
        "--golden-tags",
        default=None,
        help=(
            "Run goldens matching all tag filters (comma-separated key=value pairs, "
            "e.g. scenario_type=write,environment=qa; adds to eval YAML golden_tags and intersects "
            "shared keys — errors if there is no overlap)"
        ),
    )

    # --- import ---
    import_parser = sub.add_parser("import", help="Translate a platform eval definition to YAML")
    import_parser.add_argument("ref", help="Eval config resource ref (e.g. harness://evals/my-eval@2)")
    import_parser.add_argument("-o", "--output", default=None, help="Output file (default: stdout)")

    # --- trace ---
    trace_parser = sub.add_parser("trace", help="Capture and inspect local traces")
    trace_commands = trace_parser.add_subparsers(dest="trace_command", required=True)
    trace_list_parser = trace_commands.add_parser("list", help="List traces in an OTLP JSONL capture")
    trace_list_parser.add_argument("--trace-file", required=True, help="Path to a trace capture")
    trace_list_parser.add_argument("--trace-format", choices=("auto", "jsonl", "envelope"), default="auto")
    trace_eval_parser = trace_commands.add_parser("eval", help="Preview monitor or test metrics on a local trace")
    trace_validate_parser = trace_commands.add_parser(
        "validate", help="Validate selected configuration without scoring"
    )
    for preview_parser in (trace_eval_parser, trace_validate_parser):
        preview_parser.add_argument(
            "--trace-file", required=preview_parser is trace_eval_parser, help="Path to an OTLP JSONL capture"
        )
        preview_parser.add_argument("--trace-format", choices=("auto", "jsonl", "envelope"), default="auto")
        preview_parser.add_argument("--eval", required=True, help="Path to an agent evaluation YAML file")
        preview_parser.add_argument("--eval-id", default=None, help="Exact evaluation identifier")
        preview_parser.add_argument("--mode", required=True, choices=("monitor", "test"))
        preview_parser.add_argument("--dataset-row-id", default=None, help="Select a matching dataset row in test mode")
        preview_parser.add_argument(
            "--trace-mapping", default=None, help="Local trace mapping file within the source root"
        )
        preview_parser.add_argument("--input-attribute", default=None, help="Exact span attribute for input")
        preview_parser.add_argument("--output-attribute", default=None, help="Exact span attribute for output")
        preview_parser.add_argument(
            "--input-span", type=_trace_ordinal, default=None, help="One-based input span ordinal"
        )
        preview_parser.add_argument(
            "--output-span", type=_trace_ordinal, default=None, help="One-based output span ordinal"
        )
        preview_parser.add_argument("--parse-input-json", action="store_true", help="Decode a mapped input JSON string")
        preview_parser.add_argument(
            "--parse-output-json", action="store_true", help="Decode a mapped output JSON string"
        )
        preview_parser.add_argument("--source-root", default=None, help="Root bounding configuration references")
        preview_parser.add_argument("--explain", action="store_true", help="Show a payload-free readiness summary")
        preview_parser.add_argument(
            "--compare-modes",
            action="store_true",
            help="Compare resolved authored test and monitor metrics (not hosted parity)",
        )
        preview_parser.add_argument("--show-config", action="store_true", help="Show metric options")
        preview_parser.add_argument("--format", choices=("text", "json"), default="text")
        trace_selector = preview_parser.add_mutually_exclusive_group()
        trace_selector.add_argument("--trace-id", default=None, help="Trace ID or unique prefix")
        trace_selector.add_argument("--latest", action="store_true", help="Select the latest observed trace")
        preview_parser.add_argument("--span-id", default=None, help="Evaluate only this span and its descendants")
    trace_capture_parser = trace_commands.add_parser("capture", help="Capture local OTLP traces using Docker")
    trace_capture_parser.add_argument("-o", "--output", default=None, help="OTLP JSONL output file")
    trace_capture_parser.add_argument(
        "--print-config", action="store_true", help="Print configuration for your own collector without starting Docker"
    )
    trace_capture_parser.add_argument("--http-port", type=_trace_port, default=4318, help="OTLP HTTP port")
    trace_capture_parser.add_argument("--grpc-port", type=_trace_port, default=4317, help="OTLP gRPC port")

    # --- list-metrics ---
    sub.add_parser("list-metrics", help="List all available metrics")

    # --- discover ---
    discover_parser = sub.add_parser("discover", help="Discover eval configs in a directory")
    discover_parser.add_argument("path", nargs="?", default=".", help="Directory to search (default: .)")
    discover_parser.add_argument(
        "--glob",
        default=None,
        help="Custom glob pattern (default: **/*.eval.yaml for YAML configs, **/eval_*.py for Python eval files)",
    )

    # --- recommend ---
    recommend_parser = sub.add_parser("recommend", help="Recommend evals for a prompt, endpoint, or traces")
    recommend_parser.add_argument("--prompt", default=None, help="Path to a prompt file or prompt text")
    recommend_parser.add_argument("--endpoint", default=None, help="HTTP endpoint URL to evaluate")
    recommend_parser.add_argument("--traces", default=None, help="Path to a traces file (JSONL)")
    recommend_parser.add_argument(
        "--api-key", default=None, help="LLM provider API key (or set ANTHROPIC_API_KEY/OPENAI_API_KEY env var)"
    )
    recommend_parser.add_argument(
        "--provider", default="anthropic", choices=["anthropic", "openai"], help="LLM provider"
    )
    recommend_parser.add_argument("--model", default=None, help="Model name override")
    recommend_parser.add_argument("-o", "--output", default=".", help="Output directory for EvalConfig and goldens")

    try:
        args = parser.parse_args(argv)
    except _TraceJSONArgumentError:
        from harness_evals.trace_eval import _sdk_version

        print("Error: Invalid command arguments.", file=sys.stderr)
        if trace_json:
            print(
                json.dumps(
                    {
                        "schema_version": 1,
                        "sdk_version": _sdk_version(),
                        "command": trace_args[1],
                        "mode": None,
                        "result": "ERROR",
                        "metrics": [],
                        "reasons": [],
                        "error": {"code": "invalid_arguments", "message": "Invalid command arguments."},
                        "exit_code": 2,
                    }
                )
            )
        return 2

    if args.command is None:
        parser.print_help()
        return 0

    try:
        if args.command == "trace":
            if args.trace_command in ("eval", "validate"):
                from harness_evals.trace_eval import run_trace_eval

                return run_trace_eval(args)
            if args.trace_command == "capture":
                try:
                    from harness_evals.trace_capture import print_capture_config, run_capture

                    if args.print_config:
                        return print_capture_config(args.output, http_port=args.http_port, grpc_port=args.grpc_port)
                    if args.output is None:
                        trace_capture_parser.error("--output is required for capture")
                    return run_capture(args.output, http_port=args.http_port, grpc_port=args.grpc_port)
                except Exception:
                    print("Error: trace capture failed.", file=sys.stderr)
                    return 2
            return _cmd_trace_list(args)
        if args.command == "recommend":
            return _cmd_recommend(args)
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "import":
            return _cmd_import(args)
        if args.command == "list-metrics":
            return _cmd_list_metrics()
        if args.command == "discover":
            return _cmd_discover(args)
    except HarnessEvalsError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if args.verbose:
            raise
        return 2
    except FileNotFoundError as exc:
        print(f"File not found: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        if args.verbose:
            raise
        return 2

    return 0


def _trace_port(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("port must be an integer") from None


def _cmd_trace_list(args: argparse.Namespace) -> int:
    from harness_evals.importers.trace_file import TraceFileError, TraceFileReadError, read_trace_file

    try:
        capture = read_trace_file(args.trace_file, file_format=args.trace_format)
    except TraceFileReadError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 4
    except TraceFileError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    for warning in capture.warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    if not capture.traces:
        print("Error: No traces are available.", file=sys.stderr)
        return 2
    print("TRACE ID                          SPANS  COMPLETENESS")
    for trace in capture.traces.values():
        print(f"{trace.trace_id}  {len(trace.spans):5}  {trace.completeness.value}")
    return 0


def _cmd_recommend(args: argparse.Namespace) -> int:
    from harness_evals._async_compat import _run_async
    from harness_evals.config.runner import build_llm
    from harness_evals.config.schema import ModelSpec
    from harness_evals.recommender.engine import recommend
    from harness_evals.recommender.output import default_model, print_recommendation, write_outputs
    from harness_evals.recommender.scenarios import load_scenario

    env_var = _PROVIDER_ENV_VARS.get(args.provider)
    api_key = args.api_key or (os.environ.get(env_var) if env_var else None)
    if not api_key:
        raise HarnessEvalsError(
            f"No API key provided. Pass --api-key or set {env_var or 'the provider API key'} env var."
        )

    scenario = load_scenario(
        prompt=getattr(args, "prompt", None),
        endpoint=getattr(args, "endpoint", None),
        traces=getattr(args, "traces", None),
    )

    # The CLI owns LLM construction — build_llm resolves the provider class and
    # wires the api_key into the ModelSpec params.
    model_name = args.model or default_model(args.provider)
    logger.info("Building %s LLM for recommendation (model=%s)", args.provider, model_name)
    model_spec = ModelSpec(
        provider=args.provider,
        name=model_name,
        params={"api_key": api_key},
    )
    llm = build_llm(model_spec)

    recommendation = _run_async(recommend(scenario=scenario, llm=llm))
    print_recommendation(recommendation)
    config_path, goldens_path = write_outputs(
        recommendation,
        output_dir=args.output,
        provider=args.provider,
        model=getattr(args, "model", None),
    )
    print(f"EvalConfig written to: {config_path}")
    print(f"Goldens written to:    {goldens_path}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from harness_evals.config.runner import (
        apply_json_result_file,
        build_baseline_store,
        gate_against_baseline,
        run_config,
        scores_to_baseline_dict,
    )
    from harness_evals.config.schema import load_config
    from harness_evals.datasets.filter import (
        intersect_golden_tag_filters,
        intersect_string_filters,
        parse_golden_ids,
        parse_golden_tags,
        parse_modules,
    )
    from harness_evals.logging_config import configure_logging

    configure_logging(args.log_level)
    cfg = load_config(args.config)

    if args.golden_ids:
        cli_golden_ids = parse_golden_ids(args.golden_ids)
        assert cli_golden_ids is not None
        cfg.golden_ids = intersect_string_filters(cfg.golden_ids, cli_golden_ids, field_name="golden_ids")
    if args.modules:
        cli_modules = parse_modules(args.modules)
        assert cli_modules is not None
        cfg.modules = intersect_string_filters(cfg.modules, cli_modules, field_name="modules")
    if args.golden_tags:
        cli_golden_tags = parse_golden_tags(args.golden_tags)
        assert cli_golden_tags is not None
        cfg.golden_tags = intersect_golden_tag_filters(cfg.golden_tags, cli_golden_tags)

    if args.validate:
        detail = f"{len(cfg.metrics)} metrics"
        if cfg.golden_ids:
            detail += f", golden_ids={','.join(cfg.golden_ids)}"
        if cfg.modules:
            detail += f", modules={','.join(cfg.modules)}"
        if cfg.golden_tags:
            detail += f", golden_tags={cfg.golden_tags}"
        print(f"Config valid: {cfg.name} ({detail})", file=sys.stderr)
        return 0

    if args.result_file:
        apply_json_result_file(cfg, args.result_file)

    baseline_spec = cfg.baseline if (args.baseline or args.update_baseline) else None

    scores = run_config(cfg, baseline=None, show_progress=not args.no_progress)

    exit_code = 0

    if baseline_spec:
        try:
            gate_against_baseline(scores, baseline_spec)
        except BaselineRegressionError as exc:
            print(f"Baseline regression: {exc}", file=sys.stderr)
            exit_code = 1

    if _any_metric_failed(scores):
        print("Some metrics failed their thresholds.", file=sys.stderr)
        exit_code = 1

    if args.fail_under is not None:
        fail_under_result = _check_fail_under(scores, args.fail_under)
        if fail_under_result:
            print(fail_under_result, file=sys.stderr)
            exit_code = 1

    if args.update_baseline and cfg.baseline:
        if exit_code != 0:
            # Never persist a failing run as the new baseline — doing so would
            # silently ratchet the baseline down to the regressed scores.
            print(
                "Skipping --update-baseline: run did not pass its gates; baseline left unchanged.",
                file=sys.stderr,
            )
        else:
            store = build_baseline_store(cfg.baseline)
            run_id = str(uuid.uuid4())[:8]
            store.save(run_id, scores_to_baseline_dict(scores))
            print(f"Baseline saved as run {run_id!r}", file=sys.stderr)

    return exit_code


def _any_metric_failed(scores: list[list]) -> bool:
    for case_scores in scores:
        for score in case_scores:
            if not score.passed:
                return True
    return False


def _check_fail_under(scores: list[list], threshold: float) -> str | None:
    """Return an error message if any metric's mean score is below *threshold*."""

    from collections import defaultdict

    by_metric: dict[str, list[float]] = defaultdict(list)
    for case_scores in scores:
        for score in case_scores:
            by_metric[score.name].append(score.value)

    failures: list[str] = []
    for name, values in sorted(by_metric.items()):
        mean = sum(values) / len(values)
        if mean < threshold:
            failures.append(f"{name}={mean:.4f}")

    if failures:
        return f"Metrics below --fail-under {threshold}: {', '.join(failures)}"
    return None


def _cmd_import(args: argparse.Namespace) -> int:
    import yaml

    from harness_evals._async_compat import _run_async
    from harness_evals.plugins import eval_config_source
    from harness_evals.refs import resolve

    ref = resolve(args.ref)
    source_cls = eval_config_source(ref.source)
    source = source_cls()

    async def _fetch():
        async with source:
            return await source.fetch(ref)

    cfg = _run_async(_fetch())

    out_text = yaml.dump(_eval_config_to_dict(cfg), default_flow_style=False, sort_keys=False)
    if args.output:
        Path(args.output).write_text(out_text, encoding="utf-8")
        print(f"Wrote {args.output}", file=sys.stderr)
    else:
        print(out_text)

    return 0


def _eval_config_to_dict(cfg) -> dict:
    """Serialize an EvalConfig back to a dict suitable for YAML output."""

    d: dict = {"name": cfg.name}
    d["dataset"] = f"{cfg.dataset.source}://{cfg.dataset.id}" + (
        f"@{cfg.dataset.version}" if cfg.dataset.version else ""
    )
    d["target"] = {"type": cfg.target.type, **cfg.target.params}
    d["metrics"] = []
    for m in cfg.metrics:
        if not m.params and m.threshold is None:
            d["metrics"].append(m.kind)
        else:
            entry: dict = {"kind": m.kind}
            if m.threshold is not None:
                entry["threshold"] = m.threshold
            if m.params:
                entry["params"] = m.params
            d["metrics"].append(entry)
    if cfg.sinks and cfg.sinks != []:
        d["sinks"] = []
        for s in cfg.sinks:
            if not s.params:
                d["sinks"].append(s.type)
            else:
                d["sinks"].append({"type": s.type, **s.params})
    return d


def _cmd_list_metrics() -> int:
    from harness_evals.catalog import catalog

    entries = catalog()
    entries.sort(key=lambda e: (e.category, e.kind))

    col_kind = max(len(e.kind) for e in entries) + 2
    col_cat = max(len(e.category) for e in entries) + 2
    col_dim = max(len(e.dimension.value) for e in entries) + 2

    header = f"{'KIND':<{col_kind}}{'CATEGORY':<{col_cat}}{'DIMENSION':<{col_dim}}{'THRESHOLD':>10}  {'LLM':>3}"
    print(header)
    print("-" * len(header))
    for e in entries:
        llm_flag = "yes" if e.requires_llm else ""
        print(
            f"{e.kind:<{col_kind}}{e.category:<{col_cat}}{e.dimension.value:<{col_dim}}{e.default_threshold:>10.2f}  {llm_flag:>3}"
        )

    print(f"\n{len(entries)} metrics available")
    return 0


def _cmd_discover(args: argparse.Namespace) -> int:
    from harness_evals.config.schema import load_config

    root = Path(args.path)
    if not root.exists():
        print(f"Path not found: {root}", file=sys.stderr)
        return 2

    yaml_patterns = ["**/*.eval.yaml"]
    py_patterns = ["**/eval_*.py"]
    if args.glob:
        yaml_patterns = [args.glob]
        py_patterns = []

    found = 0

    def _is_hidden(path: Path, base: Path) -> bool:
        try:
            rel = path.relative_to(base)
        except ValueError:
            rel = path.resolve().relative_to(base.resolve())
        return any(part.startswith(".") for part in rel.parts)

    for pattern in yaml_patterns:
        for config_path in sorted(root.glob(pattern)):
            if _is_hidden(config_path, root):
                continue
            try:
                cfg = load_config(str(config_path))
                print(f"  {config_path}  name={cfg.name}  metrics={len(cfg.metrics)}")
                found += 1
            except Exception as exc:
                print(f"  {config_path}  ERROR: {exc}", file=sys.stderr)

    for pattern in py_patterns:
        for py_path in sorted(root.glob(pattern)):
            if _is_hidden(py_path, root):
                continue
            print(f"  {py_path}  (Python eval file)")
            found += 1

    print(f"\n{found} eval(s) discovered", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
