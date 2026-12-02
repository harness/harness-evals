"""harness-evals CLI — run, import, list-metrics, discover."""

from __future__ import annotations

import argparse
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


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``harness-evals`` console script."""

    parser = argparse.ArgumentParser(prog="harness-evals", description="AI evaluation framework CLI")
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
        "--html",
        default=None,
        help="Write a self-contained HTML report to this path (overrides existing html sink or appends one)",
    )
    run_parser.add_argument(
        "--judge-cache",
        action="store_true",
        help="Enable local SQLite judge LLM response caching (.harness-evals/cache/judge_cache.sqlite)",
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

    # --- curate ---
    curate_parser = sub.add_parser(
        "curate",
        help="Promote JsonSink runs, EvalCase JSONL, or OTel span JSON into regression Goldens",
    )
    curate_parser.add_argument("source", help="Input JsonSink JSONL, EvalCase JSONL, or OTel span JSON file")
    curate_parser.add_argument("-o", "--output", required=True, help="Output .jsonl golden dataset path")
    curate_parser.add_argument("--only-failed", action="store_true", help="Include only items with failed scores")
    curate_parser.add_argument("--scrub-pii", action="store_true", help="Redact PII and bearer/API tokens")
    curate_parser.add_argument(
        "--conversation",
        action="store_true",
        help="Emit ConversationGolden records instead of single-turn Golden records",
    )
    curate_parser.add_argument(
        "--keep-output-as-expected",
        action="store_true",
        help="Populate expected from actual output even when --only-failed is set",
    )

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    try:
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
        if args.command == "curate":
            return _cmd_curate(args)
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
        apply_html_report_file,
        apply_json_result_file,
        build_baseline_store,
        gate_against_baseline,
        run_config,
        scores_to_baseline_dict,
        validate_config,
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
        validation_errors = validate_config(cfg)
        if validation_errors:
            print(f"Config validation failed for {cfg.name!r}:", file=sys.stderr)
            for err in validation_errors:
                print(f"  - {err}", file=sys.stderr)
            return 2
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
    if args.html:
        apply_html_report_file(cfg, args.html)
    if args.judge_cache and not cfg.judge_cache:
        cfg.judge_cache = True

    baseline_spec = cfg.baseline if (args.baseline or args.update_baseline) else None

    scores = run_config(cfg, baseline=None, show_progress=not args.no_progress)

    exit_code = 0

    if baseline_spec:
        try:
            gate_against_baseline(scores, baseline_spec)
        except FileNotFoundError:
            if args.baseline or baseline_spec.run_id is not None:
                raise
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

    metric_error_count = _count_metric_errors(scores)
    if metric_error_count:
        print(f"{metric_error_count} metric evaluation(s) raised execution errors.", file=sys.stderr)
        exit_code = 2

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


def _count_metric_errors(scores: list[list]) -> int:
    from harness_evals.summary import is_metric_error

    return sum(1 for case_scores in scores for score in case_scores if is_metric_error(score))


def _any_metric_failed(scores: list[list]) -> bool:
    from harness_evals.summary import is_metric_error

    for case_scores in scores:
        for score in case_scores:
            if not is_metric_error(score) and not score.passed:
                return True
    return False


def _check_fail_under(scores: list[list], threshold: float) -> str | None:
    """Return an error message if any metric's mean score is below *threshold*."""

    from collections import defaultdict

    from harness_evals.summary import is_metric_error

    by_metric: dict[str, list[float]] = defaultdict(list)
    for case_scores in scores:
        for score in case_scores:
            if not is_metric_error(score):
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


def _cmd_curate(args: argparse.Namespace) -> int:
    import json

    from harness_evals.datasets.curate import curate_from_file
    from harness_evals.datasets.io import save_dataset

    use_output = True if args.keep_output_as_expected else None
    curated = curate_from_file(
        args.source,
        only_failed=args.only_failed,
        scrub_pii=args.scrub_pii,
        conversation=args.conversation,
        use_output_as_expected=use_output,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.conversation:
        with out_path.open("w", encoding="utf-8") as f:
            for item in curated:
                f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
    else:
        save_dataset(curated, str(out_path))  # type: ignore[arg-type]

    print(f"Curated {len(curated)} golden(s) to {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
