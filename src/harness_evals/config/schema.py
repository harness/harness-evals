"""Eval config dataclasses and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from harness_evals.datasets.filter import parse_golden_ids, parse_golden_tags, parse_modules
from harness_evals.errors import HarnessEvalsError
from harness_evals.refs import ResourceRef, resolve


@dataclass
class MetricSpec:
    """Parsed representation of a single metric entry in a YAML config."""

    kind: str
    threshold: float | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class SinkSpec:
    """Parsed representation of a single sink entry in a YAML config."""

    type: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelSpec:
    """LLM provider + model name, resolved to a BaseLLM by the runner."""

    provider: str
    name: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class TargetSpec:
    """Parsed representation of the ``target:`` block in a YAML config."""

    type: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversationSpec:
    """Parsed representation of the optional ``conversation:`` block."""

    mode: str | None = None
    max_turns: int | None = None
    max_elicitation_rounds: int | None = None
    simulator_llm: ModelSpec | None = None
    elicitation_adapter: str | None = None
    elicitation_resume_delay_s: float | None = None
    post_elicitation_settle_delay_s: float | None = None


@dataclass
class BaselineSpec:
    """Parsed representation of the ``baseline:`` block in a YAML config."""

    store: str = "json"
    path: str = ".harness-evals/baselines"
    tolerance: float = 0.05
    run_id: str | None = None
    gate_case_regressions: bool = True


@dataclass
class EvalConfig:
    """Full eval configuration — the parsed output of a YAML eval file."""

    name: str
    dataset: ResourceRef
    target: TargetSpec
    metrics: list[MetricSpec]
    judge_llm: ModelSpec | None = None
    embedding_model: ModelSpec | None = None
    decision_provider: ModelSpec | None = None
    conversation: ConversationSpec | None = None
    sinks: list[SinkSpec] = field(default_factory=lambda: [SinkSpec("stdout")])
    baseline: BaselineSpec | None = None
    plugins: list[str] = field(default_factory=list)
    concurrency: int | None = None
    judge_concurrency: int | None = None
    judge_cache: bool | str | None = None
    repeat: int | None = None
    golden_ids: list[str] | None = None
    modules: list[str] | None = None
    golden_tags: dict[str, str | list[str]] | None = None


_KNOWN_TOP_LEVEL_KEYS = frozenset(
    {
        "name",
        "dataset",
        "target",
        "metrics",
        "judge_llm",
        "embedding_model",
        "decision_provider",
        "conversation",
        "sinks",
        "baseline",
        "plugins",
        "concurrency",
        "judge_concurrency",
        "judge_cache",
        "repeat",
        "golden_ids",
        "modules",
        "golden_tags",
    }
)


def load_config(path: str) -> EvalConfig:
    """Read a YAML eval config file and return a validated ``EvalConfig``.

    Relative paths inside the config (e.g. ``dataset: ./goldens.jsonl``)
    are resolved against the config file's parent directory.
    """

    cfg_path = Path(path).resolve()
    text = cfg_path.read_text(encoding="utf-8")
    return loads_config(text, base_dir=cfg_path.parent)


def loads_config(text: str, *, base_dir: Path | None = None) -> EvalConfig:
    """Parse a YAML string into a validated ``EvalConfig``.

    If *base_dir* is provided, relative dataset paths are resolved against it.
    """

    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise HarnessEvalsError("Eval config must be a YAML mapping")

    unknown = set(raw) - _KNOWN_TOP_LEVEL_KEYS
    if unknown:
        raise HarnessEvalsError(f"Unknown top-level key(s) in eval config: {', '.join(sorted(unknown))}")

    name = raw.get("name")
    if not name or not isinstance(name, str):
        raise HarnessEvalsError("Eval config requires a non-empty 'name' string")

    if "dataset" not in raw:
        raise HarnessEvalsError("Eval config requires a 'dataset' field")
    raw_dataset = raw["dataset"]
    if base_dir is not None and isinstance(raw_dataset, str):
        dataset_path = Path(raw_dataset)
        if not dataset_path.is_absolute() and "://" not in raw_dataset:
            raw_dataset = str(base_dir / dataset_path)
    dataset = resolve(raw_dataset)

    if "target" not in raw:
        raise HarnessEvalsError("Eval config requires a 'target' field")
    target = _parse_target(raw["target"])

    raw_metrics = raw.get("metrics")
    if not raw_metrics or not isinstance(raw_metrics, list):
        raise HarnessEvalsError("Eval config requires a non-empty 'metrics' list")
    metrics = [_parse_metric(m) for m in raw_metrics]

    judge_llm = _parse_model(raw["judge_llm"]) if raw.get("judge_llm") else None
    embedding_model = _parse_model(raw["embedding_model"]) if raw.get("embedding_model") else None
    decision_provider = _parse_model(raw["decision_provider"]) if raw.get("decision_provider") else None
    conversation = _parse_conversation(raw["conversation"], judge_llm=judge_llm) if raw.get("conversation") else None

    raw_sinks = raw.get("sinks", ["stdout"])
    sinks = [_parse_sink(s) for s in (raw_sinks if isinstance(raw_sinks, list) else [raw_sinks])]

    baseline = _parse_baseline(raw["baseline"]) if raw.get("baseline") else None

    plugins = raw.get("plugins", [])
    if not isinstance(plugins, list):
        raise HarnessEvalsError("'plugins' must be a list of module names")

    concurrency = raw.get("concurrency")
    if concurrency is not None and (
        isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1
    ):
        raise HarnessEvalsError("'concurrency' must be an integer >= 1")

    judge_concurrency = raw.get("judge_concurrency")
    if judge_concurrency is not None and (
        isinstance(judge_concurrency, bool) or not isinstance(judge_concurrency, int) or judge_concurrency < 1
    ):
        raise HarnessEvalsError("'judge_concurrency' must be an integer >= 1")

    judge_cache = raw.get("judge_cache")
    if judge_cache is not None and not isinstance(judge_cache, (bool, str)):
        raise HarnessEvalsError("'judge_cache' must be a boolean or file path string")
    if isinstance(judge_cache, str) and not judge_cache.strip():
        raise HarnessEvalsError("'judge_cache' path string must not be empty")

    repeat = raw.get("repeat")
    if repeat is not None and (isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1):
        raise HarnessEvalsError("'repeat' must be an integer >= 1")

    golden_ids = parse_golden_ids(raw["golden_ids"]) if raw.get("golden_ids") is not None else None
    modules = parse_modules(raw["modules"]) if raw.get("modules") is not None else None
    golden_tags = parse_golden_tags(raw["golden_tags"]) if raw.get("golden_tags") is not None else None

    return EvalConfig(
        name=name,
        dataset=dataset,
        target=target,
        metrics=metrics,
        judge_llm=judge_llm,
        embedding_model=embedding_model,
        decision_provider=decision_provider,
        conversation=conversation,
        sinks=sinks,
        baseline=baseline,
        plugins=plugins,
        concurrency=concurrency,
        judge_concurrency=judge_concurrency,
        judge_cache=judge_cache,
        repeat=repeat,
        golden_ids=golden_ids,
        modules=modules,
        golden_tags=golden_tags,
    )


def _parse_metric(raw: str | dict) -> MetricSpec:
    if isinstance(raw, str):
        return MetricSpec(kind=raw)
    if not isinstance(raw, dict):
        raise HarnessEvalsError(f"Each metric must be a string or dict, got {type(raw).__name__}")
    if "kind" not in raw:
        raise HarnessEvalsError("Metric dict requires a 'kind' key")
    kind = raw["kind"]
    threshold = raw.get("threshold")
    params = raw.get("params", {})
    if not isinstance(params, dict):
        raise HarnessEvalsError(f"Metric params must be a dict, got {type(params).__name__}")
    return MetricSpec(kind=kind, threshold=float(threshold) if threshold is not None else None, params=params)


def _parse_sink(raw: str | dict) -> SinkSpec:
    if isinstance(raw, str):
        return SinkSpec(type=raw)
    if not isinstance(raw, dict):
        raise HarnessEvalsError(f"Each sink must be a string or dict, got {type(raw).__name__}")
    if "type" not in raw:
        raise HarnessEvalsError("Sink dict requires a 'type' key")
    sink_type = raw["type"]
    params = {k: v for k, v in raw.items() if k != "type"}
    return SinkSpec(type=sink_type, params=params)


def _parse_target(raw: dict) -> TargetSpec:
    if not isinstance(raw, dict):
        raise HarnessEvalsError(f"'target' must be a dict, got {type(raw).__name__}")
    if "type" not in raw:
        raise HarnessEvalsError("Target dict requires a 'type' key")
    target_type = raw["type"]
    params = {k: v for k, v in raw.items() if k != "type"}
    return TargetSpec(type=target_type, params=params)


def _parse_model(raw: dict) -> ModelSpec:
    if not isinstance(raw, dict):
        raise HarnessEvalsError(f"Model spec must be a dict, got {type(raw).__name__}")
    if "provider" not in raw or "name" not in raw:
        raise HarnessEvalsError("Model spec requires 'provider' and 'name' keys")
    provider = raw["provider"]
    name = raw["name"]
    params = {k: v for k, v in raw.items() if k not in {"provider", "name"}}
    return ModelSpec(provider=provider, name=name, params=params)


def _parse_conversation(raw: dict, *, judge_llm: ModelSpec | None) -> ConversationSpec:
    if not isinstance(raw, dict):
        raise HarnessEvalsError(f"'conversation' must be a dict, got {type(raw).__name__}")

    mode = raw.get("mode")
    if mode is not None and mode not in {"simulate", "scripted", "replay", "graph"}:
        raise HarnessEvalsError("'conversation.mode' must be one of: simulate, scripted, replay, graph")

    simulator_llm = _parse_model(raw["simulator_llm"]) if raw.get("simulator_llm") else None
    if mode in {None, "simulate", "graph"} and simulator_llm is None and judge_llm is None:
        raise HarnessEvalsError(
            "conversation mode 'simulate' or 'graph' requires 'conversation.simulator_llm' or 'judge_llm'"
        )

    max_turns = raw.get("max_turns")
    if max_turns is not None and int(max_turns) < 1:
        raise HarnessEvalsError("'conversation.max_turns' must be >= 1")

    max_elicitation_rounds = raw.get("max_elicitation_rounds")
    if max_elicitation_rounds is not None and int(max_elicitation_rounds) < 1:
        raise HarnessEvalsError("'conversation.max_elicitation_rounds' must be >= 1")

    elicitation_resume_delay_s = raw.get("elicitation_resume_delay_s")
    if elicitation_resume_delay_s is not None and float(elicitation_resume_delay_s) < 0:
        raise HarnessEvalsError("'conversation.elicitation_resume_delay_s' must be >= 0")

    post_elicitation_settle_delay_s = raw.get("post_elicitation_settle_delay_s")
    if post_elicitation_settle_delay_s is not None and float(post_elicitation_settle_delay_s) < 0:
        raise HarnessEvalsError("'conversation.post_elicitation_settle_delay_s' must be >= 0")

    return ConversationSpec(
        mode=str(mode) if mode is not None else None,
        max_turns=int(max_turns) if max_turns is not None else None,
        max_elicitation_rounds=int(max_elicitation_rounds) if max_elicitation_rounds is not None else None,
        simulator_llm=simulator_llm,
        elicitation_adapter=str(raw["elicitation_adapter"]) if raw.get("elicitation_adapter") else None,
        elicitation_resume_delay_s=(
            float(elicitation_resume_delay_s) if elicitation_resume_delay_s is not None else None
        ),
        post_elicitation_settle_delay_s=(
            float(post_elicitation_settle_delay_s) if post_elicitation_settle_delay_s is not None else None
        ),
    )


def _parse_baseline(raw: dict) -> BaselineSpec:
    if not isinstance(raw, dict):
        raise HarnessEvalsError(f"'baseline' must be a dict, got {type(raw).__name__}")
    gate_cases = raw.get("gate_case_regressions", True)
    if not isinstance(gate_cases, bool):
        raise HarnessEvalsError("'baseline.gate_case_regressions' must be a boolean")
    return BaselineSpec(
        store=raw.get("store", "json"),
        path=raw.get("path", ".harness-evals/baselines"),
        tolerance=float(raw.get("tolerance", 0.05)),
        run_id=raw.get("run_id"),
        gate_case_regressions=gate_cases,
    )
