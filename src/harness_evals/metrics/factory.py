"""Shared metric factory — single code path for building BaseMetric instances.

Used by the eval engine (CLI/SDK) and by server-side scoring services.
Dispatches on metric type: llm, heuristic, code, composite. Server-side
callers must pass ``allow_code_loading=False`` so arbitrary code metrics
are refused.
"""

from __future__ import annotations

import asyncio
import functools
import importlib
import importlib.util
import inspect
import logging
import os
import types
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints
from weakref import WeakSet

from harness_evals import BaseMetric, Dimension, EvalCase, Score
from harness_evals.catalog import catalog
from harness_evals.core.metric import MetricInputs
from harness_evals.decision.base import BaseDecisionProvider
from harness_evals.llm.base import _retry_kwargs
from harness_evals.llm.openai_embedding import OpenAIEmbedding
from harness_evals.metrics import AnswerCorrectnessMetric, GEvalMetric, RubricJudgeMetric

logger = logging.getLogger("harness_evals.metrics.factory")

_FACTORY_COMPOSITE_CLASSES: WeakSet[type[BaseMetric]] = WeakSet()

# Legacy option names supported by earlier metric configuration schemas.
# Translate only values whose semantics remain unambiguous.
_LEGACY_HEURISTIC_OPTIONS = {
    "latency": ("max_value", "max_ms"),
    "token_cost": ("max_value", "max_tokens"),
    "cost_efficiency": ("max_value", "max_cost_usd"),
    "bleu": ("max_ngram", "max_n"),
    "tool_correctness": ("pair", "mode"),
}
_MIN_LEGACY_TOKEN_COUNT = 100

try:
    from harness_evals.llm.openai import OpenAILLM
except ImportError:
    OpenAILLM = None  # type: ignore[assignment,misc]

try:
    from harness_evals.llm.anthropic import AnthropicLLM
except ImportError:
    AnthropicLLM = None  # type: ignore[assignment,misc]

try:
    from harness_evals.llm.bedrock import BedrockAnthropicLLM
except ImportError:
    BedrockAnthropicLLM = None  # type: ignore[assignment,misc]

try:
    from harness_evals.llm.bedrock import BedrockOpenAILLM
except ImportError:
    BedrockOpenAILLM = None  # type: ignore[assignment,misc]

try:
    from harness_evals.llm.cloud import BearerTokenOpenAILLM, VertexAnthropicLLM, vertex_openai_base_url
except ImportError:
    BearerTokenOpenAILLM = None  # type: ignore[assignment,misc]
    VertexAnthropicLLM = None  # type: ignore[assignment,misc]

try:
    from harness_evals.llm.harness_gateway import HarnessGatewayOpenAIEmbedding, HarnessGatewayOpenAILLM
except ImportError:
    HarnessGatewayOpenAILLM = None  # type: ignore[assignment,misc]
    HarnessGatewayOpenAIEmbedding = None  # type: ignore[assignment,misc]

try:
    from harness_evals.decision.typesafe import TypeSafeDecisionProvider
except ImportError:
    TypeSafeDecisionProvider = None  # type: ignore[assignment,misc]

_GATEWAY_PROVIDERS = frozenset({"harness_gateway", "harness_llm_gateway"})
# Providers that may route LLM chat/completions through /llm-gw/v1 when use_llm_gateway is set.
# Anthropic is included: the gateway proxies Claude via online/anthropic/... model aliases.
_LLM_GATEWAY_COMPAT_PROVIDERS = frozenset({"openai", "anthropic", *_GATEWAY_PROVIDERS})


def _uses_llm_gateway(metadata: dict[str, Any], provider: str) -> bool:
    """True when metric metadata should build HarnessGatewayOpenAILLM."""
    if provider in _GATEWAY_PROVIDERS:
        return True
    return bool(metadata.get("use_llm_gateway") and provider in _LLM_GATEWAY_COMPAT_PROVIDERS)


def _resolve_gateway_key(metadata_api_key: str | None, provider: str) -> str | None:
    """Pick the credential sent to the gateway as ``x-api-key``.

    ``provider: harness_gateway`` means the configured key *is* the PAT, so it wins.
    When ``use_llm_gateway`` promotes an openai/anthropic connector, the configured key
    is that vendor's key (``sk-``/``sk-ant-``) and would be rejected by the gateway,
    so the PAT from the environment must win instead.
    """
    gateway_key = (os.environ.get("HARNESS_TOKEN") or os.environ.get("LLM_GATEWAY_API_KEY") or "").strip() or None
    if provider in _GATEWAY_PROVIDERS:
        return metadata_api_key or gateway_key
    return gateway_key


def _uses_embedding_gateway(metadata: dict[str, Any], provider: str) -> bool:
    """True when embeddings should route through HarnessGatewayOpenAIEmbedding.

    Unlike LLM routing, any ``use_llm_gateway`` connector uses the gateway for
    embeddings — including Anthropic judges where the gateway is the only
    OpenAI-compatible embedding backend.
    """
    if provider in _GATEWAY_PROVIDERS:
        return True
    return bool(metadata.get("use_llm_gateway"))


def build_metric(
    metric_type: str,
    config: dict[str, Any],
    score_name: str | None = None,
    threshold: float = 0.0,
    suite_path: Path | None = None,
    *,
    entry_config: dict[str, Any] | None = None,
    allow_code_loading: bool = True,
    dimension: str | Dimension | None = None,
    builtins_only: bool = False,
) -> BaseMetric:
    """Build a BaseMetric instance from type and config.

    Parameters
    ----------
    allow_code_loading:
        When ``False`` (server-side/online), refuse to load arbitrary code
        metrics. Only CLI/SDK callers should set this to ``True``.
    builtins_only:
        Resolve shipped metrics without discovering or loading plugins, including
        for composite children. Does not itself disable explicit code loading.
    dimension:
        Optional override applied after construction (e.g. a caller-configured
        dimension stored alongside the metric config). Every concrete metric
        class already sets its own ``dimension`` at ``__init__`` time, so
        without this override any externally-configured dimension is silently
        ignored and every score reports under whatever dimension the metric
        class happens to declare — this is what lets ``build_metric()`` and a
        caller's own dimension bookkeeping disagree.

    Raises ValueError if type is unknown or config is invalid.
    """
    effective_config = normalize_metric_config(metric_type, config, entry_config, builtins_only=builtins_only)
    metadata = effective_config.get("metadata")
    if isinstance(metadata, dict) and metadata.get("max_retries") is not None:
        _retry_kwargs(metadata["max_retries"])
        if metric_type not in ("llm", "ai_judge", "embedding", "composite"):
            raise ValueError(f"max_retries cannot configure metric type {metric_type!r}")

    if metric_type in ("llm", "ai_judge"):
        metric = _build_llm_metric(effective_config, score_name, threshold, builtins_only=builtins_only)
    elif metric_type == "embedding":
        metric = _build_embedding_metric(effective_config, score_name, threshold, builtins_only=builtins_only)
    elif metric_type == "heuristic":
        metric = _build_heuristic_metric(effective_config, score_name, threshold, builtins_only=builtins_only)
    elif metric_type == "code":
        metric = _build_code_metric(
            effective_config, score_name, threshold, suite_path, allow_code_loading=allow_code_loading
        )
    elif metric_type == "composite":
        metric = _build_composite_metric(
            effective_config,
            score_name,
            threshold,
            suite_path,
            allow_code_loading=allow_code_loading,
            builtins_only=builtins_only,
        )
    elif metric_type == "decision":
        metric = _build_decision_metric(
            effective_config, score_name, threshold, allow_code_loading=allow_code_loading, builtins_only=builtins_only
        )
    else:
        raise ValueError(f"Unknown metric type: {metric_type!r}")

    if dimension is not None:
        metric.dimension = dimension if isinstance(dimension, Dimension) else Dimension(dimension)
    return metric


def merge_metric_config(
    base_config: dict[str, Any],
    entry_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge base metric config with per-entry overrides.

    Top-level keys are merged shallowly. The nested ``options`` dict is merged
    one level deeper so partial per-entry overrides do not discard base options.
    An explicit base ``metadata.max_retries`` survives a metadata replacement
    unless the entry explicitly overrides it.
    """
    override = entry_config or {}
    effective = {**base_config, **override}

    base_metadata = base_config.get("metadata")
    if isinstance(base_metadata, dict) and base_metadata.get("max_retries") is not None and "metadata" in override:
        override_metadata = override["metadata"]
        if not isinstance(override_metadata, dict):
            raise ValueError("entry metadata must be a mapping when base max_retries is configured")
        effective["metadata"] = {"max_retries": base_metadata["max_retries"], **override_metadata}

    base_options = base_config.get("options")
    override_options = override.get("options")
    if isinstance(base_options, dict) or isinstance(override_options, dict):
        effective["options"] = {
            **(base_options if isinstance(base_options, dict) else {}),
            **(override_options if isinstance(override_options, dict) else {}),
        }

    return effective


def normalize_metric_config(
    metric_type: str,
    config: dict[str, Any],
    entry_config: dict[str, Any] | None = None,
    *,
    kind: str | None = None,
    builtins_only: bool = False,
) -> dict[str, Any]:
    """Merge metric config and translate compatible legacy heuristic options.

    The result is a new mapping.  In particular, ``token_cost.max_value`` is
    only interpreted as ``max_tokens`` for token-plausible, non-boolean
    integers. Historical small or fractional values represented a monetary
    cost instead.
    """
    effective_config = merge_metric_config(config, entry_config)
    options = effective_config.get("options")
    kind = kind or effective_config.get("kind")
    if metric_type != "heuristic" or not kind or not isinstance(options, dict):
        return effective_config

    normalized_options = dict(options)
    option_names = _LEGACY_HEURISTIC_OPTIONS.get(kind)
    if option_names is not None:
        legacy_option_name, option_name = option_names
        if legacy_option_name in normalized_options:
            legacy_value = normalized_options[legacy_option_name]
            token_cost_value_is_compatible = (
                kind != "token_cost"
                or option_name in normalized_options
                or (
                    isinstance(legacy_value, int)
                    and not isinstance(legacy_value, bool)
                    and legacy_value >= _MIN_LEGACY_TOKEN_COUNT
                )
            )
            if token_cost_value_is_compatible:
                normalized_options.pop(legacy_option_name)
                if option_name in normalized_options:
                    logger.warning(
                        "Heuristic metric %r received both %r and %r; ignoring the legacy %r.",
                        kind,
                        legacy_option_name,
                        option_name,
                        legacy_option_name,
                    )
                normalized_options.setdefault(option_name, legacy_value)
            elif kind == "token_cost":
                logger.warning(
                    "Heuristic metric %r did not convert legacy %r=%r: only non-boolean integers >= %d "
                    "are token counts; rejected values are treated as monetary cost, not tokens. "
                    "Set %r explicitly.",
                    kind,
                    legacy_option_name,
                    legacy_value,
                    _MIN_LEGACY_TOKEN_COUNT,
                    option_name,
                )

    options_schema = (
        heuristic_options_schema(kind, builtins_only=True) if builtins_only else heuristic_options_schema(kind)
    )
    if options_schema is not None:
        unsupported_options = sorted(set(normalized_options) - set(options_schema["properties"]))
        if unsupported_options:
            logger.warning(
                "Heuristic metric %r has options not declared by the SDK: %s; "
                "they may be rejected by the metric factory.",
                kind,
                ", ".join(unsupported_options),
            )
    return {**effective_config, "options": normalized_options}


@functools.cache
def _catalog_registry(
    builtins_only: bool = False,
) -> tuple[
    dict[str, type[BaseMetric]],
    dict[str, type[BaseMetric]],
    dict[str, type[BaseMetric]],
    dict[str, type[BaseMetric]],
]:
    """Auto-derive heuristic, LLM, embedding, and decision registries from the catalog."""
    heuristic: dict[str, type[BaseMetric]] = {}
    llm: dict[str, type[BaseMetric]] = {}
    embedding: dict[str, type[BaseMetric]] = {}
    decision: dict[str, type[BaseMetric]] = {}

    for entry in catalog(include_plugins=False) if builtins_only else catalog():
        if entry.kind == "composite":
            continue
        if entry.requires_provider:
            decision[entry.kind] = entry.metric_class
        elif entry.requires_llm:
            llm[entry.kind] = entry.metric_class
        elif entry.requires_embedding:
            embedding[entry.kind] = entry.metric_class
        else:
            heuristic[entry.kind] = entry.metric_class

    return heuristic, llm, embedding, decision


def _heuristic_registry(*, builtins_only: bool = False) -> dict[str, type[BaseMetric]]:
    return _catalog_registry(True)[0] if builtins_only else _catalog_registry()[0]


def heuristic_options_schema(kind: str, *, builtins_only: bool = False) -> dict[str, Any] | None:
    """Return JSON Schema properties for a heuristic metric's options."""
    registry = _heuristic_registry(builtins_only=True) if builtins_only else _heuristic_registry()
    metric_class = registry.get(kind)
    if metric_class is None:
        return None

    properties: dict[str, Any] = {}
    for klass in metric_class.__mro__:
        if klass.__module__ == "harness_evals.core.metric":
            continue
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        try:
            annotations = get_type_hints(init)
        except (NameError, TypeError):
            annotations = {}
        for name, parameter in inspect.signature(init).parameters.items():
            if name in ("self", "threshold") or parameter.kind not in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                continue
            prop = _infer_json_schema_type(
                parameter.default,
                annotations.get(name, parameter.annotation),
            )
            if prop and parameter.default is not None and parameter.default is not inspect.Parameter.empty:
                prop["default"] = parameter.default
            properties.setdefault(name, prop)
    return {"type": "object", "properties": properties}


def _infer_json_schema_type(value: Any, annotation: Any = inspect.Parameter.empty) -> dict[str, Any]:
    """Infer a JSON Schema property type from a constructor default."""
    annotated = _json_schema_from_annotation(annotation)
    if annotated:
        return {**annotated, "default": None} if value is None else annotated
    if value is inspect.Parameter.empty or value is None:
        return {}
    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, int):
        return {"type": "integer"}
    if isinstance(value, float):
        return {"type": "number"}
    if isinstance(value, str):
        return {"type": "string"}
    if isinstance(value, list):
        if value and all(isinstance(item, str) for item in value):
            return {"type": "array", "items": {"type": "string"}}
        return {"type": "array"}
    if isinstance(value, dict):
        return {"type": "object", "additionalProperties": True}
    return {}


def _json_schema_from_annotation(annotation: Any) -> dict[str, Any]:
    """Convert a supported constructor type annotation to a JSON Schema type."""
    origin = get_origin(annotation)
    if origin in (types.UnionType, getattr(types, "UnionType", None)) or str(origin) == "typing.Union":
        schemas = [_json_schema_from_annotation(arg) for arg in get_args(annotation)]
        if not all(schemas):
            return {}
        null_schema = {"type": "null"}
        non_null_schemas = [schema for schema in schemas if schema != null_schema]
        if len(non_null_schemas) == 1 and len(non_null_schemas) != len(schemas):
            schema = dict(non_null_schemas[0])
            schema_type = schema["type"]
            schema["type"] = [*schema_type, "null"] if isinstance(schema_type, list) else [schema_type, "null"]
            return schema
        schema_types = [
            schema_type
            for schema in schemas
            for schema_type in (schema["type"] if isinstance(schema["type"], list) else [schema["type"]])
        ]
        if schema_types:
            return {"type": schema_types[0] if len(schema_types) == 1 else schema_types}
        return {}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is str:
        return {"type": "string"}
    if annotation is list or origin is list:
        args = get_args(annotation)
        return {"type": "array", "items": {"type": "string"}} if args == (str,) else {"type": "array"}
    if annotation is set or origin is set:
        args = get_args(annotation)
        schema = {"type": "array", "uniqueItems": True}
        if args == (str,):
            schema["items"] = {"type": "string"}
        return schema
    if annotation is dict or origin is dict:
        return {"type": "object", "additionalProperties": True}
    if annotation is type(None):
        return {"type": "null"}
    return {}


def _llm_metric_registry(*, builtins_only: bool = False) -> dict[str, type[BaseMetric]]:
    return _catalog_registry(True)[1] if builtins_only else _catalog_registry()[1]


def _embedding_registry(*, builtins_only: bool = False) -> dict[str, type[BaseMetric]]:
    return _catalog_registry(True)[2] if builtins_only else _catalog_registry()[2]


def _decision_registry(*, builtins_only: bool = False) -> dict[str, type[BaseMetric]]:
    return _catalog_registry(True)[3] if builtins_only else _catalog_registry()[3]


def _validate_constructor_options(
    metric_class: type[BaseMetric],
    options: dict[str, Any],
    reserved: set[str] | None = None,
    runtime_only: set[str] | frozenset[str] | None = None,
) -> None:
    """Reject misspelled metric options before constructors can swallow them."""
    accepted: set[str] = set()
    for klass in metric_class.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        for name, parameter in inspect.signature(init).parameters.items():
            if name != "self" and parameter.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                accepted.add(name)

    declared_by_metric: set[str] = set()
    for klass in metric_class.__mro__:
        if klass.__module__ == "harness_evals.core.metric":
            continue
        init = klass.__dict__.get("__init__")
        if init is None:
            continue
        declared_by_metric.update(inspect.signature(init).parameters)

    # name/dimension are BaseMetric-only kwargs unless the metric declares them itself
    factory_supplied = {"llm", "embedding", "threshold"} | ({"name", "dimension"} - declared_by_metric)

    factory_conflicts = sorted(set(options) & factory_supplied)
    if factory_conflicts:
        raise TypeError(
            f"{metric_class.__name__} option(s) conflict with factory-supplied arguments: "
            f"{', '.join(factory_conflicts)}"
        )
    reserved_conflicts = sorted(set(options) & (reserved or set()))
    if reserved_conflicts:
        raise TypeError(
            f"{metric_class.__name__} option(s) conflict with factory-supplied arguments: "
            f"{', '.join(reserved_conflicts)}"
        )
    runtime_conflicts = sorted(set(options) & set(runtime_only or ()))
    if runtime_conflicts:
        raise TypeError(
            f"{metric_class.__name__} option(s) are runtime-only and cannot be persisted: "
            f"{', '.join(runtime_conflicts)}"
        )
    unknown = sorted(set(options) - accepted)
    if unknown:
        raise TypeError(f"{metric_class.__name__} received unknown option(s): {', '.join(unknown)}")


def _bedrock_sigv4_kwargs(metadata: dict[str, Any]) -> dict[str, Any]:
    """AWS SigV4 credential kwargs for ``BedrockAnthropicLLM`` when ``metadata["aws_auth"] == "sigv4"``.

    A ``aws_credentials_provider`` callable (re-read on every request) takes precedence over the
    static ``aws_access_key_id`` / ``aws_secret_access_key`` / ``aws_session_token`` values.
    """
    if metadata.get("aws_auth") != "sigv4":
        return {}
    provider = metadata.get("aws_credentials_provider")
    if provider is not None:
        return {"credentials_provider": provider}
    return {
        "aws_access_key_id": metadata.get("aws_access_key_id"),
        "aws_secret_access_key": metadata.get("aws_secret_access_key"),
        "aws_session_token": metadata.get("aws_session_token"),
    }


def _access_token_kwargs(metadata: dict[str, Any]) -> dict[str, Any]:
    """Bearer-token source for access-token authentication: a refreshing callable wins over a fixed token."""
    provider = metadata.get("access_token_provider")
    if provider is not None:
        return {"token_provider": provider}
    return {"access_token": metadata.get("access_token")}


def _build_access_token_llm(
    metadata: dict[str, Any],
    provider: str,
    model: str,
    base_url: str | None,
    temperature: float | None,
    token_kwargs: dict[str, Any],
) -> Any | None:
    """LLM for connectors that authenticate with a short-lived access token (Vertex AI, OAuth 2.0 gateways)."""
    has_token = metadata.get("access_token") or metadata.get("access_token_provider") is not None
    if provider == "anthropic" and metadata.get("vertex"):
        if VertexAnthropicLLM is None:
            raise ValueError("Vertex provider requires: pip install 'harness-evals[llm]'")
        return VertexAnthropicLLM(
            model=model,
            project_id=metadata.get("project_id"),
            region=metadata.get("region"),
            temperature=temperature,
            **_access_token_kwargs(metadata),
            **token_kwargs,
        )
    if provider == "openai" and metadata.get("vertex"):
        if BearerTokenOpenAILLM is None:
            raise ValueError("Vertex provider requires: pip install 'harness-evals[llm]'")
        return BearerTokenOpenAILLM(
            model=model,
            base_url=vertex_openai_base_url(metadata.get("project_id") or "", metadata.get("region") or ""),
            json_via_prompt=True,
            temperature=temperature,
            **_access_token_kwargs(metadata),
            **token_kwargs,
        )
    if provider == "openai" and has_token and base_url:
        if BearerTokenOpenAILLM is None:
            raise ValueError("OpenAI provider requires: pip install 'harness-evals[llm]'")
        return BearerTokenOpenAILLM(
            model=model,
            base_url=base_url,
            default_headers=metadata.get("default_headers"),
            temperature=temperature,
            **_access_token_kwargs(metadata),
            **token_kwargs,
        )
    return None


def build_llm_provider(config: dict[str, Any]) -> Any:
    """Instantiate the correct LLM provider from config metadata."""
    metadata = config.get("metadata", {})
    retry_kwargs = _retry_kwargs(metadata.get("max_retries"))
    if metadata.get("llm") is not None:
        if retry_kwargs:
            raise ValueError("max_retries cannot configure a pre-built llm")
        return metadata["llm"]
    provider = metadata.get("provider", "openai")
    model = metadata.get("model", "gpt-4o-mini")
    api_key = metadata.get("api_key")
    base_url = metadata.get("base_url")
    temperature = float(metadata["temperature"]) if metadata.get("temperature") is not None else None
    # None means "not set" — each provider's own constructor default wins. Only pass max_tokens
    # when explicitly configured so e.g. BedrockOpenAILLM's 8192 default applies for gpt-oss judges.
    max_tokens: int | None = int(metadata["max_tokens"]) if metadata.get("max_tokens") is not None else None
    token_kwargs: dict[str, Any] = {"max_tokens": max_tokens} if max_tokens is not None else {}
    token_kwargs.update(retry_kwargs)

    sigv4 = metadata.get("aws_auth") == "sigv4"
    use_gateway = _uses_llm_gateway(metadata, provider)
    gateway_path = metadata.get("llm_gateway_path", "/llm-gw/v1")

    # Harness-managed connectors route through the OpenAI-compatible LLM gateway
    # (HarnessGatewayOpenAILLM). Only auto-resolve base_url when absent.
    if use_gateway:
        from harness_evals.llm.harness_gateway import resolve_gateway_base_url

        api_key = _resolve_gateway_key(api_key, provider)
        if not base_url:
            base_url = resolve_gateway_base_url(gateway_path)
        if not base_url or not api_key:
            raise ValueError(
                "Harness-managed LLM connector requires HARNESS_BASE_URL and HARNESS_TOKEN (or "
                "LLM_GATEWAY_API_KEY) env vars when base_url is not pre-resolved"
            )

    if use_gateway:
        if HarnessGatewayOpenAILLM is None:
            raise ValueError("Harness gateway provider requires: pip install 'harness-evals[llm]'")
        from harness_evals.llm.harness_gateway import normalize_gateway_routing_model

        gateway_kwargs: dict[str, Any] = {
            "model": normalize_gateway_routing_model(provider, model),
            "api_key": api_key,
            "temperature": temperature,
            "gateway_path": gateway_path,
            **token_kwargs,
        }
        if base_url:
            gateway_kwargs["base_url"] = base_url
        for key in ("x_source", "x_source_class"):
            if metadata.get(key) is not None:
                gateway_kwargs[key] = metadata[key]
        return HarnessGatewayOpenAILLM(**gateway_kwargs)

    access_token_llm = _build_access_token_llm(metadata, provider, model, base_url, temperature, token_kwargs)
    if access_token_llm is not None:
        return access_token_llm

    if provider == "bedrock_anthropic":
        if BedrockAnthropicLLM is None:
            raise ValueError("Bedrock provider requires: pip install 'harness-evals[llm]'")
        return BedrockAnthropicLLM(
            model=model,
            api_key=None if sigv4 else api_key,
            aws_region=metadata.get("region"),
            temperature=temperature,
            **_bedrock_sigv4_kwargs(metadata),
            **token_kwargs,
        )

    if provider == "bedrock_openai":
        if BedrockOpenAILLM is None:
            raise ValueError("Bedrock provider requires: pip install 'harness-evals[llm]'")
        return BedrockOpenAILLM(
            model=model,
            api_key=api_key,
            aws_region=metadata.get("region"),
            temperature=temperature,
            **token_kwargs,
        )

    if provider == "anthropic" and metadata.get("bedrock"):
        if BedrockAnthropicLLM is None:
            raise ValueError("Bedrock provider requires: pip install 'harness-evals[llm]'")
        return BedrockAnthropicLLM(
            model=model,
            api_key=None if sigv4 else api_key,
            aws_region=metadata.get("region"),
            temperature=temperature,
            **_bedrock_sigv4_kwargs(metadata),
            **token_kwargs,
        )

    if provider == "anthropic":
        if AnthropicLLM is None:
            raise ValueError("Anthropic provider requires: pip install 'harness-evals[llm]'")
        return AnthropicLLM(
            model=model,
            api_key=api_key,
            temperature=temperature,
            **token_kwargs,
        )

    if provider == "openai" and metadata.get("bedrock"):
        if BedrockOpenAILLM is None:
            raise ValueError("Bedrock provider requires: pip install 'harness-evals[llm]'")
        return BedrockOpenAILLM(
            model=model,
            api_key=api_key,
            aws_region=metadata.get("region"),
            temperature=temperature,
            **token_kwargs,
        )

    if OpenAILLM is None:
        raise ValueError("OpenAI provider requires: pip install 'harness-evals[llm]'")
    kwargs: dict[str, Any] = {
        "model": model,
        "api_key": api_key,
        "temperature": temperature,
        **token_kwargs,
    }
    if base_url:
        kwargs["base_url"] = base_url
    if metadata.get("default_headers"):
        # Gateways authenticated by a custom header need no bearer key; the client only requires a non-empty one.
        kwargs["default_headers"] = dict(metadata["default_headers"])
        kwargs["api_key"] = kwargs["api_key"] or "unused"
    return OpenAILLM(**kwargs)


def build_embedding_provider(metadata: dict[str, Any]) -> OpenAIEmbedding:
    """Instantiate an OpenAIEmbedding routed to the right backend.

    Routing precedence (mirrors build_llm_provider):
    1. ``embedding_api_key`` in metadata — explicit per-metric override, wins always.
       Optionally paired with ``embedding_base_url`` and ``embedding_model``.
    2. ``use_llm_gateway`` — Harness-managed connector; route through the LLM gateway
       (OpenAI-compatible) using HARNESS_TOKEN + HARNESS_BASE_URL.
    3. ``provider == "openai"`` + ``bedrock`` — same bearer key, Bedrock OpenAI-compat endpoint.
    4. ``provider == "openai"`` direct — use the judge key as-is, no base_url.
    5. ``provider == "anthropic"`` (direct or bedrock) — Anthropic has no embeddings API.
       Raises a clear error directing the user to set ``embedding_api_key`` on the metric config.
    """
    retry_kwargs = _retry_kwargs(metadata.get("max_retries"))
    embedding_api_key = metadata.get("embedding_api_key")
    embedding_model = metadata.get("embedding_model") or "text-embedding-3-small"

    # 1. Explicit per-metric embedding credential — always wins.
    # Targets platform.openai.com directly; no base_url needed.
    if embedding_api_key:
        return OpenAIEmbedding(api_key=embedding_api_key, model=embedding_model, **retry_kwargs)

    provider = metadata.get("provider", "openai")

    use_gateway = _uses_embedding_gateway(metadata, provider)
    gateway_path = metadata.get("llm_gateway_path", "/llm-gw/v1")

    # 2. Harness-managed (gateway) — PAT via x-api-key.
    if use_gateway:
        if HarnessGatewayOpenAIEmbedding is None:
            raise ValueError("Harness gateway provider requires: pip install 'harness-evals[llm]'")
        from harness_evals.llm.harness_gateway import resolve_gateway_base_url

        base_url = metadata.get("base_url") or resolve_gateway_base_url(gateway_path)
        api_key = _resolve_gateway_key(metadata.get("api_key"), provider)
        if not base_url or not api_key:
            raise ValueError(
                "Harness-managed connector requires HARNESS_BASE_URL and HARNESS_TOKEN (or "
                "LLM_GATEWAY_API_KEY) env vars to route embeddings through the gateway"
            )
        embed_kwargs: dict[str, Any] = {
            "model": embedding_model,
            "api_key": api_key,
            "base_url": base_url,
            "gateway_path": gateway_path,
            **retry_kwargs,
        }
        for key in ("x_source", "x_source_class"):
            if metadata.get(key) is not None:
                embed_kwargs[key] = metadata[key]
        return HarnessGatewayOpenAIEmbedding(**embed_kwargs)

    # 3. OpenAI via Bedrock — same bearer, Bedrock OpenAI-compat endpoint.
    if provider in ("bedrock_openai", "openai") and (provider == "bedrock_openai" or metadata.get("bedrock")):
        region = (
            metadata.get("region")
            or os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION")
            or "us-east-1"
        )
        base_url = f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1"
        api_key = metadata.get("api_key")
        if not api_key:
            raise ValueError(
                "Bedrock OpenAI embedding requires an API key (the Bedrock bearer token). "
                "Ensure the judge connector key is decrypted and available in metric metadata."
            )
        return OpenAIEmbedding(api_key=api_key, base_url=base_url, model=embedding_model, **retry_kwargs)

    # 4. Direct OpenAI — use the judge key.
    if provider == "openai":
        api_key = metadata.get("api_key")
        kwargs: dict[str, Any] = {"model": embedding_model, **retry_kwargs}
        if api_key:
            kwargs["api_key"] = api_key
        try:
            return OpenAIEmbedding(**kwargs)
        except ValueError as err:
            raise ValueError(
                "Embedding-based metric requires an OpenAI API key. "
                "Set it via 'embedding_api_key' in the metric config, or set OPENAI_API_KEY."
            ) from err

    # 5. Anthropic (direct or Bedrock) — no embeddings API exists.
    raise ValueError(
        f"The judge connector uses provider '{provider}', which has no embeddings API. "
        "Embedding-based metrics (answer_correctness, answer_similarity, embedding_similarity) "
        "require an OpenAI-compatible embedding backend. "
        "Set 'embedding_api_key' in the metric config with a valid OpenAI key."
    )


def build_decision_provider(config: dict[str, Any], *, allow_code_loading: bool = True) -> Any:
    """Instantiate the correct decision-primitive provider from config metadata."""
    metadata = config.get("metadata", {})
    provider_instance = metadata.get("provider_instance")
    if provider_instance is not None:
        if not allow_code_loading:
            raise ValueError(
                "A pre-built 'provider_instance' is not allowed in server-side/online execution. "
                "Use the CLI or SDK to run decision metrics with a custom provider locally."
            )
        if not isinstance(provider_instance, BaseDecisionProvider):
            raise ValueError(
                f"metadata['provider_instance'] must be a BaseDecisionProvider, got {type(provider_instance)!r}"
            )
        return provider_instance

    provider = metadata.get("provider", "typesafe")
    if provider != "typesafe":
        raise ValueError(f"Unknown decision provider: {provider!r}. Available: ['typesafe']")
    if TypeSafeDecisionProvider is None:
        raise ValueError(
            "Decision metrics require the 'decision' optional dependency: pip install 'harness-evals[decision]'"
        )

    kwargs: dict[str, Any] = {}
    if metadata.get("model") is not None:
        kwargs["model"] = metadata["model"]
    if metadata.get("api_key") is not None:
        kwargs["api_key"] = metadata["api_key"]
    if metadata.get("timeout") is not None:
        kwargs["timeout"] = float(metadata["timeout"])
    return TypeSafeDecisionProvider(**kwargs)


def _build_llm_metric(
    config: dict[str, Any],
    score_name: str | None,
    threshold: float,
    *,
    builtins_only: bool = False,
) -> BaseMetric:
    if OpenAILLM is None and AnthropicLLM is None:
        raise ValueError("LLM metric requires the 'llm' optional dependency.")

    llm = build_llm_provider(config)
    kind = config.get("kind")
    registry = _llm_metric_registry(builtins_only=True) if builtins_only else _llm_metric_registry()
    metric_class = registry.get(kind) if kind else None
    options = config.get("options") or {}

    if metric_class is not None:
        if metric_class is AnswerCorrectnessMetric:
            embedding = build_embedding_provider(config.get("metadata", {}))
            _validate_constructor_options(metric_class, options)
            try:
                metric = metric_class(llm=llm, embedding=embedding, threshold=threshold, **options)
            except TypeError as e:
                if "got multiple values for keyword argument" in str(e):
                    import re

                    match = re.search(r"keyword argument '(\w+)'", str(e))
                    key = match.group(1) if match else "unknown"
                    raise TypeError(
                        f"{metric_class.__name__} option(s) conflict with factory-supplied arguments: {key}"
                    ) from None
                raise

        else:
            kind_kwargs: dict[str, Any] = {}
            if "criteria" in config:
                kind_kwargs["criteria"] = config["criteria"]
            if "rubric" in config and isinstance(config["rubric"], dict):
                kind_kwargs["rubric"] = {int(k): v for k, v in config["rubric"].items()}
            if "prompt_instructions" in config:
                kind_kwargs["prompt_instructions"] = config["prompt_instructions"]
            if "allowed_topics" in config:
                kind_kwargs["allowed_topics"] = config["allowed_topics"]
            if kind == "role_violation" and "role_description" in config:
                kind_kwargs["role_description"] = config["role_description"]
            reserved_options = set(kind_kwargs)
            runtime_only = set(getattr(metric_class, "factory_reserved_options", ()))
            _validate_constructor_options(metric_class, options, reserved_options, runtime_only=runtime_only)
            try:
                metric = metric_class(llm=llm, threshold=threshold, **kind_kwargs, **options)
            except TypeError as e:
                if "got multiple values for keyword argument" in str(e):
                    import re

                    match = re.search(r"keyword argument '(\w+)'", str(e))
                    key = match.group(1) if match else "unknown"
                    raise TypeError(
                        f"{metric_class.__name__} option(s) conflict with factory-supplied arguments: {key}"
                    ) from None
                raise

    else:
        rubric = config.get("rubric")
        if isinstance(rubric, dict):
            metric = RubricJudgeMetric(llm, rubric={int(k): v for k, v in rubric.items()}, threshold=threshold)
            metric.name = score_name or kind or "llm_judge"
            return metric
        criteria_text = _extract_criteria(config)
        metric = GEvalMetric(llm=llm, criteria=criteria_text, threshold=threshold)

    metric.name = score_name or kind or "llm_judge"
    return metric


def _build_embedding_metric(
    config: dict[str, Any],
    score_name: str | None,
    threshold: float,
    *,
    builtins_only: bool = False,
) -> BaseMetric:
    kind = config.get("kind")
    if not kind:
        raise ValueError("Embedding metric config must have 'kind' field")

    registry = _embedding_registry(builtins_only=True) if builtins_only else _embedding_registry()
    if kind not in registry:
        raise ValueError(f"Unknown embedding kind: {kind!r}. Available: {sorted(registry.keys())}")

    metadata = config.get("metadata", {})
    embedding = build_embedding_provider(metadata)

    metric_class = registry[kind]
    options = config.get("options") or {}
    _validate_constructor_options(metric_class, options)
    metric = metric_class(embedding=embedding, threshold=threshold, **options)

    metric.name = score_name or kind
    return metric


def _build_decision_metric(
    config: dict[str, Any],
    score_name: str | None,
    threshold: float,
    *,
    allow_code_loading: bool = True,
    builtins_only: bool = False,
) -> BaseMetric:
    kind = config.get("kind")
    if not kind:
        raise ValueError("Decision metric config must have 'kind' field")

    registry = _decision_registry(builtins_only=True) if builtins_only else _decision_registry()
    if kind not in registry:
        raise ValueError(f"Unknown decision kind: {kind!r}. Available: {sorted(registry.keys())}")

    metric_class = registry[kind]
    provider = build_decision_provider(config, allow_code_loading=allow_code_loading)
    options = config.get("options") or {}

    kind_kwargs: dict[str, Any] = {}
    if "instructions" in config:
        kind_kwargs["instructions"] = config["instructions"]
    if "criteria" in config:
        kind_kwargs["criteria"] = config["criteria"]

    reserved_options = {"provider", *kind_kwargs}
    _validate_constructor_options(metric_class, options, reserved_options)
    metric = metric_class(provider=provider, threshold=threshold, **kind_kwargs, **options)

    metric.name = score_name or kind
    return metric


def _extract_criteria(config: dict[str, Any]) -> str:
    """Extract criteria/rubric text from config for GEval fallback."""
    criteria_list = config.get("criteria", [])
    prompt_config = config.get("prompt", {})
    if isinstance(prompt_config, dict):
        messages = prompt_config.get("messages", [])
        criteria_text = "\n".join(msg.get("content", "") for msg in messages).strip()
    else:
        criteria_text = str(prompt_config) if prompt_config else ""

    if not criteria_text and criteria_list:
        if isinstance(criteria_list, list):
            criteria_text = "; ".join(str(c) for c in criteria_list)
        else:
            criteria_text = str(criteria_list)

    return criteria_text or "Is the response accurate, relevant, and complete?"


def _build_heuristic_metric(
    config: dict[str, Any],
    score_name: str | None,
    threshold: float,
    *,
    builtins_only: bool = False,
) -> BaseMetric:
    kind = config.get("kind")
    if not kind:
        raise ValueError("Heuristic metric config must have 'kind' field")

    registry = _heuristic_registry(builtins_only=True) if builtins_only else _heuristic_registry()
    if kind not in registry:
        raise ValueError(f"Unknown heuristic kind: {kind!r}. Available: {sorted(registry.keys())}")
    metric_class = registry[kind]
    options = config.get("options") or {}

    _validate_constructor_options(metric_class, options)
    metric = metric_class(threshold=threshold, **options)

    metric.name = score_name or kind
    return metric


def _build_code_metric(
    config: dict[str, Any],
    score_name: str | None,
    threshold: float,
    suite_path: Path | None,
    *,
    allow_code_loading: bool = True,
) -> BaseMetric:
    """Build code metric — supports module:ClassName or relative file path."""
    path = config.get("path")
    if not path:
        raise ValueError("Code metric config must have 'path' field")

    if not allow_code_loading:
        raise ValueError(
            "Code metrics are not allowed in server-side/online execution. "
            "Use the CLI or SDK to run code metrics locally."
        )

    if ":" in path:
        module_name, class_name = path.split(":", 1)
        _ALLOWED_MODULE_PREFIXES = ("harness_evals.",)
        if not any(module_name.startswith(prefix) for prefix in _ALLOWED_MODULE_PREFIXES):
            raise ValueError(
                f"Code metric module '{module_name}' is not from an allowed package. "
                f"Allowed prefixes: {_ALLOWED_MODULE_PREFIXES}"
            )
        module = importlib.import_module(module_name)
        metric_class = getattr(module, class_name)
    else:
        p = Path(path)
        if p.is_absolute():
            full_path = p.resolve()
            if not full_path.exists():
                raise ValueError(f"Code metric file not found: {full_path}")
        else:
            if suite_path is None:
                raise ValueError(
                    f"Code metric path '{path}' is a relative file path but no suite_path was provided to resolve it"
                )
            full_path = (suite_path.parent / path).resolve()
            suite_dir = suite_path.parent.resolve()
            if not str(full_path).startswith(str(suite_dir) + "/") and full_path != suite_dir:
                raise ValueError(f"Code metric path '{path}' resolves outside the suite directory")
        spec = importlib.util.spec_from_file_location("metric_module", full_path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Could not load metric from {full_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        metric_class = _find_metric_class(module)
        if metric_class is None:
            raise ValueError(f"Metric module {full_path} must contain a BaseMetric subclass")

    if not issubclass(metric_class, BaseMetric):
        raise ValueError(f"{metric_class.__name__} must extend BaseMetric, got {metric_class}")

    extra_config = config.get("config") or {}
    _validate_constructor_options(metric_class, extra_config)
    metric = metric_class(threshold=threshold, **extra_config)

    metric.name = score_name or path
    return metric


def _build_composite_metric(
    config: dict[str, Any],
    score_name: str | None,
    threshold: float,
    suite_path: Path | None,
    *,
    allow_code_loading: bool = True,
    builtins_only: bool = False,
) -> BaseMetric:
    sub_configs = config.get("metrics", [])
    aggregation = config.get("aggregation", "average")
    metadata = config.get("metadata")
    retry_kwargs = _retry_kwargs(metadata.get("max_retries")) if isinstance(metadata, dict) else {}

    if not sub_configs:
        raise ValueError("Composite metric must have at least one sub-metric")

    sub_metrics: list[BaseMetric] = []
    weights: list[float] = []
    for ref_config in sub_configs:
        ref = ref_config.get("ref")
        if not ref:
            raise ValueError("Composite sub-metric must have 'ref' field")
        raw_weight = ref_config.get("weight", 1.0)
        weight = float(raw_weight) if raw_weight is not None else 1.0

        sub_type = ref_config.get("type")
        sub_config = ref_config.get("config") or {}
        if retry_kwargs and sub_type in ("llm", "ai_judge", "embedding", "composite"):
            sub_metadata = sub_config.get("metadata", {})
            if not isinstance(sub_metadata, dict):
                raise ValueError("child metadata must be a mapping when composite max_retries is configured")
            sub_config = {**sub_config, "metadata": {**retry_kwargs, **sub_metadata}}
        elif retry_kwargs and sub_type in ("code", "decision"):
            raise ValueError(f"composite max_retries cannot configure metric type {sub_type!r}")
        if sub_type:
            sub_metric = build_metric(
                sub_type,
                sub_config,
                score_name=ref,
                suite_path=suite_path,
                allow_code_loading=allow_code_loading,
                builtins_only=builtins_only,
            )
        else:
            raise ValueError(f"Composite sub-metric '{ref}' must have 'type' field")

        sub_metrics.append(sub_metric)
        weights.append(weight)

    if aggregation == "weighted_average" and sum(weights) == 0:
        raise ValueError("Composite metric weighted_average has zero total weight")

    final_name = score_name or "composite"

    class CompositeMetric(BaseMetric):
        def __init__(self) -> None:
            super().__init__(name=final_name, dimension=Dimension.CORRECTNESS, threshold=threshold)
            self.sub_metrics = sub_metrics
            self.weights = weights
            self.aggregation = aggregation
            self.eval_inputs = MetricInputs.union(*(metric.eval_inputs for metric in sub_metrics))

        def _build_score(
            self,
            sub_scores: list[float],
            sub_weights: list[float],
            sub_details: list[dict[str, Any]],
        ) -> Score | None:
            if not sub_scores:
                return None

            if self.aggregation == "weighted_average":
                total_w = sum(sub_weights)
                if total_w == 0:
                    return None
                final = sum(s * w for s, w in zip(sub_scores, sub_weights, strict=True)) / total_w
            elif self.aggregation == "min":
                final = min(sub_scores)
            elif self.aggregation == "max":
                final = max(sub_scores)
            elif self.aggregation == "all_pass":
                final = 1.0 if all(s >= 1.0 for s in sub_scores) else 0.0
            else:
                final = sum(sub_scores) / len(sub_scores)

            return Score(
                name=self.name,
                value=max(0.0, min(1.0, final)),
                threshold=self.threshold,
                metadata={"sub_scores": sub_details, "aggregation": self.aggregation},
            )

        async def a_measure(self, eval_case: EvalCase) -> Score | None:
            sub_scores: list[float] = []
            sub_weights: list[float] = []
            sub_details: list[dict[str, Any]] = []
            for m, weight in zip(self.sub_metrics, self.weights, strict=True):
                s = await m.a_measure(eval_case)
                if asyncio.iscoroutine(s):
                    s = await s
                if s is None:
                    continue
                sub_scores.append(s.value)
                sub_weights.append(weight)
                sub_details.append({"name": m.name, "value": s.value})

            return self._build_score(sub_scores, sub_weights, sub_details)

        def measure(self, eval_case: EvalCase) -> Score | None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop and loop.is_running():
                logger.warning(
                    "Composite metric '%s' is being measured synchronously inside a running event loop; "
                    "async sub-metrics may be skipped.",
                    self.name,
                )
                sub_scores: list[float] = []
                sub_weights: list[float] = []
                sub_details: list[dict[str, Any]] = []
                for m, weight in zip(self.sub_metrics, self.weights, strict=True):
                    s = m.measure(eval_case)
                    if asyncio.iscoroutine(s):
                        s.close()
                        continue
                    if s is None:
                        continue
                    sub_scores.append(s.value)
                    sub_weights.append(weight)
                    sub_details.append({"name": m.name, "value": s.value})
                return self._build_score(sub_scores, sub_weights, sub_details)
            return asyncio.run(self.a_measure(eval_case))

    _FACTORY_COMPOSITE_CLASSES.add(CompositeMetric)
    return CompositeMetric()


def _find_metric_class(module: Any) -> type[BaseMetric] | None:
    fallback = None
    for attr_name in dir(module):
        obj = getattr(module, attr_name)
        if isinstance(obj, type) and issubclass(obj, BaseMetric) and obj is not BaseMetric:
            if obj.__module__ == module.__name__:
                return obj
            if fallback is None:
                fallback = obj
    return fallback
