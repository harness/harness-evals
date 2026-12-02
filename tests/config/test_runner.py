"""Tests for config runner — builder functions and run_config."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from harness_evals.config.runner import (
    apply_json_result_file,
    build_baseline_store,
    build_metric,
    build_sink,
    build_target,
    gate_against_baseline,
    run_config,
    scores_to_baseline_dict,
)
from harness_evals.config.schema import (
    BaselineSpec,
    EvalConfig,
    MetricSpec,
    SinkSpec,
    TargetSpec,
    loads_config,
)
from harness_evals.core.score import Score
from harness_evals.errors import BaselineRegressionError, HarnessEvalsError, UnknownMetricError
from harness_evals.refs import ResourceRef
from harness_evals.sinks.json_sink import JsonSink
from harness_evals.sinks.stdout import StdoutSink

# ---------------------------------------------------------------------------
# build_metric
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestBuildMetric:
    def test_deterministic_metric(self) -> None:
        metric = build_metric(MetricSpec(kind="exact_match"))
        assert metric.name == "exact_match"
        assert metric.threshold == 1.0

    def test_threshold_override(self) -> None:
        metric = build_metric(MetricSpec(kind="exact_match", threshold=0.8))
        assert metric.threshold == 0.8

    def test_params_forwarded(self) -> None:
        metric = build_metric(MetricSpec(kind="latency", params={"max_ms": 2000}))
        assert metric.max_ms == 2000

    def test_unknown_kind_raises(self) -> None:
        with pytest.raises(UnknownMetricError, match="no_such_metric"):
            build_metric(MetricSpec(kind="no_such_metric"))

    def test_llm_metric_without_llm_raises(self) -> None:
        with pytest.raises(HarnessEvalsError, match="requires an LLM"):
            build_metric(MetricSpec(kind="geval", params={"criteria": "test"}))

    def test_llm_metric_with_llm(self, mock_llm) -> None:
        llm = mock_llm()
        metric = build_metric(MetricSpec(kind="geval", params={"criteria": "Is it correct?"}), llm=llm)
        assert metric.name == "geval"

    @pytest.mark.parametrize(
        "kind",
        [
            "turn_faithfulness",
            "turn_contextual_precision",
            "turn_contextual_recall",
            "turn_contextual_relevancy",
        ],
    )
    def test_turn_level_rag_metrics_registered(self, kind: str, mock_llm) -> None:
        # Regression: these were exported but not in the registry, so config
        # users specifying them hit UnknownMetricError (PR #38 medium finding).
        metric = build_metric(MetricSpec(kind=kind), llm=mock_llm())
        assert metric.name == kind

    def test_turn_level_rag_metric_without_llm_raises(self) -> None:
        with pytest.raises(HarnessEvalsError, match="requires an LLM"):
            build_metric(MetricSpec(kind="turn_faithfulness"))

    def test_embedding_metric_without_embedding_raises(self) -> None:
        with pytest.raises(HarnessEvalsError, match="embedding_model"):
            build_metric(MetricSpec(kind="embedding_similarity"))

    def test_embedding_metric_with_embedding(self) -> None:
        from harness_evals.llm.embedding import BaseEmbedding

        class StubEmbedding(BaseEmbedding):
            async def embed(self, texts: list[str]) -> list[list[float]]:
                return [[1.0, 0.0] for _ in texts]

        emb = StubEmbedding()
        metric = build_metric(MetricSpec(kind="embedding_similarity", threshold=0.9), embedding=emb)
        assert metric.name == "embedding_similarity"
        assert metric.threshold == 0.9
        assert metric.embedding is emb

    def test_decision_metric_without_provider_raises(self) -> None:
        with pytest.raises(HarnessEvalsError, match="decision_provider"):
            build_metric(
                MetricSpec(
                    kind="decision_noul",
                    params={"instructions": "Check policy", "criteria": "Contains PII?"},
                )
            )

    def test_decision_metric_with_provider(self) -> None:
        from harness_evals.decision.base import BaseDecisionProvider
        from harness_evals.decision.types import DecisionResponse

        class StubDecisionProvider(BaseDecisionProvider):
            async def a_ask(self, state, questions):
                return DecisionResponse(model="stub", answers={}, input_tokens=0, output_tokens=0)

        provider = StubDecisionProvider()
        metric = build_metric(
            MetricSpec(
                kind="decision_noul",
                threshold=0.8,
                params={"instructions": "Check policy", "criteria": "Contains PII?"},
            ),
            decision_provider=provider,
        )
        assert metric.name == "noul"
        assert metric.threshold == 0.8
        assert metric.provider is provider

    def test_resolves_env_vars_in_metric_params(self, monkeypatch: pytest.MonkeyPatch, mock_llm) -> None:
        monkeypatch.setenv("EVAL_CRITERIA", "Must cite primary documentation")
        metric = build_metric(MetricSpec(kind="geval", params={"criteria": "${EVAL_CRITERIA}"}), llm=mock_llm())
        assert metric.criteria == "Must cite primary documentation"

    @pytest.mark.parametrize(
        ("kind", "legacy_params", "attr", "expected"),
        [
            ("latency", {"max_value": 1500}, "max_ms", 1500),
            ("token_cost", {"max_value": 500}, "max_tokens", 500),
            ("cost_efficiency", {"max_value": 0.25}, "max_cost_usd", 0.25),
            ("bleu", {"max_ngram": 3}, "max_n", 3),
            ("tool_correctness", {"pair": "subset"}, "mode", "subset"),
        ],
    )
    def test_legacy_heuristic_option_aliases_translated(
        self, kind: str, legacy_params: dict, attr: str, expected: object
    ) -> None:
        metric = build_metric(MetricSpec(kind=kind, params=legacy_params))
        assert getattr(metric, attr) == expected

    def test_legacy_heuristic_option_collision_prefers_canonical(self) -> None:
        metric = build_metric(MetricSpec(kind="latency", params={"max_value": 9999, "max_ms": 1200}))
        assert metric.max_ms == 1200

    @pytest.mark.parametrize("ambiguous_value", [0.05, 50, True, False])
    def test_legacy_token_cost_rejects_ambiguous_values(self, ambiguous_value: object) -> None:
        with pytest.raises(TypeError):
            build_metric(MetricSpec(kind="token_cost", params={"max_value": ambiguous_value}))


# ---------------------------------------------------------------------------
# env var resolution in model params
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGatewayProviderAliases:
    def test_every_factory_gateway_provider_is_resolvable(self) -> None:
        from harness_evals.config.runner import _LLM_PROVIDERS
        from harness_evals.metrics.factory import _GATEWAY_PROVIDERS

        assert set(_LLM_PROVIDERS) >= _GATEWAY_PROVIDERS

    def test_gateway_alias_maps_to_same_class(self) -> None:
        from harness_evals.config.runner import _LLM_PROVIDERS

        assert _LLM_PROVIDERS["harness_llm_gateway"] == _LLM_PROVIDERS["harness_gateway"]


@pytest.mark.unit
class TestEnvVarResolution:
    def test_resolve_env_in_build_llm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MY_TEST_KEY", "sk-test-123")
        from harness_evals.config.runner import _resolve_env_in_params

        result = _resolve_env_in_params({"api_key": "${MY_TEST_KEY}", "temperature": 0.5})
        assert result["api_key"] == "sk-test-123"
        assert result["temperature"] == 0.5

    def test_missing_env_var_raises(self) -> None:
        from harness_evals.config.runner import _resolve_env_in_params

        with pytest.raises(ValueError, match="NONEXISTENT_VAR_XYZ"):
            _resolve_env_in_params({"api_key": "${NONEXISTENT_VAR_XYZ}"})

    def test_literal_strings_untouched(self) -> None:
        from harness_evals.config.runner import _resolve_env_in_params

        result = _resolve_env_in_params({"api_key": "sk-literal", "model": "gpt-4o"})
        assert result["api_key"] == "sk-literal"
        assert result["model"] == "gpt-4o"

    def test_resolves_nested_env_values(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("API_HOST", "http://localhost:8000")
        monkeypatch.setenv("ORG_ID", "default")
        monkeypatch.setenv("PROJECT_ID", "demo")
        from harness_evals.config.runner import _resolve_env_in_params

        result = _resolve_env_in_params(
            {
                "url": "${API_HOST}/chat?org=${ORG_ID}&project=${PROJECT_ID}",
                "headers": {"X-Org": "${ORG_ID}"},
                "body_template": {
                    "harness_context": {
                        "org_id": "${ORG_ID}",
                        "project_id": "${PROJECT_ID}",
                    },
                    "events": ["${ORG_ID}", "literal"],
                },
            }
        )

        assert result["url"] == "http://localhost:8000/chat?org=default&project=demo"
        assert result["headers"]["X-Org"] == "default"
        assert result["body_template"]["harness_context"]["org_id"] == "default"
        assert result["body_template"]["harness_context"]["project_id"] == "demo"
        assert result["body_template"]["events"] == ["default", "literal"]

    def test_resolves_inline_env_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPTIONAL_TAG", raising=False)
        from harness_evals.config.runner import _resolve_env_in_params

        result = _resolve_env_in_params({"tag": "${OPTIONAL_TAG:-fallback}"})
        assert result["tag"] == "fallback"

    def test_inline_env_default_overridden_by_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPTIONAL_TAG", "custom")
        from harness_evals.config.runner import _resolve_env_in_params

        result = _resolve_env_in_params({"tag": "${OPTIONAL_TAG:-fallback}"})
        assert result["tag"] == "custom"


@pytest.mark.unit
class TestBuildSink:
    def test_stdout(self) -> None:
        sink = build_sink(SinkSpec(type="stdout"))
        assert isinstance(sink, StdoutSink)

    def test_json_with_path(self, tmp_path) -> None:
        sink = build_sink(SinkSpec(type="json", params={"path": str(tmp_path / "out.jsonl")}))
        assert isinstance(sink, JsonSink)

    def test_json_resolves_env_path(self, tmp_path, monkeypatch) -> None:
        out = tmp_path / "custom-results.jsonl"
        monkeypatch.setenv("EVAL_RESULT_FILE", str(out))
        sink = build_sink(
            SinkSpec(
                type="json",
                params={"path": "${EVAL_RESULT_FILE:-./output/default.jsonl}"},
            )
        )
        assert isinstance(sink, JsonSink)
        assert sink.path == out

    def test_html_sink(self, tmp_path) -> None:
        from harness_evals.reporting.html_sink import HtmlSink

        out = tmp_path / "report.html"
        sink = build_sink(SinkSpec(type="html", params={"path": str(out), "title": "My Report"}))
        assert isinstance(sink, HtmlSink)
        assert sink.path == out

    def test_bare_html_sink_uses_default_path_and_bare_json_raises_harness_error(self) -> None:
        from pathlib import Path

        from harness_evals.reporting.html_sink import HtmlSink

        html_sink = build_sink(SinkSpec(type="html"))
        assert isinstance(html_sink, HtmlSink)
        assert html_sink.path == Path("eval-report.html")

        with pytest.raises(HarnessEvalsError, match="path"):
            build_sink(SinkSpec(type="json"))

    def test_otlp_sink(self) -> None:
        from unittest.mock import MagicMock

        from harness_evals.sinks.otlp_sink import OtlpSink

        mock_metric_exporter = MagicMock()
        mock_span_exporter = MagicMock()
        with patch(
            "harness_evals.sinks.otlp_sink._load_http_exporters",
            return_value=(mock_metric_exporter, mock_span_exporter),
        ):
            sink = build_sink(SinkSpec(type="otlp", params={"endpoint": "http://localhost:4318", "protocol": "http"}))
            try:
                assert isinstance(sink, OtlpSink)
            finally:
                sink.shutdown()

    def test_langfuse_sink(self) -> None:
        from harness_evals.sinks.langfuse_sink import LangfuseSink

        with patch("harness_evals.sinks.langfuse_sink.Langfuse"):
            sink = build_sink(
                SinkSpec(
                    type="langfuse",
                    params={"public_key": "pk-test", "secret_key": "sk-test", "host": "http://localhost:3000"},
                )
            )
            assert isinstance(sink, LangfuseSink)

    def test_otlp_sink_missing_extra_raises_clear_install_hint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import builtins

        from harness_evals.errors import MissingAdapterError

        real_import = builtins.__import__

        def block_otlp(name, *args, **kwargs):
            if name == "harness_evals.sinks.otlp_sink":
                raise ImportError("No module named 'opentelemetry'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", block_otlp)
        with pytest.raises(MissingAdapterError, match=r"harness-evals\[otlp\]"):
            build_sink(SinkSpec(type="otlp"))

    def test_langfuse_sink_missing_extra_raises_clear_install_hint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import builtins

        from harness_evals.errors import MissingAdapterError

        real_import = builtins.__import__

        def block_langfuse(name, *args, **kwargs):
            if name == "harness_evals.sinks.langfuse_sink":
                raise ImportError("No module named 'langfuse'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", block_langfuse)
        with pytest.raises(MissingAdapterError, match=r"harness-evals\[langfuse\]"):
            build_sink(SinkSpec(type="langfuse"))


@pytest.mark.unit
class TestApplyJsonResultFile:
    def test_overrides_json_sink_path(self) -> None:
        from harness_evals.config.schema import SinkSpec, TargetSpec
        from harness_evals.refs import ResourceRef

        cfg = EvalConfig(
            name="test",
            dataset=ResourceRef(source="local", id="data.jsonl"),
            target=TargetSpec(type="http", params={"url": "http://localhost"}),
            metrics=[],
            sinks=[
                SinkSpec(type="stdout"),
                SinkSpec(type="json", params={"path": "./output/default.jsonl"}),
            ],
        )
        apply_json_result_file(cfg, "./output/custom.jsonl")
        assert cfg.sinks[1].params["path"] == "./output/custom.jsonl"

    def test_raises_when_no_json_sink(self) -> None:
        from harness_evals.config.schema import SinkSpec, TargetSpec
        from harness_evals.errors import HarnessEvalsError
        from harness_evals.refs import ResourceRef

        cfg = EvalConfig(
            name="test",
            dataset=ResourceRef(source="local", id="data.jsonl"),
            target=TargetSpec(type="http", params={"url": "http://localhost"}),
            metrics=[],
            sinks=[SinkSpec(type="stdout")],
        )
        with pytest.raises(HarnessEvalsError, match="No JSON sink"):
            apply_json_result_file(cfg, "./output/custom.jsonl")

    def test_csv(self, tmp_path) -> None:
        from harness_evals.sinks.csv_sink import CsvSink

        sink = build_sink(SinkSpec(type="csv", params={"path": str(tmp_path / "out.csv")}))
        assert isinstance(sink, CsvSink)


# ---------------------------------------------------------------------------
# build_target
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestBuildTarget:
    async def test_http_target(self) -> None:
        spec = TargetSpec(type="http", params={"url": "http://localhost:8080/run"})
        target = await build_target(spec)
        from harness_evals.targets.http import HttpTarget

        assert isinstance(target, HttpTarget)
        assert target.url == "http://localhost:8080/run"

    async def test_http_target_with_bearer_auth(self) -> None:
        spec = TargetSpec(
            type="http",
            params={
                "url": "http://localhost:8080/run",
                "auth": {"type": "bearer", "token": "tok123"},
            },
        )
        target = await build_target(spec)
        from harness_evals.targets.auth import BearerAuth

        assert isinstance(target.auth, BearerAuth)

    async def test_streaming_http_target_resolves_env_in_params(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("API_HOST", "http://localhost:8000")
        monkeypatch.setenv("ACCOUNT_ID", "acct")
        monkeypatch.setenv("ORG_ID", "default")
        monkeypatch.setenv("PROJECT_ID", "demo")
        spec = TargetSpec(
            type="streaming_http",
            params={
                "url": "${API_HOST}/chat/unified?orgIdentifier=${ORG_ID}&projectIdentifier=${PROJECT_ID}",
                "body_template": {
                    "prompt": None,
                    "stream": True,
                    "harness_context": {
                        "account_id": "${ACCOUNT_ID}",
                        "org_id": "${ORG_ID}",
                        "project_id": "${PROJECT_ID}",
                    },
                },
            },
        )

        target = await build_target(spec)
        from harness_evals.targets.streaming_http import StreamingHttpTarget

        assert isinstance(target, StreamingHttpTarget)
        assert target.url == "http://localhost:8000/chat/unified?orgIdentifier=default&projectIdentifier=demo"
        assert target.body_template is not None
        assert target.body_template["harness_context"] == {
            "account_id": "acct",
            "org_id": "default",
            "project_id": "demo",
        }

    async def test_prompt_target(self, tmp_path) -> None:
        prompt_path = tmp_path / "prompt.txt"
        prompt_path.write_text("Answer {{input}}", encoding="utf-8")

        spec = TargetSpec(
            type="prompt",
            params={
                "prompt": str(prompt_path),
                "model": {"provider": "openai", "name": "gpt-4o"},
            },
        )

        with patch("harness_evals.config.runner.build_llm") as mock_build_llm:
            mock_build_llm.return_value = AsyncMock()
            target = await build_target(spec)

        from harness_evals.targets.prompt import PromptTarget

        assert isinstance(target, PromptTarget)

    async def test_prompt_target_missing_prompt_raises(self) -> None:
        spec = TargetSpec(type="prompt", params={"model": {"provider": "openai", "name": "gpt-4o"}})
        with pytest.raises(HarnessEvalsError, match="prompt"):
            await build_target(spec)

    async def test_prompt_target_missing_model_raises(self, tmp_path) -> None:
        prompt_path = tmp_path / "prompt.txt"
        prompt_path.write_text("Answer {{input}}", encoding="utf-8")
        spec = TargetSpec(type="prompt", params={"prompt": str(prompt_path)})
        with pytest.raises(HarnessEvalsError, match="model"):
            await build_target(spec)


# ---------------------------------------------------------------------------
# build_baseline_store
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestBuildBaselineStore:
    def test_json_store(self, tmp_path) -> None:
        spec = BaselineSpec(store="json", path=str(tmp_path / "baselines"))
        store = build_baseline_store(spec)
        from harness_evals.baseline.json_store import JsonBaselineStore

        assert isinstance(store, JsonBaselineStore)


# ---------------------------------------------------------------------------
# scores_to_baseline_dict
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestScoresToBaselineDict:
    def test_pivots_correctly(self) -> None:
        scores = [
            [Score(name="exact_match", value=1.0, threshold=0.8), Score(name="latency", value=0.9, threshold=0.5)],
            [Score(name="exact_match", value=0.5, threshold=0.8), Score(name="latency", value=0.7, threshold=0.5)],
        ]
        result = scores_to_baseline_dict(scores)
        assert len(result["exact_match"]) == 2
        assert len(result["latency"]) == 2
        assert result["exact_match"][0].value == 1.0
        assert result["exact_match"][1].value == 0.5


# ---------------------------------------------------------------------------
# gate_against_baseline
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGateAgainstBaseline:
    def test_raises_on_regression(self, tmp_path) -> None:
        from harness_evals.baseline.json_store import JsonBaselineStore

        baseline_dir = str(tmp_path / "baselines")
        store = JsonBaselineStore(baseline_dir=baseline_dir)
        store.save("baseline-run", {"m": [Score(name="m", value=0.9, threshold=0.5)]})

        spec = BaselineSpec(store="json", path=baseline_dir, tolerance=0.05)
        current_scores = [[Score(name="m", value=0.5, threshold=0.5)]]

        with pytest.raises(BaselineRegressionError):
            gate_against_baseline(current_scores, spec)

    def test_passes_when_no_regression(self, tmp_path) -> None:
        from harness_evals.baseline.json_store import JsonBaselineStore

        baseline_dir = str(tmp_path / "baselines")
        store = JsonBaselineStore(baseline_dir=baseline_dir)
        store.save("baseline-run", {"m": [Score(name="m", value=0.9, threshold=0.5)]})

        spec = BaselineSpec(store="json", path=baseline_dir, tolerance=0.05)
        current_scores = [[Score(name="m", value=0.9, threshold=0.5)]]

        gate_against_baseline(current_scores, spec)


# ---------------------------------------------------------------------------
# run_config end-to-end (mocked)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRunConfig:
    @pytest.mark.parametrize(
        ("field_name", "empty_value"),
        [("golden_ids", []), ("modules", []), ("golden_tags", {})],
    )
    def test_explicit_empty_filter_fails_closed(self, tmp_path, field_name, empty_value) -> None:
        dataset_path = tmp_path / "goldens.jsonl"
        dataset_path.write_text('{"id": "row-a", "input": "a", "expected": "A"}\n')
        cfg = EvalConfig(
            name="test",
            dataset=ResourceRef(source="local", id=str(dataset_path)),
            target=TargetSpec(type="http", params={"url": "http://localhost"}),
            metrics=[MetricSpec(kind="exact_match")],
            sinks=[],
        )
        setattr(cfg, field_name, empty_value)

        with pytest.raises(HarnessEvalsError, match="must contain at least one"):
            run_config(cfg)

    def test_end_to_end_with_local_dataset(self, tmp_path) -> None:
        dataset_path = tmp_path / "goldens.jsonl"
        dataset_path.write_text('{"input": "2+2?", "expected": "4"}\n')

        prompt_path = tmp_path / "prompt.txt"
        prompt_path.write_text("Answer: {{input}}", encoding="utf-8")

        from tests.conftest import MockLLM

        mock = MockLLM()

        cfg = EvalConfig(
            name="test",
            dataset=ResourceRef(source="local", id=str(dataset_path)),
            target=TargetSpec(
                type="prompt",
                params={
                    "prompt": str(prompt_path),
                    "model": mock,
                },
            ),
            metrics=[MetricSpec(kind="exact_match")],
            sinks=[],
        )

        with patch("harness_evals.config.runner.build_llm") as mock_build_llm:
            mock_build_llm.return_value = mock
            scores = run_config(cfg)

        assert len(scores) == 1
        assert len(scores[0]) == 1
        assert scores[0][0].name == "exact_match"

    def test_filters_by_golden_ids(self, tmp_path) -> None:
        dataset_path = tmp_path / "goldens.jsonl"
        dataset_path.write_text(
            '{"id": "row-a", "input": "a", "expected": "A"}\n{"id": "row-b", "input": "b", "expected": "B"}\n'
        )

        prompt_path = tmp_path / "prompt.txt"
        prompt_path.write_text("Answer: {{input}}", encoding="utf-8")

        from tests.conftest import MockLLM

        mock = MockLLM()
        captured: list = []

        async def capture_evaluate_dataset(goldens, *args, **kwargs):
            captured.extend(goldens)
            from harness_evals.core.score import Score

            return [[Score(name="exact_match", value=1.0, threshold=1.0)] for _ in goldens]

        cfg = EvalConfig(
            name="test",
            dataset=ResourceRef(source="local", id=str(dataset_path)),
            target=TargetSpec(
                type="prompt",
                params={
                    "prompt": str(prompt_path),
                    "model": mock,
                },
            ),
            metrics=[MetricSpec(kind="exact_match")],
            sinks=[],
            golden_ids=["row-b"],
        )

        with patch("harness_evals.config.runner.build_llm") as mock_build_llm:
            mock_build_llm.return_value = mock
            with patch("harness_evals.config.runner.evaluate_dataset", side_effect=capture_evaluate_dataset):
                scores = run_config(cfg)

        assert len(scores) == 1
        assert len(captured) == 1
        assert captured[0].id == "row-b"

    def test_filters_by_modules(self, tmp_path) -> None:
        dataset_path = tmp_path / "goldens.jsonl"
        dataset_path.write_text(
            '{"id": "a", "input": "a", "expected": "A", "tags": {"module": "ci"}}\n'
            '{"id": "b", "input": "b", "expected": "B", "tags": {"module": "ce"}}\n'
            '{"id": "c", "input": "c", "expected": "C", "tags": {"module": "cd"}}\n'
        )

        prompt_path = tmp_path / "prompt.txt"
        prompt_path.write_text("Answer: {{input}}", encoding="utf-8")

        from tests.conftest import MockLLM

        mock = MockLLM()
        captured: list = []

        async def capture_evaluate_dataset(goldens, *args, **kwargs):
            captured.extend(goldens)
            from harness_evals.core.score import Score

            return [[Score(name="exact_match", value=1.0, threshold=1.0)] for _ in goldens]

        cfg = EvalConfig(
            name="test",
            dataset=ResourceRef(source="local", id=str(dataset_path)),
            target=TargetSpec(
                type="prompt",
                params={
                    "prompt": str(prompt_path),
                    "model": mock,
                },
            ),
            metrics=[MetricSpec(kind="exact_match")],
            sinks=[],
            modules=["ci", "ce"],
        )

        with patch("harness_evals.config.runner.build_llm") as mock_build_llm:
            mock_build_llm.return_value = mock
            with patch("harness_evals.config.runner.evaluate_dataset", side_effect=capture_evaluate_dataset):
                scores = run_config(cfg)

        assert len(scores) == 2
        assert [g.id for g in captured] == ["a", "b"]


@pytest.mark.unit
class TestGoldenIdsConfig:
    def test_loads_comma_separated_golden_ids(self) -> None:
        cfg = loads_config(
            """
name: test
dataset: ./data.jsonl
target:
  type: http
  url: http://localhost
metrics:
  - exact_match
golden_ids: alpha, beta
"""
        )
        assert cfg.golden_ids == ["alpha", "beta"]

    def test_loads_golden_ids_list(self) -> None:
        cfg = loads_config(
            """
name: test
dataset: ./data.jsonl
target:
  type: http
  url: http://localhost
metrics:
  - exact_match
golden_ids:
  - one
  - two
"""
        )
        assert cfg.golden_ids == ["one", "two"]

    def test_loads_modules_and_golden_tags(self) -> None:
        cfg = loads_config(
            """
name: test
dataset: ./data.jsonl
target:
  type: http
  url: http://localhost
metrics:
  - exact_match
modules: ci, ce
golden_tags:
  scenario_type: write
"""
        )
        assert cfg.modules == ["ci", "ce"]
        assert cfg.golden_tags == {"scenario_type": "write"}
