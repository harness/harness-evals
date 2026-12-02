"""Tests for the harness-evals CLI."""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from harness_evals.cli import main
from harness_evals.llm.base import BaseLLM
from harness_evals.logging_config import ENV_VAR

_MINIMAL_CONFIG = """\
name: cli-test
dataset: {dataset_path}
target:
  type: prompt
  prompt: {prompt_path}
  model: {{provider: openai, name: gpt-4o}}
metrics:
  - exact_match
sinks: []
"""


def _write_config(tmp_path, goldens_content='{"input": "hi", "expected": "hello"}\n', prompt_content="{{input}}"):
    dataset_path = tmp_path / "goldens.jsonl"
    dataset_path.write_text(goldens_content)
    prompt_path = tmp_path / "prompt.txt"
    prompt_path.write_text(prompt_content, encoding="utf-8")
    config_path = tmp_path / "eval.yaml"
    config_path.write_text(_MINIMAL_CONFIG.format(dataset_path=str(dataset_path), prompt_path=str(prompt_path)))
    return str(config_path)


@pytest.fixture(autouse=True)
def reset_harness_logger(monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    logger = logging.getLogger("harness_evals")
    original_handlers = list(logger.handlers)
    original_level = logger.level
    original_propagate = logger.propagate
    logger.handlers.clear()
    yield
    logger.handlers.clear()
    logger.handlers.extend(original_handlers)
    logger.setLevel(original_level)
    logger.propagate = original_propagate


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCmdRun:
    def test_run_success(self, tmp_path) -> None:
        config_path = _write_config(tmp_path, goldens_content='{"input": "4", "expected": "4"}\n')

        from tests.conftest import MockLLM

        mock = MockLLM()
        mock._fixed_output = "4"

        async def fake_generate(prompt, **kwargs):
            return "4"

        mock.generate = fake_generate

        with patch("harness_evals.config.runner.build_llm", return_value=mock):
            exit_code = main(["run", config_path])

        assert exit_code == 0

    def test_run_log_level_debug_outputs_framework_logs(self, tmp_path, capsys) -> None:
        config_path = _write_config(tmp_path, goldens_content='{"input": "4", "expected": "4"}\n')

        from tests.conftest import MockLLM

        mock = MockLLM()

        async def fake_generate(prompt, **kwargs):
            return "4"

        mock.generate = fake_generate

        with patch("harness_evals.config.runner.build_llm", return_value=mock):
            exit_code = main(["run", config_path, "--log-level", "debug"])

        assert exit_code == 0
        captured = capsys.readouterr()
        assert "DEBUG harness_evals.config.runner: Loaded dataset local://" in captured.err
        assert "DEBUG harness_evals.core.runner: [1/1] input='4' output='4' metrics=[exact_match]" in captured.err

    def test_run_file_not_found(self) -> None:
        exit_code = main(["run", "/nonexistent/config.yaml"])
        assert exit_code == 2

    def test_run_validate_only(self, tmp_path, capsys) -> None:
        config_path = _write_config(tmp_path)
        exit_code = main(["run", config_path, "--validate"])
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "Config valid" in captured.err

    def test_run_validate_catches_unknown_metric_kind(self, tmp_path, capsys) -> None:
        config_path = _write_config(tmp_path)
        cfg_file = tmp_path / "eval.yaml"
        cfg_file.write_text(cfg_file.read_text(encoding="utf-8").replace("exact_match", "not_a_real_metric"))

        exit_code = main(["run", config_path, "--validate"])
        assert exit_code == 2
        assert "not_a_real_metric" in capsys.readouterr().err

    def test_run_validate_catches_missing_judge_llm_for_http_target(self, tmp_path, capsys) -> None:
        dataset_path = tmp_path / "goldens.jsonl"
        dataset_path.write_text('{"input": "hi", "expected": "hello"}\n')
        cfg_path = tmp_path / "http-judge.yaml"
        cfg_path.write_text(
            "name: missing-judge\n"
            f"dataset: {dataset_path}\n"
            "target:\n"
            "  type: http\n"
            "  url: http://localhost:8080/run\n"
            "metrics:\n"
            "  - geval\n"
        )

        exit_code = main(["run", str(cfg_path), "--validate"])
        assert exit_code == 2
        assert "judge_llm" in capsys.readouterr().err

    def test_run_validate_catches_reliability_metric_without_repeat(self, tmp_path, capsys) -> None:
        config_path = _write_config(tmp_path)
        cfg_file = tmp_path / "eval.yaml"
        cfg_file.write_text(cfg_file.read_text(encoding="utf-8").replace("exact_match", "outcome_consistency"))

        exit_code = main(["run", config_path, "--validate"])
        assert exit_code == 2
        assert "repeat" in capsys.readouterr().err

    def test_run_validate_catches_missing_expected_field_in_local_dataset(self, tmp_path, capsys) -> None:
        config_path = _write_config(tmp_path, goldens_content='{"input": "hi without expected"}\n')

        exit_code = main(["run", config_path, "--validate"])
        assert exit_code == 2
        err = capsys.readouterr().err
        assert "exact_match" in err
        assert "expected" in err

    def test_run_validate_catches_invalid_metric_contract_options(self, tmp_path, capsys) -> None:
        dataset_path = tmp_path / "goldens.jsonl"
        dataset_path.write_text('{"input": "hi", "expected": "hello"}\n')
        prompt_path = tmp_path / "prompt.txt"
        prompt_path.write_text("{{input}}", encoding="utf-8")
        cfg_path = tmp_path / "bad-opts.yaml"
        cfg_path.write_text(
            "name: bad-opts\n"
            f"dataset: {dataset_path}\n"
            "target:\n"
            "  type: prompt\n"
            f"  prompt: {prompt_path}\n"
            "  model: {provider: openai, name: gpt-4o}\n"
            "metrics:\n"
            "  - kind: tool_correctness\n"
            "    params:\n"
            "      mode: not_a_valid_mode\n"
        )

        exit_code = main(["run", str(cfg_path), "--validate"])
        assert exit_code == 2
        assert "tool_correctness" in capsys.readouterr().err

    def test_run_result_file_overrides_json_sink_path(self, tmp_path) -> None:
        dataset_path = tmp_path / "goldens.jsonl"
        dataset_path.write_text('{"input": "hi", "expected": "hello"}\n')
        prompt_path = tmp_path / "prompt.txt"
        prompt_path.write_text("{{input}}", encoding="utf-8")
        config_path = tmp_path / "eval.yaml"
        config_path.write_text(
            _MINIMAL_CONFIG.format(dataset_path=str(dataset_path), prompt_path=str(prompt_path)).replace(
                "sinks: []",
                "sinks:\n  - type: json\n    path: ./output/default.jsonl",
            )
        )
        captured_cfg: list = []

        def capture_run(cfg, *, baseline=..., show_progress=True):
            captured_cfg.append(cfg)
            return []

        with patch("harness_evals.config.runner.run_config", side_effect=capture_run):
            exit_code = main(["run", str(config_path), "--result-file", str(tmp_path / "custom.jsonl")])

        assert exit_code == 0
        assert len(captured_cfg) == 1
        json_sinks = [s for s in captured_cfg[0].sinks if s.type == "json"]
        assert json_sinks
        assert json_sinks[0].params["path"] == str(tmp_path / "custom.jsonl")

    def test_run_html_flag_writes_report_without_yaml_edit(self, tmp_path) -> None:
        config_path = _write_config(tmp_path, goldens_content='{"input": "4", "expected": "4"}\n')
        html_out = tmp_path / "report.html"

        from tests.conftest import MockLLM

        mock = MockLLM()

        async def fake_generate(prompt, **kwargs):
            return "4"

        mock.generate = fake_generate

        with patch("harness_evals.config.runner.build_llm", return_value=mock):
            exit_code = main(["run", config_path, "--html", str(html_out)])

        assert exit_code == 0
        assert html_out.exists()
        assert "cli-test" in html_out.read_text(encoding="utf-8")

    def test_run_html_flag_overrides_existing_html_sink(self, tmp_path) -> None:
        dataset_path = tmp_path / "goldens.jsonl"
        dataset_path.write_text('{"input": "4", "expected": "4"}\n')
        prompt_path = tmp_path / "prompt.txt"
        prompt_path.write_text("{{input}}", encoding="utf-8")
        config_path = tmp_path / "eval.yaml"
        config_path.write_text(
            _MINIMAL_CONFIG.format(dataset_path=str(dataset_path), prompt_path=str(prompt_path)).replace(
                "sinks: []",
                "sinks:\n  - type: html\n    path: ./output/default.html\n    title: Custom Title",
            )
        )
        captured_cfg: list = []

        def capture_run(cfg, *, baseline=..., show_progress=True):
            captured_cfg.append(cfg)
            return []

        with patch("harness_evals.config.runner.run_config", side_effect=capture_run):
            exit_code = main(["run", str(config_path), "--html", str(tmp_path / "override.html")])

        assert exit_code == 0
        html_sinks = [s for s in captured_cfg[0].sinks if s.type == "html"]
        assert len(html_sinks) == 1
        assert html_sinks[0].params["path"] == str(tmp_path / "override.html")
        assert html_sinks[0].params["title"] == "Custom Title"

    def test_run_fail_under(self, tmp_path) -> None:
        config_path = _write_config(tmp_path)

        from tests.conftest import MockLLM

        mock = MockLLM()

        async def fake_generate(prompt, **kwargs):
            return "wrong answer"

        mock.generate = fake_generate

        with patch("harness_evals.config.runner.build_llm", return_value=mock):
            exit_code = main(["run", config_path, "--fail-under", "0.99"])

        assert exit_code == 1

    def test_run_baseline_regression_exit_code(self, tmp_path, capsys) -> None:
        _write_config(tmp_path, goldens_content='{"input": "4", "expected": "4"}\n')

        from tests.conftest import MockLLM

        mock = MockLLM()

        async def fake_generate(prompt, **kwargs):
            return "4"

        mock.generate = fake_generate

        result_mock = MagicMock()
        result_mock.has_regressions = True
        result_mock.summary.return_value = "exact_match regressed by 0.10"

        with (
            patch("harness_evals.config.runner.build_llm", return_value=mock),
            patch("harness_evals.config.runner.compare_to_baseline", return_value=result_mock),
            patch("harness_evals.baseline.json_store.JsonBaselineStore.load", return_value={}),
        ):
            cfg_text = (
                "name: baseline-test\n"
                f"dataset: {tmp_path / 'goldens.jsonl'}\n"
                "target:\n"
                "  type: prompt\n"
                f"  prompt: {tmp_path / 'prompt.txt'}\n"
                "  model: {provider: openai, name: gpt-4o}\n"
                "metrics:\n"
                "  - exact_match\n"
                "baseline:\n"
                "  store: json\n"
                f"  path: {tmp_path / 'baselines'}\n"
            )
            cfg_path = tmp_path / "baseline-eval.yaml"
            cfg_path.write_text(cfg_text)
            exit_code = main(["run", str(cfg_path), "--baseline"])

        assert exit_code == 1
        captured = capsys.readouterr()
        assert "Baseline regression" in captured.err

    def test_run_baseline_and_fail_under_both_reported(self, tmp_path, capsys) -> None:
        _write_config(tmp_path)

        from tests.conftest import MockLLM

        mock = MockLLM()

        async def fake_generate(prompt, **kwargs):
            return "wrong answer"

        mock.generate = fake_generate

        result_mock = MagicMock()
        result_mock.has_regressions = True
        result_mock.summary.return_value = "exact_match regressed"

        with (
            patch("harness_evals.config.runner.build_llm", return_value=mock),
            patch("harness_evals.config.runner.compare_to_baseline", return_value=result_mock),
            patch("harness_evals.baseline.json_store.JsonBaselineStore.load", return_value={}),
        ):
            cfg_text = (
                "name: both-test\n"
                f"dataset: {tmp_path / 'goldens.jsonl'}\n"
                "target:\n"
                "  type: prompt\n"
                f"  prompt: {tmp_path / 'prompt.txt'}\n"
                "  model: {provider: openai, name: gpt-4o}\n"
                "metrics:\n"
                "  - exact_match\n"
                "baseline:\n"
                "  store: json\n"
                f"  path: {tmp_path / 'baselines'}\n"
            )
            cfg_path = tmp_path / "both-eval.yaml"
            cfg_path.write_text(cfg_text)
            exit_code = main(["run", str(cfg_path), "--baseline", "--fail-under", "0.99"])

        assert exit_code == 1
        captured = capsys.readouterr()
        assert "Baseline regression" in captured.err
        assert "--fail-under" in captured.err

    def test_run_metric_error_returns_exit_code_2_and_skips_update_baseline(self, tmp_path, capsys) -> None:
        from harness_evals.core.score import Score

        dataset_path = tmp_path / "goldens.jsonl"
        dataset_path.write_text('{"input": "4", "expected": "4"}\n')
        prompt_path = tmp_path / "prompt.txt"
        prompt_path.write_text("{{input}}", encoding="utf-8")
        cfg_path = tmp_path / "err-eval.yaml"
        cfg_path.write_text(
            "name: err-test\n"
            f"dataset: {dataset_path}\n"
            "target:\n"
            "  type: prompt\n"
            f"  prompt: {prompt_path}\n"
            "  model: {provider: openai, name: gpt-4o}\n"
            "metrics:\n"
            "  - exact_match\n"
            "baseline:\n"
            "  store: json\n"
            f"  path: {tmp_path / 'baselines'}\n"
        )

        errored_scores = [
            [
                Score(
                    name="geval",
                    value=0.0,
                    threshold=0.7,
                    reason="Metric raised: 429 rate limit",
                    metadata={"metric_error": True},
                )
            ]
        ]
        with patch("harness_evals.config.runner.run_config", return_value=errored_scores):
            exit_code = main(["run", str(cfg_path), "--update-baseline"])

        assert exit_code == 2
        captured = capsys.readouterr()
        assert "execution error" in captured.err
        assert not (tmp_path / "baselines" / "latest.json").exists()

    def test_run_update_baseline_initializes_on_first_run_and_blocks_regression_ratchet(self, tmp_path, capsys) -> None:
        from harness_evals.core.score import Score

        dataset_path = tmp_path / "goldens.jsonl"
        dataset_path.write_text('{"input": "4", "expected": "4"}\n')
        prompt_path = tmp_path / "prompt.txt"
        prompt_path.write_text("{{input}}", encoding="utf-8")
        baselines_dir = tmp_path / "baselines"
        cfg_path = tmp_path / "init-baseline.yaml"
        cfg_path.write_text(
            "name: init-baseline\n"
            f"dataset: {dataset_path}\n"
            "target:\n"
            "  type: prompt\n"
            f"  prompt: {prompt_path}\n"
            "  model: {provider: openai, name: gpt-4o}\n"
            "metrics:\n"
            "  - exact_match\n"
            "baseline:\n"
            "  store: json\n"
            f"  path: {baselines_dir}\n"
        )

        passing = [[Score(name="exact_match", value=1.0, threshold=0.8)]]
        with patch("harness_evals.config.runner.run_config", return_value=passing):
            assert main(["run", str(cfg_path), "--update-baseline"]) == 0

        latest_file = baselines_dir / "latest.json"
        assert latest_file.exists()
        initial_latest = latest_file.read_text(encoding="utf-8")

        regressed = [[Score(name="exact_match", value=0.82, threshold=0.8)]]
        with patch("harness_evals.config.runner.run_config", return_value=regressed):
            assert main(["run", str(cfg_path), "--update-baseline"]) == 1

        assert latest_file.read_text(encoding="utf-8") == initial_latest

    def test_curate_command_writes_failed_goldens_jsonl(self, tmp_path) -> None:
        from harness_evals.core.eval_case import EvalCase
        from harness_evals.core.score import Score
        from harness_evals.datasets.io import load_dataset
        from harness_evals.sinks.json_sink import JsonSink

        sink_file = tmp_path / "run.jsonl"
        out_goldens = tmp_path / "curated.goldens.jsonl"
        sink = JsonSink(str(sink_file), include_eval_case=True, omit_messages=True, overwrite=True)
        sink.write(
            [Score(name="exact_match", value=1.0, threshold=1.0)],
            EvalCase(input="ok", output="ok", expected="ok", metadata={"golden_id": "g-pass"}),
        )
        sink.write(
            [Score(name="exact_match", value=0.0, threshold=1.0, reason="mismatch")],
            EvalCase(
                input="broken user@example.com",
                output="wrong",
                expected="right",
                metadata={"golden_id": "g-fail"},
            ),
        )
        sink.finalize()

        exit_code = main(["curate", str(sink_file), "-o", str(out_goldens), "--only-failed", "--scrub-pii"])
        assert exit_code == 0
        curated = load_dataset(str(out_goldens))
        assert len(curated) == 1
        assert curated[0].id == "g-fail"
        assert "user@example.com" not in str(curated[0].input)


# ---------------------------------------------------------------------------
# list-metrics
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCmdListMetrics:
    def test_list_metrics_outputs_table(self, capsys) -> None:
        exit_code = main(["list-metrics"])
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "exact_match" in captured.out
        assert "metrics available" in captured.out


# ---------------------------------------------------------------------------
# discover
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCmdDiscover:
    def test_discovers_yaml_files(self, tmp_path) -> None:
        config_path = tmp_path / "my-eval.eval.yaml"
        config_path.write_text("""\
name: discovered-eval
dataset: ./goldens.jsonl
target: {type: http, url: http://localhost:8080}
metrics: [exact_match]
""")
        exit_code = main(["discover", str(tmp_path)])
        assert exit_code == 0

    def test_discovers_nothing_in_empty_dir(self, tmp_path, capsys) -> None:
        exit_code = main(["discover", str(tmp_path)])
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "0 eval(s) discovered" in captured.err

    def test_skips_hidden_directories(self, tmp_path, capsys) -> None:
        hidden = tmp_path / ".git" / "hooks"
        hidden.mkdir(parents=True)
        (hidden / "pre-commit.eval.yaml").write_text(
            "name: shouldskip\ndataset: x\ntarget: {type: http, url: http://x}\nmetrics: [exact_match]\n"
        )
        visible = tmp_path / "evals"
        visible.mkdir()
        (visible / "real.eval.yaml").write_text(
            "name: real\ndataset: x\ntarget: {type: http, url: http://x}\nmetrics: [exact_match]\n"
        )
        exit_code = main(["discover", str(tmp_path)])
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "name=real" in captured.out
        assert "shouldskip" not in captured.out
        assert "1 eval(s) discovered" in captured.err

    def test_nonexistent_path(self) -> None:
        exit_code = main(["discover", "/nonexistent/path"])
        assert exit_code == 2


# ---------------------------------------------------------------------------
# import
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCmdImport:
    def test_import_writes_yaml(self, tmp_path, capsys) -> None:
        from harness_evals.config.schema import EvalConfig, MetricSpec, SinkSpec, TargetSpec
        from harness_evals.refs import ResourceRef

        fake_cfg = EvalConfig(
            name="imported-eval",
            dataset=ResourceRef(source="file", id="data.jsonl"),
            target=TargetSpec(type="http", params={"url": "http://localhost"}),
            metrics=[MetricSpec(kind="exact_match")],
            sinks=[SinkSpec(type="stdout")],
        )

        mock_source = AsyncMock()
        mock_source.fetch = AsyncMock(return_value=fake_cfg)
        mock_source_cls = MagicMock(return_value=mock_source)

        out_path = tmp_path / "out.yaml"
        with (
            patch("harness_evals.plugins.eval_config_source", return_value=mock_source_cls),
            patch("harness_evals.refs.resolve", return_value=MagicMock(source="harness")),
        ):
            exit_code = main(["import", "harness://evals/test@1", "-o", str(out_path)])

        assert exit_code == 0
        assert out_path.exists()
        content = out_path.read_text()
        assert "imported-eval" in content


# ---------------------------------------------------------------------------
# no command / help
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestNoCommand:
    def test_no_args_prints_help(self, capsys) -> None:
        exit_code = main([])
        assert exit_code == 0


# ---------------------------------------------------------------------------
# recommend
# ---------------------------------------------------------------------------


_MOCK_RECOMMENDATION = {
    "dimensions_covered": [{"dimension": "correctness", "applies": True, "rationale": "test"}],
    "recommended_metrics": [{"name": "exact_match", "dimension": "correctness", "rationale": "test", "threshold": 0.8}],
    "recommended_dataset": [
        {
            "input": "test",
            "expected": "output",
            "context": None,
            "metric_tested": "exact_match",
        }
    ],
    "recommended_actions": "Run harness-evals run recommended.eval.yaml",
}


class _FakeLLM(BaseLLM):
    """A BaseLLM that returns a canned recommendation from generate_json."""

    def __init__(self, response: dict) -> None:
        self._response = response

    async def generate(self, prompt: str, **kwargs) -> str:
        return ""

    async def generate_json(self, prompt: str, schema: dict, **kwargs) -> dict:
        return self._response


@pytest.mark.unit
class TestCmdRecommend:
    def test_recommend_prompt_success(self, tmp_path) -> None:
        """recommend --prompt builds an LLM, calls generate_json, and writes outputs."""
        fake_llm = _FakeLLM(_MOCK_RECOMMENDATION)

        with patch("harness_evals.config.runner.build_llm", return_value=fake_llm):
            exit_code = main(["recommend", "--prompt", "You are helpful", "--api-key", "fake-key", "-o", str(tmp_path)])

        assert exit_code == 0
        assert (tmp_path / "recommended.eval.yaml").exists()
        assert (tmp_path / "recommended.goldens.jsonl").exists()

    def test_recommend_builds_llm_with_model_spec(self, tmp_path) -> None:
        """The CLI creates the LLM through build_llm(ModelSpec) with provider + api_key."""
        fake_llm = _FakeLLM(_MOCK_RECOMMENDATION)

        with patch("harness_evals.config.runner.build_llm", return_value=fake_llm) as mock_build:
            exit_code = main(
                ["recommend", "--prompt", "test", "--provider", "openai", "--api-key", "fake-key", "-o", str(tmp_path)]
            )

        assert exit_code == 0
        mock_build.assert_called_once()
        spec = mock_build.call_args[0][0]
        assert spec.provider == "openai"
        assert spec.name == "gpt-4o"
        assert spec.params["api_key"] == "fake-key"

    def test_recommend_anthropic_api_key_env_fallback(self, tmp_path, monkeypatch) -> None:
        """ANTHROPIC_API_KEY environment variable is used when --api-key is absent."""
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-anthropic-key")
        fake_llm = _FakeLLM(_MOCK_RECOMMENDATION)

        with patch("harness_evals.config.runner.build_llm", return_value=fake_llm) as mock_build:
            exit_code = main(["recommend", "--prompt", "test", "--provider", "anthropic", "-o", str(tmp_path)])

        assert exit_code == 0
        spec = mock_build.call_args[0][0]
        assert spec.provider == "anthropic"
        assert spec.name == "claude-sonnet-4-20250514"
        assert spec.params["api_key"] == "fake-anthropic-key"

    def test_recommend_openai_api_key_env_fallback(self, tmp_path, monkeypatch) -> None:
        """OPENAI_API_KEY environment variable is used when --api-key is absent."""
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")
        fake_llm = _FakeLLM(_MOCK_RECOMMENDATION)

        with patch("harness_evals.config.runner.build_llm", return_value=fake_llm) as mock_build:
            exit_code = main(["recommend", "--prompt", "test", "--provider", "openai", "-o", str(tmp_path)])

        assert exit_code == 0
        spec = mock_build.call_args[0][0]
        assert spec.provider == "openai"
        assert spec.params["api_key"] == "fake-openai-key"

    def test_recommend_missing_api_key_returns_exit_code_2(self, tmp_path, monkeypatch) -> None:
        """Missing API key returns exit code 2."""
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        exit_code = main(["recommend", "--prompt", "test", "--provider", "anthropic", "-o", str(tmp_path)])
        assert exit_code == 2

    def test_recommend_verbose_reraises_exception(self, tmp_path) -> None:
        """--verbose reraises an exception instead of swallowing it."""
        with (
            patch("harness_evals.config.runner.build_llm", side_effect=ValueError("Test error")),
            pytest.raises(ValueError, match="Test error"),
        ):
            main(["--verbose", "recommend", "--prompt", "test", "--api-key", "fake-key", "-o", str(tmp_path)])
