"""Tests for LLM abstraction with mocked providers."""

import sys
from unittest.mock import MagicMock

import pytest

from harness_evals._async_compat import _run_async
from harness_evals.llm._schema import make_strict_schema
from harness_evals.llm.base import BaseLLM


@pytest.fixture(autouse=True)
def _disable_dynamic_cost_lookup(monkeypatch):
    """Keep mocked provider modules isolated from LiteLLM's import graph."""
    monkeypatch.setattr("harness_evals.llm.openai.estimate_llm_cost", lambda response, model: None)
    monkeypatch.setattr("harness_evals.llm.anthropic.estimate_llm_cost", lambda response, model: None)


class MockLLM(BaseLLM):
    """Mock LLM for testing. Returns configurable responses."""

    def __init__(self, text_response: str = "mock response", json_response: dict | None = None):
        self._text_response = text_response
        self._json_response = json_response or {}
        self.calls: list[str] = []

    async def generate(self, prompt: str, **kwargs) -> str:
        self.calls.append(prompt)
        return self._text_response

    async def generate_json(self, prompt: str, schema: dict, **kwargs) -> dict:
        self.calls.append(prompt)
        return self._json_response


@pytest.mark.unit
class TestBaseLLM:
    async def test_mock_generate(self):
        llm = MockLLM(text_response="hello")
        result = await llm.generate("test prompt")
        assert result == "hello"
        assert len(llm.calls) == 1

    async def test_mock_generate_json(self):
        llm = MockLLM(json_response={"score": 0.9, "reasoning": "good"})
        result = await llm.generate_json("test", {"type": "object"})
        assert result["score"] == 0.9

    def test_sync_wrapper(self):
        llm = MockLLM(text_response="sync result")
        result = llm.generate_sync("test")
        assert result == "sync result"

    def test_sync_json_wrapper(self):
        llm = MockLLM(json_response={"key": "value"})
        result = llm.generate_json_sync("test", {})
        assert result == {"key": "value"}

    async def test_sync_wrapper_inside_async_context(self):
        """generate_sync() must not crash when an event loop is already running."""
        llm = MockLLM(text_response="from async")
        result = llm.generate_sync("test")
        assert result == "from async"

    async def test_sync_json_wrapper_inside_async_context(self):
        """generate_json_sync() must not crash when an event loop is already running."""
        llm = MockLLM(json_response={"ok": True})
        result = llm.generate_json_sync("test", {})
        assert result == {"ok": True}

    async def test_multiple_calls_tracked(self):
        llm = MockLLM()
        await llm.generate("prompt 1")
        await llm.generate("prompt 2")
        assert len(llm.calls) == 2
        assert "prompt 1" in llm.calls[0]


@pytest.mark.unit
class TestRunAsync:
    def test_run_async_no_loop(self):
        """_run_async works from a plain sync context."""

        async def coro():
            return 42

        assert _run_async(coro()) == 42

    async def test_run_async_inside_loop(self):
        """_run_async works when an event loop is already running."""

        async def coro():
            return "hello from nested"

        result = _run_async(coro())
        assert result == "hello from nested"

    async def test_run_async_propagates_exceptions(self):
        async def failing():
            raise ValueError("test error")

        with pytest.raises(ValueError, match="test error"):
            _run_async(failing())


@pytest.mark.unit
class TestOpenAILLMParams:
    """Verify OpenAILLM forwards optional sampling params to the SDK."""

    @pytest.fixture(autouse=True)
    def _patch_openai(self, monkeypatch):

        self.mock_create = MagicMock()

        async def fake_create(**kwargs):
            self.mock_create(**kwargs)
            choice = MagicMock()
            choice.message.content = '{"score": 1}' if "response_format" in kwargs else "ok"
            resp = MagicMock()
            resp.choices = [choice]
            return resp

        mock_openai = MagicMock()
        mock_client = MagicMock()
        mock_client.chat.completions.create = fake_create
        mock_openai.AsyncOpenAI.return_value = mock_client
        monkeypatch.setitem(sys.modules, "openai", mock_openai)

    def _make(self, **kwargs):
        from harness_evals.llm.openai import OpenAILLM

        return OpenAILLM(model="gpt-4o", api_key="sk-test", **kwargs)

    async def test_no_optional_params_by_default(self):
        llm = self._make()
        await llm.generate("hi")
        call_kwargs = self.mock_create.call_args[1]
        assert "temperature" not in call_kwargs
        assert "top_p" not in call_kwargs
        assert "frequency_penalty" not in call_kwargs
        assert "presence_penalty" not in call_kwargs

    async def test_temperature_forwarded(self):
        llm = self._make(temperature=0.7)
        await llm.generate("hi")
        assert self.mock_create.call_args[1]["temperature"] == 0.7

    async def test_top_p_forwarded(self):
        llm = self._make(top_p=0.9)
        await llm.generate("hi")
        assert self.mock_create.call_args[1]["top_p"] == 0.9

    async def test_frequency_penalty_forwarded(self):
        llm = self._make(frequency_penalty=0.5)
        await llm.generate("hi")
        assert self.mock_create.call_args[1]["frequency_penalty"] == 0.5

    async def test_presence_penalty_forwarded(self):
        llm = self._make(presence_penalty=0.3)
        await llm.generate("hi")
        assert self.mock_create.call_args[1]["presence_penalty"] == 0.3

    async def test_all_optional_params(self):
        llm = self._make(top_p=0.95, frequency_penalty=0.4, presence_penalty=0.2)
        await llm.generate("hi")
        kw = self.mock_create.call_args[1]
        assert kw["top_p"] == 0.95
        assert kw["frequency_penalty"] == 0.4
        assert kw["presence_penalty"] == 0.2

    async def test_system_prompt_uses_chat_system_role(self):
        llm = self._make()
        await llm.generate("What is the return policy?", system_prompt="You are a policy assistant.")
        assert self.mock_create.call_args[1]["messages"] == [
            {"role": "system", "content": "You are a policy assistant."},
            {"role": "user", "content": "What is the return policy?"},
        ]

    async def test_generate_json_system_prompt_uses_chat_system_role(self):
        llm = self._make()
        await llm.generate_json(
            "Score this answer.",
            {"type": "object", "properties": {"score": {"type": "number"}}},
            system_prompt="You are a judge.",
        )
        assert self.mock_create.call_args[1]["messages"] == [
            {"role": "system", "content": "You are a judge."},
            {"role": "user", "content": "Score this answer."},
        ]

    def test_positional_arg_backward_compat(self):
        """Existing callers using positional args still work."""
        from harness_evals.llm.openai import OpenAILLM

        llm = OpenAILLM("gpt-4o", "sk-test", 0.5, 2048)
        assert llm.model == "gpt-4o"
        assert llm.temperature == 0.5
        assert llm.max_tokens == 2048
        assert llm.top_p is None

    def test_pat_key_with_base_url_keeps_bearer_auth_on_openai(self):
        """OpenAILLM must not auto-route PAT keys to x-api-key; use harness_gateway instead."""
        captured: dict = {}

        def capture(**kwargs):
            captured.update(kwargs)
            mock_client = MagicMock()
            mock_client.chat.completions.create = self.mock_create
            return mock_client

        import sys

        mock_openai = sys.modules["openai"]
        mock_openai.AsyncOpenAI.side_effect = capture

        from harness_evals.llm.openai import OpenAILLM

        OpenAILLM(
            model="online/openai/gpt-4o",
            api_key="pat.acc.tok.secret",
            base_url="https://qa.harness.io/prod1/llm-gw/v1",
        )

        assert captured["api_key"] == "pat.acc.tok.secret"
        assert "http_client" not in captured

    def test_openai_key_with_base_url_keeps_bearer_auth(self):
        captured: dict = {}

        def capture(**kwargs):
            captured.update(kwargs)
            mock_client = MagicMock()
            mock_client.chat.completions.create = self.mock_create
            return mock_client

        import sys

        mock_openai = sys.modules["openai"]
        mock_openai.AsyncOpenAI.side_effect = capture

        from harness_evals.llm.openai import OpenAILLM

        OpenAILLM(
            model="gpt-4o",
            api_key="sk-test",
            base_url="https://proxy.example/v1",
        )

        assert captured["api_key"] == "sk-test"
        assert "http_client" not in captured


@pytest.mark.unit
class TestHarnessGatewayOpenAILLM:
    """Harness LLM gateway uses PAT via x-api-key and budget headers."""

    @pytest.fixture(autouse=True)
    def _patch_openai(self, monkeypatch):
        self.mock_create = MagicMock()

        async def fake_create(**kwargs):
            self.mock_create(**kwargs)
            choice = MagicMock()
            choice.message.content = "ok"
            resp = MagicMock()
            resp.choices = [choice]
            return resp

        mock_openai = MagicMock()
        mock_client = MagicMock()
        mock_client.chat.completions.create = fake_create
        mock_openai.AsyncOpenAI.return_value = mock_client
        monkeypatch.setitem(sys.modules, "openai", mock_openai)

    def test_pat_with_base_url_uses_x_api_key_client(self):
        pytest.importorskip("httpx")
        captured: dict = {}

        def capture(**kwargs):
            captured.update(kwargs)
            mock_client = MagicMock()
            mock_client.chat.completions.create = self.mock_create
            return mock_client

        mock_openai = sys.modules["openai"]
        mock_openai.AsyncOpenAI.side_effect = capture

        from harness_evals.llm.harness_gateway import HarnessGatewayOpenAILLM

        HarnessGatewayOpenAILLM(
            model="online/openai/gpt-4o",
            api_key="pat.acc.tok.secret",
            base_url="https://qa.harness.io/prod1/llm-gw/v1",
        )

        assert captured["api_key"] == "unused"
        assert captured["http_client"] is not None

    @pytest.mark.asyncio
    async def test_x_api_key_client_rewrite_auth_hook(self):
        httpx = pytest.importorskip("httpx")

        from harness_evals.llm.harness_gateway import _gateway_budget_headers, _make_x_api_key_http_client

        client = _make_x_api_key_http_client(
            "pat.acc.tok.secret",
            extra_headers=_gateway_budget_headers(None, None),
        )
        request = httpx.Request(
            "POST",
            "https://qa.harness.io/prod1/llm-gw/v1/chat/completions",
            headers={
                "authorization": "Bearer unused",
                "content-type": "application/json",
            },
        )
        await client._event_hooks["request"][0](request)
        assert "authorization" not in request.headers
        assert request.headers["x-api-key"] == "pat.acc.tok.secret"
        assert request.headers["x-source"] == "harness-evals"
        assert request.headers["x-source-class"] == "LocalDev"
        assert client.timeout.connect == 5.0
        assert client.timeout.read == 600.0
        await client.aclose()

    def test_gateway_env_key_prefers_harness_token(self, monkeypatch):
        from harness_evals.llm.harness_gateway import _resolve_gateway_api_key

        monkeypatch.setenv("HARNESS_TOKEN", "pat.harness")
        monkeypatch.setenv("LLM_GATEWAY_API_KEY", "pat.gateway")

        assert _resolve_gateway_api_key(None) == "pat.harness"

    def test_gateway_budget_headers_defaults(self):
        from harness_evals.llm.harness_gateway import _gateway_budget_headers

        headers = _gateway_budget_headers(None, None)
        assert headers == {"x-source": "harness-evals", "x-source-class": "LocalDev"}

    def test_pricing_model_strips_online_prefix(self):
        from harness_evals.llm.harness_gateway import normalize_harness_gateway_model_for_pricing

        assert normalize_harness_gateway_model_for_pricing("online/openai/gpt-4o") == "openai/gpt-4o"
        assert normalize_harness_gateway_model_for_pricing("online/openai/gpt-4o@1.2.3") == "openai/gpt-4o"

    def test_normalize_gateway_routing_model_prefixes_anthropic(self):
        from harness_evals.llm.harness_gateway import normalize_gateway_routing_model

        assert normalize_gateway_routing_model("anthropic", "claude-sonnet-4-5") == (
            "online/anthropic/claude-sonnet-4-5"
        )
        assert normalize_gateway_routing_model("anthropic", "online/anthropic/claude-sonnet-4-5") == (
            "online/anthropic/claude-sonnet-4-5"
        )
        assert normalize_gateway_routing_model("openai", "gpt-4o") == "gpt-4o"

    def test_build_llm_provider_use_llm_gateway(self, monkeypatch):
        pytest.importorskip("httpx")
        captured: dict = {}

        def capture(**kwargs):
            captured.update(kwargs)
            mock_client = MagicMock()
            mock_client.chat.completions.create = MagicMock()
            return mock_client

        mock_openai = sys.modules["openai"]
        mock_openai.AsyncOpenAI.side_effect = capture
        monkeypatch.setenv("HARNESS_BASE_URL", "https://qa.harness.io/prod1")
        monkeypatch.setenv("HARNESS_TOKEN", "pat.acc.tok.secret")

        from harness_evals.metrics.factory import build_llm_provider

        llm = build_llm_provider({"metadata": {"use_llm_gateway": True, "model": "gpt-4o"}})
        from harness_evals.llm.harness_gateway import HarnessGatewayOpenAILLM

        assert isinstance(llm, HarnessGatewayOpenAILLM)
        assert captured["base_url"] == "https://qa.harness.io/prod1/llm-gw/v1"
        assert captured["http_client"] is not None


@pytest.mark.unit
class TestAnthropicLLMParams:
    """Verify AnthropicLLM forwards optional sampling params to the SDK."""

    @pytest.fixture(autouse=True)
    def _patch_anthropic(self, monkeypatch):
        self.mock_create = MagicMock()

        async def fake_create(**kwargs):
            self.mock_create(**kwargs)
            block = MagicMock()
            block.text = '{"score": 1}' if "output_config" in kwargs else "ok"
            resp = MagicMock()
            resp.content = [block]
            return resp

        mock_anthropic = MagicMock()
        mock_client = MagicMock()
        mock_client.messages.create = fake_create
        mock_anthropic.AsyncAnthropic.return_value = mock_client
        monkeypatch.setitem(sys.modules, "anthropic", mock_anthropic)

    def _make(self, **kwargs):
        from harness_evals.llm.anthropic import AnthropicLLM

        return AnthropicLLM(model="claude-sonnet-4-20250514", api_key="sk-ant-test", **kwargs)

    async def test_no_optional_params_by_default(self):
        llm = self._make()
        await llm.generate("hi")
        call_kwargs = self.mock_create.call_args[1]
        assert "temperature" not in call_kwargs
        assert "top_p" not in call_kwargs
        assert "top_k" not in call_kwargs

    async def test_temperature_forwarded(self):
        llm = self._make(temperature=0.5)
        await llm.generate("hi")
        assert self.mock_create.call_args[1]["temperature"] == 0.5

    async def test_top_p_forwarded(self):
        llm = self._make(top_p=0.9)
        await llm.generate("hi")
        assert self.mock_create.call_args[1]["top_p"] == 0.9

    async def test_top_k_forwarded(self):
        llm = self._make(top_k=40)
        await llm.generate("hi")
        assert self.mock_create.call_args[1]["top_k"] == 40

    async def test_both_optional_params(self):
        llm = self._make(top_p=0.95, top_k=50)
        await llm.generate("hi")
        kw = self.mock_create.call_args[1]
        assert kw["top_p"] == 0.95
        assert kw["top_k"] == 50

    async def test_system_prompt_uses_native_system_param(self):
        llm = self._make()
        await llm.generate("What is the return policy?", system_prompt="You are a policy assistant.")
        kw = self.mock_create.call_args[1]
        assert kw["messages"] == [{"role": "user", "content": "What is the return policy?"}]
        assert kw["system"] == "You are a policy assistant."

    async def test_generate_json_system_prompt_uses_native_system_param(self):
        llm = self._make()
        await llm.generate_json(
            "Score this answer.",
            {"type": "object", "properties": {"score": {"type": "number"}}},
            system_prompt="You are a judge.",
        )
        kw = self.mock_create.call_args[1]
        assert kw["messages"] == [{"role": "user", "content": "Score this answer."}]
        assert kw["system"] == "You are a judge."

    def test_positional_arg_backward_compat(self):
        from harness_evals.llm.anthropic import AnthropicLLM

        llm = AnthropicLLM("claude-sonnet-4-20250514", "sk-ant-test", 0.5, 2048)
        assert llm.model == "claude-sonnet-4-20250514"
        assert llm.temperature == 0.5
        assert llm.max_tokens == 2048
        assert llm.top_p is None
        assert llm.top_k is None


@pytest.mark.unit
@pytest.mark.parametrize("route", [{"provider": "bedrock_anthropic"}, {"provider": "anthropic", "bedrock": True}])
async def test_bedrock_anthropic_signs_with_explicit_aws_session(monkeypatch, route):
    import anthropic
    import httpx

    from harness_evals.metrics.factory import build_llm_provider

    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_PROFILE", raising=False)
    monkeypatch.setenv("ANTHROPIC_BEDROCK_BASE_URL", "https://unexpected.example.test")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "ambient-session")
    real_client = anthropic.AsyncAnthropicBedrock

    def respond(request):
        assert request.url.host == "bedrock-runtime.us-east-2.amazonaws.com"
        assert request.url.path == "/model/model-id/invoke"
        auth = request.headers["Authorization"]
        assert auth.startswith("AWS4-HMAC-SHA256 Credential=fixture-id/")
        assert "/us-east-2/bedrock/aws4_request," in auth
        assert request.headers["X-Amz-Security-Token"] == "fixture-session"
        return httpx.Response(200, json={"content": [{"type": "text", "text": '{"ok": true}'}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        monkeypatch.setattr(
            anthropic, "AsyncAnthropicBedrock", lambda **kwargs: real_client(http_client=http_client, **kwargs)
        )
        llm = build_llm_provider(
            {
                "metadata": {
                    **route,
                    "model": "model-id",
                    "region": "us-east-2",
                    "aws_access_key": "fixture-id",
                    "aws_secret_key": "fixture-secret",
                    "aws_session_token": "fixture-session",
                }
            }
        )
        assert await llm.generate_json("Judge this response", {"type": "object"}) == {"ok": True}


class TestBedrockAnthropicLLM:
    """BedrockAnthropicLLM routes to AsyncAnthropicBedrock with bearer auth + region,
    reusing AnthropicLLM's request logic."""

    @pytest.fixture(autouse=True)
    def _patch_anthropic(self, monkeypatch):
        self.mock_create = MagicMock()
        self.client_kwargs: dict = {}
        # content is set per-test via self.content
        self.content = '{"ok": true}'

        async def fake_create(**kwargs):
            self.mock_create(**kwargs)
            block = MagicMock()
            block.text = self.content
            resp = MagicMock()
            resp.content = [block]
            resp.usage = None
            return resp

        def fake_bedrock_ctor(**kwargs):
            self.client_kwargs = kwargs
            client = MagicMock()
            client.messages.create = fake_create
            return client

        mock_anthropic = MagicMock()
        mock_anthropic.AsyncAnthropicBedrock.side_effect = fake_bedrock_ctor
        monkeypatch.setitem(sys.modules, "anthropic", mock_anthropic)
        # Bedrock must not depend on a direct-Anthropic key or ambient AWS env.
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        monkeypatch.delenv("AWS_REGION", raising=False)
        monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)

    def _make(self, **kwargs):
        from harness_evals.llm.bedrock import BedrockAnthropicLLM

        kwargs.setdefault("api_key", "bedrock-bearer-token")
        kwargs.setdefault("aws_region", "us-east-2")
        return BedrockAnthropicLLM(model="global.anthropic.claude-sonnet-4-5-20250929-v1:0", **kwargs)

    def test_builds_bedrock_client_with_bearer_and_region(self):
        self._make()
        assert self.client_kwargs.get("api_key") == "bedrock-bearer-token"
        assert self.client_kwargs.get("aws_region") == "us-east-2"

    def test_does_not_use_the_default_aws_credential_chain(self, monkeypatch):
        from harness_evals.llm.bedrock import BedrockAnthropicLLM

        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "ambient-id")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "ambient-secret")
        with pytest.raises(ValueError, match="No Bedrock API key"):
            BedrockAnthropicLLM(model="m")

    def test_legacy_bearer_token_from_environment(self, monkeypatch):
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "ambient-bearer")
        self._make(api_key=None)
        assert self.client_kwargs["api_key"] == "ambient-bearer"

    @pytest.mark.parametrize(
        "overrides,ambient_bearer,error",
        [
            ({"aws_session_token": None}, False, "requires aws_access_key"),
            ({"api_key": "explicit-bearer"}, False, "cannot be combined"),
            ({}, True, "cannot be combined"),
            ({"aws_region": None}, False, "requires a valid AWS region"),
            ({"aws_region": "us-east-2.example.test/path"}, False, "requires a valid AWS region"),
        ],
    )
    def test_aws_session_auth_rejects_invalid_configuration(self, monkeypatch, overrides, ambient_bearer, error):
        if ambient_bearer:
            monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "ambient-bearer")
        options = {
            "aws_access_key": "fixture-id",
            "aws_secret_key": "fixture-secret",
            "aws_session_token": "fixture-session",
            "aws_region": "us-east-2",
            "api_key": None,
            **overrides,
        }
        with pytest.raises(ValueError, match=error):
            self._make(**options)
        assert not self.client_kwargs

    def test_does_not_require_anthropic_api_key(self):
        # A bearer is sufficient; ANTHROPIC_API_KEY is neither needed nor used.
        self._make()  # passes a bearer via _make's default api_key
        assert self.client_kwargs.get("api_key") == "bedrock-bearer-token"

    async def test_generate_reuses_parent_path(self):
        llm = self._make()
        out = await llm.generate("hi")
        assert out == '{"ok": true}'
        assert self.mock_create.call_args[1]["model"] == "global.anthropic.claude-sonnet-4-5-20250929-v1:0"

    async def test_generate_json_does_not_send_output_config(self):
        # Bedrock rejects output_config with 400; generate_json must append schema to prompt instead.
        llm = self._make()
        result = await llm.generate_json("hi", {"type": "object", "properties": {"ok": {"type": "boolean"}}})
        assert result == {"ok": True}
        assert "output_config" not in self.mock_create.call_args[1]

    async def test_generate_json_schema_appended_to_prompt(self):
        schema = {"type": "object", "properties": {"score": {"type": "number"}}}
        llm = self._make()
        self.content = '{"score": 0.9}'
        await llm.generate_json("evaluate this", schema)
        prompt_sent = self.mock_create.call_args[1]["messages"][0]["content"]
        assert "evaluate this" in prompt_sent
        assert '"score"' in prompt_sent

    async def test_generate_json_extracts_reasoning_wrapped_json(self):
        self.content = '<reasoning>Thinking...</reasoning>**{ "score": 1.0, "reason": "correct" }'
        llm = self._make()
        result = await llm.generate_json("score it", {"type": "object", "properties": {"score": {"type": "number"}}})
        assert result == {"score": 1.0, "reason": "correct"}
        assert "output_config" not in self.mock_create.call_args[1]

    async def test_generate_json_extracts_fenced_json(self):
        self.content = 'Sure!\n```json\n{"score": 0.5}\n```'
        llm = self._make()
        result = await llm.generate_json("score it", {"type": "object"})
        assert result == {"score": 0.5}

    async def test_sampling_params_forwarded(self):
        llm = self._make(temperature=0.3, top_p=0.9, top_k=40)
        await llm.generate("hi")
        kw = self.mock_create.call_args[1]
        assert kw["temperature"] == 0.3
        assert kw["top_p"] == 0.9
        assert kw["top_k"] == 40

    async def test_temperature_omitted_by_default(self):
        llm = self._make()
        await llm.generate("hi")
        assert "temperature" not in self.mock_create.call_args[1]

    def test_env_fallback_for_bearer_and_region(self, monkeypatch):
        # With no constructor api_key/aws_region, the SDK client gets the values from env.
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-bearer")
        monkeypatch.setenv("AWS_REGION", "eu-west-1")
        from harness_evals.llm.bedrock import BedrockAnthropicLLM

        BedrockAnthropicLLM(model="m")
        assert self.client_kwargs.get("api_key") == "env-bearer"
        assert self.client_kwargs.get("aws_region") == "eu-west-1"

    def test_constructor_args_override_env(self, monkeypatch):
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-bearer")
        monkeypatch.setenv("AWS_REGION", "eu-west-1")
        from harness_evals.llm.bedrock import BedrockAnthropicLLM

        BedrockAnthropicLLM(model="m", api_key="ctor-bearer", aws_region="us-east-2")
        assert self.client_kwargs.get("api_key") == "ctor-bearer"
        assert self.client_kwargs.get("aws_region") == "us-east-2"

    def test_retains_explicit_aws_region_for_pricing(self):
        llm = self._make(aws_region="ap-southeast-1")
        assert llm.aws_region == "ap-southeast-1"
        assert self.client_kwargs.get("aws_region") == "ap-southeast-1"
        assert "bedrock-bearer-token" not in repr(llm)
        assert "api_key" not in vars(llm)

    def test_retains_environment_region_for_pricing(self, monkeypatch):
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-bearer")
        monkeypatch.setenv("AWS_REGION", "eu-west-1")
        from harness_evals.llm.bedrock import BedrockAnthropicLLM

        llm = BedrockAnthropicLLM(model="m")
        assert llm.aws_region == "eu-west-1"
        assert self.client_kwargs.get("aws_region") == "eu-west-1"
        assert "env-bearer" not in repr(llm)

    def test_retains_aws_default_region_for_pricing(self, monkeypatch):
        # boto's own chain honours AWS_DEFAULT_REGION, so a caller who only sets that gets a
        # concrete region on the wire; pricing needs the same value as a `region` dimension.
        monkeypatch.setenv("AWS_DEFAULT_REGION", "sa-east-1")
        from harness_evals.llm.bedrock import BedrockAnthropicLLM

        llm = BedrockAnthropicLLM(model="m", api_key="bedrock-bearer-token")
        assert llm.aws_region == "sa-east-1"
        assert self.client_kwargs.get("aws_region") == "sa-east-1"

    def test_aws_region_wins_over_aws_default_region(self, monkeypatch):
        monkeypatch.setenv("AWS_REGION", "eu-west-1")
        monkeypatch.setenv("AWS_DEFAULT_REGION", "sa-east-1")
        from harness_evals.llm.bedrock import BedrockAnthropicLLM

        llm = BedrockAnthropicLLM(model="m", api_key="bedrock-bearer-token")
        assert llm.aws_region == "eu-west-1"

    def test_absent_region_remains_none_when_client_omits_it(self):
        from harness_evals.llm.bedrock import BedrockAnthropicLLM

        llm = BedrockAnthropicLLM(model="m", api_key="bedrock-bearer-token")
        assert llm.aws_region is None
        assert "aws_region" not in self.client_kwargs
        assert "bedrock-bearer-token" not in repr(llm)

    def test_retains_client_resolved_region_for_pricing(self, monkeypatch):
        from harness_evals.llm.bedrock import BedrockAnthropicLLM

        def fake_bedrock_ctor(**kwargs):
            self.client_kwargs = kwargs
            client = MagicMock()
            client.aws_region = "ap-northeast-1"
            return client

        monkeypatch.setattr(
            __import__("sys").modules["anthropic"].AsyncAnthropicBedrock,
            "side_effect",
            fake_bedrock_ctor,
        )
        llm = BedrockAnthropicLLM(model="m", api_key="bedrock-bearer-token")
        assert "aws_region" not in self.client_kwargs
        assert llm.aws_region == "ap-northeast-1"


@pytest.mark.unit
class TestBedrockOpenAILLM:
    """BedrockOpenAILLM points the OpenAI SDK at the Bedrock OpenAI-compatible endpoint
    and extracts JSON robustly (Bedrock doesn't enforce json_schema)."""

    @pytest.fixture(autouse=True)
    def _patch_openai(self, monkeypatch):
        self.mock_create = MagicMock()
        self.client_kwargs: dict = {}
        # content and finish_reason are set per-test
        self.content = "pong"
        self.finish_reason = "stop"
        # Set to ints in tests that need to assert token-usage recording.
        self.prompt_tokens: int | None = None
        self.completion_tokens: int | None = None

        async def fake_create(**kwargs):
            self.mock_create(**kwargs)
            msg = MagicMock()
            msg.content = self.content
            choice = MagicMock()
            choice.message = msg
            choice.finish_reason = self.finish_reason
            resp = MagicMock()
            resp.choices = [choice]
            if self.prompt_tokens is not None or self.completion_tokens is not None:
                usage = MagicMock()
                usage.prompt_tokens = self.prompt_tokens
                usage.completion_tokens = self.completion_tokens
                resp.usage = usage
            else:
                resp.usage = None
            return resp

        def fake_ctor(**kwargs):
            self.client_kwargs = kwargs
            client = MagicMock()
            client.chat.completions.create = fake_create
            return client

        mock_openai = MagicMock()
        mock_openai.AsyncOpenAI.side_effect = fake_ctor
        monkeypatch.setitem(sys.modules, "openai", mock_openai)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
        monkeypatch.delenv("AWS_REGION", raising=False)
        monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)

    def _make(self, **kwargs):
        from harness_evals.llm.bedrock import BedrockOpenAILLM

        kwargs.setdefault("api_key", "bedrock-bearer-token")
        kwargs.setdefault("aws_region", "us-east-1")
        return BedrockOpenAILLM(model="arn:aws:bedrock:us-east-1:1:application-inference-profile/x", **kwargs)

    def test_points_at_bedrock_openai_endpoint_with_bearer(self):
        self._make(aws_region="us-west-2")
        assert self.client_kwargs.get("api_key") == "bedrock-bearer-token"
        assert self.client_kwargs.get("base_url") == "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1"

    async def test_generate_json_extracts_reasoning_wrapped_json(self):
        # gpt-oss on Bedrock emits reasoning + non-strict JSON; extractor must recover it.
        self.content = '<reasoning>The answer is correct.</reasoning>**{ "score": 1.0, "reason": "correct" }'
        llm = self._make()
        result = await llm.generate_json("score it", {"type": "object", "properties": {"score": {"type": "number"}}})
        assert result == {"score": 1.0, "reason": "correct"}
        # No strict json_schema response_format is relied upon.
        assert "response_format" not in self.mock_create.call_args[1]

    async def test_generate_json_plain_json(self):
        self.content = '{"score": 0.5, "reason": "partial"}'
        llm = self._make()
        assert await llm.generate_json("x", {"type": "object"}) == {"score": 0.5, "reason": "partial"}

    def test_requires_bearer_key(self):
        # No api_key and no AWS_BEARER_TOKEN_BEDROCK: must raise rather than let the OpenAI SDK
        # silently fall back to OPENAI_API_KEY (which would send a direct-OpenAI key to Bedrock).
        from harness_evals.llm.bedrock import BedrockOpenAILLM

        with pytest.raises(ValueError, match="No Bedrock API key"):
            BedrockOpenAILLM(model="arn:aws:bedrock:us-east-1:1:application-inference-profile/x", api_key=None)

    def test_env_fallback_for_bearer_and_region(self, monkeypatch):
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-bearer")
        monkeypatch.setenv("AWS_REGION", "eu-west-1")
        from harness_evals.llm.bedrock import BedrockOpenAILLM

        BedrockOpenAILLM(model="m")
        assert self.client_kwargs.get("api_key") == "env-bearer"
        assert self.client_kwargs.get("base_url") == "https://bedrock-runtime.eu-west-1.amazonaws.com/openai/v1"

    def test_constructor_args_override_env(self, monkeypatch):
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-bearer")
        monkeypatch.setenv("AWS_REGION", "eu-west-1")
        from harness_evals.llm.bedrock import BedrockOpenAILLM

        BedrockOpenAILLM(model="m", api_key="ctor-bearer", aws_region="us-east-2")
        assert self.client_kwargs.get("api_key") == "ctor-bearer"
        assert self.client_kwargs.get("base_url") == "https://bedrock-runtime.us-east-2.amazonaws.com/openai/v1"

    def test_retains_explicit_aws_region_for_pricing(self):
        llm = self._make(aws_region="us-west-2")
        assert llm.aws_region == "us-west-2"
        assert self.client_kwargs.get("base_url") == "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1"
        assert "bedrock-bearer-token" not in repr(llm)
        assert "api_key" not in vars(llm)

    def test_retains_environment_region_for_pricing(self, monkeypatch):
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-bearer")
        monkeypatch.setenv("AWS_REGION", "eu-west-1")
        from harness_evals.llm.bedrock import BedrockOpenAILLM

        llm = BedrockOpenAILLM(model="m")
        assert llm.aws_region == "eu-west-1"
        assert self.client_kwargs.get("base_url") == "https://bedrock-runtime.eu-west-1.amazonaws.com/openai/v1"
        assert "env-bearer" not in repr(llm)

    def test_retains_aws_default_region_for_pricing(self, monkeypatch):
        monkeypatch.setenv("AWS_DEFAULT_REGION", "sa-east-1")
        from harness_evals.llm.bedrock import BedrockOpenAILLM

        llm = BedrockOpenAILLM(model="m", api_key="bedrock-bearer-token")
        assert llm.aws_region == "sa-east-1"
        assert self.client_kwargs.get("base_url") == "https://bedrock-runtime.sa-east-1.amazonaws.com/openai/v1"

    def test_retains_default_us_east_1_region_for_pricing(self):
        from harness_evals.llm.bedrock import BedrockOpenAILLM

        llm = BedrockOpenAILLM(model="m", api_key="bedrock-bearer-token")
        assert llm.aws_region == "us-east-1"
        assert self.client_kwargs.get("base_url") == "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1"
        assert "bedrock-bearer-token" not in repr(llm)

    def test_default_max_tokens_is_8192(self):
        llm = self._make()
        assert llm.max_tokens == 8192

    async def test_generate_json_length_finish_reason_raises_clear_error(self):
        # gpt-oss completes <reasoning> block but hits token limit before emitting JSON.
        # The stripped remainder is empty — must raise a clear budget error, not the
        # cryptic "No JSON object found" message.
        self.content = "<reasoning>Some evaluation thinking here.</reasoning>"
        self.finish_reason = "length"
        llm = self._make()
        import json

        with pytest.raises(json.JSONDecodeError, match="finish_reason=length"):
            await llm.generate_json("evaluate", {"type": "object"})

    async def test_generate_json_stop_with_no_json_raises_original_error(self):
        # finish_reason=stop but no JSON in response — not a budget issue, pass through.
        self.content = "I cannot evaluate this."
        self.finish_reason = "stop"
        llm = self._make()
        import json

        with pytest.raises(json.JSONDecodeError, match="No JSON object found"):
            await llm.generate_json("evaluate", {"type": "object"})

    async def test_generate_json_length_with_truncated_json_raises_clear_error(self):
        # Reasoning closed but JSON is cut off mid-object.
        self.content = '<reasoning>done</reasoning>{"score": 0.9, "rea'
        self.finish_reason = "length"
        llm = self._make()
        import json

        with pytest.raises(json.JSONDecodeError, match="finish_reason=length"):
            await llm.generate_json("evaluate", {"type": "object"})

    async def test_generate_json_records_token_usage(self):
        # generate_json makes the API call directly (not via inherited generate), so
        # _record_openai_usage must be called inside it. Verify via collect_token_usage().
        from harness_evals.llm.usage import collect_token_usage

        self.content = '{"score": 1}'
        self.prompt_tokens = 42
        self.completion_tokens = 7
        llm = self._make()
        with collect_token_usage() as usage:
            await llm.generate_json("evaluate", {"type": "object"})
        assert usage.input_tokens == 42
        assert usage.output_tokens == 7


@pytest.mark.unit
class TestMakeStrictSchema:
    def test_adds_additional_properties_false(self):
        schema = {
            "type": "object",
            "required": ["score"],
            "properties": {"score": {"type": "number"}},
        }
        result = make_strict_schema(schema)
        assert result["additionalProperties"] is False

    def test_populates_required_from_properties(self):
        schema = {
            "type": "object",
            "properties": {
                "reasoning": {"type": "string"},
                "score": {"type": "number"},
            },
        }
        result = make_strict_schema(schema)
        assert set(result["required"]) == {"reasoning", "score"}

    def test_preserves_existing_required(self):
        schema = {
            "type": "object",
            "required": ["score"],
            "properties": {
                "score": {"type": "number"},
                "reasoning": {"type": "string"},
            },
        }
        result = make_strict_schema(schema)
        assert result["required"] == ["score"]

    def test_strips_unsupported_keywords(self):
        schema = {
            "type": "object",
            "required": ["score"],
            "properties": {
                "score": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
        }
        result = make_strict_schema(schema)
        assert "minimum" not in result["properties"]["score"]
        assert "maximum" not in result["properties"]["score"]
        assert result["properties"]["score"]["type"] == "number"

    def test_handles_nested_objects_in_arrays(self):
        schema = {
            "type": "object",
            "required": ["verdicts"],
            "properties": {
                "verdicts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "claim": {"type": "string"},
                            "verdict": {"type": "string"},
                        },
                    },
                }
            },
        }
        result = make_strict_schema(schema)
        items = result["properties"]["verdicts"]["items"]
        assert items["additionalProperties"] is False
        assert set(items["required"]) == {"claim", "verdict"}

    def test_adds_additional_properties_false_to_bare_object(self):
        schema = {
            "type": "object",
            "required": ["response"],
            "properties": {
                "response": {"type": "object"},
            },
        }
        result = make_strict_schema(schema)
        assert result["properties"]["response"]["additionalProperties"] is False

    def test_does_not_mutate_original(self):
        schema = {
            "type": "object",
            "properties": {"score": {"type": "number", "minimum": 0.0}},
        }
        make_strict_schema(schema)
        assert "minimum" in schema["properties"]["score"]
        assert "additionalProperties" not in schema
