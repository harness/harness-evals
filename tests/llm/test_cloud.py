"""Access-token LLM clients: Vertex AI Anthropic and bearer-token OpenAI-compatible endpoints."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest

from harness_evals.llm.cloud import BearerTokenOpenAILLM, VertexAnthropicLLM, vertex_openai_base_url
from harness_evals.metrics.factory import build_llm_provider

pytestmark = pytest.mark.unit


@pytest.fixture
def fake_anthropic(monkeypatch):
    mod = MagicMock()
    mod.constructed = []

    def vertex(**kwargs):
        mod.constructed.append(kwargs)
        client = MagicMock()
        block = MagicMock()
        block.text = '```json\n{"ok": true}\n```'
        response = MagicMock(content=[block], usage=None)

        async def create(**_):
            return response

        client.messages.create = create
        return client

    mod.AsyncAnthropicVertex.side_effect = vertex
    monkeypatch.setitem(sys.modules, "anthropic", mod)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return mod


@pytest.fixture
def fake_openai(monkeypatch):
    mod = MagicMock()
    mod.constructed = []

    def client_ctor(**kwargs):
        mod.constructed.append(kwargs)
        client = MagicMock()
        message = MagicMock(content='{"ok": true}')
        response = MagicMock(choices=[MagicMock(message=message, finish_reason="stop")], usage=None)

        async def create(**_):
            return response

        client.chat.completions.create = create
        return client

    mod.AsyncOpenAI.side_effect = client_ctor
    monkeypatch.setitem(sys.modules, "openai", mod)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return mod


class TestVertexAnthropic:
    def test_builds_vertex_client_with_fixed_token(self, fake_anthropic):
        llm = VertexAnthropicLLM("claude", project_id="p", region="us-east5", access_token="tok")
        assert fake_anthropic.constructed == [{"region": "us-east5", "project_id": "p", "access_token": "tok"}]
        assert "tok" not in repr(llm)

    def test_requires_a_token_source_and_rejects_both(self, fake_anthropic):
        with pytest.raises(ValueError, match="No access token"):
            VertexAnthropicLLM("claude", project_id="p", region="r")
        with pytest.raises(ValueError, match="mutually exclusive"):
            VertexAnthropicLLM("claude", project_id="p", region="r", access_token="a", token_provider=lambda: "b")

    def test_requires_project_and_region(self, fake_anthropic):
        with pytest.raises(ValueError, match="project_id and region"):
            VertexAnthropicLLM("claude", project_id="", region="r", access_token="a")

    @pytest.mark.asyncio
    async def test_provider_rebuilds_the_client_only_when_the_token_rotates(self, fake_anthropic):
        tokens = ["t1"]
        llm = VertexAnthropicLLM("claude", project_id="p", region="r", token_provider=lambda: tokens[0])
        await llm.generate("hi")
        await llm.generate("hi")
        assert len(fake_anthropic.constructed) == 1
        tokens[0] = "t2"
        await llm.generate("hi")
        assert [c["access_token"] for c in fake_anthropic.constructed] == ["t1", "t2"]

    @pytest.mark.asyncio
    async def test_generate_json_parses_fenced_json(self, fake_anthropic):
        llm = VertexAnthropicLLM("claude", project_id="p", region="r", access_token="t")
        assert await llm.generate_json("q", {"type": "object"}) == {"ok": True}


class TestBearerTokenOpenAI:
    def test_vertex_base_url(self):
        assert (
            vertex_openai_base_url("p", "us-central1")
            == "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/endpoints/openapi"
        )
        assert vertex_openai_base_url("p", "global").startswith("https://aiplatform.googleapis.com/")

    def test_uses_bearer_token_and_headers(self, fake_openai):
        BearerTokenOpenAILLM("gpt", base_url="https://gw/v1", access_token="tok", default_headers={"x-route": "a"})
        assert fake_openai.constructed == [
            {"api_key": "tok", "base_url": "https://gw/v1", "default_headers": {"x-route": "a"}}
        ]

    @pytest.mark.asyncio
    async def test_provider_rotation_rebuilds_the_client(self, fake_openai):
        tokens = ["t1"]
        llm = BearerTokenOpenAILLM("gpt", base_url="https://gw/v1", token_provider=lambda: tokens[0])
        await llm.generate("hi")
        tokens[0] = "t2"
        await llm.generate("hi")
        assert [c["api_key"] for c in fake_openai.constructed] == ["t1", "t2"]

    @pytest.mark.asyncio
    async def test_json_via_prompt_extracts_json_without_response_format(self, fake_openai):
        llm = BearerTokenOpenAILLM("gpt", base_url="https://gw/v1", access_token="t", json_via_prompt=True)
        assert await llm.generate_json("q", {"type": "object"}) == {"ok": True}


class TestFactoryRouting:
    def test_anthropic_vertex(self, fake_anthropic):
        llm = build_llm_provider(
            {
                "metadata": {
                    "provider": "anthropic",
                    "vertex": True,
                    "project_id": "p",
                    "region": "us-east5",
                    "model": "claude",
                    "access_token": "tok",
                }
            }
        )
        assert isinstance(llm, VertexAnthropicLLM)

    def test_openai_vertex_uses_the_vertex_endpoint_and_prompt_json(self, fake_openai):
        llm = build_llm_provider(
            {
                "metadata": {
                    "provider": "openai",
                    "vertex": True,
                    "project_id": "p",
                    "region": "us-central1",
                    "model": "m",
                    "access_token_provider": lambda: "tok",
                }
            }
        )
        assert isinstance(llm, BearerTokenOpenAILLM)
        assert llm._base_url.endswith("/projects/p/locations/us-central1/endpoints/openapi")
        assert llm._json_via_prompt is True

    def test_openai_oauth2_token_with_connector_base_url(self, fake_openai):
        llm = build_llm_provider(
            {"metadata": {"provider": "openai", "model": "m", "base_url": "https://gw/v1", "access_token": "tok"}}
        )
        assert isinstance(llm, BearerTokenOpenAILLM)
        assert llm._json_via_prompt is False

    def test_custom_header_without_api_key(self, fake_openai):
        build_llm_provider(
            {
                "metadata": {
                    "provider": "openai",
                    "model": "m",
                    "base_url": "https://gw/v1",
                    "default_headers": {"x-api-key": "secret"},
                }
            }
        )
        assert fake_openai.constructed == [
            {"api_key": "unused", "base_url": "https://gw/v1", "default_headers": {"x-api-key": "secret"}}
        ]

    def test_plain_openai_is_untouched(self, fake_openai):
        build_llm_provider({"metadata": {"provider": "openai", "model": "m", "api_key": "sk"}})
        assert fake_openai.constructed == [{"api_key": "sk"}]
