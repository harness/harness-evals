"""LLM clients for connectors that authenticate with short-lived access tokens instead of a static API key.

- ``VertexAnthropicLLM`` — Claude on Google Vertex AI via ``anthropic.AsyncAnthropicVertex``.
- ``BearerTokenOpenAILLM`` — any OpenAI-compatible endpoint (Vertex AI's OpenAI endpoint, an OAuth 2.0
  protected gateway) authenticated with a bearer token.

Both take either a fixed ``access_token`` or a ``token_provider`` callable that is read before every request, so a
token refreshed by the caller is picked up without rebuilding the metric. A rotated token rebuilds the client.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from harness_evals.llm.anthropic import AnthropicLLM
from harness_evals.llm.base import _retry_kwargs
from harness_evals.llm.bedrock import _extract_json_object
from harness_evals.llm.openai import OpenAILLM, _record_openai_usage

TokenProvider = Callable[[], str]


def vertex_openai_base_url(project_id: str, region: str) -> str:
    """Vertex AI's OpenAI-compatible chat-completions base URL."""
    host = "aiplatform.googleapis.com" if region == "global" else f"{region}-aiplatform.googleapis.com"
    return f"https://{host}/v1/projects/{project_id}/locations/{region}/endpoints/openapi"


def _require_token_source(access_token: str | None, token_provider: TokenProvider | None) -> None:
    if access_token and token_provider is not None:
        raise ValueError("access_token and token_provider are mutually exclusive")
    if not access_token and token_provider is None:
        raise ValueError("No access token: pass access_token= or token_provider=")


class VertexAnthropicLLM(AnthropicLLM):
    """Anthropic Claude on **Google Vertex AI**. Requires ``pip install harness-evals[llm]``.

    Authenticates with an OAuth 2.0 access token (``access_token`` or ``token_provider``); it does not use
    ``ANTHROPIC_API_KEY``. ``generate_json`` appends the schema to the prompt instead of sending ``output_config``.
    """

    def __init__(
        self,
        model: str,
        *,
        project_id: str,
        region: str,
        access_token: str | None = None,
        token_provider: TokenProvider | None = None,
        temperature: float | None = None,
        max_tokens: int = 4096,
        top_p: float | None = None,
        top_k: int | None = None,
        max_retries: int | None = None,
    ) -> None:
        try:
            import anthropic  # noqa: F811
        except ImportError as e:
            raise ImportError("Install anthropic: pip install harness-evals[llm]") from e
        if not project_id or not region:
            raise ValueError("Vertex AI requires project_id and region")
        _require_token_source(access_token, token_provider)

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.top_k = top_k
        self.aws_region = None
        self.vertex_region = region
        self.project_id = project_id
        self._anthropic = anthropic
        self._retry_kwargs = _retry_kwargs(max_retries)
        self._token_provider = token_provider
        self._active_token: str | None = None
        self._vertex_client: Any = None
        if token_provider is None:
            self._vertex_client = self._build_client(access_token)
            self._active_token = access_token

    def _build_client(self, token: str | None) -> Any:
        return self._anthropic.AsyncAnthropicVertex(
            region=self.vertex_region, project_id=self.project_id, access_token=token, **self._retry_kwargs
        )

    @property
    def _client(self) -> Any:  # type: ignore[override]
        if self._token_provider is not None:
            token = self._token_provider()
            if token != self._active_token or self._vertex_client is None:
                self._vertex_client = self._build_client(token)
                self._active_token = token
        return self._vertex_client

    async def generate_json(self, prompt: str, schema: dict, **kwargs: object) -> dict:
        instruction = (
            f"{prompt}\n\nRespond with ONLY a single JSON object matching this schema "
            f"(no markdown, no commentary):\n{json.dumps(schema)}"
        )
        return _extract_json_object(await self.generate(instruction, **kwargs))


class BearerTokenOpenAILLM(OpenAILLM):
    """OpenAI-compatible endpoint authenticated with a bearer access token. Requires ``pip install harness-evals[llm]``.

    ``access_token`` is fixed; ``token_provider`` is read before every request. With ``json_via_prompt`` the schema is
    appended to the prompt rather than sent as ``response_format`` (for endpoints that do not enforce json_schema).
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        access_token: str | None = None,
        token_provider: TokenProvider | None = None,
        temperature: float | None = None,
        max_tokens: int = 4096,
        top_p: float | None = None,
        default_headers: dict[str, str] | None = None,
        json_via_prompt: bool = False,
        max_retries: int | None = None,
    ) -> None:
        try:
            import openai  # noqa: F811
        except ImportError as e:
            raise ImportError("Install openai: pip install harness-evals[llm]") from e
        if not base_url:
            raise ValueError("base_url is required")
        _require_token_source(access_token, token_provider)

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.frequency_penalty = None
        self.presence_penalty = None
        self._openai = openai
        self._base_url = base_url
        self._default_headers = dict(default_headers or {})
        self._retry_kwargs = _retry_kwargs(max_retries)
        self._json_via_prompt = json_via_prompt
        self._token_provider = token_provider
        self._active_token: str | None = None
        self._bearer_client: Any = None
        if token_provider is None:
            self._bearer_client = self._build_client(access_token)
            self._active_token = access_token

    def _build_client(self, token: str | None) -> Any:
        kwargs: dict[str, Any] = {"api_key": token, "base_url": self._base_url, **self._retry_kwargs}
        if self._default_headers:
            kwargs["default_headers"] = self._default_headers
        return self._openai.AsyncOpenAI(**kwargs)

    @property
    def _client(self) -> Any:  # type: ignore[override]
        if self._token_provider is not None:
            token = self._token_provider()
            if token != self._active_token or self._bearer_client is None:
                self._bearer_client = self._build_client(token)
                self._active_token = token
        return self._bearer_client

    async def generate_json(self, prompt: str, schema: dict, **kwargs: object) -> dict:
        if not self._json_via_prompt:
            return await super().generate_json(prompt, schema, **kwargs)
        instruction = (
            f"{prompt}\n\nRespond with ONLY a single JSON object matching this schema "
            f"(no markdown, no commentary):\n{json.dumps(schema)}"
        )
        response = await self._client.chat.completions.create(
            model=self.model,
            messages=self._messages(instruction, kwargs.get("system_prompt")),
            max_completion_tokens=self.max_tokens,
            **self._optional_params(),
        )
        _record_openai_usage(response, model=self.model, pricing_model=self._pricing_model())
        return _extract_json_object(response.choices[0].message.content or "")
