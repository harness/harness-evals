"""Anthropic Claude and OpenAI-compatible models served through AWS Bedrock.

Two clients, each subclassing its direct-API counterpart and overriding only what differs
(so request logic + token-usage recording is inherited):

- ``BedrockAnthropicLLM`` — Claude via ``anthropic.AsyncAnthropicBedrock``.
- ``BedrockOpenAILLM`` — OpenAI-compatible models via Bedrock's OpenAI-compatible endpoint
  (``https://bedrock-runtime.<region>.amazonaws.com/openai/v1``).

Both authenticate with a Bedrock **API key (bearer token)**: constructor ``api_key`` or the
``AWS_BEARER_TOKEN_BEDROCK`` env var. ``BedrockAnthropicLLM`` additionally supports AWS SigV4. Region: ``aws_region``, or the ``AWS_REGION`` / ``AWS_DEFAULT_REGION`` env vars.
``model`` is a Bedrock model id / inference-profile id or ARN.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from harness_evals.llm.anthropic import AnthropicLLM
from harness_evals.llm.base import _retry_kwargs
from harness_evals.llm.openai import OpenAILLM, _record_openai_usage


@dataclass(frozen=True)
class AwsCredentials:
    """Short-lived AWS credentials (e.g. STS) used to SigV4-sign Bedrock requests."""

    access_key_id: str
    secret_access_key: str
    session_token: str | None = None


class BedrockAnthropicLLM(AnthropicLLM):
    """Anthropic Claude accessed through **AWS Bedrock**. Requires ``pip install harness-evals[llm]``.

    Reuses :class:`AnthropicLLM`'s ``generate`` path and token-usage recording; only the
    underlying client and auth differ. ``generate_json`` is overridden to append the schema to
    the prompt instead of sending ``output_config`` (which the Bedrock endpoint rejects with 400).

    Sampling params (``temperature``, ``top_p``, ``top_k``) are sent only when explicitly set;
    some Claude 4 models on Bedrock deprecate ``temperature`` and 400 if it is sent.

    Auth, in order of precedence (it never uses ``ANTHROPIC_API_KEY``):

    1. Bedrock API key (bearer token): ``api_key`` or the ``AWS_BEARER_TOKEN_BEDROCK`` env var.
    2. AWS SigV4 with explicit credentials: ``aws_access_key_id`` / ``aws_secret_access_key`` /
       ``aws_session_token``, or ``credentials_provider`` — a callable returning
       :class:`AwsCredentials`, invoked before each request so refreshed credentials are picked up.
    3. The default AWS credential chain (env, profile, IRSA).

    SigV4 requires ``pip install harness-evals[bedrock]`` (``anthropic[bedrock]`` / boto3).
    Region: ``aws_region``, or the ``AWS_REGION`` / ``AWS_DEFAULT_REGION`` env vars.
    """

    def __init__(
        self,
        model: str = "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
        api_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 4096,
        *,
        aws_region: str | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        max_retries: int | None = None,
        aws_access_key_id: str | None = None,
        aws_secret_access_key: str | None = None,
        aws_session_token: str | None = None,
        credentials_provider: Callable[[], AwsCredentials] | None = None,
    ) -> None:
        try:
            import anthropic  # noqa: F811
        except ImportError as e:
            raise ImportError("Install anthropic: pip install harness-evals[llm]") from e

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.top_k = top_k

        bearer = api_key or os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        if bool(aws_access_key_id) != bool(aws_secret_access_key):
            raise ValueError("aws_access_key_id and aws_secret_access_key must be provided together")
        explicit = (
            AwsCredentials(aws_access_key_id, aws_secret_access_key, aws_session_token)
            if aws_access_key_id and aws_secret_access_key
            else None
        )
        if credentials_provider is not None and (explicit or api_key):
            raise ValueError("credentials_provider is mutually exclusive with api_key and explicit AWS credentials")
        if api_key and explicit:
            raise ValueError("Pass either a Bedrock API key or AWS credentials, not both")

        region = aws_region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        self._anthropic = anthropic
        self._retry_kwargs = _retry_kwargs(max_retries)
        self._region_kwarg = {"aws_region": region} if region else {}
        self._credentials_provider = credentials_provider
        self._active_credentials: AwsCredentials | None = None

        if credentials_provider is None and explicit is None and bearer:
            self._bedrock_client = anthropic.AsyncAnthropicBedrock(
                api_key=bearer, **self._retry_kwargs, **self._region_kwarg
            )
        elif credentials_provider is not None:
            self._bedrock_client = None
        else:
            self._bedrock_client = self._build_sigv4_client(explicit)
            self._active_credentials = explicit
        # The Bedrock SDK resolves AWS_DEFAULT_REGION / boto config when aws_region is omitted.
        client = self._bedrock_client
        client_region = getattr(client, "aws_region", None) if client is not None else None
        self.aws_region = region or (client_region if isinstance(client_region, str) and client_region else None)

    def _build_sigv4_client(self, credentials: AwsCredentials | None) -> Any:
        try:
            import botocore  # noqa: F401
        except ImportError as e:
            raise ImportError("Bedrock IAM (SigV4) auth requires: pip install 'harness-evals[bedrock]'") from e
        kwargs: dict[str, Any] = {**self._retry_kwargs, **self._region_kwarg}
        if credentials is not None:
            kwargs["aws_access_key"] = credentials.access_key_id
            kwargs["aws_secret_key"] = credentials.secret_access_key
            if credentials.session_token:
                kwargs["aws_session_token"] = credentials.session_token
        return self._anthropic.AsyncAnthropicBedrock(**kwargs)

    @property
    def _client(self) -> Any:  # type: ignore[override]
        if self._credentials_provider is not None:
            credentials = self._credentials_provider()
            if credentials != self._active_credentials or self._bedrock_client is None:
                self._bedrock_client = self._build_sigv4_client(credentials)
                self._active_credentials = credentials
        return self._bedrock_client

    async def generate_json(self, prompt: str, schema: dict, **kwargs: object) -> dict:
        instruction = (
            f"{prompt}\n\nRespond with ONLY a single JSON object matching this schema "
            f"(no markdown, no commentary, no <reasoning> tags):\n{json.dumps(schema)}"
        )
        text = await self.generate(instruction, **kwargs)
        return _extract_json_object(text)


_REASONING_RE = re.compile(r"<reasoning>.*?</reasoning>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _extract_json_object(text: str) -> dict:
    """Best-effort extraction of a single JSON object from model text.

    Handles: clean JSON, markdown-fenced JSON, and JSON preceded by reasoning/prose
    (as gpt-oss models on Bedrock emit).
    """
    cleaned = _REASONING_RE.sub("", text).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    fence = _FENCE_RE.search(cleaned)
    if fence:
        try:
            return json.loads(fence.group(1))
        except json.JSONDecodeError:
            pass

    # Last resort: scan for the first balanced {...} object and parse it.
    start = cleaned.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(cleaned)):
            ch = cleaned[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(cleaned[start : i + 1])
                    except json.JSONDecodeError:
                        break
        start = cleaned.find("{", start + 1)

    raise json.JSONDecodeError("No JSON object found in Bedrock OpenAI response", text, 0)


class BedrockOpenAILLM(OpenAILLM):
    """OpenAI-compatible model accessed through AWS Bedrock. Requires ``pip install harness-evals[llm]``.

    Reuses :class:`OpenAILLM`'s ``generate`` (chat completions) and token-usage recording;
    overrides only the client construction (Bedrock base URL + bearer auth) and ``generate_json``
    (prompt-appended schema + robust extraction, since Bedrock doesn't enforce json_schema).

    gpt-oss models on Bedrock externalize reasoning in ``<reasoning>...</reasoning>`` tags
    inside the visible response. The default ``max_tokens`` is set to 8192 so the model has
    enough budget to complete its reasoning block **and** emit the JSON output. At 4096 the
    reasoning block often completes but the JSON is cut off, leaving nothing parseable after
    tag-stripping and producing "No JSON object found" errors.
    """

    def __init__(
        self,
        model: str = "openai.gpt-oss-120b-1:0",
        api_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 8192,
        *,
        aws_region: str | None = None,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        try:
            import openai  # noqa: F811
        except ImportError as e:
            raise ImportError("Install openai: pip install harness-evals[llm]") from e

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty

        key = api_key or os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        if not key:
            # Require the Bedrock bearer explicitly. If we passed api_key=None (or omitted it),
            # AsyncOpenAI would silently fall back to OPENAI_API_KEY and send a direct-OpenAI key
            # as a Bedrock bearer, producing a confusing 401 at call time. Bedrock's
            # OpenAI-compatible endpoint is bearer-only, so fail fast with a clear message.
            raise ValueError("No Bedrock API key: pass api_key= or set AWS_BEARER_TOKEN_BEDROCK")
        region = aws_region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
        self.aws_region = region
        base_url = f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1"
        self._client = openai.AsyncOpenAI(api_key=key, base_url=base_url, **_retry_kwargs(max_retries))

    async def generate_json(self, prompt: str, schema: dict, **kwargs: object) -> dict:
        instruction = (
            f"{prompt}\n\nRespond with ONLY a single JSON object matching this schema "
            f"(no markdown, no commentary, no <reasoning> tags):\n{json.dumps(schema)}"
        )
        response = await self._client.chat.completions.create(
            model=self.model,
            messages=self._messages(instruction, kwargs.get("system_prompt")),
            max_completion_tokens=self.max_tokens,
            **self._optional_params(),
        )
        _record_openai_usage(
            response,
            model=self.model,
            pricing_model=self._pricing_model(),
        )
        text = response.choices[0].message.content or ""
        finish_reason = response.choices[0].finish_reason
        try:
            return _extract_json_object(text)
        except json.JSONDecodeError as exc:
            if finish_reason == "length":
                raise json.JSONDecodeError(
                    f"Bedrock OpenAI response hit token limit (finish_reason=length) before "
                    f"emitting JSON — increase max_tokens (current: {self.max_tokens})",
                    text,
                    0,
                ) from exc
            raise
