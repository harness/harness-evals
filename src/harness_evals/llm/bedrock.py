"""Anthropic Claude and OpenAI-compatible models served through AWS Bedrock.

Two clients, each subclassing its direct-API counterpart and overriding only what differs
(so request logic + token-usage recording is inherited):

- ``BedrockAnthropicLLM`` — Claude via ``anthropic.AsyncAnthropicBedrock``.
- ``BedrockOpenAILLM`` — OpenAI-compatible models via Bedrock's OpenAI-compatible endpoint
  (``https://bedrock-runtime.<region>.amazonaws.com/openai/v1``).

Both support Bedrock API keys through ``api_key`` or ``AWS_BEARER_TOKEN_BEDROCK``.
The Claude client also supports explicit AWS session credentials for SigV4 request signing.
Region: ``aws_region`` or the ``AWS_REGION`` / ``AWS_DEFAULT_REGION`` env vars.
``model`` is a Bedrock model id / inference-profile id or ARN.
"""

from __future__ import annotations

import json
import os
import re

from harness_evals.llm.anthropic import AnthropicLLM
from harness_evals.llm.base import _retry_kwargs
from harness_evals.llm.openai import OpenAILLM, _record_openai_usage


class BedrockAnthropicLLM(AnthropicLLM):
    """Anthropic Claude accessed through **AWS Bedrock**. Requires ``pip install harness-evals[llm]``.

    Reuses :class:`AnthropicLLM`'s ``generate`` path and token-usage recording; only the
    underlying client and auth differ. ``generate_json`` is overridden to append the schema to
    the prompt instead of sending ``output_config`` (which the Bedrock endpoint rejects with 400).

    Sampling params (``temperature``, ``top_p``, ``top_k``) are sent only when explicitly set;
    some Claude 4 models on Bedrock deprecate ``temperature`` and 400 if it is sent.

    Use a Bedrock API key (``api_key`` or ``AWS_BEARER_TOKEN_BEDROCK``) or pass all three
    AWS session credential fields explicitly. Session credentials require a region and cannot
    be mixed with a bearer token. The caller is responsible for obtaining and renewing them.
    """

    def __init__(
        self,
        model: str = "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
        api_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int = 4096,
        *,
        aws_region: str | None = None,
        aws_access_key: str | None = None,
        aws_secret_key: str | None = None,
        aws_session_token: str | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        max_retries: int | None = None,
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

        region = aws_region or os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
        client_kwargs = _retry_kwargs(max_retries)
        session = (aws_access_key, aws_secret_key, aws_session_token)
        if any(value is not None for value in session):
            if not all(isinstance(value, str) and value.strip() for value in session):
                raise ValueError(
                    "Bedrock AWS session auth requires aws_access_key, aws_secret_key, and aws_session_token"
                )
            if api_key or "AWS_BEARER_TOKEN_BEDROCK" in os.environ:
                raise ValueError("Bedrock AWS session auth cannot be combined with api_key or AWS_BEARER_TOKEN_BEDROCK")
            if not region or not re.fullmatch(r"[a-z]{2}(?:-[a-z0-9]+)+-[0-9]+", region):
                raise ValueError("Bedrock AWS session auth requires a valid AWS region")
            suffix = "amazonaws.com.cn" if region.startswith("cn-") else "amazonaws.com"
            # Do not use an ambient endpoint override for connector-supplied session credentials.
            client_kwargs.update(
                aws_access_key=aws_access_key,
                aws_secret_key=aws_secret_key,
                aws_session_token=aws_session_token,
                base_url=f"https://bedrock-runtime.{region}.{suffix}",
            )
        else:
            bearer = api_key or os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
            if not bearer:
                raise ValueError("No Bedrock API key: pass api_key= or set AWS_BEARER_TOKEN_BEDROCK")
            client_kwargs["api_key"] = bearer
        if region:
            client_kwargs["aws_region"] = region
        self._client = anthropic.AsyncAnthropicBedrock(**client_kwargs)
        # The Bedrock SDK resolves AWS_DEFAULT_REGION / boto config when aws_region is omitted.
        client_region = getattr(self._client, "aws_region", None)
        self.aws_region = region or (client_region if isinstance(client_region, str) and client_region else None)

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
