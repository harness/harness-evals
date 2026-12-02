"""Tests for content-addressed SQLite CachedLLM wrapper."""

from __future__ import annotations

import pytest

from harness_evals.llm.base import BaseLLM
from harness_evals.llm.cache import CachedLLM
from harness_evals.llm.usage import collect_token_usage, record_token_usage


class _CountingLLM(BaseLLM):
    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model
        self.text_calls = 0
        self.json_calls = 0

    async def generate(self, prompt: str, **kwargs: object) -> str:
        self.text_calls += 1
        record_token_usage(input_tokens=10, output_tokens=5, cost_usd=0.001, model=self.model)
        return f"reply:{self.text_calls}:{prompt}"

    async def generate_json(self, prompt: str, schema: dict, **kwargs: object) -> dict:
        self.json_calls += 1
        record_token_usage(input_tokens=20, output_tokens=8, cost_usd=0.002, model=self.model)
        return {"score": 0.9, "reasoning": f"call-{self.json_calls}"}


@pytest.mark.unit
class TestCachedLLM:
    @pytest.mark.asyncio
    async def test_caches_generate_and_generate_json_across_instances(self, tmp_path) -> None:
        db_path = tmp_path / "judge_cache.sqlite"
        inner1 = _CountingLLM()
        cached1 = CachedLLM(inner1, cache_path=db_path)

        with collect_token_usage() as miss_usage:
            out1 = await cached1.generate("hello", system_prompt="sys")
        assert out1 == "reply:1:hello"
        assert inner1.text_calls == 1
        assert cached1.misses == 1
        assert cached1.hits == 0
        assert miss_usage.input_tokens == 10
        assert miss_usage.cost_usd == pytest.approx(0.001)

        # Second call on a brand-new CachedLLM pointing at the same SQLite file hits disk cache.
        inner2 = _CountingLLM()
        cached2 = CachedLLM(inner2, cache_path=db_path)
        with collect_token_usage() as hit_usage:
            out2 = await cached2.generate("hello", system_prompt="sys")
        assert out2 == "reply:1:hello"
        assert inner2.text_calls == 0
        assert cached2.hits == 1
        assert hit_usage.input_tokens is None  # no live LLM spend occurred

        schema = {"type": "object", "properties": {"score": {"type": "number"}}}
        j1 = await cached1.generate_json("grade this", schema)
        j2 = await cached2.generate_json("grade this", schema)
        assert j1 == j2 == {"score": 0.9, "reasoning": "call-1"}
        assert inner1.json_calls == 1
        assert inner2.json_calls == 0

    @pytest.mark.asyncio
    async def test_different_schema_or_model_produces_distinct_cache_key(self, tmp_path) -> None:
        db_path = tmp_path / "judge_cache.sqlite"
        inner_a = _CountingLLM(model="gpt-4o-mini")
        inner_b = _CountingLLM(model="gpt-4o")
        cached_a = CachedLLM(inner_a, cache_path=db_path)
        cached_b = CachedLLM(inner_b, cache_path=db_path)

        schema1 = {"type": "object", "properties": {"score": {"type": "number"}}}
        schema2 = {"type": "object", "properties": {"score": {"type": "integer"}}}

        await cached_a.generate_json("same prompt", schema1)
        await cached_a.generate_json("same prompt", schema2)
        await cached_b.generate_json("same prompt", schema1)

        assert inner_a.json_calls == 2
        assert inner_b.json_calls == 1

    @pytest.mark.asyncio
    async def test_sampling_params_distinguish_cache_keys(self, tmp_path) -> None:
        db_path = tmp_path / "judge_cache.sqlite"
        inner_a = _CountingLLM()
        inner_a.frequency_penalty = 0.0  # type: ignore[attr-defined]
        inner_b = _CountingLLM()
        inner_b.frequency_penalty = 0.7  # type: ignore[attr-defined]

        cached_a = CachedLLM(inner_a, cache_path=db_path)
        cached_b = CachedLLM(inner_b, cache_path=db_path)
        try:
            await cached_a.generate("prompt")
            await cached_b.generate("prompt")
            assert inner_a.text_calls == 1
            assert inner_b.text_calls == 1
        finally:
            cached_a.close()
            cached_b.close()
