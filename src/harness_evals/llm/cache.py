"""Content-addressed SQLite disk cache wrapper for BaseLLM judge providers."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harness_evals.llm.base import BaseLLM
from harness_evals.llm.usage import collect_token_usage, record_token_usage

DEFAULT_JUDGE_CACHE_PATH = ".harness-evals/cache/judge_cache.sqlite"


def _fingerprint(llm: BaseLLM) -> dict[str, Any]:
    cls = type(llm)
    meta: dict[str, Any] = {"provider_class": f"{cls.__module__}.{cls.__qualname__}"}
    for attr in ("model", "temperature", "top_p", "max_tokens", "base_url"):
        val = getattr(llm, attr, None)
        if isinstance(val, (str, int, float, bool)):
            meta[attr] = val
    return meta


def _cache_key(
    fingerprint: dict[str, Any],
    *,
    method: str,
    prompt: str,
    schema: dict[str, Any] | None,
    kwargs: dict[str, object],
) -> str:
    safe_kwargs = {
        k: str(v) if not isinstance(v, (str, int, float, bool, type(None))) else v for k, v in sorted(kwargs.items())
    }
    payload = {
        "v": 1,
        "llm": fingerprint,
        "method": method,
        "prompt": prompt,
        "schema": schema,
        "kwargs": safe_kwargs,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class CachedLLM(BaseLLM):
    """Wrap any :class:`BaseLLM` with a persistent, content-addressed SQLite cache.

    Eliminates redundant LLM judge spend and latency during local eval iteration.
    Cache hits do not emit live token spend to ``collect_token_usage()``.
    """

    def __init__(self, inner: BaseLLM, cache_path: str | Path = DEFAULT_JUDGE_CACHE_PATH) -> None:
        if isinstance(inner, CachedLLM):
            inner = inner.inner
        self.inner = inner
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.model = getattr(inner, "model", type(inner).__name__)
        self._fingerprint = _fingerprint(inner)
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.cache_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    method TEXT NOT NULL,
                    model TEXT,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def _lookup(self, key: str) -> Any | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT response_json FROM llm_cache WHERE cache_key = ?", (key,)).fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def _store(self, key: str, method: str, value: Any) -> None:
        serialized = json.dumps(value, ensure_ascii=False)
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (cache_key, method, model, response_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key, method, str(self.model), serialized, now),
            )

    async def generate(self, prompt: str, **kwargs: object) -> str:
        key = _cache_key(self._fingerprint, method="generate", prompt=prompt, schema=None, kwargs=kwargs)
        hit = self._lookup(key)
        if hit is not None:
            self.hits += 1
            return str(hit)

        self.misses += 1
        with collect_token_usage() as captured:
            result = await self.inner.generate(prompt, **kwargs)
        self._store(key, "generate", result)
        if captured.by_model:
            for m_name, spend in captured.by_model.items():
                record_token_usage(
                    input_tokens=spend.input_tokens,
                    output_tokens=spend.output_tokens,
                    cost_usd=spend.cost_usd,
                    model=m_name,
                )
        elif captured.input_tokens is not None or captured.output_tokens is not None or captured.cost_usd is not None:
            record_token_usage(
                input_tokens=captured.input_tokens,
                output_tokens=captured.output_tokens,
                cost_usd=captured.cost_usd,
                model=str(self.model),
            )
        return result

    async def generate_json(self, prompt: str, schema: dict, **kwargs: object) -> dict:
        key = _cache_key(self._fingerprint, method="generate_json", prompt=prompt, schema=schema, kwargs=kwargs)
        hit = self._lookup(key)
        if isinstance(hit, dict):
            self.hits += 1
            return hit

        self.misses += 1
        with collect_token_usage() as captured:
            result = await self.inner.generate_json(prompt, schema, **kwargs)
        self._store(key, "generate_json", result)
        if captured.by_model:
            for m_name, spend in captured.by_model.items():
                record_token_usage(
                    input_tokens=spend.input_tokens,
                    output_tokens=spend.output_tokens,
                    cost_usd=spend.cost_usd,
                    model=m_name,
                )
        elif captured.input_tokens is not None or captured.output_tokens is not None or captured.cost_usd is not None:
            record_token_usage(
                input_tokens=captured.input_tokens,
                output_tokens=captured.output_tokens,
                cost_usd=captured.cost_usd,
                model=str(self.model),
            )
        return result
