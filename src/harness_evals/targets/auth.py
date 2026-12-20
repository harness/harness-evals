"""Authentication configuration for HTTP targets."""

from __future__ import annotations

import asyncio
import base64
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from harness_evals.env import resolve_env_value

if TYPE_CHECKING:
    import httpx


class RequestAuth(Protocol):
    kind: str
    refresh_on_unauthorized: bool

    async def authorize(self, request: httpx.Request, *, force_refresh: bool = False) -> httpx.Request:
        """Attach credentials to the fully rendered request immediately before send."""
        ...

    def secret_values(self) -> list[str]:
        """Return any credential values not captured by header or query redaction."""
        ...


@dataclass(frozen=True)
class HttpxAuthAdapter:
    """Adapt a single-request ``httpx.Auth`` flow without blocking the event loop."""

    auth: httpx.Auth = field(repr=False)
    kind: str
    refresh: Callable[[], None] | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False, compare=False)

    @property
    def refresh_on_unauthorized(self) -> bool:
        return self.refresh is not None

    async def authorize(self, request: httpx.Request, *, force_refresh: bool = False) -> httpx.Request:
        return await asyncio.to_thread(self._authorize, request, force_refresh)

    def _authorize(self, request: httpx.Request, force_refresh: bool) -> httpx.Request:
        with self._lock:
            if force_refresh and self.refresh is not None:
                self.refresh()
            flow = self.auth.auth_flow(request)
            try:
                return next(flow)
            finally:
                flow.close()

    def secret_values(self) -> list[str]:
        return []


class AuthConfig(ABC):
    """Base class for HTTP authentication strategies."""

    @abstractmethod
    def apply(self, headers: dict[str, str], params: dict[str, str]) -> None:
        """Mutate *headers* and/or *params* to attach credentials."""


@dataclass(frozen=True)
class NoAuth(AuthConfig):
    """No authentication — pass-through."""

    def apply(self, headers: dict[str, str], params: dict[str, str]) -> None:
        return None


@dataclass(frozen=True)
class BearerAuth(AuthConfig):
    """Bearer token authentication. Supports ``${VAR}`` interpolation."""

    token: str

    def apply(self, headers: dict[str, str], params: dict[str, str]) -> None:
        headers["Authorization"] = f"Bearer {resolve_env_value(self.token)}"


@dataclass(frozen=True)
class ApiKeyAuth(AuthConfig):
    """API key authentication in a header or query parameter.

    Supports ``${VAR}`` interpolation on the key value.
    """

    key: str
    header: str = "X-API-Key"
    location: str = "header"

    def __post_init__(self) -> None:
        if self.location not in {"header", "query"}:
            raise ValueError(f"location must be 'header' or 'query', got {self.location!r}")

    def apply(self, headers: dict[str, str], params: dict[str, str]) -> None:
        resolved = resolve_env_value(self.key)
        if self.location == "query":
            params[self.header] = resolved
        else:
            headers[self.header] = resolved


@dataclass(frozen=True)
class BasicAuth(AuthConfig):
    """HTTP Basic authentication. Supports ``${VAR}`` interpolation."""

    username: str
    password: str

    def apply(self, headers: dict[str, str], params: dict[str, str]) -> None:
        user = resolve_env_value(self.username)
        pwd = resolve_env_value(self.password)
        credentials = base64.b64encode(f"{user}:{pwd}".encode()).decode("ascii")
        headers["Authorization"] = f"Basic {credentials}"
