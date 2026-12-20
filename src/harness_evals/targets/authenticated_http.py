from __future__ import annotations

import asyncio
import time
from dataclasses import replace

try:
    import httpx
except ModuleNotFoundError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

from harness_evals.targets.auth import RequestAuth
from harness_evals.targets.http_diagnostics import (
    CAPTURE_LIMIT,
    HttpCall,
    HttpExchange,
    HttpFailureCategory,
    apply_status_failure,
    apply_transport_failure,
    header_items,
    record_request_auth,
)


async def execute_authenticated(
    client: httpx.AsyncClient | None,
    exchange: HttpExchange,
    body: bytes,
    auth: RequestAuth,
    *,
    retries: int,
    backoff_s: float,
    timeout_s: float,
    verify_tls: bool,
) -> HttpCall:
    if httpx is None:
        raise ImportError("httpx is required for RequestAuth: pip install harness-evals[harness]")
    if not verify_tls:
        raise ValueError("RequestAuth requires TLS verification")
    if client is None:
        async with httpx.AsyncClient(timeout=timeout_s) as local:
            return await execute_authenticated(
                local,
                exchange,
                body,
                auth,
                retries=retries,
                backoff_s=backoff_s,
                timeout_s=timeout_s,
                verify_tls=verify_tls,
            )
    headers = [(header.name, header.value) for header in exchange.headers]
    refreshed = False
    force_refresh = False
    retry = 0
    while True:
        attempt = replace(exchange, headers=list(exchange.headers), secrets=list(exchange.secrets))
        start = time.perf_counter()
        try:
            request = client.build_request(exchange.method, exchange.url, content=body, headers=headers)
            unsigned_url, unsigned_headers = request.url, dict(request.headers)
            if unsigned_url.scheme != "https" or unsigned_url.userinfo:
                raise ValueError("RequestAuth requires an HTTPS URL without embedded credentials")
            request = await auth.authorize(request, force_refresh=force_refresh)
            if (
                request.url.copy_with(query=None) != unsigned_url.copy_with(query=None)
                or request.method != exchange.method.upper()
                or request.content != body
            ):
                raise ValueError("Request authorization may only change headers and query parameters")
            record_request_auth(attempt, request, unsigned_url, unsigned_headers, auth)
        except Exception:
            attempt.category = HttpFailureCategory.AUTHENTICATION
            return HttpCall(None, "", (time.perf_counter() - start) * 1000, "Request authentication failed", attempt)
        force_refresh = False
        try:
            response = await client.send(request, stream=True, follow_redirects=False)
            try:
                elapsed = (time.perf_counter() - start) * 1000
                status = response.status_code
                response_headers = header_items(response.headers)
                if 200 <= status < 300:
                    await response.aread()
                    attempt.status = status
                    attempt.response_headers = response_headers
                    raw = response.text
                    attempt.response_body_text = raw[:CAPTURE_LIMIT]
                    return HttpCall(raw, response.headers.get("content-type", "").lower(), elapsed, None, attempt)
                if status == 401 and auth.refresh_on_unauthorized and not refreshed:
                    refreshed = force_refresh = True
                    continue
                error = apply_status_failure(attempt, status, "", response_headers)
                if status < 500 or retry >= retries:
                    return HttpCall(None, "", elapsed, error, attempt)
            finally:
                await response.aclose()
        except Exception as exc:
            error = apply_transport_failure(attempt, exc)
            if retry >= retries:
                return HttpCall(None, "", (time.perf_counter() - start) * 1000, error, attempt)
        await asyncio.sleep(backoff_s * 2**retry)
        retry += 1
