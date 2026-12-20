import json
import ssl
from contextlib import AsyncExitStack

import httpx
import pytest

from harness_evals import Golden, Message
from harness_evals.errors import TargetInvocationError
from harness_evals.targets import ConversationalStreamingHttpTarget, HttpTarget, HttpxAuthAdapter, StreamingHttpTarget


@pytest.mark.parametrize("target_type", [HttpTarget, StreamingHttpTarget, ConversationalStreamingHttpTarget])
@pytest.mark.parametrize("pooled", [False, True])
async def test_authorizes_final_request_on_every_attempt_and_redacts(target_type, pooled, monkeypatch):
    attempts = []
    refreshes = []

    class Auth(httpx.Auth):
        def auth_flow(self, request):
            request.headers["Authorization"] = f"Bearer synthetic-credential-{len(attempts)}"
            yield request

    def respond(request):
        payload = json.loads(request.content)
        assert request.url.params["qualifier"] == "a/b"
        assert payload["session"] == request.headers["X-Session"]
        assert len(payload["session"]) >= 33
        attempts.append((payload["session"], request.headers["Authorization"]))
        if len(attempts) == 1:
            return httpx.Response(500)
        if len(attempts) == 2:
            return httpx.Response(401)
        token = request.headers["Authorization"].split(" ", 1)[1]
        return httpx.Response(200, json={"output": "ok", "echo": token})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    target = target_type(
        "https://agent.example/runtimes/a%2Fb/invocations?qualifier=a%2Fb",
        body_template={"session": "{{session.id}}"},
        headers={"X-Session": "{{session.id}}"},
        retries=1,
        backoff_s=0,
        request_auth=HttpxAuthAdapter(Auth(), "example", refresh=lambda: refreshes.append(True)),
        record_diagnostics=True,
    )
    async with AsyncExitStack() as stack:
        if pooled:
            await stack.enter_async_context(target)
        if isinstance(target, ConversationalStreamingHttpTarget):
            assert (await target.agenerate([Message(role="user", content="hello")])).content == "ok"
        else:
            assert (await target.ainvoke(Golden(input="hello"))).output == "ok"
    assert len({session for session, _ in attempts}) == 1
    assert len({credential for _, credential in attempts}) == 3
    assert refreshes == [True]
    diagnostic = target.last_diagnostic.to_dict()
    assert "synthetic-credential" not in str(diagnostic)
    authorization = next(h for h in diagnostic["headers"] if h["name"] == "authorization")
    assert authorization["provenance"][0]["kind"] == "auth:example"


@pytest.mark.parametrize("status", [302, 401])
async def test_authenticated_redirects_and_second_unauthorized_are_not_retried(status, monkeypatch):
    calls = []
    refreshes = []

    def respond(request):
        calls.append(request.url.host)
        return httpx.Response(status, headers={"Location": "https://other.example/"})

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    target = StreamingHttpTarget(
        "https://agent.example/",
        request_auth=HttpxAuthAdapter(
            httpx.BasicAuth("test", "test"), "example", refresh=lambda: refreshes.append(True)
        ),
    )
    with pytest.raises(TargetInvocationError, match=f"HTTP {status}"):
        await target.ainvoke(Golden(input="hello"))
    assert calls == ["agent.example"] * (2 if status == 401 else 1)
    assert len(refreshes) == (1 if status == 401 else 0)


@pytest.mark.parametrize("target_type", [HttpTarget, StreamingHttpTarget, ConversationalStreamingHttpTarget])
@pytest.mark.parametrize("pooled", [False, True])
async def test_tls_context_without_request_auth(target_type, pooled, monkeypatch):
    context = ssl.create_default_context()

    def respond(request):
        assert request.url.scheme == "https"
        assert "Authorization" not in request.headers
        return httpx.Response(200, json={"output": "ok"})

    client = httpx.AsyncClient

    def client_factory(**kwargs):
        assert kwargs["verify"] is context
        assert kwargs["trust_env"] is False
        return client(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client_factory)
    target = target_type("https://agent.example/", tls_context=context)
    async with AsyncExitStack() as stack:
        if pooled:
            await stack.enter_async_context(target)
        if isinstance(target, ConversationalStreamingHttpTarget):
            assert (await target.agenerate([Message(role="user", content="hello")])).content == "ok"
        else:
            assert (await target.ainvoke(Golden(input="hello"))).output == "ok"


async def test_stream_error_frame_fails_even_when_output_was_already_emitted(monkeypatch):
    def respond(request):
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            text='data: {"output":"partial"}\n\ndata: {"errorCode":500,"errorMessage":"error"}\n\n',
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    async with StreamingHttpTarget(
        "https://agent.example/", error_frame_fields=(("errorCode", "errorMessage"),)
    ) as target:
        with pytest.raises(TargetInvocationError, match="Remote agent returned an error frame"):
            await target.ainvoke(Golden(input="hello"))
