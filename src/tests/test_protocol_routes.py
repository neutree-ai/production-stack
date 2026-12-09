import asyncio
import gzip
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi import FastAPI
from starlette.datastructures import Headers

from vllm_router import service_discovery
from vllm_router.routers.main_router import main_router
from vllm_router.routers.passthrough_router import passthrough_router
from vllm_router.routers.routing_logic import RoundRobinRouter
from vllm_router.service_discovery import EndpointInfo
from vllm_router.services.request_service import request as request_service
from vllm_router.stats.request_stats import RequestStatsMonitor
from vllm_router.utils import SingletonABCMeta, SingletonMeta


@pytest.fixture(params=["/v1/responses", "/v1/messages"])
def path(request):
    return request.param


@pytest.fixture
def serve(monkeypatch):
    @asynccontextmanager
    async def start(path, handler, *, passthrough=False):
        backend = web.Application()
        backend.router.add_post(path, handler)
        async with TestServer(backend) as server, aiohttp.ClientSession() as session:
            replica = EndpointInfo(
                url=str(server.make_url("/")).rstrip("/"),
                model_names=[] if passthrough else ["m"],
                Id="replica",
                added_timestamp=0,
                model_label=None,
                sleep=False,
                workspace="ws",
                endpoint="ep",
                passthrough=passthrough,
            )
            monkeypatch.setattr(
                service_discovery,
                "_global_service_discovery",
                SimpleNamespace(get_endpoint_info=lambda: [replica]),
            )
            monkeypatch.setattr(SingletonABCMeta, "_instances", {})
            monkeypatch.setattr(SingletonMeta, "_instances", {})
            app = FastAPI()
            app.include_router(main_router)
            app.include_router(passthrough_router)
            app.state.router = RoundRobinRouter()
            app.state.request_stats_monitor = RequestStatsMonitor(
                sliding_window_size=10
            )
            app.state.engine_stats_scraper = None
            app.state.semantic_cache_available = True
            app.state.aiohttp_client_wrapper = lambda: session
            yield app

    return start


async def post(app, path, body, *, on_chunk=None, headers=None):
    """Drive ASGI directly so a client can act on each response body event."""
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/ws/ep" + path,
        "query_string": b"",
        "headers": Headers({"Content-Type": "application/json", **(headers or {})}).raw,
    }
    incoming = asyncio.Queue()
    incoming.put_nowait({"type": "http.request", "body": body})
    events = []

    async def send(event):
        events.append(event)
        if on_chunk and event.get("body"):
            on_chunk(event["body"])

    await asyncio.wait_for(app(scope, incoming.get, send), timeout=5)
    start, *chunks = events
    return (
        start["status"],
        Headers(raw=start["headers"]),
        b"".join(c["body"] for c in chunks),
    )


async def test_json_forwarding(serve, path):
    if path == "/v1/responses":
        payload = {"model": "m", "input": "hi"}
    else:
        payload = {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 32,
        }
    body = json.dumps(payload).encode()
    request_headers = {
        "Anthropic-Version": "2023-06-01",
        "Anthropic-Beta": "feature",
        "X-Request-Id": "client-id",
    }
    reply = b'{"ok":true}'

    async def backend(request):
        assert request.path == path
        assert await request.read() == body
        assert {k: request.headers[k] for k in request_headers} == request_headers
        return web.Response(
            body=gzip.compress(reply),
            content_type="application/json",
            headers={
                "Content-Encoding": "gzip",
                "Connection": "close",
                "x-request-id": "upstream",
                "X-Vendor": "kept",
            },
        )

    async with serve(path, backend) as app:
        status, headers, received = await post(app, path, body, headers=request_headers)
    assert (status, received) == (200, reply)
    assert headers["content-type"] == "application/json"
    assert headers.getlist("x-request-id") == ["client-id"]
    assert headers["x-vendor"] == "kept"
    assert not {"content-encoding", "content-length", "connection"} & set(headers)


async def test_sse_delivers_first_event_before_upstream_continues(serve, path):
    release = asyncio.Event()
    first, second = b"data: one\n\n", b"data: two\n\n"

    async def backend(request):
        stream = web.StreamResponse(
            headers={"Content-Type": "text/event-stream", "x-request-id": "upstream"}
        )
        await stream.prepare(request)
        await stream.write(first)
        await release.wait()
        await stream.write(second)
        return stream

    def on_chunk(chunk):
        if not release.is_set():
            assert chunk == first
            release.set()

    async with serve(path, backend) as app:
        try:
            status, headers, received = await post(
                app,
                path,
                b'{"model":"m","stream":true}',
                headers={"X-Request-Id": "sse"},
                on_chunk=on_chunk,
            )
        finally:
            release.set()
    assert (status, received) == (200, first + second)
    assert headers["content-type"] == "text/event-stream"
    assert headers.getlist("x-request-id") == ["sse"]
    assert "transfer-encoding" not in headers


async def test_empty_stream_without_content_type(serve, path):
    async def backend(request):
        return web.Response(status=204)

    async with serve(path, backend) as app:
        status, headers, body = await post(app, path, b'{"model":"m","stream":true}')
    assert (status, body) == (204, b"")
    assert "content-type" not in headers


@pytest.mark.parametrize("error", [429, 500])
async def test_json_errors(serve, path, error):
    async def backend(request):
        return web.json_response(
            {"error": "unavailable"},
            status=error,
            headers={"Retry-After": "15"} if error == 429 else {},
        )

    async with serve(path, backend) as app:
        status, headers, body = await post(app, path, b'{"model":"m","stream":true}')
    assert (status, json.loads(body)) == (error, {"error": "unavailable"})
    assert headers["content-type"].split(";")[0] == "application/json"
    if error == 429:
        assert headers["retry-after"] == "15"


async def test_passthrough_accepts_opaque_body(serve, path):
    async def backend(request):
        return web.Response(body=await request.read())

    async with serve(path, backend, passthrough=True) as app:
        status, _, body = await post(app, path, b"opaque body without a model")
    assert (status, body) == (200, b"opaque body without a model")


@pytest.mark.parametrize(
    "route, stream, callbacks",
    [
        ("/v1/chat/completions", False, False),
        ("/v1/chat/completions", True, False),
        ("/v1/messages", True, True),
        ("/v1/responses", False, False),
    ],
)
async def test_response_consumers(serve, monkeypatch, route, stream, callbacks):
    async def backend(request):
        return web.Response(body=b"reply")

    store = AsyncMock()
    post_request = AsyncMock()
    monkeypatch.setattr(
        request_service, "store_in_semantic_cache", store, raising=False
    )
    async with serve(route, backend) as app:
        if callbacks:
            app.state.callbacks = SimpleNamespace(
                pre_request=lambda *args: None, post_request=post_request
            )
        body = json.dumps({"model": "m", "stream": stream}).encode()
        status, _, received = await post(app, route, body)

    assert (status, received) == (200, b"reply")
    if route == "/v1/chat/completions" and not stream:
        store.assert_awaited_once_with(
            endpoint=route, method="POST", body=body, chunk=received
        )
    else:
        store.assert_not_awaited()
    if callbacks:
        assert post_request.await_args.args[1] == received
