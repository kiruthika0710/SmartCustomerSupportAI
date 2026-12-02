import asyncio

import pytest

from src.api.request_logging import RequestLoggingMiddleware


def test_request_logging_non_http_scope():
    calls = []

    async def fake_app(scope, receive, send):
        calls.append(scope["type"])
        await send({"type": "custom.message"})

    middleware = RequestLoggingMiddleware(fake_app)

    scope = {"type": "lifespan"}
    messages = []

    async def receive():
        return {}

    async def send(message):
        messages.append(message)

    asyncio.run(middleware(scope, receive, send))

    assert calls == ["lifespan"]
    assert messages == [{"type": "custom.message"}]


def test_request_logging_exception_branch(monkeypatch):
    exception_logs = []

    async def failing_app(scope, receive, send):
        raise RuntimeError("Simulated request failure")

    monkeypatch.setattr(
        "src.api.request_logging.logger.exception",
        lambda *args, **kwargs: exception_logs.append(args),
    )

    middleware = RequestLoggingMiddleware(failing_app)

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/test-error",
        "headers": [],
    }

    async def receive():
        return {}

    async def send(message):
        pass

    with pytest.raises(RuntimeError, match="Simulated request failure"):
        asyncio.run(middleware(scope, receive, send))

    assert len(exception_logs) == 1
    assert "REQUEST FAILED" in exception_logs[0][0]
