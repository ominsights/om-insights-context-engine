import pytest

from context_engine.adapters.mcp_server.transport import (
    multi_server as multi_server_module,
)
from context_engine.adapters.mcp_server.transport import session as session_module
from context_engine.adapters.mcp_server.transport.multi_server import (
    MultiServerTransport,
)
from context_engine.adapters.mcp_server.transport.session import (
    ManagedMCPSession,
    normalize_transport,
)


class _StreamContext:
    def __init__(self, calls, *, fail_enter=False):
        self.calls = calls
        self.fail_enter = fail_enter
        self.exited = False

    async def __aenter__(self):
        if self.fail_enter:
            raise RuntimeError("stream failed")
        return "read", "write", lambda: "session-id"

    async def __aexit__(self, exc_type, exc, tb):
        self.exited = True


class _FakeClientSession:
    instances = []

    def __init__(self, read_stream, write_stream):
        self.read_stream = read_stream
        self.write_stream = write_stream
        self.initialized = False
        self.exited = False
        self.__class__.instances.append(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.exited = True

    async def initialize(self):
        self.initialized = True


class _FailingClientSession(_FakeClientSession):
    async def initialize(self):
        raise RuntimeError("initialize failed")


def test_managed_mcp_session_normalizes_url_headers_and_config_values():
    session = ManagedMCPSession(
        "primary",
        {
            "transport": "streamable-http",
            "url": " http://mcp.local ",
            "headers": {"X-API-Key": "secret", "Skip": None},
            "timeout": "7.5",
            "terminate_on_close": "yes",
        },
    )

    assert session.transport == "streamable_http"
    assert session.url == "http://mcp.local/mcp"
    assert session._headers() == {"X-API-Key": "secret"}
    assert session._float_config("timeout_seconds", "timeout", default=30.0) == 7.5
    assert session._bool_config("terminate_on_close", default=False) is True


def test_managed_mcp_session_rejects_bad_config_values():
    missing_url = ManagedMCPSession("primary", {})
    bad_headers = ManagedMCPSession(
        "primary", {"url": "http://mcp", "headers": ["bad"]}
    )
    bad_timeout = ManagedMCPSession("primary", {"url": "http://mcp", "timeout": "slow"})

    with pytest.raises(ValueError, match="missing required URL"):
        _ = missing_url.url
    with pytest.raises(ValueError, match="headers must be a mapping"):
        bad_headers._headers()
    with pytest.raises(ValueError, match="must be numeric"):
        bad_timeout._float_config("timeout", default=30.0)
    with pytest.raises(ValueError, match="Unsupported MCP transport"):
        normalize_transport("stdio")


@pytest.mark.asyncio
async def test_managed_mcp_session_connects_once_and_closes_stack(monkeypatch):
    stream_calls = []

    def _fake_streamablehttp_client(*args, **kwargs):
        stream_calls.append((args, kwargs))
        return _StreamContext(stream_calls)

    _FakeClientSession.instances = []
    monkeypatch.setattr(
        session_module, "streamablehttp_client", _fake_streamablehttp_client
    )
    monkeypatch.setattr(session_module, "ClientSession", _FakeClientSession)
    managed = ManagedMCPSession(
        "primary",
        {
            "url": "http://mcp.local",
            "headers": {"X-API-Key": "secret"},
            "timeout_seconds": 2,
            "read_timeout_seconds": 9,
            "terminate_on_close": False,
        },
    )

    first = await managed.connect()
    second = await managed.connect()
    await managed.close()

    assert first is second
    assert first.initialized is True
    assert first.exited is True
    assert len(stream_calls) == 1
    args, kwargs = stream_calls[0]
    assert args == ("http://mcp.local/mcp",)
    assert kwargs["headers"] == {"X-API-Key": "secret"}
    assert kwargs["timeout"] == 2.0
    assert kwargs["sse_read_timeout"] == 9.0
    assert kwargs["terminate_on_close"] is False
    assert managed.session is None


@pytest.mark.asyncio
async def test_managed_mcp_session_cleans_up_after_connect_failure(monkeypatch):
    stream_contexts = []

    def _fake_streamablehttp_client(*_args, **_kwargs):
        context = _StreamContext(stream_contexts)
        stream_contexts.append(context)
        return context

    _FailingClientSession.instances = []
    monkeypatch.setattr(
        session_module, "streamablehttp_client", _fake_streamablehttp_client
    )
    monkeypatch.setattr(session_module, "ClientSession", _FailingClientSession)
    managed = ManagedMCPSession("primary", {"url": "http://mcp.local"})

    with pytest.raises(RuntimeError, match="initialize failed"):
        await managed.connect()

    assert managed.session is None
    assert managed._stack is None
    assert stream_contexts[0].exited is True
    assert _FailingClientSession.instances[0].exited is True


class _ManagedSessionFake:
    def __init__(self, name, config):
        self.server_name = name
        self.config = config
        self.close_calls = 0
        self.connect_calls = 0
        self.session = object()

    async def connect(self):
        self.connect_calls += 1
        if self.config.get("fail_connect"):
            raise RuntimeError("connect failed")
        return self.session

    async def close(self):
        self.close_calls += 1
        if self.config.get("fail_close"):
            raise RuntimeError("close failed")


@pytest.mark.asyncio
async def test_multi_server_transport_connects_idempotently_and_reconnects_after_request_error(
    monkeypatch,
):
    monkeypatch.setattr(multi_server_module, "ManagedMCPSession", _ManagedSessionFake)
    transport = MultiServerTransport({"primary": {"url": "http://mcp"}})

    await transport.connect()
    await transport.connect()
    assert list(transport.sessions) == ["primary"]
    managed = transport._managed_sessions["primary"]
    assert managed.connect_calls == 1

    await transport.__aexit__(RuntimeError, RuntimeError("boom"), None)

    assert managed.close_calls == 2
    with pytest.raises(RuntimeError, match="not connected"):
        _ = transport.sessions


@pytest.mark.asyncio
async def test_multi_server_transport_cleans_up_after_partial_connect_failure(
    monkeypatch,
):
    monkeypatch.setattr(multi_server_module, "ManagedMCPSession", _ManagedSessionFake)
    transport = MultiServerTransport(
        {
            "first": {"url": "http://mcp"},
            "second": {"url": "http://mcp", "fail_connect": True},
        }
    )

    with pytest.raises(RuntimeError, match="connect failed"):
        await transport.connect()

    assert transport._sessions == {}
    assert transport._connected is False
    assert transport._managed_sessions["first"].close_calls == 2
    assert transport._managed_sessions["second"].close_calls == 2


@pytest.mark.asyncio
async def test_multi_server_transport_close_is_best_effort(monkeypatch):
    monkeypatch.setattr(multi_server_module, "ManagedMCPSession", _ManagedSessionFake)
    transport = MultiServerTransport(
        {"primary": {"url": "http://mcp", "fail_close": True}}
    )

    await transport.disconnect()

    assert transport._sessions == {}
    assert transport._connected is False
