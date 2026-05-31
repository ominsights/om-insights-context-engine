import pytest

from context_engine.adapters.business_service import transport as transport_module
from context_engine.adapters.business_service.learning_observation_client import (
    BusinessServiceLearningObservationClient,
)
from context_engine.adapters.business_service.transport import (
    BusinessServiceTransport,
    _INTERNAL_SERVICE_KEY_HEADER,
)
from shared_layer.logging import TRACE_ID_HEADER


class _Response:
    def __init__(self, status_code=200):
        self.status_code = status_code


class _FakeAsyncClient:
    instances = []

    def __init__(self, *, timeout):
        self.timeout = timeout
        self.posts = []
        _FakeAsyncClient.instances.append(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, url, *, json, headers):
        self.posts.append({"url": url, "json": json, "headers": headers})
        return _Response()


class _RecordingTransport:
    def __init__(self, outcomes=None):
        self.outcomes = list(outcomes or [_Response()])
        self.calls = []

    async def post_json(self, path, *, payload, timeout=None):
        self.calls.append({"path": path, "payload": payload, "timeout": timeout})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.mark.asyncio
async def test_business_service_transport_builds_canonical_url_headers_and_timeout(monkeypatch):
    _FakeAsyncClient.instances = []
    monkeypatch.setattr(transport_module.httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(
        transport_module.LogContext,
        "get_dict",
        staticmethod(lambda: {"trace_id": "trace-1"}),
    )
    transport = BusinessServiceTransport(
        base_url="http://bs.local/",
        internal_service_api_key=" secret ",
        default_timeout=1.5,
    )

    response = await transport.post_json(
        "/v1/example",
        payload={"ok": True},
        timeout=0.75,
    )

    assert response.status_code == 200
    assert len(_FakeAsyncClient.instances) == 1
    client = _FakeAsyncClient.instances[0]
    assert client.timeout == 0.75
    assert client.posts == [
        {
            "url": "http://bs.local/v1/example",
            "json": {"ok": True},
            "headers": {
                TRACE_ID_HEADER: "trace-1",
                _INTERNAL_SERVICE_KEY_HEADER: "secret",
            },
        }
    ]


@pytest.mark.asyncio
async def test_learning_observation_client_skips_empty_work_and_fails_open():
    client = BusinessServiceLearningObservationClient(timeout=0.05)
    client.transport = _RecordingTransport([
        _Response(status_code=503),
        RuntimeError("bs down"),
    ])

    await client.record_learning_observations(business_id="", payload={"candidates": [{}]})
    await client.record_learning_observations(business_id="biz-1", payload={})
    await client.record_learning_observations(
        business_id="biz-1",
        payload={"candidates": [{"kind": "candidate"}]},
        timeout=0.2,
    )
    await client.record_learning_observations(
        business_id="biz-1",
        payload={"candidates": [{"kind": "candidate"}]},
    )

    assert client.transport.calls == [
        {
            "path": "/v1/business/biz-1/learning-observations",
            "payload": {"candidates": [{"kind": "candidate"}]},
            "timeout": 0.2,
        },
        {
            "path": "/v1/business/biz-1/learning-observations",
            "payload": {"candidates": [{"kind": "candidate"}]},
            "timeout": 0.1,
        },
    ]
