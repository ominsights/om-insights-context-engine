import httpx
import pytest

from context_engine.adapters.business_service.document_scope_client import (
    BusinessServiceDocumentScopeClient,
)


class _Response:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {"data": {"status": "valid"}}

    def json(self):
        return self._payload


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
async def test_document_scope_validation_skips_transport_without_business_or_scope():
    client = BusinessServiceDocumentScopeClient(timeout=0.25)
    client.transport = _RecordingTransport()

    no_business = await client.validate_document_scope(
        business_id="",
        document_ids=["doc-1"],
    )
    no_scope = await client.validate_document_scope(
        business_id="biz-1",
        document_ids=["", " "],
    )

    assert no_business["status"] == "no_scope"
    assert no_scope["status"] == "no_scope"
    assert client.transport.calls == []


@pytest.mark.asyncio
async def test_document_scope_validation_normalizes_ids_and_passes_through_owned_data():
    payload = {
        "data": {
            "status": "valid",
            "document_ids": {"requested": ["doc-1", "doc-2"], "owned": ["doc-1"], "rejected": []},
            "project": {"requested": "project-1", "owned": True, "document_ids": ["doc-1"]},
        }
    }
    client = BusinessServiceDocumentScopeClient(timeout=0.25)
    client.transport = _RecordingTransport([_Response(payload=payload)])

    result = await client.validate_document_scope(
        business_id="biz-1",
        document_ids=[" doc-1 ", "doc-1", None, "doc-2"],
        project_id=" project-1 ",
    )

    assert result == payload["data"]
    assert client.transport.calls == [
        {
            "path": "/v1/business/biz-1/document-scope/validate",
            "payload": {"document_ids": ["doc-1", "doc-2"], "project_id": "project-1"},
            "timeout": 0.25,
        }
    ]


@pytest.mark.asyncio
async def test_document_scope_validation_fails_closed_on_non_200_or_malformed_payload():
    client = BusinessServiceDocumentScopeClient(timeout=0.25)
    client.transport = _RecordingTransport([
        _Response(status_code=503),
        _Response(payload={"data": ["not", "a", "dict"]}),
    ])

    non_200 = await client.validate_document_scope(
        business_id="biz-1",
        document_ids=["doc-1"],
        project_id="project-1",
    )
    malformed = await client.validate_document_scope(
        business_id="biz-1",
        document_ids=["doc-2"],
    )

    assert non_200["status"] == "unavailable"
    assert non_200["document_ids"]["rejected"] == [
        {"document_id": "doc-1", "reason": "validation_unavailable"}
    ]
    assert non_200["project"] == {
        "requested": "project-1",
        "owned": False,
        "document_ids": [],
    }
    assert malformed["status"] == "unavailable"
    assert malformed["document_ids"]["rejected"] == [
        {"document_id": "doc-2", "reason": "validation_unavailable"}
    ]


@pytest.mark.asyncio
async def test_document_scope_validation_fails_closed_on_transport_errors():
    client = BusinessServiceDocumentScopeClient(timeout=0.25)
    client.transport = _RecordingTransport([httpx.TimeoutException("slow")])

    result = await client.validate_document_scope(
        business_id="biz-1",
        document_ids=["doc-1"],
    )

    assert result["status"] == "unavailable"
    assert result["document_ids"]["owned"] == []
    assert result["document_ids"]["rejected"][0]["reason"] == "validation_unavailable"
