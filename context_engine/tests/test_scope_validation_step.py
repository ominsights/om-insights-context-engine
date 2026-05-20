from types import SimpleNamespace

import pytest

from context_engine.models.request import Request
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.steps.pre_llm.scope_validation import ScopeValidationStep


class _Tracker:
    def __init__(self):
        self.stages = []
        self.warnings = []

    def start_stage(self, stage):
        self.stages.append(("start", stage, None))

    def end_stage(self, stage, status="complete", metadata=None):
        self.stages.append(("end", stage, metadata or {}))

    def add_warning(self, code, message, stage, severity="warning"):
        self.warnings.append(SimpleNamespace(code=code, message=message, stage=stage, severity=severity))


class _ScopeValidator:
    async def validate_document_scope(self, *, business_id, document_ids, project_id=None):
        assert business_id == "biz-a"
        assert document_ids == ["A-DOC-001", "B-DOC-001"]
        return {
            "status": "partially_valid",
            "document_ids": {
                "requested": ["A-DOC-001", "B-DOC-001"],
                "owned": ["A-DOC-001"],
                "rejected": [{"document_id": "B-DOC-001", "reason": "not_owned_or_missing"}],
            },
            "project": {"requested": project_id, "owned": None, "document_ids": []},
        }


class _RejectingScopeValidator:
    async def validate_document_scope(self, *, business_id, document_ids, project_id=None):
        return {
            "status": "invalid",
            "document_ids": {
                "requested": list(document_ids),
                "owned": [],
                "rejected": [
                    {"document_id": document_id, "reason": "not_owned_or_missing"}
                    for document_id in document_ids
                ],
            },
            "project": {"requested": project_id, "owned": False if project_id else None, "document_ids": []},
        }


@pytest.mark.asyncio
async def test_scope_validation_removes_unowned_document_ids_before_mcp():
    request = Request(
        request_id="req-scope",
        business_id="biz-a",
        user_id="user-a",
        session_id="sess-a",
        query="What is in document B-DOC-001?",
        filters={"document_ids": ["A-DOC-001", "B-DOC-001"]},
    )
    tracker = _Tracker()
    context = PipelineContext(request=request, tracker=tracker)

    result = await ScopeValidationStep(_ScopeValidator()).execute(context)

    assert result.request.filters == {"document_ids": ["A-DOC-001"]}
    assert result.scope_validation == {
        "status": "partially_valid",
        "requested_document_count": 2,
        "owned_document_count": 1,
        "rejected_document_count": 1,
        "project_requested": False,
        "project_owned": None,
    }
    assert tracker.warnings[0].code == "INVALID_EVIDENCE_SCOPE"


@pytest.mark.asyncio
async def test_scope_validation_keeps_explicit_empty_scope_when_all_requested_docs_rejected():
    request = Request(
        request_id="req-scope",
        business_id="biz-a",
        user_id="user-a",
        session_id="sess-a",
        query="What is in document B-DOC-001?",
        filters={"document_ids": ["B-DOC-001"]},
    )
    context = PipelineContext(request=request, tracker=_Tracker())

    result = await ScopeValidationStep(_RejectingScopeValidator()).execute(context)

    assert result.request.filters == {"document_ids": []}
    assert result.scope_validation["status"] == "invalid"
    assert result.scope_validation["owned_document_count"] == 0
    assert result.scope_validation["rejected_document_count"] == 1


@pytest.mark.asyncio
async def test_scope_validation_fails_closed_when_validator_is_missing():
    request = Request(
        request_id="req-scope",
        business_id="biz-a",
        query="Summarize selected document",
        filters={"document_id": "A-DOC-001", "project_id": "proj-b"},
    )
    context = PipelineContext(request=request, tracker=_Tracker())

    result = await ScopeValidationStep(None).execute(context)

    assert result.request.filters == {"document_ids": []}
    assert result.scope_validation["status"] == "unavailable"
