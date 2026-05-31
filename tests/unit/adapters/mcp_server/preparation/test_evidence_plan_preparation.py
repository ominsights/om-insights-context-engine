import time
from types import SimpleNamespace

import pytest

from context_engine.models.context_strategy import ContextStrategyTrace
from tests.unit.adapters.mcp_server._support import (
    _client_for_preparation_tests,
    _FailingEvidencePlanner,
)


@pytest.mark.asyncio
async def test_evidence_planner_failure_records_explicit_invalid_plan():
    client = _client_for_preparation_tests()
    client.evidence_planner = _FailingEvidencePlanner()
    mcp_context = SimpleNamespace(context_strategy=ContextStrategyTrace())

    warnings = await client._plan_evidence(
        query="summarize selected docs",
        tool_calls=[{"name": "document_analyzer", "args": {}, "id": "call-1"}],
        tools=[],
        mcp_context=mcp_context,
        deadline=time.monotonic() + 10,
    )

    assert mcp_context.evidence_plan.status == "planner_invalid"
    assert (
        mcp_context.context_strategy.actual.evidence_planning_status
        == "planner_invalid"
    )
    assert warnings[0]["code"] == "EVIDENCE_PLANNER_INVALID"


@pytest.mark.asyncio
async def test_missing_evidence_planner_records_unavailable_plan_instead_of_guessing():
    client = _client_for_preparation_tests()
    client.evidence_planner = None
    mcp_context = SimpleNamespace(context_strategy=ContextStrategyTrace())

    warnings = await client._plan_evidence(
        query="summarize selected docs",
        tool_calls=[{"name": "document_analyzer", "args": {}, "id": "call-1"}],
        tools=[],
        mcp_context=mcp_context,
        deadline=time.monotonic() + 10,
    )

    assert mcp_context.evidence_plan.status == "planner_invalid"
    assert mcp_context.evidence_plan.planning_mode == "planner_unavailable"
    assert (
        mcp_context.context_strategy.actual.evidence_planning_status
        == "planner_invalid"
    )
    assert warnings[0]["code"] == "EVIDENCE_PLANNER_UNAVAILABLE"
