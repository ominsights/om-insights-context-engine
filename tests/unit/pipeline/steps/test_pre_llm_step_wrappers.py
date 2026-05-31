from types import SimpleNamespace

import pytest

from context_engine.models.context_strategy import ActiveFocus, ContextPlan
from context_engine.models.request import Request
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.steps.pre_llm.mcp_context_assembly import MCPContextAssemblyStep
from context_engine.pipeline.steps.pre_llm.prompt_build import PromptBuildStep
from context_engine.pipeline.steps.pre_llm.result_build import ToolResultPreLLMResultStep
from context_engine.pipeline.steps.pre_llm.tool_execution import ToolExecutionStep


class _Assembler:
    def __init__(self):
        self.calls = []

    def assemble(self, request, memory, business_resources, tracker):
        self.calls.append((request, memory, business_resources, tracker))
        return SimpleNamespace(memory={}, context_strategy=None, kb_context=None)


class _PromptBuilder:
    def __init__(self):
        self.calls = []

    async def synthesize(self, mcp_context, **kwargs):
        self.calls.append({"mcp_context": mcp_context, **kwargs})
        return [{"role": "system", "content": "ready"}]


class _Tracker:
    def __init__(self):
        self.stages = []
        self.warnings = []

    def start_stage(self, stage):
        self.stages.append(("start", stage))

    def end_stage(self, stage, metadata=None):
        self.stages.append(("end", stage, metadata or {}))

    def add_warning(self, code, message, stage, severity):
        self.warnings.append((code, message, stage, severity))


def _request(**overrides):
    data = {
        "request_id": "req-1",
        "business_id": "biz-1",
        "user_id": "user-1",
        "session_id": "sess-1",
        "query": "Summarize the document",
        "filters": {},
        "metadata": {},
    }
    data.update(overrides)
    return Request(**data)


@pytest.mark.asyncio
async def test_mcp_context_assembly_builds_legacy_resources_and_records_scope_facts():
    assembler = _Assembler()
    step = MCPContextAssemblyStep(assembler)
    context = PipelineContext(
        request=_request(
            filters={"document_ids": ["doc-1", "doc-2"]},
            metadata={"scope_mode": "document", "idempotency_key": "idem-1"},
        ),
        tracker=_Tracker(),
        recipe_name="default_query",
        context_needs=ContextPlan(candidate_kb_needed=True, reasons=["needs evidence"]),
        langchain_memory=SimpleNamespace(chat_memory=SimpleNamespace(messages=[])),
        kb_entries=[{"entry_id": "kb-1"}],
        cross_session_context={"summary": "prior"},
        context_load_times={"kb": 0.01},
        context_load_errors=["kb slow"],
        active_focus=ActiveFocus(
            focus_type="multi_document",
            document_ids=["doc-1", "doc-2"],
            source="scope_ledger",
            confidence=0.8,
        ),
        scope_validation={
            "status": "valid",
            "rejected_document_count": 0,
            "project_owned": None,
        },
        record_context_memory={
            "record_context_hash": "hash-1",
            "record_context_version": "v1",
            "source": "session_memory",
            "status": "loaded",
            "record_context_age_seconds": 9,
        },
    )

    updated = await step.execute(context)

    resources = assembler.calls[0][2]
    assert resources.kb_entries == [{"entry_id": "kb-1"}]
    assert resources.cross_session_memory == {"summary": "prior"}
    assert updated.mcp_context.memory["active_focus"]["document_ids"] == ["doc-1", "doc-2"]
    assert updated.mcp_context.context_strategy.recipe_name == "default_query"
    assert updated.mcp_context.context_strategy.actual.scope_mode == "document"
    assert updated.mcp_context.context_strategy.actual.scope_source == "document_selection"
    assert updated.mcp_context.context_strategy.actual.document_count == 2
    assert updated.mcp_context.context_strategy.actual.kb_entries_loaded == 0
    assert updated.mcp_context.context_strategy.actual.idempotency_key_present is True
    assert updated.mcp_context.context_strategy.actual.scope_validation_status == "valid"
    assert updated.mcp_context.context_strategy.actual.record_context_memory_status == "loaded"


def test_tool_result_empty_helper_returns_boolean_for_non_dict_json_payloads():
    assert ToolExecutionStep._tool_result_is_empty({"content": "[]"}) is True
    assert ToolExecutionStep._tool_result_is_empty({"content": "[{\"chunk\":\"evidence\"}]"}) is False
    assert ToolExecutionStep._tool_result_is_empty({"content": "\"short\""}) is False


@pytest.mark.asyncio
async def test_prompt_build_step_passes_tool_context_and_debug_trace_without_raw_runtime_leak():
    prompt_builder = _PromptBuilder()
    tracker = _Tracker()
    tool_result = SimpleNamespace(
        selection_message="selected",
        tool_result_messages=["tool-result"],
        tool_metadata_by_name={"document_search": {"side_effect": False}},
        debug_logs=["tool debug"],
    )
    context = PipelineContext(
        request=_request(debug=True),
        tracker=tracker,
        context_needs=ContextPlan(
            reasons=["document selected"],
            refinement_applied=True,
            original_query="old",
            effective_query="new",
            refinement_intent="factual",
            refinement_confidence=0.75,
        ),
        original_query="old",
        mcp_context=SimpleNamespace(_optimization_warnings=[
            {
                "code": "CONTEXT_TRUNCATED",
                "message": "Some context was trimmed",
                "stage": "context_optimization",
                "severity": "info",
            }
        ]),
        tool_result=tool_result,
        langchain_memory=SimpleNamespace(
            chat_memory=SimpleNamespace(messages=["history"]),
            moving_summary_buffer="summary",
        ),
        active_focus=ActiveFocus(
            focus_type="document",
            document_id="doc-1",
            document_filename="contract.pdf",
            source="document_selection",
            confidence=0.9,
        ),
    )

    updated = await PromptBuildStep(prompt_builder).execute(context)

    assert prompt_builder.calls[0]["chat_history"] == ["history"]
    assert prompt_builder.calls[0]["selection_message"] == "selected"
    assert prompt_builder.calls[0]["tool_metadata_by_name"] == {
        "document_search": {"side_effect": False}
    }
    assert tracker.warnings == [
        ("CONTEXT_TRUNCATED", "Some context was trimmed", "context_optimization", "info")
    ]
    assert updated.final_messages == [{"role": "system", "content": "ready"}]
    assert updated.pre_llm_result.final_messages == updated.final_messages
    assert "Context needs: document selected" in updated.debug_logs
    assert any(log.startswith("Context plan refined:") for log in updated.debug_logs)
    assert any(log.startswith("Active focus:") for log in updated.debug_logs)


@pytest.mark.asyncio
async def test_tool_result_pre_llm_result_step_only_runs_for_tool_only_contexts():
    step = ToolResultPreLLMResultStep()
    blocked = PipelineContext(
        request=_request(),
        tracker=_Tracker(),
        pre_llm_result=object(),
        tool_result=SimpleNamespace(debug_logs=["debug"]),
        mcp_context=SimpleNamespace(),
    )
    runnable = PipelineContext(
        request=_request(),
        tracker=_Tracker(),
        tool_result=SimpleNamespace(debug_logs=["debug"]),
        mcp_context=SimpleNamespace(),
        langchain_memory=SimpleNamespace(),
        session_context=SimpleNamespace(session_id="sess-1"),
    )

    assert step.should_run(blocked) is False
    assert step.should_run(runnable) is True

    updated = await step.execute(runnable)

    assert updated.final_messages == []
    assert updated.debug_logs == ["debug"]
    assert updated.pre_llm_result.mcp_context is runnable.mcp_context
