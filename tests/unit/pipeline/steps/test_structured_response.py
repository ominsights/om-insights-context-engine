"""Structured extraction response tests."""

# Keep importorskip before LangChain imports so optional deps skip cleanly.
# ruff: noqa: E402

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("langchain_classic")

from langchain_core.messages import ToolMessage

from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.models.phase_results import PreLLMResult
from context_engine.models.request import Request
from context_engine.pipeline.protocols import StepContract
from context_engine.pipeline.recipes.structured_extraction import (
    StructuredExtractionRecipe,
)
from context_engine.pipeline.steps.structured_response import (
    build_structured_response,
    StructuredToolResultExtractor,
)


def _tool_result_from(pre_llm_result):
    return SimpleNamespace(
        selection_message=None,
        tool_result_messages=[
            message
            for message in pre_llm_result.final_messages
            if isinstance(message, ToolMessage)
        ],
        tool_calls=[],
        tool_metadata_by_name={},
        execution_warnings=[],
        debug_logs=list(pre_llm_result.debug_logs or []),
    )


class _Tracker:
    def __init__(self):
        self.context = SimpleNamespace(trace_id="trace-structured")
        self.warnings = []
        self.completed = None

    def complete(self, **kwargs):
        self.completed = kwargs


class _PreLLMRunner:
    name = "test_structured_pre_llm"

    def __init__(self, pre_llm_result):
        self.pre_llm_result = pre_llm_result
        self.contract = StepContract(
            name=self.name,
            requires=frozenset({"request", "tracker"}),
            provides=frozenset(
                {
                    "pre_llm_result",
                    "mcp_context",
                    "tool_result",
                    "final_messages",
                    "debug_logs",
                }
            ),
        )

    async def run(self, context):
        context.pre_llm_result = self.pre_llm_result
        context.mcp_context = self.pre_llm_result.mcp_context
        context.tool_result = _tool_result_from(self.pre_llm_result)
        context.final_messages = self.pre_llm_result.final_messages
        context.debug_logs = self.pre_llm_result.debug_logs
        return context


def test_structured_response_uses_tool_structured_data_without_rewrite():
    payload = {
        "success": True,
        "data": {
            "structured_data": {
                "status": "completed",
                "degradation_level": "none",
                "candidates": [
                    {"description": "File reply", "source_document_ids": ["doc-1"]}
                ],
            },
            "model": "test-model",
            "tokens_used": 123,
        },
        "tokens_used": 123,
    }
    message = ToolMessage(
        content=json.dumps(payload),
        tool_call_id="call-1",
        name="legal_order_obligation_extraction",
    )

    structured, model_name, tokens = StructuredToolResultExtractor.from_tool_message(
        message
    )

    assert structured["candidates"][0]["description"] == "File reply"
    assert model_name == "test-model"
    assert tokens == 123


def test_structured_response_fails_closed_on_invalid_tool_json():
    message = ToolMessage(
        content='Here is the JSON: {"candidates": []}',
        tool_call_id="call-1",
        name="legal_order_obligation_extraction",
    )

    structured, _model_name, _tokens = StructuredToolResultExtractor.from_tool_message(
        message
    )

    assert structured["status"] == "failed"
    assert structured["degradation_level"] == "full"
    assert structured["candidates"] == []


def test_structured_response_preserves_bounded_raw_failed_output_for_repair():
    malformed = '{"status":"completed","matter_ai_summary":{"case_summary":"Alpha v Beta"}}'
    payload = {
        "success": False,
        "error": "Template output validation failed at matter_ai_summary",
        "error_code": "OUTPUT_SCHEMA_VALIDATION_FAILED",
        "error_details": {
            "field": "matter_ai_summary",
            "validator": "additionalProperties",
            "raw_output": malformed,
            "raw_output_truncated": False,
        },
    }
    message = ToolMessage(
        content=json.dumps(payload),
        tool_call_id="call-1",
        name="legal_case_intelligence_brief",
    )

    structured, _model_name, _tokens = StructuredToolResultExtractor.from_tool_message(
        message
    )

    assert structured["status"] == "failed"
    assert structured["raw_failed_response"] == malformed
    assert structured["tool_error_details"]["field"] == "matter_ai_summary"
    assert "raw_output" not in structured["tool_error_details"]


def test_structured_response_unwraps_tool_result_envelope():
    payload = {
        "tool_name": "legal_order_obligation_extraction",
        "status": "success",
        "summary": "Extracted candidates",
        "data": {
            "success": True,
            "data": {
                "structured_data": {
                    "status": "completed",
                    "degradation_level": "none",
                    "candidates": [
                        {"description": "Pay costs", "source_document_ids": ["doc-1"]}
                    ],
                },
                "model": "gpt-4.1",
                "tokens_used": 321,
            },
            "tokens_used": 321,
        },
    }
    message = ToolMessage(
        content=json.dumps(payload),
        tool_call_id="call-1",
        name="legal_order_obligation_extraction",
    )

    structured, model_name, tokens = StructuredToolResultExtractor.from_tool_message(
        message
    )

    assert structured["status"] == "completed"
    assert structured["candidates"][0]["description"] == "Pay costs"
    assert model_name == "gpt-4.1"
    assert tokens == 321


def test_structured_response_returns_requested_intermediate_artifacts():
    research_payload = {
        "success": True,
        "data": {
            "structured_data": {
                "status": "completed",
                "research_results": {
                    "key_precedents": [{"title": "A v B", "document_id": "ik-1"}]
                },
            },
            "model": "gpt-4.1-mini",
            "tokens_used": 50,
        },
    }
    summary_payload = {
        "success": True,
        "data": {
            "structured_data": {
                "status": "completed",
                "matter_ai_summary": {
                    "summary_sections": {"case_overview": "Brief summary"}
                },
            },
            "model": "gpt-4.1-mini",
            "tokens_used": 75,
        },
    }
    messages = [
        ToolMessage(
            content=json.dumps(research_payload),
            tool_call_id="call-research",
            name="precedent_research",
        ),
        ToolMessage(
            content=json.dumps(summary_payload),
            tool_call_id="call-summary",
            name="fixture_researched_matter_brief",
        ),
    ]
    strategy = ContextStrategyTrace()
    strategy.actual.tool_artifacts = [
        {
            "artifact_type": "research_results",
            "producer_tool": "precedent_research",
            "schema_version": "research_results.v1",
        }
    ]
    request = Request(
        request_id="extract-1",
        business_id="business-1",
        query="Generate summary",
        response_mode="raw_json",
        active_tools=["fixture_researched_matter_brief"],
        metadata={
            "execution_policy": {
                "return_artifacts": ["research_results"],
            }
        },
    )
    pre_llm_result = PreLLMResult(
        final_messages=messages,
        mcp_context=SimpleNamespace(context_strategy=strategy),
        langchain_memory=None,
        debug_logs=[],
    )

    public = build_structured_response(
        request=request,
        tracker=_Tracker(),
        pre_llm_result=pre_llm_result,
        tool_messages=messages,
    )

    assert public.structured_data["matter_ai_summary"]["summary_sections"]["case_overview"] == "Brief summary"
    assert public.structured_data["artifact_outputs"]["research_results"]["key_precedents"][0]["document_id"] == "ik-1"
    response_payload = json.loads(public.response)
    assert response_payload["artifact_outputs"]["research_results"]["key_precedents"][0]["document_id"] == "ik-1"


def test_structured_response_returns_requested_native_tool_artifacts():
    document_search_payload = {
        "success": True,
        "data": {
            "query": "deadline risk",
            "results": [
                {
                    "document_id": "doc-1",
                    "chunk_id": "chunk-1",
                    "excerpt": "The affidavit must be filed before the next date.",
                }
            ],
        },
    }
    enrichment_payload = {
        "success": True,
        "data": {
            "structured_data": {
                "status": "completed",
                "matter_ai_summary_patch": {
                    "base_summary_id": "summary-1",
                    "patch_operations": [],
                    "preserved_sections": [],
                    "change_log": [],
                    "source_signal_hints": {
                        "possible_obligations": [],
                        "readiness_flags": [],
                        "new_issue_candidates": [],
                    },
                    "warnings": [],
                },
            },
            "model": "gpt-4.1-mini",
            "tokens_used": 25,
        },
    }
    messages = [
        ToolMessage(
            content=json.dumps(document_search_payload),
            tool_call_id="call-document-search",
            name="document_search",
        ),
        ToolMessage(
            content=json.dumps(enrichment_payload),
            tool_call_id="call-enrichment",
            name="fixture_matter_brief_refresh",
        ),
    ]
    strategy = ContextStrategyTrace()
    strategy.actual.tool_artifacts = [
        {
            "artifact_type": "evidence_chunks",
            "producer_tool": "document_search",
            "schema_version": "evidence_chunks.v1",
        }
    ]
    request = Request(
        request_id="extract-2",
        business_id="business-1",
        query="Enrich summary",
        response_mode="raw_json",
        active_tools=["fixture_matter_brief_refresh"],
        metadata={
            "execution_policy": {
                "return_artifacts": ["evidence_chunks"],
            }
        },
    )
    pre_llm_result = PreLLMResult(
        final_messages=messages,
        mcp_context=SimpleNamespace(context_strategy=strategy),
        langchain_memory=None,
        debug_logs=[],
    )

    public = build_structured_response(
        request=request,
        tracker=_Tracker(),
        pre_llm_result=pre_llm_result,
        tool_messages=messages,
    )

    evidence = public.structured_data["artifact_outputs"]["evidence_chunks"]
    assert evidence["results"][0]["document_id"] == "doc-1"
    response_payload = json.loads(public.response)
    assert response_payload["artifact_outputs"]["evidence_chunks"]["results"][0]["chunk_id"] == "chunk-1"


@pytest.mark.asyncio
async def test_structured_extraction_recipe_returns_raw_json_response_from_tool_result():
    payload = {
        "success": True,
        "data": {
            "structured_data": {
                "status": "completed",
                "degradation_level": "none",
                "candidates": [
                    {"description": "Pay costs", "source_document_ids": ["doc-1"]}
                ],
            },
            "model": "gpt-4.1",
            "tokens_used": 321,
        },
        "tokens_used": 321,
    }
    message = ToolMessage(
        content=json.dumps(payload),
        tool_call_id="call-1",
        name="legal_order_obligation_extraction",
    )
    strategy = ContextStrategyTrace(is_document_scoped=True)
    pre_llm_result = PreLLMResult(
        final_messages=[message],
        mcp_context=SimpleNamespace(context_strategy=strategy),
        langchain_memory=None,
        debug_logs=["debug"],
    )
    recipe = StructuredExtractionRecipe(pre_llm_runner=_PreLLMRunner(pre_llm_result))
    request = Request(
        request_id="extract-1",
        business_id="business-1",
        query="Extract JSON only",
        response_mode="raw_json",
        active_tools=["legal_order_obligation_extraction"],
        metadata={"operation": "structured_extraction"},
    )
    tracker = _Tracker()

    bundle = await recipe.run(request=request, tracker=tracker)

    assert bundle.public.response_mode == "raw_json"
    assert bundle.public.context_strategy["recipe_name"] == "structured_extraction"
    assert bundle.public.structured_data["candidates"][0]["description"] == "Pay costs"
    assert bundle.public.token_usage.total == 321
    assert bundle.public.context_strategy["actual"]["llm_model_label"] == "gpt-4.1"
    assert tracker.completed["metadata"]["response_mode"] == "raw_json"
    assert tracker.completed["metadata"]["structured_extraction"] is True
    assert tracker.completed["metadata"]["recipe_name"] == "structured_extraction"
