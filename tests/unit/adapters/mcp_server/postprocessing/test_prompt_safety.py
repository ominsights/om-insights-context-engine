import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from context_engine.adapters.mcp_server.materialization.artifact_board import (
    ToolArtifact,
)
from context_engine.adapters.mcp_server.postprocessing.tool_result_prompt_safety import (
    prompt_safe_tool_result_text,
)
from context_engine.adapters.mcp_server.execution.invoker import ToolInvoker
from context_engine.fusion.prompt.prompt_builder import PromptBuilder


class _MessageBuilder:
    def build_system_prefix(self, _mcp_context):
        return [SystemMessage(content="system")]

    def assemble_final(
        self,
        *,
        system_prefix,
        chat_history,
        current_user_turn,
        tool_selection_message,
        tool_result_messages,
        summary_memory,
        variable_context_blocks=None,
    ):
        return [
            *system_prefix,
            *chat_history,
            current_user_turn,
            *(tool_result_messages or []),
        ]


def _raw_tool_message():
    return ToolMessage(
        name="document_search",
        tool_call_id="call-1",
        content=json.dumps(
            {
                "tool_name": "document_search",
                "status": "success",
                "summary": "Found 1 relevant document chunk.",
                "retrieval_mode": "vector",
                "chunk_count": 1,
                "data": {
                    "success": True,
                    "data": {
                        "results": [
                            {
                                "content": "Payment is due in 60 days.",
                                "filename": "Lease Packet.docx",
                                "page_number": 2,
                                "document_id": "doc-1",
                                "chunk_id": "chunk-7",
                                "chunk_index": 7,
                                "score": 0.91,
                                "source": "vector",
                                "metadata": {
                                    "source_id": "src-1",
                                    "document_id": "doc-1",
                                },
                            }
                        ]
                    },
                },
            }
        ),
    )


@pytest.mark.asyncio
async def test_prompt_builder_strips_retrieval_internals_from_llm_tool_messages():
    raw_message = _raw_tool_message()
    builder = PromptBuilder(message_builder=_MessageBuilder(), context_manager=None)
    context = SimpleNamespace(
        request=SimpleNamespace(query="What are the payment terms?"),
        memory={},
        resources=[],
        kb_context=None,
        context_strategy=None,
    )

    messages = await builder.synthesize(
        context,
        chat_history=[HumanMessage(content="Earlier turn")],
        selection_message=None,
        tool_result_messages=[raw_message],
        summary_memory="",
        tool_metadata_by_name={"document_search": {"category": "search"}},
    )

    prompt_tool_message = next(
        message for message in messages if isinstance(message, ToolMessage)
    )
    prompt_content = prompt_tool_message.content

    assert "Payment is due in 60 days." in prompt_content
    assert "Lease Packet.docx" in prompt_content
    assert '"page": "2"' in prompt_content
    assert "chunk_id" not in prompt_content
    assert "chunk_index" not in prompt_content
    assert "raw_chunks" not in prompt_content
    assert "retrieval_mode" not in prompt_content
    assert "score" not in prompt_content
    assert "metadata" not in prompt_content
    assert "doc-1" not in prompt_content
    assert "chunk-7" in raw_message.content


def test_evidence_artifact_admission_sanitizes_downstream_template_prompt_payload():
    artifact = ToolArtifact(
        artifact_type="evidence_chunks",
        producer_tool="document_search",
        schema_version="evidence_chunks.v1",
        rank_by="score",
        payload=[
            {
                "content": "Termination requires 30 days notice.",
                "filename": "Agreement.pdf",
                "page_number": 5,
                "document_id": "doc-2",
                "chunk_id": "chunk-9",
                "chunk_index": 9,
                "score": 0.88,
                "metadata": {"source_id": "src-2"},
            }
        ],
    )

    admitted, admission = artifact.admit_for(
        consumer_tool="analysis_tool",
        artifact_type="evidence_chunks",
        contract={},
    )

    assert admitted.payload == [
        {
            "source": "Agreement.pdf",
            "excerpt": "Termination requires 30 days notice.",
            "page": "5",
        }
    ]
    assert admission.admitted_tokens < admission.original_tokens


def test_prompt_safety_parses_python_repr_and_strips_internal_chunk_values():
    payload = {
        "success": True,
        "data": {
            "results": [
                {
                    "content": "The service period renews annually.",
                    "filename": "Services.pdf",
                    "page_number": 4,
                    "document_id": "doc-1",
                    "chunk_id": "chunk-7",
                    "chunk_index": 7,
                    "metadata": {"source_id": "src-1", "document_id": "doc-1"},
                }
            ]
        },
    }
    message = ToolMessage(
        name="document_search", tool_call_id="call-1", content=str(payload)
    )

    prompt_content = prompt_safe_tool_result_text(message)

    assert "The service period renews annually." in prompt_content
    assert "Services.pdf" in prompt_content
    assert '"page": "4"' in prompt_content
    assert "chunk_id" not in prompt_content
    assert "chunk-7" not in prompt_content
    assert "source_id" not in prompt_content
    assert "src-1" not in prompt_content
    assert "document_id" not in prompt_content
    assert "doc-1" not in prompt_content


@pytest.mark.asyncio
async def test_tool_invoker_json_serializes_structured_tool_results():
    class _StructuredTool:
        name = "structured_result_tool"

        async def ainvoke(self, _arguments, **_kwargs):
            return {
                "success": True,
                "data": {"answer": "structured"},
                "raw_chunks": [{"chunk_id": "chunk-1"}],
            }

    invoker = ToolInvoker()

    messages = await invoker.execute(
        [{"name": "structured_result_tool", "args": {}, "id": "call-1"}],
        [_StructuredTool()],
    )

    assert json.loads(messages[0].content)["success"] is True
