import pytest
from langchain_core.tools import StructuredTool

from context_engine.adapters.mcp_server.discovery.loader import MCPToolLoader


@pytest.mark.asyncio
async def test_project_id_survives_structured_tool_ainvoke_for_document_search_contract():
	loader=object.__new__(MCPToolLoader)
	args_model=loader._build_args_model("document_search", {
		"type": "object",
		"properties": {
			"query": {"type": "string"},
			"document_id": {"type": "string"},
			"project_id": {"type": "string"},
		},
		"required": ["query"],
	})
	seen={}

	async def execute_via_gateway(**kwargs):
		seen.update(kwargs)
		return "ok"

	def execute_sync(**kwargs):
		seen.update(kwargs)
		return "ok"

	tool=StructuredTool(
		name="document_search",
		description="Search documents",
		func=execute_sync,
		coroutine=execute_via_gateway,
		args_schema=args_model,
	)

	await tool.ainvoke({
		"query": "payment clause",
		"document_id": "doc-1",
		"project_id": "project-1",
	})

	assert seen["project_id"] == "project-1"


def test_tool_loader_accepts_json_schema_union_type_for_artifact_inputs():
	loader=object.__new__(MCPToolLoader)
	args_model=loader._build_args_model("legal_authority_search", {
		"type": "object",
		"properties": {
			"legal_research_query": {
				"type": ["object", "string"],
				"description": "Structured legal_research_query artifact or fallback text.",
			},
		},
	})

	assert "legal_research_query" in args_model.model_fields
	args_model(legal_research_query={"primary_query": "Section 5 Limitation Act"})
	args_model(legal_research_query="Section 5 Limitation Act")
