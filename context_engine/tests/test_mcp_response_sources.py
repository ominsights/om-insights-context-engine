from langchain_core.messages import ToolMessage

from context_engine.models.mcp_response import extract_source_refs


def test_extract_source_refs_from_document_search_results():
	message=ToolMessage(
		name="document_search",
		tool_call_id="call-1",
		content=(
			'{"success": true, "data": {"results": ['
			'{"document_id": "doc-1", "filename": "Lease Packet.docx", '
			'"page_number": 2, "score": 0.72}'
			']}}'
		),
	)

	sources=extract_source_refs([message])

	assert len(sources) == 1
	assert sources[0].kind == "document"
	assert sources[0].source_id == "doc-1"
	assert sources[0].label == "Lease Packet.docx"
	assert sources[0].locator == "page:2"
	assert sources[0].tool == "document_search"


def test_extract_source_refs_from_template_tool_sources():
	message=ToolMessage(
		name="document_analyzer",
		tool_call_id="call-2",
		content=(
			'{"success": true, "data": {"response": "ok", "sources": ['
			'{"document_id": "doc-2", "filename": "HR Review.docx"}'
			']}}'
		),
	)

	sources=extract_source_refs([message])

	assert len(sources) == 1
	assert sources[0].kind == "document"
	assert sources[0].source_id == "doc-2"
	assert sources[0].label == "HR Review.docx"
	assert sources[0].tool == "document_analyzer"


def test_extract_source_refs_does_not_infer_sources_from_plain_answer_text():
	sources=extract_source_refs([
		{
			"tool": "document_search",
			"content": '{"success": true, "data": {"response": "The answer refers to Lease Packet.docx."}}',
		}
	])

	assert sources == []


def test_extract_source_refs_does_not_treat_bare_tool_text_as_source():
	message=ToolMessage(
		name="document_search",
		tool_call_id="call-3",
		content="The answer refers to Lease Packet.docx page 2.",
	)

	sources=extract_source_refs([message])

	assert sources == []
