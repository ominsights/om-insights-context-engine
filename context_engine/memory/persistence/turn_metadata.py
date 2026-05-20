"""Turn metadata extraction for session-history enrichment."""

from typing import Any, Dict

from context_engine.models.mcp_context import MCPContext
from context_engine.scope import scope_frame_from_mcp_context, trusted_document_filenames


def extract_turn_metadata(mcp_context: MCPContext) -> Dict[str, Any]:
	"""Extract vertical-agnostic metadata from the current MCP context."""
	meta={}

	active_tools=getattr(mcp_context.request, "active_tools", None)
	if active_tools:
		meta["tools_used"]=active_tools

	scope_frame=scope_frame_from_mcp_context(mcp_context)
	if scope_frame:
		meta["scope"]=scope_frame.model_dump(exclude_none=True)
		meta["scope_source"]=scope_frame.source
		document_ids=list(dict.fromkeys([*(scope_frame.document_ids or []), *([scope_frame.document_id] if scope_frame.document_id else [])]))
		if len(document_ids) == 1:
			meta["document_id"]=document_ids[0]
		elif document_ids:
			meta["document_ids"]=document_ids
		if scope_frame.project_id:
			meta["project_id"]=scope_frame.project_id

	doc_filenames=scope_frame.document_filenames if scope_frame and scope_frame.document_filenames else trusted_document_filenames(mcp_context.request)
	if doc_filenames:
		meta["documents_referenced"]=doc_filenames[:5]

	domain=getattr(mcp_context.request, "domain", None)
	if domain and domain!="all":
		meta["domain"]=domain

	kb_context=getattr(mcp_context, "kb_context", None)
	if kb_context and hasattr(kb_context, "trace") and kb_context.trace:
		kb_titles=[t.title for t in kb_context.trace if t.title]
		if kb_titles:
			meta["kb_entries_applied"]=kb_titles[:5]

	return meta
