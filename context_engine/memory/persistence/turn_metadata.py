"""Turn metadata extraction for session-history enrichment."""

from typing import Any, Dict

from context_engine.models.mcp_context import MCPContext
from context_engine.scope import trusted_document_filenames


def extract_turn_metadata(mcp_context: MCPContext) -> Dict[str, Any]:
	"""Extract vertical-agnostic metadata from the current MCP context."""
	meta={}

	active_tools=getattr(mcp_context.request, "active_tools", None)
	if active_tools:
		meta["tools_used"]=active_tools

	filters=getattr(mcp_context.request, "filters", None) or {}
	doc_id=filters.get("document_id")
	if doc_id:
		meta["document_id"]=doc_id

	doc_filenames=trusted_document_filenames(mcp_context.request)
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
