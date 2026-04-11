# context_engine/client/mcp/postprocessors.py
"""
Post-processors for tool result messages.

These processors run after tool execution to refine results before prompt building.
They handle different result types: raw search chunks, calculated results, structured data.
"""
import json
from typing import List, Dict, Any

from langchain_core.messages import BaseMessage

from context_engine.client.mcp.interfaces.interfaces import PostProcessor
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("postprocessor")


class ToolResultProcessor(PostProcessor):
	"""
	Processes tool results based on their type.
	
	Handles different result formats:
	- Search results with raw_chunks: Filters by relevance score
	- Calculated results: Passes through unchanged
	- Structured data: Passes through unchanged
	
	This ensures we don't break results we don't understand while
	optimizing results we can improve.
	"""
	
	def __init__(self, min_relevance_score: float = 80.0) -> None:
		self.min_relevance_score=min_relevance_score
	
	def process_tool_messages(self, messages: List[BaseMessage]) -> List[BaseMessage]:
		processed=[]
		for message in messages:
			try:
				content=getattr(message, "content", "{}")
				payload=json.loads(content) if isinstance(content, str) else content
				
				if isinstance(payload, dict):
					processed_payload=self._process_payload(payload)
					message.content=json.dumps(processed_payload)
			except json.JSONDecodeError:
				# Not JSON - pass through as-is (might be plain text result)
				logger.debug("Tool result is not JSON, passing through")
			except Exception as e:
				logger.warning(f"Error processing tool result: {e}")
			
			processed.append(message)
		return processed
	
	def _process_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
		"""
		Process payload based on its structure.
		
		Detection logic:
		- Has 'raw_chunks' with scores → search result, filter by score
		- Has calculated/structured data → pass through
		"""
		# Search results with raw chunks - filter by relevance
		if "raw_chunks" in payload and isinstance(payload["raw_chunks"], list):
			return self._filter_search_results(payload)
		
		# Everything else passes through unchanged
		# This includes: calculated results, structured data, aggregations
		return payload
	
	def _filter_search_results(self, payload: Dict[str, Any]) -> Dict[str, Any]:
		"""
		Filter search results by relevance score.
		
		Removes low-relevance chunks while preserving other fields
		like calculations or metadata that may accompany the results.
		"""
		raw_chunks=payload.get("raw_chunks", [])
		
		filtered_chunks=[chunk for chunk in raw_chunks if chunk.get("score", 0) >= self.min_relevance_score]
		
		# Update raw_chunks
		payload["raw_chunks"]=filtered_chunks
		
		# Sync sources if present
		if "sources" in payload:
			payload["sources"]=payload["sources"][:len(filtered_chunks)]
		
		logger.debug(f"Filtered search results: {len(raw_chunks)} → {len(filtered_chunks)} chunks")
		
		return payload


class EnvelopeNormalizer(PostProcessor):
	"""
	Wraps every tool result into a ToolResultEnvelope.

	Runs AFTER ToolResultProcessor (which filters low-relevance chunks).
	The envelope gives SmartContextManager a structured shape to truncate
	safely: drop ``data`` first, keep ``summary`` + ``citations`` always.

	Handles:
	- JSON payloads (MCP server responses) → extract summary, citations, data
	- Plain text (error messages, timeouts) → wrap as summary
	- Already-enveloped results → pass through
	"""

	def process_tool_messages(self, messages: List[BaseMessage]) -> List[BaseMessage]:
		for message in messages:
			try:
				message.content = self._normalize(message)
			except Exception as e:
				logger.warning(f"Envelope normalization failed, passing through: {e}")
		return messages

	# ── internals ────────────────────────────────────────────────

	def _normalize(self, message: BaseMessage) -> str:
		raw = getattr(message, "content", "") or ""
		tool_name = getattr(message, "name", "unknown")

		# Already enveloped (idempotent)
		try:
			parsed = json.loads(raw) if isinstance(raw, str) else raw
			if isinstance(parsed, dict) and "tool_name" in parsed and "status" in parsed:
				return raw
		except (json.JSONDecodeError, TypeError):
			parsed = None

		# Detect error / timeout from raw text
		if self._is_error(raw):
			return self._build_envelope(tool_name=tool_name, status="error", summary=raw)
		if self._is_timeout(raw):
			return self._build_envelope(tool_name=tool_name, status="timeout", summary=raw)

		# Non-JSON plain text
		if parsed is None:
			if not raw.strip():
				return self._build_envelope(tool_name=tool_name, status="empty", summary="No results returned.")
			return self._build_envelope(tool_name=tool_name, status="success", summary=raw[:300], data=raw)

		# JSON payload — extract structured fields
		if not isinstance(parsed, dict):
			return self._build_envelope(tool_name=tool_name, status="success", summary=str(parsed)[:300], data=parsed)

		summary = self._extract_summary(parsed)
		citations = self._extract_citations(parsed)
		retrieval_mode = parsed.get("retrieval_mode")
		chunk_count = None
		if "raw_chunks" in parsed and isinstance(parsed["raw_chunks"], list):
			chunk_count = len(parsed["raw_chunks"])
		confidence = parsed.get("confidence")

		status = "success"
		if parsed.get("success") is False or parsed.get("error"):
			status = "error"
			summary = parsed.get("error", summary)
		elif not summary and not parsed:
			status = "empty"
			summary = "No results returned."

		return self._build_envelope(
			tool_name=tool_name, status=status, summary=summary, data=parsed,
			citations=citations, confidence=confidence,
			retrieval_mode=retrieval_mode, chunk_count=chunk_count,
		)

	@staticmethod
	def _build_envelope(*, tool_name: str, status: str, summary: str = "",
						data: Any = None, citations: List[str] = None,
						confidence: float = None, retrieval_mode: str = None,
						chunk_count: int = None) -> str:
		from context_engine.models.tool_result_envelope import ToolResultEnvelope
		env = ToolResultEnvelope(
			tool_name=tool_name, status=status, summary=summary, data=data,
			citations=citations or [], confidence=confidence,
			retrieval_mode=retrieval_mode, chunk_count=chunk_count,
		)
		# Serialize the full envelope (SmartContextManager parses it for truncation).
		# The LLM sees this JSON — keep metadata fields minimal.
		# tool_name/status/truncated are small and help the LLM understand result quality.
		return env.model_dump_json(exclude_none=True)

	@staticmethod
	def _extract_summary(payload: Dict[str, Any]) -> str:
		"""Best-effort 1-2 sentence summary from common result shapes."""
		# MCP template tools return {"response": "..."}
		if "response" in payload and isinstance(payload["response"], str):
			text = payload["response"]
			return text[:300] + ("..." if len(text) > 300 else "")
		# Search tools return {"raw_chunks": [...]}
		if "raw_chunks" in payload:
			count = len(payload["raw_chunks"])
			return f"Found {count} relevant document chunk{'s' if count != 1 else ''}."
		# Generic: first string value
		for v in payload.values():
			if isinstance(v, str) and len(v) > 20:
				return v[:300] + ("..." if len(v) > 300 else "")
		return str(payload)[:300]

	@staticmethod
	def _extract_citations(payload: Dict[str, Any]) -> List[str]:
		"""Extract source references from common result shapes."""
		sources = payload.get("sources", [])
		if isinstance(sources, list):
			return [str(s) for s in sources[:20]]
		chunks = payload.get("raw_chunks", [])
		if isinstance(chunks, list):
			seen = set()
			citations = []
			for c in chunks:
				src = c.get("source") or c.get("filename") or c.get("document_id")
				if src and src not in seen:
					seen.add(src)
					citations.append(str(src))
			return citations[:20]
		return []

	@staticmethod
	def _is_error(text: str) -> bool:
		lower = text.lower()
		return lower.startswith("tool '") and "failed:" in lower

	@staticmethod
	def _is_timeout(text: str) -> bool:
		lower = text.lower()
		return "timed out" in lower
