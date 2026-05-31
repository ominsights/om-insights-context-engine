"""Normalize raw MCP tool messages into ToolResultEnvelope JSON."""

import json
from typing import Any, Dict, List

from langchain_core.messages import BaseMessage

from context_engine.adapters.mcp_server.models import ToolResultEnvelope
from context_engine.adapters.mcp_server.protocols import PostProcessor
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("postprocessor")


class EnvelopeNormalizer(PostProcessor):
	"""
	Wrap every tool result into a ToolResultEnvelope.

	Runs after ToolResultProcessor. The envelope gives downstream prompt
	budgeting a structured shape to truncate safely: drop ``data`` first,
	keep ``summary`` and ``citations`` available.
	"""

	def process_tool_messages(self, messages: List[BaseMessage]) -> List[BaseMessage]:
		for message in messages:
			try:
				message.content = self._normalize(message)
			except Exception as e:
				logger.warning(f"Envelope normalization failed, passing through: {e}")
		return messages

	def _normalize(self, message: BaseMessage) -> str:
		raw = getattr(message, "content", "") or ""
		tool_name = getattr(message, "name", "unknown")

		try:
			parsed = json.loads(raw) if isinstance(raw, str) else raw
			if isinstance(parsed, dict) and "tool_name" in parsed and "status" in parsed:
				return raw
		except (json.JSONDecodeError, TypeError):
			parsed = None

		if self._is_error(raw):
			return self._build_envelope(tool_name=tool_name, status="error", summary=raw)
		if self._is_timeout(raw):
			return self._build_envelope(tool_name=tool_name, status="timeout", summary=raw)

		if parsed is None:
			if not raw.strip():
				return self._build_envelope(tool_name=tool_name, status="empty", summary="No results returned.")
			return self._build_envelope(tool_name=tool_name, status="success", summary=raw[:300], data=raw)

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
			tool_name=tool_name,
			status=status,
			summary=summary,
			data=parsed,
			citations=citations,
			confidence=confidence,
			retrieval_mode=retrieval_mode,
			chunk_count=chunk_count,
		)

	@staticmethod
	def _build_envelope(
		*,
		tool_name: str,
		status: str,
		summary: str = "",
		data: Any = None,
		citations: List[str] = None,
		confidence: float = None,
		retrieval_mode: str = None,
		chunk_count: int = None,
	) -> str:
		env = ToolResultEnvelope(
			tool_name=tool_name,
			status=status,
			summary=summary,
			data=data,
			citations=citations or [],
			confidence=confidence,
			retrieval_mode=retrieval_mode,
			chunk_count=chunk_count,
		)
		return env.model_dump_json(exclude_none=True)

	@staticmethod
	def _extract_summary(payload: Dict[str, Any]) -> str:
		"""Best-effort 1-2 sentence summary from common result shapes."""
		if "response" in payload and isinstance(payload["response"], str):
			text = payload["response"]
			return text[:300] + ("..." if len(text) > 300 else "")
		if "raw_chunks" in payload:
			count = len(payload["raw_chunks"])
			return f"Found {count} relevant document chunk{'s' if count != 1 else ''}."
		for value in payload.values():
			if isinstance(value, str) and len(value) > 20:
				return value[:300] + ("..." if len(value) > 300 else "")
		return str(payload)[:300]

	@staticmethod
	def _extract_citations(payload: Dict[str, Any]) -> List[str]:
		"""Extract source references from common result shapes."""
		sources = payload.get("sources", [])
		if isinstance(sources, list) and sources:
			return [str(source) for source in sources[:20]]
		chunks = payload.get("raw_chunks", [])
		if isinstance(chunks, list):
			seen = set()
			citations = []
			for chunk in chunks:
				if not isinstance(chunk, dict):
					continue
				src = chunk.get("source") or chunk.get("filename") or chunk.get("document_id")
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
