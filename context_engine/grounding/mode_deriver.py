"""Deterministic grounding-mode derivation from already-available CE signals."""

from typing import Any, Dict, Iterable, Optional, Set

from context_engine.grounding.protocols import GroundingModeDeriverProtocol
from context_engine.models.grounding import GroundingMode


class GroundingModeDeriver(GroundingModeDeriverProtocol):
	"""Derives the evidence basis for a request without an LLM call."""

	def __init__(
		self,
		document_categories: Optional[Iterable[str]] = None,
		drafting_categories: Optional[Iterable[str]] = None,
		document_provides: Optional[Iterable[str]] = None,
		drafting_provides: Optional[Iterable[str]] = None,
	):
		self.document_categories=self._normalized_set(document_categories or {"search", "retrieval", "evidence"})
		self.drafting_categories=self._normalized_set(drafting_categories or {"generation", "drafting"})
		self.document_provides=self._normalized_set(
			document_provides or {"document_evidence", "document_search", "document_analysis", "evidence", "evidence_chunks"}
		)
		self.drafting_provides=self._normalized_set(drafting_provides or {"draft", "generated_document"})

	def derive(self, request: Any, context_strategy: Any = None, mcp_context: Any = None) -> GroundingMode:
		"""Return the highest-priority grounding mode for the request."""
		filters=dict(getattr(request, "filters", None) or {})
		metadata=dict(getattr(request, "metadata", None) or {})

		if self._has_document_filter(filters):
			return GroundingMode.DOCUMENT_GROUNDED
		if bool(getattr(context_strategy, "is_document_scoped", False)):
			return GroundingMode.DOCUMENT_GROUNDED
		if self._tool_metadata_matches(
			mcp_context,
			categories=self.document_categories,
			provides=self.document_provides,
			skip_auto_inserted=False,
		):
			return GroundingMode.DOCUMENT_GROUNDED

		if self._has_kb_signal(metadata=metadata, context_strategy=context_strategy, mcp_context=mcp_context):
			return GroundingMode.KB_GROUNDED

		if self._has_drafting_signal(request=request, context_strategy=context_strategy, mcp_context=mcp_context):
			return GroundingMode.DRAFTING

		return GroundingMode.GENERAL_REASONING

	@staticmethod
	def _normalized_set(values: Iterable[str]) -> Set[str]:
		return {str(value).strip().lower() for value in values if str(value).strip()}

	@staticmethod
	def _has_document_filter(filters: Dict[str, Any]) -> bool:
		return bool(filters.get("document_id") or filters.get("project_id")) or (
			"document_ids" in filters and filters.get("document_ids") is not None
		)

	@staticmethod
	def _actual_value(context_strategy: Any, key: str, default: Any = None) -> Any:
		actual=getattr(context_strategy, "actual", None)
		if actual is None and isinstance(context_strategy, dict):
			actual=(context_strategy.get("actual") or {})
		if isinstance(actual, dict):
			return actual.get(key, default)
		return getattr(actual, key, default)

	def _has_kb_signal(self, *, metadata: Dict[str, Any], context_strategy: Any, mcp_context: Any) -> bool:
		if int(self._actual_value(context_strategy, "kb_entries_loaded", 0) or 0) > 0:
			return True
		for key in ("kb_entry_ids", "selected_kb_entry_ids", "kb_entries", "kb_context_entry_ids"):
			if metadata.get(key):
				return True
		kb_context=getattr(mcp_context, "kb_context", None)
		if not kb_context:
			return False
		if getattr(kb_context, "entries", None) or getattr(kb_context, "trace", None):
			return True
		return False

	def _has_drafting_signal(self, *, request: Any, context_strategy: Any, mcp_context: Any) -> bool:
		query_type=getattr(context_strategy, "query_type", None)
		if isinstance(context_strategy, dict):
			query_type=context_strategy.get("query_type")
		if query_type == "generative":
			return True
		return self._tool_metadata_matches(mcp_context, categories=self.drafting_categories, provides=self.drafting_provides)

	def _tool_metadata_matches(
		self,
		mcp_context: Any,
		*,
		categories: Set[str],
		provides: Set[str],
		skip_auto_inserted: bool = False,
	) -> bool:
		if not mcp_context:
			return False
		metadata_by_name=self._tool_metadata_by_name(mcp_context)
		stage_summary=dict(getattr(mcp_context, "_tool_stage_summary", {}) or {})
		auto_inserted={
			str(name).strip()
			for name in (stage_summary.get("auto_inserted_tools") or [])
			if str(name).strip()
		}
		names=[]
		for key in ("selected_tools", "executed_tools"):
			names.extend(stage_summary.get(key) or [])
		for name in names:
			name=str(name).strip()
			if skip_auto_inserted and name in auto_inserted:
				continue
			metadata=metadata_by_name.get(str(name), {})
			if self._metadata_matches(metadata, categories=categories, provides=provides):
				return True
		return False

	@staticmethod
	def _tool_metadata_by_name(mcp_context: Any) -> Dict[str, Dict[str, Any]]:
		for attr in ("tool_metadata_by_name", "_tool_metadata_by_name"):
			value=getattr(mcp_context, attr, None)
			if isinstance(value, dict):
				return value
		if isinstance(mcp_context, dict):
			value=mcp_context.get("tool_metadata_by_name") or mcp_context.get("_tool_metadata_by_name")
			if isinstance(value, dict):
				return value
		return {}

	@staticmethod
	def _metadata_matches(metadata: Dict[str, Any], *, categories: Set[str], provides: Set[str]) -> bool:
		metadata=metadata or {}
		if isinstance(metadata.get("mcp_tool"), dict):
			nested=dict(metadata.get("mcp_tool") or {})
			merged=dict(nested)
			merged.update(metadata)
			metadata=merged
		category=str(metadata.get("category", "") or "").strip().lower()
		if category and category in categories:
			return True
		provided=metadata.get("provides") or []
		if isinstance(provided, str):
			provided=[provided]
		return bool({str(item).strip().lower() for item in provided if str(item).strip()} & provides)
