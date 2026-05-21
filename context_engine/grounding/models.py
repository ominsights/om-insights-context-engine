"""Typed grounding models for structural answer-grounding telemetry."""

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

__all__ = [
	"GroundingAction",
	"GroundingEvaluationInput",
	"GroundingEvidenceSnapshot",
	"GroundingGuardResult",
	"GroundingMode",
]


class GroundingMode(str, Enum):
	"""Evidence basis expected for a CE response."""

	DOCUMENT_GROUNDED="document_grounded"
	KB_GROUNDED="kb_grounded"
	DRAFTING="drafting"
	GENERAL_REASONING="general_reasoning"


class GroundingAction(str, Enum):
	"""Guard action vocabulary for observation and future enforcement modes."""

	PASS="pass"
	WOULD_QUALIFY="would_qualify"
	WOULD_REFUSE="would_refuse"
	WOULD_REVALIDATE_CACHE="would_revalidate_cache"
	QUALIFY="qualify"
	REFUSE="refuse"
	REVALIDATE_CACHE="revalidate_cache"


class GroundingGuardResult(BaseModel):
	"""Structural guard result written to context_strategy.actual after evaluation."""

	grounding_mode: GroundingMode
	grounding_passed: bool
	grounding_action: GroundingAction
	grounding_reason: str
	guard_schema_version: str="grounding_guard.v1"
	confidence: Optional[float]=None
	failed_checks: List[str]=Field(default_factory=list)
	observed_checks: Dict[str, Any]=Field(default_factory=dict)


class GroundingEvidenceSnapshot(BaseModel):
	"""Normalized evidence facts extracted from tool results already in the request path."""

	tool_result_count: int=0
	usable_evidence_count: int=0
	failed_tool_count: int=0
	empty_tool_count: int=0
	selected_tools: List[str]=Field(default_factory=list)
	executed_tools: List[str]=Field(default_factory=list)
	failed_tools: List[str]=Field(default_factory=list)
	empty_tools: List[str]=Field(default_factory=list)
	document_ids: List[str]=Field(default_factory=list)
	project_ids: List[str]=Field(default_factory=list)
	source_ids: List[str]=Field(default_factory=list)
	evidence_text: str=""
	metadata: Dict[str, Any]=Field(default_factory=dict)


class GroundingEvaluationInput(BaseModel):
	"""Immutable-ish input snapshot consumed by the deterministic structural guard."""

	request_id: Optional[str]=None
	trace_id: Optional[str]=None
	business_id: str
	session_id: Optional[str]=None
	conversation_id: Optional[str]=None
	user_id: Optional[str]=None
	query: str
	filters: Dict[str, Any]=Field(default_factory=dict)
	active_tools: List[str]=Field(default_factory=list)
	response_mode: Optional[str]=None
	grounding_mode: GroundingMode
	final_response_text: str
	pass1_response_text: Optional[str]=None
	context_strategy: Dict[str, Any]=Field(default_factory=dict)
	evidence: GroundingEvidenceSnapshot=Field(default_factory=GroundingEvidenceSnapshot)
	cache_tier: Optional[str]=None
