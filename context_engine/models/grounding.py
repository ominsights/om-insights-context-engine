"""Typed grounding and evaluation models for the answer truth contract."""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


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
	"""Result written to context_strategy.actual after guard evaluation."""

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
	"""Immutable-ish input snapshot consumed by the deterministic grounding guard."""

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


class EvalEvent(BaseModel):
	"""Versioned async event for offline grounding evaluation."""

	eval_schema_version: str="eval.v1"
	event_name: Literal["turn_completed", "cache_hit_served"]
	request_id: Optional[str]=None
	trace_id: Optional[str]=None
	business_id: str
	session_id: Optional[str]=None
	conversation_id: Optional[str]=None
	user_id: Optional[str]=None
	request_scope: Dict[str, Any]=Field(default_factory=dict)
	query_type: Optional[str]=None
	response_mode: Optional[str]=None
	document_scoped: bool=False
	document_ids: List[str]=Field(default_factory=list)
	document_filenames: List[str]=Field(default_factory=list)
	cache_tier: Optional[str]=None
	guard_result: Optional[GroundingGuardResult]=None
	context_strategy_actual: Dict[str, Any]=Field(default_factory=dict)
	evidence_counts: Dict[str, int]=Field(default_factory=dict)
	tools: Dict[str, Any]=Field(default_factory=dict)
	kb_entry_ids: List[str]=Field(default_factory=list)
	kb_refinement: Dict[str, Any]=Field(default_factory=dict)
	token_usage: Dict[str, Any]=Field(default_factory=dict)
	persistence: Dict[str, Any]=Field(default_factory=dict)
	answer_text: Optional[str]=None
	evidence_excerpt: Optional[str]=None
	created_at: datetime
