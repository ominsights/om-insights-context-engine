"""Evaluation event models owned by the evaluation sink."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from context_engine.grounding.models import GroundingGuardResult

__all__ = ["EvalEvent", "SemanticGroundingJudgeResult"]


class SemanticGroundingJudgeResult(BaseModel):
	"""Telemetry-only LLM judgment comparing the final answer to retrieved evidence."""

	schema_version: str="semantic_grounding_judge.v1"
	verdict: Literal["grounded", "partially_grounded", "ungrounded", "inconclusive"]="inconclusive"
	confidence: Optional[float]=None
	supported_claim_count: int=0
	unsupported_claims: List[Dict[str, Any]]=Field(default_factory=list)
	evidence_gaps: List[str]=Field(default_factory=list)
	model_label: Optional[str]=None
	latency_ms: Optional[float]=None
	error: Optional[str]=None


class EvalEvent(BaseModel):
	"""Versioned async event for offline grounding evaluation."""

	eval_schema_version: str="eval.v1"
	event_name: Literal["turn_completed", "cache_hit_served"]
	grounding_type: Literal["structural", "semantic"]="structural"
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
	semantic_judge: Optional[SemanticGroundingJudgeResult]=None
	context_strategy_actual: Dict[str, Any]=Field(default_factory=dict)
	evidence_counts: Dict[str, int]=Field(default_factory=dict)
	evidence_refs: Dict[str, Any]=Field(default_factory=dict)
	tools: Dict[str, Any]=Field(default_factory=dict)
	kb_entry_ids: List[str]=Field(default_factory=list)
	kb_refinement: Dict[str, Any]=Field(default_factory=dict)
	token_usage: Dict[str, Any]=Field(default_factory=dict)
	persistence: Dict[str, Any]=Field(default_factory=dict)
	answer_text: Optional[str]=None
	evidence_excerpt: Optional[str]=None
	created_at: datetime
