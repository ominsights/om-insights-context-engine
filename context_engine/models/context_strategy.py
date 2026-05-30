"""Typed context strategy models for planning and response tracing."""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


QueryType = Literal["factual", "analytical", "comparative", "generative", "follow_up", "conversational", "unknown"]
LayoutHint = Literal["standard", "evidence_first", "brief_plus_evidence", "minimal"]
FocusType = Literal["document", "multi_document", "project", "empty_document_scope"]


class ActiveFocus(BaseModel):
	"""Response-safe working-memory focus resolved from already-loaded context."""

	focus_type: FocusType=Field("document", description="Current working-memory focus shape.")
	document_id: Optional[str]=Field(None, description="Focused document identifier when available.")
	document_ids: List[str]=Field(default_factory=list, description="Focused document identifiers for multi-document scope.")
	project_id: Optional[str]=Field(None, description="Focused project identifier when available.")
	document_filename: Optional[str]=Field(None, description="Focused document filename when available.")
	document_filenames: List[str]=Field(default_factory=list, description="Focused filenames for multi-document scope.")
	labels: List[str]=Field(default_factory=list, description="Response-safe labels used for scope disambiguation.")
	entity_markers: List[str]=Field(default_factory=list, description="High-signal markers already present in context.")
	source: str=Field("unknown", description="How the active focus was derived.")
	confidence: float=Field(0.0, ge=0.0, le=1.0)
	last_confirmed_turn: Optional[int]=Field(
		None,
		description="0=current request, 1=immediately prior turn, higher=older history turns.",
	)


class ContextPlan(BaseModel):
	"""
	Pre-execution strategy selected before expensive context work runs.

	This is intentionally response-safe for the caller: it records decisions,
	budget intent, and the user's own query interpretation, not raw prompts,
	chunks, KB content, or hidden business data.
	"""

	schema_version: str=Field("context_strategy.v1", description="Schema version for UI and telemetry consumers.")
	needs_cross_session: bool=Field(False, description="Whether prior session summaries should be loaded.")
	is_document_scoped: bool=Field(False, description="Whether the request is scoped to a specific document.")
	candidate_kb_needed: bool=Field(False, description="Whether the query appears to benefit from KB context.")
	should_refine_with_llm: bool=Field(False, description="Whether the deterministic plan should be refined with the fast LLM.")
	query_type: QueryType=Field("unknown", description="Deterministic query classification.")
	layout_hint: LayoutHint=Field("standard", description="Recommended prompt/context layout.")
	evidence_budget_pct: float=Field(0.60, ge=0.0, le=1.0)
	history_budget_pct: float=Field(0.20, ge=0.0, le=1.0)
	kb_budget_pct: float=Field(0.10, ge=0.0, le=1.0)
	reasons: List[str]=Field(default_factory=list, description="Short non-sensitive strategy reasons.")
	original_query: Optional[str]=Field(None, description="Original user query before optional refinement.")
	effective_query: Optional[str]=Field(None, description="Query used downstream after optional refinement.")
	refinement_applied: bool=Field(False, description="Whether optional LLM refinement was accepted.")
	refinement_confidence: Optional[float]=Field(None, ge=0.0, le=1.0)
	refinement_intent: Optional[str]=None
	refinement_reason: Optional[str]=Field(None, description="Short non-sensitive rationale for the refinement.")
	refinement_rejected_reason: Optional[str]=Field(None, description="Why refinement was rejected, if applicable.")


class ContextPlanRefinement(BaseModel):
	"""Structured output returned by the optional LLM plan refiner."""

	effective_query: str=Field(..., description="Self-contained query interpretation for downstream stages.")
	confidence: float=Field(0.0, ge=0.0, le=1.0)
	intent: QueryType=Field("unknown")
	candidate_kb_needed: bool=False
	layout_hint: LayoutHint="standard"
	reason: str=Field("", description="Short rationale. Do not include chain-of-thought.")


class ContextStrategyActual(BaseModel):
	"""Execution facts collected as the pipeline runs."""

	cross_session_loaded: bool=False
	kb_entries_loaded: int=0
	evidence_tokens_used: int=0
	evidence_brief_tokens_used: int=0
	history_tokens_used: int=0
	kb_tokens_used: int=0
	summary_tokens_used: int=0
	resource_tokens_used: int=0
	total_context_tokens_used: int=0
	tool_results_truncated: bool=False
	history_truncated: bool=False
	summary_truncated: bool=False
	cache_hit: bool=False
	cache_tier: Optional[str]=None
	tools_skipped: bool=False
	tool_calls_count: int=0
	tool_result_count: int=0
	idempotency_key_present: bool=False
	artifact_count: int=0
	artifact_types: List[str]=Field(default_factory=list)
	artifact_admission_count: int=0
	artifact_truncation_count: int=0
	tool_graph_phases: int=0
	tool_artifacts: List[Dict[str, Any]]=Field(default_factory=list)
	artifact_admissions: List[Dict[str, Any]]=Field(default_factory=list)
	auto_inserted_tools: List[str]=Field(default_factory=list)
	blocked_tools: List[str]=Field(default_factory=list)
	blocked_tool_reasons: List[Dict[str, Any]]=Field(default_factory=list)
	evidence_planning_status: Optional[str]=None
	evidence_planning_mode: Optional[str]=None
	evidence_plan_node_count: int=0
	evidence_plan: Optional[Dict[str, Any]]=None
	scope_validation_status: Optional[str]=None
	scope_rejected_document_count: int=0
	scope_project_owned: Optional[bool]=None
	scope_decision: Optional[str]=None
	scope_decision_source: Optional[str]=None
	scope_decision_reason: Optional[str]=None
	scope_decision_confidence: Optional[float]=None
	scope_age_turns: Optional[int]=None
	scope_ledger_size: int=0
	scope_candidates: List[Dict[str, Any]]=Field(default_factory=list)
	scope_mode: Optional[str]=None
	scope_source: Optional[str]=None
	answer_basis: Optional[str]=None
	record_scope_domain: Optional[str]=None
	record_scope_kind: Optional[str]=None
	record_scope_id: Optional[str]=None
	record_context_source_count: int=0
	record_context_source_types: List[str]=Field(default_factory=list)
	record_context_hash: Optional[str]=None
	record_context_version: Optional[str]=None
	record_context_source: Optional[str]=None
	record_context_memory_status: Optional[str]=None
	record_context_age_seconds: Optional[int]=None
	document_count: int=0
	document_intent_without_scope: bool=False
	workspace_search_intent: bool=False
	broad_document_search_allowed: bool=False
	llm_tier: Optional[str]=None
	llm_model_label: Optional[str]=None
	llm_timeout_seconds: Optional[float]=None
	# KB Refinement (Pass 2) metrics
	kb_refinement_triggered: bool=False
	kb_refinement_accepted: bool=False
	kb_refinement_rejection_reason: Optional[str]=None
	kb_refinement_confidence: Optional[float]=None
	kb_refinement_template_coverage_pct: Optional[float]=None
	kb_refinement_missing_fields: List[str]=Field(default_factory=list)
	kb_refinement_pass2_tokens: int=0
	# Answer grounding guard metrics
	grounding_mode: Optional[str]=None
	grounding_passed: Optional[bool]=None
	grounding_action: Optional[str]=None
	grounding_reason: Optional[str]=None
	guard_schema_version: Optional[str]=None


class ContextStrategyTrace(BaseModel):
	"""
	Response-safe flight recorder for the context pipeline.

	`planned` explains what the planner intended. `actual` explains what the
	pipeline really used after cache, tool execution, KB loading, and context
	window optimization.
	"""

	schema_version: str="context_strategy.v1"
	recipe_name: Optional[str]=Field(None, description="Named route recipe that produced this trace.")
	query_type: QueryType="unknown"
	layout_hint: LayoutHint="standard"
	needs_cross_session: bool=False
	is_document_scoped: bool=False
	candidate_kb_needed: bool=False
	should_refine_with_llm: bool=False
	planned: Dict[str, Any]=Field(default_factory=dict)
	actual: ContextStrategyActual=Field(default_factory=ContextStrategyActual)
	reasons: List[str]=Field(default_factory=list)
	refinement: Dict[str, Any]=Field(default_factory=dict)
	active_focus: Optional[ActiveFocus]=Field(default=None, description="Current working-memory focus for this turn.")

	@classmethod
	def from_plan(cls, plan: Optional[ContextPlan]) -> "ContextStrategyTrace":
		if not plan:
			return cls()
		return cls(
			schema_version=plan.schema_version,
			query_type=plan.query_type,
			layout_hint=plan.layout_hint,
			needs_cross_session=plan.needs_cross_session,
			is_document_scoped=plan.is_document_scoped,
			candidate_kb_needed=plan.candidate_kb_needed,
			should_refine_with_llm=plan.should_refine_with_llm,
			planned={
				"evidence_budget_pct": plan.evidence_budget_pct,
				"history_budget_pct": plan.history_budget_pct,
				"kb_budget_pct": plan.kb_budget_pct,
			},
			reasons=list(plan.reasons or []),
			refinement={
				"original_query": plan.original_query,
				"effective_query": plan.effective_query,
				"applied": plan.refinement_applied,
				"confidence": plan.refinement_confidence,
				"intent": plan.refinement_intent,
				"reason": plan.refinement_reason,
				"rejected_reason": plan.refinement_rejected_reason,
			},
		)

	def mark_actual(self, **updates: Any) -> None:
		"""Merge execution facts into the actual trace."""
		current=self.actual.model_dump()
		current.update({k: v for k, v in updates.items() if v is not None})
		self.actual=ContextStrategyActual(**current)

	def set_active_focus(self, focus: Optional[ActiveFocus]) -> None:
		"""Record the current working-memory focus in a response-safe way."""
		self.active_focus=focus

	def to_response_dict(self) -> Dict[str, Any]:
		"""Return the redacted stable response contract."""
		return {
			"schema_version": self.schema_version,
			"recipe_name": self.recipe_name,
			"query_type": self.query_type,
			"layout_hint": self.layout_hint,
			"needs_cross_session": self.needs_cross_session,
			"is_document_scoped": self.is_document_scoped,
			"candidate_kb_needed": self.candidate_kb_needed,
			"should_refine_with_llm": self.should_refine_with_llm,
			"planned": dict(self.planned or {}),
			"actual": self.actual.model_dump(),
			"reasons": list(self.reasons or []),
			"refinement": dict(self.refinement or {}),
			"active_focus": self.active_focus.model_dump() if self.active_focus else None,
		}
