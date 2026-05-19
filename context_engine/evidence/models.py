"""Response-safe evidence planning models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


EvidencePlanningOutcome = Literal[
	"not_applicable",
	"planned",
	"no_evidence_needed",
	"scope_required",
	"clarification_required",
	"evidence_unavailable",
	"provider_unavailable",
	"planner_invalid",
	"policy_blocked",
	"budget_exceeded",
]


class EvidenceBudget(BaseModel):
	"""Per-artifact budget selected before provider execution."""

	max_items: int = Field(12, ge=1, le=25)
	max_tokens: int = Field(6000, ge=256, le=20000)
	timeout_ms: int = Field(8000, ge=500, le=30000)


class EvidenceScope(BaseModel):
	"""Trusted executable evidence scope supplied by BS or active focus."""

	document_id: str | None = None
	document_ids: list[str] = Field(default_factory=list)
	project_id: str | None = None
	explicit_empty_document_scope: bool = False
	scope_source: str = "unknown"

	def has_scope(self) -> bool:
		return bool(self.document_id or self.document_ids or self.project_id or self.explicit_empty_document_scope)

	def to_tool_args(self, supported_fields: set[str]) -> dict[str, Any]:
		args: dict[str, Any] = {}
		if self.project_id and "project_id" in supported_fields:
			args["project_id"] = self.project_id
		if self.document_ids:
			if "document_ids" in supported_fields:
				args["document_ids"] = list(self.document_ids)
			elif len(self.document_ids) == 1 and "document_id" in supported_fields:
				args["document_id"] = self.document_ids[0]
		elif self.document_id:
			if "document_id" in supported_fields:
				args["document_id"] = self.document_id
			elif "document_ids" in supported_fields:
				args["document_ids"] = [self.document_id]
		elif self.explicit_empty_document_scope and "document_ids" in supported_fields:
			args["document_ids"] = []
		return args


class EvidencePlanNode(BaseModel):
	"""Provider call CE wants MCP to execute before consumer tools."""

	node_id: str
	artifact_type: str
	provider_tool: str
	source: str = "uploaded_documents"
	required: bool = False
	target_tools: list[str] = Field(default_factory=list)
	query: str
	scope: EvidenceScope = Field(default_factory=EvidenceScope)
	budget: EvidenceBudget = Field(default_factory=EvidenceBudget)
	min_items: int = Field(1, ge=0, le=25)
	requires_citations: bool = False
	on_insufficient: Literal["degrade", "block", "clarify"] = "degrade"
	confidence: float = Field(1.0, ge=0.0, le=1.0)
	reason: str = ""


class EvidencePlan(BaseModel):
	"""CE-owned evidence graph plan. This is not raw evidence."""

	schema_version: str = "evidence_plan.v1"
	status: EvidencePlanningOutcome = "not_applicable"
	planning_mode: str = "none"
	nodes: list[EvidencePlanNode] = Field(default_factory=list)
	blocked: list[dict[str, Any]] = Field(default_factory=list)
	warnings: list[dict[str, Any]] = Field(default_factory=list)
	reasons: list[str] = Field(default_factory=list)

	model_config = ConfigDict(extra="forbid")

	def to_trace(self) -> dict[str, Any]:
		return {
			"schema_version": self.schema_version,
			"status": self.status,
			"planning_mode": self.planning_mode,
			"node_count": len(self.nodes),
			"nodes": [
				{
					"node_id": node.node_id,
					"artifact_type": node.artifact_type,
					"provider_tool": node.provider_tool,
					"source": node.source,
					"required": node.required,
					"target_tools": list(node.target_tools),
					"scope": {
						"has_scope": node.scope.has_scope(),
						"scope_source": node.scope.scope_source,
						"document_count": len(node.scope.document_ids) or (1 if node.scope.document_id else 0),
						"has_project": bool(node.scope.project_id),
						"explicit_empty_document_scope": node.scope.explicit_empty_document_scope,
					},
					"budget": node.budget.model_dump(),
					"sufficiency": {
						"min_items": node.min_items,
						"requires_citations": node.requires_citations,
						"on_insufficient": node.on_insufficient,
					},
					"confidence": node.confidence,
					"reason": node.reason,
				}
				for node in self.nodes[:10]
			],
			"blocked": list(self.blocked[:10]),
			"warnings": list(self.warnings[:10]),
			"reasons": list(self.reasons[:10]),
		}
