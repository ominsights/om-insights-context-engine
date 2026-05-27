"""Contract-bound evidence planning for CE tool orchestration."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from context_engine.evidence.models import EvidenceBudget, EvidencePlan, EvidencePlanNode, EvidenceScope
from context_engine.evidence.protocols import EvidencePlannerProtocol
from context_engine.scope import has_explicit_document_intent, request_filters
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("evidence-planner")

_INTRINSIC_CONTEXT_ARTIFACTS = {"request_context"}


class ContractBoundEvidencePlanner(EvidencePlannerProtocol):
	"""Plan provider artifacts from selected tools, then validate every LLM decision."""

	def __init__(
		self,
		*,
		language_model_client: Any | None = None,
		enabled: bool = True,
		optional_llm_enabled: bool = True,
		timeout_seconds: float = 4.0,
		max_provider_calls: int = 1,
		default_max_items: int = 12,
		default_max_tokens: int = 6000,
		default_timeout_ms: int = 8000,
	) -> None:
		self.language_model_client = language_model_client
		self.enabled = bool(enabled)
		self.optional_llm_enabled = bool(optional_llm_enabled)
		self.timeout_seconds = max(0.5, float(timeout_seconds or 4.0))
		self.max_provider_calls = max(0, int(max_provider_calls or 0))
		self.default_budget = EvidenceBudget(
			max_items=max(1, int(default_max_items or 12)),
			max_tokens=max(256, int(default_max_tokens or 6000)),
			timeout_ms=max(500, int(default_timeout_ms or 8000)),
		)

	async def plan(
		self,
		*,
		query: str,
		tool_calls: list[dict],
		tools: list[Any],
		mcp_context: Any,
		deadline: float | None = None,
	) -> EvidencePlan:
		if not tool_calls:
			return EvidencePlan(status="not_applicable", planning_mode="none", reasons=["No selected tools"])

		metadata_by_name = {
			str(getattr(tool, "name", "") or ""): self._tool_metadata(tool)
			for tool in tools
			if str(getattr(tool, "name", "") or "")
		}
		providers_by_artifact = self._providers_by_artifact(tools, mcp_context)
		consumer_contracts = self._consumer_contracts(tool_calls, metadata_by_name, providers_by_artifact)
		if not consumer_contracts:
			return EvidencePlan(
				status="not_applicable",
				planning_mode="deterministic_contract",
				reasons=["Selected tools do not require or accept evidence artifacts"],
			)

		scope = self._trusted_scope(mcp_context)
		has_executable_evidence_scope = self._has_executable_evidence_scope(scope)
		required_contracts = [contract for contract in consumer_contracts if contract["required"]]
		optional_contracts = [contract for contract in consumer_contracts if not contract["required"]]
		required_plan = self._plan_required_contracts(
			required_contracts,
			providers_by_artifact,
			query=query,
			scope=scope,
			mcp_context=mcp_context,
		)
		if required_plan.status != "planned" and required_contracts:
			return required_plan
		required_insertions = self._provider_insertions_needed(required_plan.nodes, tool_calls)
		if required_plan.nodes and not self._policy_allows_provider_count(mcp_context, len(tool_calls), required_insertions):
			return self._policy_blocked_plan("Evidence provider call would exceed max_tool_calls policy")

		if not optional_contracts:
			return required_plan if required_plan.nodes else EvidencePlan(
				status="no_evidence_needed",
				planning_mode="deterministic_contract",
				reasons=["No optional evidence candidates were selected"],
			)

		if not has_executable_evidence_scope:
			empty_scope = bool(scope.explicit_empty_document_scope)
			status = "clarification_required" if has_explicit_document_intent(query) else "no_evidence_needed"
			warnings = [{
				"code": "OPTIONAL_EVIDENCE_SCOPE_EMPTY" if empty_scope else "OPTIONAL_EVIDENCE_SCOPE_ABSENT",
				"message": (
					"Optional evidence was not planned because the selected record has no linked documents"
					if empty_scope
					else "Optional evidence was not planned because no trusted document or project scope was available"
				),
				"stage": "evidence_planning",
				"severity": "info" if status == "no_evidence_needed" else "warning",
			}]
			nodes = list(required_plan.nodes)
			return EvidencePlan(
				status="planned" if nodes else status,
				planning_mode="deterministic_contract",
				nodes=nodes,
				warnings=[*required_plan.warnings, *warnings],
				reasons=[*required_plan.reasons, "Optional scoped evidence requires trusted scope"],
			)

		if not self.enabled or not self.optional_llm_enabled or not self.language_model_client:
			scoped_optional_plan = self._plan_scoped_optional_contracts(
				optional_contracts,
				providers_by_artifact,
				query=query,
				scope=scope,
			)
			planned_nodes = self._dedupe_nodes([*required_plan.nodes, *scoped_optional_plan.nodes])
			insertions_needed = self._provider_insertions_needed(planned_nodes, tool_calls)
			if planned_nodes and not self._policy_allows_provider_count(mcp_context, len(tool_calls), insertions_needed):
				return self._policy_blocked_plan("Evidence provider call would exceed max_tool_calls policy")
			if planned_nodes:
				return EvidencePlan(
					status="planned",
					planning_mode="deterministic_contract",
					nodes=planned_nodes,
					warnings=[*required_plan.warnings, *scoped_optional_plan.warnings],
					reasons=[
						*required_plan.reasons,
						*scoped_optional_plan.reasons,
						"Scoped optional evidence contracts planned deterministically",
					],
				)
			reason = (
				"Optional evidence LLM planner is disabled"
				if not self.optional_llm_enabled
				else "Optional evidence requires planner enablement"
			)
			return EvidencePlan(
				status="planned" if required_plan.nodes else "no_evidence_needed",
				planning_mode="deterministic_contract",
				nodes=list(required_plan.nodes),
				warnings=[*required_plan.warnings, {
					"code": "EVIDENCE_OPTIONAL_LLM_PLANNER_DISABLED",
					"message": "Optional evidence planning skipped because optional LLM evidence planning is disabled",
					"stage": "evidence_planning",
					"severity": "warning",
				}],
				reasons=[*required_plan.reasons, reason],
			)

		llm_result = await self._plan_optional_with_llm(
			query=query,
			optional_contracts=optional_contracts,
			providers_by_artifact=providers_by_artifact,
			scope=scope,
			mcp_context=mcp_context,
			deadline=deadline,
		)
		if llm_result.status != "planned":
			nodes = list(required_plan.nodes)
			return EvidencePlan(
				status="planned" if nodes else llm_result.status,
				planning_mode="hybrid_llm_validated",
				nodes=nodes,
				blocked=list(llm_result.blocked),
				warnings=[*required_plan.warnings, *llm_result.warnings],
				reasons=[*required_plan.reasons, *llm_result.reasons],
			)

		nodes = self._dedupe_nodes([*required_plan.nodes, *llm_result.nodes])
		insertions_needed = self._provider_insertions_needed(nodes, tool_calls)
		if nodes and not self._policy_allows_provider_count(mcp_context, len(tool_calls), insertions_needed):
			return self._policy_blocked_plan("Evidence provider call would exceed max_tool_calls policy")
		status = "planned" if nodes else "no_evidence_needed"
		return EvidencePlan(
			status=status,
			planning_mode="hybrid_llm_validated",
			nodes=nodes,
			blocked=list(llm_result.blocked),
			warnings=[*required_plan.warnings, *llm_result.warnings],
			reasons=[*required_plan.reasons, *llm_result.reasons],
		)

	def _plan_required_contracts(
		self,
		contracts: list[dict[str, Any]],
		providers_by_artifact: dict[str, list[dict[str, Any]]],
		*,
		query: str,
		scope: EvidenceScope,
		mcp_context: Any,
	) -> EvidencePlan:
		nodes: list[EvidencePlanNode] = []
		blocked: list[dict[str, Any]] = []
		for contract in contracts:
			provider = self._select_provider(contract["artifact_type"], providers_by_artifact, scope=scope)
			if not provider:
				blocked.append(self._provider_unavailable_block(contract, providers_by_artifact, scope))
				continue
			if contract["artifact_type"] == "evidence_chunks" and not self._has_executable_evidence_scope(scope):
				blocked.append({
					"artifact_type": contract["artifact_type"],
					"target_tool": contract["target_tool"],
					"reason": "empty_evidence_scope" if scope.explicit_empty_document_scope else "scope_required",
				})
				continue
			existing = self._matching_node(nodes, contract["artifact_type"], provider["name"])
			if existing:
				if contract["target_tool"] not in existing.target_tools:
					existing.target_tools.append(contract["target_tool"])
				continue
			nodes.append(self._node_from_contract(contract, provider, query=query, scope=scope, required=True))

		if blocked:
			status = (
				"scope_required"
				if any(item["reason"] == "scope_required" for item in blocked)
				else "evidence_unavailable"
				if any(item["reason"] == "empty_evidence_scope" for item in blocked)
				else "provider_unavailable"
			)
			warning_code = (
				"EVIDENCE_SCOPE_EMPTY"
				if status == "evidence_unavailable"
				else "PROVIDER_SCOPE_UNSUPPORTED"
				if any(item["reason"] == "provider_scope_unsupported" for item in blocked)
				else status.upper()
			)
			return EvidencePlan(
				status=status,
				planning_mode="deterministic_contract",
				blocked=blocked,
				warnings=[{
					"code": warning_code,
					"message": "Required evidence could not be planned from the available trusted scope and providers",
					"stage": "evidence_planning",
					"severity": "warning",
				}],
				reasons=["Required evidence contract was unsatisfied"],
			)
		if len(nodes) > self.max_provider_calls:
			return EvidencePlan(
				status="policy_blocked",
				planning_mode="deterministic_contract",
				blocked=[{"reason": "max_provider_calls_exceeded", "node_count": len(nodes)}],
				warnings=[{
					"code": "EVIDENCE_PROVIDER_CALL_LIMIT",
					"message": "Required evidence plan exceeded the configured provider-call limit",
					"stage": "evidence_planning",
					"severity": "warning",
				}],
				reasons=["Required evidence exceeded provider call policy"],
			)
		return EvidencePlan(
			status="planned" if nodes else "no_evidence_needed",
			planning_mode="deterministic_contract",
			nodes=nodes,
			reasons=["Required evidence contracts planned deterministically"] if nodes else [],
		)

	def _plan_scoped_optional_contracts(
		self,
		contracts: list[dict[str, Any]],
		providers_by_artifact: dict[str, list[dict[str, Any]]],
		*,
		query: str,
		scope: EvidenceScope,
	) -> EvidencePlan:
		"""Deterministically materialize optional evidence for already-trusted scope."""
		nodes: list[EvidencePlanNode] = []
		for contract in contracts:
			contract_payload = contract.get("contract") or {}
			if str(contract_payload.get("mode") or "").lower() != "optional_when_scoped":
				continue
			if contract["artifact_type"] == "evidence_chunks" and not self._has_executable_evidence_scope(scope):
				continue
			provider = self._select_provider(contract["artifact_type"], providers_by_artifact, scope=scope)
			if not provider:
				continue
			existing = self._matching_node(nodes, contract["artifact_type"], provider["name"])
			if existing:
				if contract["target_tool"] not in existing.target_tools:
					existing.target_tools.append(contract["target_tool"])
				continue
			nodes.append(self._node_from_contract(contract, provider, query=query, scope=scope, required=False))
		return EvidencePlan(
			status="planned" if nodes else "no_evidence_needed",
			planning_mode="deterministic_contract",
			nodes=nodes,
			reasons=["Scoped optional evidence contracts planned deterministically"] if nodes else [],
		)

	async def _plan_optional_with_llm(
		self,
		*,
		query: str,
		optional_contracts: list[dict[str, Any]],
		providers_by_artifact: dict[str, list[dict[str, Any]]],
		scope: EvidenceScope,
		mcp_context: Any,
		deadline: float | None,
	) -> EvidencePlan:
		timeout = self._bounded_timeout(deadline)
		if timeout is None:
			return EvidencePlan(
				status="planner_invalid",
				planning_mode="hybrid_llm_validated",
				warnings=[{
					"code": "EVIDENCE_PLANNER_SKIPPED_DEADLINE",
					"message": "Evidence planner skipped because the request deadline was nearly exhausted",
					"stage": "evidence_planning",
					"severity": "warning",
				}],
				reasons=["No evidence planner budget remained"],
			)
		try:
			payload = await asyncio.wait_for(
				self._invoke_llm_planner(query, optional_contracts, providers_by_artifact, scope, mcp_context),
				timeout=timeout,
			)
		except Exception as error:
			logger.warning("Evidence LLM planner failed", extra={"error": str(error)})
			return EvidencePlan(
				status="planner_invalid",
				planning_mode="hybrid_llm_validated",
				warnings=[{
					"code": "EVIDENCE_PLANNER_INVALID",
					"message": "Evidence planner output was unavailable or invalid; CE did not guess optional evidence",
					"stage": "evidence_planning",
					"severity": "warning",
				}],
				reasons=["Optional evidence planner failed validation"],
			)
		return self._validate_llm_optional_plan(
			payload,
			query=query,
			optional_contracts=optional_contracts,
			providers_by_artifact=providers_by_artifact,
			scope=scope,
			mcp_context=mcp_context,
		)

	async def _invoke_llm_planner(
		self,
		query: str,
		optional_contracts: list[dict[str, Any]],
		providers_by_artifact: dict[str, list[dict[str, Any]]],
		scope: EvidenceScope,
		mcp_context: Any,
	) -> dict[str, Any]:
		messages = [
			SystemMessage(content=_EVIDENCE_PLANNER_SYSTEM_PROMPT),
			HumanMessage(content=json.dumps({
				"query": query,
				"domain": getattr(getattr(mcp_context, "request", None), "domain", "all"),
				"document_filenames": self._document_filenames(getattr(mcp_context, "request", None), limit=10),
				"selected_optional_consumers": [
					{
						"target_tool": contract["target_tool"],
						"artifact_type": contract["artifact_type"],
						"contract": contract["contract"],
					}
					for contract in optional_contracts
				],
				"source_catalog": self._source_catalog(providers_by_artifact),
				"trusted_scope": {
					"has_scope": scope.has_scope(),
					"scope_source": scope.scope_source,
					"document_count": len(scope.document_ids) or (1 if scope.document_id else 0),
					"has_project": bool(scope.project_id),
					"explicit_empty_document_scope": scope.explicit_empty_document_scope,
				},
				"allowed_decisions": [
					"use_evidence",
					"no_evidence_needed",
					"clarification_required",
					"source_unavailable",
					"unsupported_request",
				],
			}, ensure_ascii=True)),
		]
		if hasattr(self.language_model_client, "ainvoke"):
			response = await self.language_model_client.ainvoke(messages)
		else:
			response = self.language_model_client.invoke(messages)
		content = getattr(response, "content", response)
		if isinstance(content, dict):
			return content
		if not isinstance(content, str):
			raise ValueError("planner response content must be JSON text")
		return json.loads(self._strict_json_text(content))

	@staticmethod
	def _strict_json_text(content: str) -> str:
		"""Accept strict JSON, or one fenced JSON block with no surrounding prose."""
		text = content.strip()
		if not text.startswith("```"):
			return text
		lines = text.splitlines()
		if len(lines) < 3 or not lines[0].strip().startswith("```") or lines[-1].strip() != "```":
			return text
		language = lines[0].strip()[3:].strip().lower()
		if language and language != "json":
			return text
		return "\n".join(lines[1:-1]).strip()

	def _validate_llm_optional_plan(
		self,
		payload: dict[str, Any],
		*,
		query: str,
		optional_contracts: list[dict[str, Any]],
		providers_by_artifact: dict[str, list[dict[str, Any]]],
		scope: EvidenceScope,
		mcp_context: Any,
	) -> EvidencePlan:
		if not isinstance(payload, dict):
			return self._invalid_plan("Planner response was not a JSON object")
		decision = str(payload.get("decision") or "").strip()
		if decision in {"no_evidence_needed", "source_unavailable", "unsupported_request"}:
			return EvidencePlan(
				status="no_evidence_needed" if decision == "no_evidence_needed" else "provider_unavailable",
				planning_mode="hybrid_llm_validated",
				reasons=[str(payload.get("reason") or decision)],
			)
		if decision == "clarification_required":
			return EvidencePlan(
				status="clarification_required",
				planning_mode="hybrid_llm_validated",
				blocked=[{"reason": "clarification_required"}],
				reasons=[str(payload.get("reason") or "Planner requested evidence-scope clarification")],
			)
		if decision != "use_evidence":
			return self._invalid_plan(f"Unsupported planner decision: {decision}")

		nodes_payload = payload.get("nodes")
		if not isinstance(nodes_payload, list):
			return self._invalid_plan("Planner use_evidence decision must include nodes")
		contracts_by_key = {
			(contract["target_tool"], contract["artifact_type"]): contract
			for contract in optional_contracts
		}
		nodes: list[EvidencePlanNode] = []
		for raw_node in nodes_payload:
			if not isinstance(raw_node, dict):
				return self._invalid_plan("Planner node must be an object")
			artifact_type = str(raw_node.get("artifact_type") or "").strip()
			target_tools = [str(value).strip() for value in raw_node.get("target_tools") or [] if str(value).strip()]
			provider_tool = str(raw_node.get("provider_tool") or "").strip()
			if not artifact_type or not target_tools or not provider_tool:
				return self._invalid_plan("Planner node is missing artifact_type, target_tools, or provider_tool")
			for target_tool in target_tools:
				if (target_tool, artifact_type) not in contracts_by_key:
					return self._invalid_plan("Planner targeted a tool/artifact pair that does not accept that context")
			provider = self._provider_by_name(artifact_type, provider_tool, providers_by_artifact, scope=scope)
			if not provider:
				scope_exclusions = self._provider_scope_exclusions(
					artifact_type,
					providers_by_artifact,
					scope,
					provider_tool=provider_tool,
				)
				if scope_exclusions:
					return self._invalid_plan(
						"Planner selected a provider that cannot satisfy trusted scope: "
						f"{scope_exclusions[0]['scope_mismatch_reason']}"
					)
				return self._invalid_plan("Planner selected an unavailable provider")
			if artifact_type == "evidence_chunks" and not scope.has_scope():
				return EvidencePlan(status="scope_required", planning_mode="hybrid_llm_validated")
			if artifact_type == "evidence_chunks" and not self._has_executable_evidence_scope(scope):
				return EvidencePlan(status="evidence_unavailable", planning_mode="hybrid_llm_validated")
			budget = self._budget_from_payload(raw_node.get("budget"), [contracts_by_key[(target, artifact_type)] for target in target_tools])
			if budget is None:
				return EvidencePlan(
					status="budget_exceeded",
					planning_mode="hybrid_llm_validated",
					warnings=[{
						"code": "EVIDENCE_BUDGET_EXCEEDED",
						"message": "Evidence planner requested a budget above the tool contract",
						"stage": "evidence_planning",
						"severity": "warning",
					}],
				)
			nodes.append(EvidencePlanNode(
				node_id=f"ev_{uuid.uuid4().hex[:12]}",
				artifact_type=artifact_type,
				provider_tool=provider["name"],
				source=provider["source"],
				required=False,
				target_tools=target_tools,
				query=str(raw_node.get("query") or query).strip()[:1000],
				scope=scope,
				budget=budget,
				**self._sufficiency_from_payload(raw_node, [
					contracts_by_key[(target, artifact_type)] for target in target_tools
				], budget=budget),
				confidence=self._bounded_confidence(raw_node.get("confidence")),
				reason=str(raw_node.get("reason") or "Optional evidence was useful for the selected scoped tool"),
			))
		if not nodes:
			return EvidencePlan(status="no_evidence_needed", planning_mode="hybrid_llm_validated")
		nodes = self._dedupe_nodes(nodes)
		if len(nodes) > self.max_provider_calls:
			return EvidencePlan(status="policy_blocked", planning_mode="hybrid_llm_validated")
		return EvidencePlan(
			status="planned",
			planning_mode="hybrid_llm_validated",
			nodes=nodes,
			reasons=[str(payload.get("reason") or "Optional evidence planned by contract-bound LLM")],
		)

	def _consumer_contracts(
		self,
		tool_calls: list[dict],
		metadata_by_name: dict[str, dict[str, Any]],
		providers_by_artifact: dict[str, list[dict[str, Any]]],
	) -> list[dict[str, Any]]:
		contracts: list[dict[str, Any]] = []
		for call in tool_calls:
			name = str(call.get("name") or "").strip()
			metadata = metadata_by_name.get(name) or {}
			required = {
				artifact
				for artifact in self._as_list(metadata.get("requires"))
				if artifact not in _INTRINSIC_CONTEXT_ARTIFACTS
			}
			accepted = {
				artifact: contract
				for artifact, contract in self._accepted_context(metadata).items()
				if artifact not in _INTRINSIC_CONTEXT_ARTIFACTS
			}
			for artifact_type in sorted(required | set(accepted.keys())):
				contracts.append({
					"target_tool": name,
					"artifact_type": artifact_type,
					"required": artifact_type in required,
					"contract": accepted.get(artifact_type) or {},
				})
		return contracts

	def _providers_by_artifact(self, tools: list[Any], mcp_context: Any) -> dict[str, list[dict[str, Any]]]:
		policy = getattr(mcp_context, "policy", None)
		blocked = set(getattr(policy, "blocked_tools", None) or [])
		providers: dict[str, list[dict[str, Any]]] = {}
		for tool in tools:
			name = str(getattr(tool, "name", "") or "").strip()
			if not name:
				continue
			if name in blocked:
				continue
			metadata = self._tool_metadata(tool)
			side_effect = str(metadata.get("side_effect") or "").lower()
			if side_effect and side_effect not in {"none", "read", "external_read"}:
				continue
			for artifact_type in self._as_list(metadata.get("provides")):
				providers.setdefault(artifact_type, []).append({
					"name": name,
					"metadata": metadata,
					"source": self._source_for_provider(metadata, artifact_type, name),
				})
		return providers

	def _node_from_contract(
		self,
		contract: dict[str, Any],
		provider: dict[str, Any],
		*,
		query: str,
		scope: EvidenceScope,
		required: bool,
	) -> EvidencePlanNode:
		return EvidencePlanNode(
			node_id=f"ev_{uuid.uuid4().hex[:12]}",
			artifact_type=contract["artifact_type"],
			provider_tool=provider["name"],
			source=provider["source"],
			required=required,
			target_tools=[contract["target_tool"]],
			query=query[:1000],
			scope=scope,
			budget=self._budget_from_contract(contract),
			**self._sufficiency_from_contract(contract, required=required),
			confidence=1.0,
			reason="Required artifact declared by selected tool contract" if required else "Optional scoped artifact accepted by selected tool contract",
		)

	def _trusted_scope(self, mcp_context: Any) -> EvidenceScope:
		request = getattr(mcp_context, "request", None)
		filters = request_filters(request)
		scope_source = str((getattr(request, "metadata", None) or {}).get("document_scope_origin") or "request_filters")
		if "document_ids" in filters and filters.get("document_ids") == []:
			return EvidenceScope(explicit_empty_document_scope=True, scope_source=scope_source)
		document_ids = self._normalize_list(filters.get("document_ids"))
		document_id = str(filters.get("document_id") or "").strip() or None
		project_id = str(filters.get("project_id") or "").strip() or None
		if document_id or document_ids or project_id:
			return EvidenceScope(document_id=document_id, document_ids=document_ids, project_id=project_id, scope_source=scope_source)

		active_focus = (getattr(mcp_context, "memory", {}) or {}).get("active_focus")
		if isinstance(active_focus, dict):
			focus_type = active_focus.get("focus_type")
			focus_project = str(active_focus.get("project_id") or "").strip() or None
			if focus_type == "document":
				focus_doc = str(active_focus.get("document_id") or "").strip()
				if focus_doc:
					return EvidenceScope(document_id=focus_doc, project_id=focus_project, scope_source=str(active_focus.get("source") or "active_focus"))
			if focus_type == "multi_document":
				focus_docs = self._normalize_list(active_focus.get("document_ids"))
				if focus_docs:
					return EvidenceScope(document_ids=focus_docs, project_id=focus_project, scope_source=str(active_focus.get("source") or "active_focus"))
			if focus_type == "project" and focus_project:
				focus_docs = self._normalize_list(active_focus.get("document_ids"))
				return EvidenceScope(document_ids=focus_docs, project_id=focus_project, scope_source=str(active_focus.get("source") or "active_focus"))
		return EvidenceScope(scope_source="none")

	@staticmethod
	def _has_executable_evidence_scope(scope: EvidenceScope) -> bool:
		"""Return True only when a provider call can retrieve real evidence."""
		return bool(scope.document_id or scope.document_ids or scope.project_id)

	def _budget_from_contract(self, contract: dict[str, Any]) -> EvidenceBudget:
		payload = contract.get("contract") or {}
		return EvidenceBudget(
			max_items=self._positive_int(payload.get("max_items"), self.default_budget.max_items),
			max_tokens=self._positive_int(payload.get("max_tokens"), self.default_budget.max_tokens),
			timeout_ms=self.default_budget.timeout_ms,
		)

	def _budget_from_payload(self, payload: Any, contracts: list[dict[str, Any]]) -> EvidenceBudget | None:
		if not isinstance(payload, dict):
			payload = {}
		max_items = self._positive_int(payload.get("max_items"), self.default_budget.max_items)
		max_tokens = self._positive_int(payload.get("max_tokens"), self.default_budget.max_tokens)
		timeout_ms = self._positive_int(payload.get("timeout_ms"), self.default_budget.timeout_ms)
		for contract in contracts:
			contract_budget = self._budget_from_contract(contract)
			if max_items > contract_budget.max_items or max_tokens > contract_budget.max_tokens:
				return None
		return EvidenceBudget(max_items=max_items, max_tokens=max_tokens, timeout_ms=timeout_ms)

	def _sufficiency_from_contract(self, contract: dict[str, Any], *, required: bool) -> dict[str, Any]:
		payload = contract.get("contract") or {}
		default_min_items = 1 if contract.get("artifact_type") == "evidence_chunks" else 0
		return {
			"min_items": self._bounded_int(payload.get("min_items"), default_min_items, minimum=0, maximum=25),
			"requires_citations": bool(payload.get("requires_citations", False)),
			"on_insufficient": self._on_insufficient(payload.get("on_insufficient"), "block" if required else "degrade"),
		}

	def _sufficiency_from_payload(
		self,
		payload: Any,
		contracts: list[dict[str, Any]],
		*,
		budget: EvidenceBudget,
	) -> dict[str, Any]:
		raw = payload if isinstance(payload, dict) else {}
		raw_sufficiency = raw.get("sufficiency") if isinstance(raw.get("sufficiency"), dict) else raw
		contract_values = [self._sufficiency_from_contract(contract, required=False) for contract in contracts]
		default_min_items = max([value["min_items"] for value in contract_values], default=1)
		min_items = self._bounded_int(raw_sufficiency.get("min_items"), default_min_items, minimum=0, maximum=budget.max_items)
		requires_citations = any(value["requires_citations"] for value in contract_values) or bool(
			raw_sufficiency.get("requires_citations", False))
		on_insufficient = self._on_insufficient(
			raw_sufficiency.get("on_insufficient"),
			self._strongest_on_insufficient([value["on_insufficient"] for value in contract_values] or ["degrade"]),
		)
		return {
			"min_items": min_items,
			"requires_citations": requires_citations,
			"on_insufficient": on_insufficient,
		}

	def _select_provider(
		self,
		artifact_type: str,
		providers_by_artifact: dict[str, list[dict[str, Any]]],
		*,
		scope: EvidenceScope | None = None,
	) -> dict[str, Any] | None:
		providers = list(providers_by_artifact.get(artifact_type) or [])
		if not providers:
			return None
		providers.sort(key=lambda provider: 0 if provider["source"] == "uploaded_documents" else 1)
		for provider in providers:
			if self._provider_supports_scope(provider, artifact_type, scope):
				return provider
		return None

	@staticmethod
	def _matching_node(nodes: list[EvidencePlanNode], artifact_type: str, provider_tool: str) -> EvidencePlanNode | None:
		for node in nodes:
			if node.artifact_type == artifact_type and node.provider_tool == provider_tool:
				return node
		return None

	def _dedupe_nodes(self, nodes: list[EvidencePlanNode]) -> list[EvidencePlanNode]:
		merged: list[EvidencePlanNode] = []
		for node in nodes:
			existing = self._matching_planned_node(merged, node)
			if not existing:
				merged.append(node)
				continue
			for target_tool in node.target_tools:
				if target_tool not in existing.target_tools:
					existing.target_tools.append(target_tool)
			existing.required = existing.required or node.required
			existing.query = self._merge_queries(existing.query, node.query)
			existing.budget = EvidenceBudget(
				max_items=max(existing.budget.max_items, node.budget.max_items),
				max_tokens=max(existing.budget.max_tokens, node.budget.max_tokens),
				timeout_ms=max(existing.budget.timeout_ms, node.budget.timeout_ms),
			)
			existing.min_items = max(existing.min_items, node.min_items)
			existing.requires_citations = existing.requires_citations or node.requires_citations
			existing.on_insufficient = self._strongest_on_insufficient([
				existing.on_insufficient,
				node.on_insufficient,
			])
		return merged

	@staticmethod
	def _matching_planned_node(nodes: list[EvidencePlanNode], node: EvidencePlanNode) -> EvidencePlanNode | None:
		for existing in nodes:
			if (
				existing.artifact_type == node.artifact_type
				and existing.provider_tool == node.provider_tool
				and existing.source == node.source
				and existing.scope.model_dump() == node.scope.model_dump()
			):
				return existing
		return None

	@staticmethod
	def _merge_queries(left: str, right: str) -> str:
		left_text = str(left or "").strip()
		right_text = str(right or "").strip()
		if not right_text or right_text == left_text or right_text in left_text:
			return left_text[:1000]
		if not left_text:
			return right_text[:1000]
		return f"{left_text}\nAdditional evidence focus: {right_text}"[:1000]

	def _provider_by_name(
		self,
		artifact_type: str,
		provider_tool: str,
		providers_by_artifact: dict[str, list[dict[str, Any]]],
		*,
		scope: EvidenceScope | None = None,
	) -> dict[str, Any] | None:
		for provider in providers_by_artifact.get(artifact_type) or []:
			if provider["name"] == provider_tool and self._provider_supports_scope(provider, artifact_type, scope):
				return provider
		return None

	def _provider_unavailable_block(
		self,
		contract: dict[str, Any],
		providers_by_artifact: dict[str, list[dict[str, Any]]],
		scope: EvidenceScope,
	) -> dict[str, Any]:
		block = {
			"artifact_type": contract["artifact_type"],
			"target_tool": contract["target_tool"],
			"reason": "provider_unavailable",
		}
		exclusions = self._provider_scope_exclusions(contract["artifact_type"], providers_by_artifact, scope)
		if exclusions:
			block["reason"] = "provider_scope_unsupported"
			block["excluded_providers"] = exclusions
		return block

	def _provider_scope_exclusions(
		self,
		artifact_type: str,
		providers_by_artifact: dict[str, list[dict[str, Any]]],
		scope: EvidenceScope | None,
		*,
		provider_tool: str | None = None,
	) -> list[dict[str, Any]]:
		exclusions = []
		for provider in providers_by_artifact.get(artifact_type) or []:
			if provider_tool and provider["name"] != provider_tool:
				continue
			reason = self._provider_scope_mismatch_reason(provider, artifact_type, scope)
			if reason:
				logger.debug(
					"Evidence provider excluded for trusted scope",
					provider_tool=provider["name"],
					artifact_type=artifact_type,
					source=provider["source"],
					scope_mismatch_reason=reason,
				)
				exclusions.append({
					"provider_tool": provider["name"],
					"source": provider["source"],
					"scope_mismatch_reason": reason,
				})
		return exclusions

	def _provider_supports_scope(
		self,
		provider: dict[str, Any],
		artifact_type: str,
		scope: EvidenceScope | None,
	) -> bool:
		return self._provider_scope_mismatch_reason(provider, artifact_type, scope) is None

	def _provider_scope_mismatch_reason(
		self,
		provider: dict[str, Any],
		artifact_type: str,
		scope: EvidenceScope | None,
	) -> str | None:
		if artifact_type != "evidence_chunks" or scope is None or not scope.has_scope():
			return None
		fields = self._provider_input_fields(provider)
		if not fields:
			return "missing_input_schema_properties"
		if scope.project_id and "project_id" not in fields:
			return "missing_project_id_field"
		if scope.explicit_empty_document_scope:
			return None if "document_ids" in fields else "missing_document_ids_field"
		if scope.document_ids:
			if "document_ids" in fields:
				return None
			if len(scope.document_ids) == 1 and "document_id" in fields:
				return None
			return "missing_document_ids_field"
		if scope.document_id:
			return None if ("document_id" in fields or "document_ids" in fields) else "missing_document_id_field"
		return None

	@staticmethod
	def _provider_input_fields(provider: dict[str, Any]) -> set[str]:
		schema = (provider.get("metadata") or {}).get("input_schema") or {}
		properties = schema.get("properties") if isinstance(schema, dict) else {}
		if not isinstance(properties, dict):
			return set()
		return {str(key) for key in properties.keys()}

	@staticmethod
	def _tool_metadata(tool: Any) -> dict[str, Any]:
		metadata = getattr(tool, "metadata", None) or {}
		return metadata.get("mcp_tool", {}) or {}

	@staticmethod
	def _accepted_context(metadata: dict[str, Any]) -> dict[str, dict[str, Any]]:
		input_contract = metadata.get("input_contract") or {}
		accepted = input_contract.get("accepted_context") or {}
		return accepted if isinstance(accepted, dict) else {}

	@staticmethod
	def _as_list(value: Any) -> list[str]:
		if not value:
			return []
		if isinstance(value, str):
			return [value]
		try:
			return [str(item) for item in value if item]
		except TypeError:
			return []

	@staticmethod
	def _normalize_list(value: Any) -> list[str]:
		items = value if isinstance(value, list) else ([value] if value else [])
		result = []
		seen = set()
		for item in items:
			text = str(item or "").strip()
			if not text or text in seen:
				continue
			seen.add(text)
			result.append(text)
		return result

	def _document_filenames(self, request: Any, *, limit: int) -> list[str]:
		return self._normalize_list(getattr(request, "document_filenames", None))[:limit]

	def _source_catalog(self, providers_by_artifact: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
		catalog = []
		for artifact_type, providers in providers_by_artifact.items():
			for provider in providers:
				metadata = provider["metadata"]
				catalog.append({
					"artifact_type": artifact_type,
					"provider_tool": provider["name"],
					"source": provider["source"],
					"side_effect": metadata.get("side_effect"),
					"selection_hint": metadata.get("selection_hint"),
				})
		return catalog

	@staticmethod
	def _source_for_provider(metadata: dict[str, Any], artifact_type: str, fallback: str) -> str:
		spec = (metadata.get("output_artifacts") or {}).get(artifact_type) or {}
		return str(spec.get("source_id") or spec.get("source") or ("uploaded_documents" if artifact_type == "evidence_chunks" else fallback))

	@staticmethod
	def _positive_int(value: Any, default: int) -> int:
		try:
			parsed = int(value)
		except (TypeError, ValueError):
			return default
		return parsed if parsed > 0 else default

	@staticmethod
	def _bounded_int(value: Any, default: int, *, minimum: int, maximum: int) -> int:
		try:
			parsed = int(value)
		except (TypeError, ValueError):
			parsed = default
		return max(minimum, min(maximum, parsed))

	@staticmethod
	def _on_insufficient(value: Any, default: str) -> str:
		text = str(value or "").strip()
		return text if text in {"degrade", "block", "clarify"} else default

	@staticmethod
	def _strongest_on_insufficient(values: list[str]) -> str:
		rank = {"degrade": 0, "clarify": 1, "block": 2}
		return max((value for value in values if value in rank), key=lambda value: rank[value], default="degrade")

	@staticmethod
	def _bounded_confidence(value: Any) -> float:
		try:
			return max(0.0, min(1.0, float(value)))
		except (TypeError, ValueError):
			return 0.0

	def _bounded_timeout(self, deadline: float | None) -> float | None:
		if deadline is None:
			return self.timeout_seconds
		remaining = max(0.0, deadline - time.monotonic())
		if remaining < 0.5:
			return None
		return min(self.timeout_seconds, remaining)

	@staticmethod
	def _invalid_plan(reason: str) -> EvidencePlan:
		return EvidencePlan(
			status="planner_invalid",
			planning_mode="hybrid_llm_validated",
			warnings=[{
				"code": "EVIDENCE_PLANNER_INVALID",
				"message": reason,
				"stage": "evidence_planning",
				"severity": "warning",
			}],
			reasons=[reason],
		)

	@staticmethod
	def _policy_allows_provider_count(mcp_context: Any, selected_count: int, provider_count: int) -> bool:
		policy = getattr(mcp_context, "policy", None)
		max_tool_calls = getattr(policy, "max_tool_calls", None) if policy else None
		if max_tool_calls is None:
			return True
		try:
			return selected_count + provider_count <= int(max_tool_calls)
		except (TypeError, ValueError):
			return True

	@staticmethod
	def _provider_insertions_needed(nodes: list[EvidencePlanNode], tool_calls: list[dict]) -> int:
		selected_names = {str(call.get("name") or "").strip() for call in tool_calls}
		provider_names = {node.provider_tool for node in nodes if node.provider_tool}
		return len(provider_names - selected_names)

	@staticmethod
	def _policy_blocked_plan(reason: str) -> EvidencePlan:
		return EvidencePlan(
			status="policy_blocked",
			planning_mode="deterministic_contract",
			blocked=[{"reason": "max_tool_calls_exceeded"}],
			warnings=[{
				"code": "EVIDENCE_POLICY_BLOCKED",
				"message": reason,
				"stage": "evidence_planning",
				"severity": "warning",
			}],
			reasons=[reason],
		)


_EVIDENCE_PLANNER_SYSTEM_PROMPT = """You plan whether selected tools should receive optional evidence.
Return strict JSON only. Do not include markdown.

Rules:
- Use only providers listed in source_catalog.
- Use only artifacts accepted by selected_optional_consumers.
- Do not invent document IDs, project IDs, matter IDs, or providers.
- document_filenames are human labels only. They can help judge relevance, but they are not retrieval scope.
- If trusted_scope.has_scope is false, do not choose uploaded document evidence.
- Prefer no_evidence_needed for general knowledge/research questions where scoped evidence would distract.
- Choose use_evidence only when scoped evidence is clearly useful for the selected tool.

JSON shape:
{
  "decision": "use_evidence|no_evidence_needed|clarification_required|source_unavailable|unsupported_request",
  "reason": "short response-safe reason",
  "nodes": [
    {
      "artifact_type": "evidence_chunks",
      "provider_tool": "provider name from source_catalog",
      "target_tools": ["selected consumer tool name"],
      "query": "provider retrieval query",
      "budget": {"max_items": 12, "max_tokens": 6000, "timeout_ms": 8000},
      "sufficiency": {"min_items": 1, "requires_citations": false, "on_insufficient": "degrade|block|clarify"},
      "confidence": 0.0,
      "reason": "short node reason"
    }
  ]
}
"""
