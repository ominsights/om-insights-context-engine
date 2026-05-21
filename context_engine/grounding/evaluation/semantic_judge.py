"""Async semantic grounding evaluation hook.

This hook is observation-only. It runs after the user response is already built
and writes telemetry to eval_events; it never mutates or blocks the response.
"""

import asyncio
import json
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from context_engine.grounding.evaluation.models import EvalEvent, SemanticGroundingJudgeResult
from context_engine.grounding.evaluation.protocols import EvalEventStoreProtocol
from context_engine.grounding.evidence_extractor import GroundingEvidenceExtractor
from context_engine.grounding.models import GroundingGuardResult, GroundingMode
from context_engine.pipeline.executors.post_llm.protocols import PostTurnHookProtocol
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine.eval.semantic_grounding")

_SYSTEM_PROMPT=(
	"You are a strict legal-document grounding evaluator. Compare the final answer only against "
	"the provided evidence. Return JSON only. Do not add prose. Mark unsupported factual claims "
	"even when the answer sounds plausible. If the evidence is insufficient to judge, return "
	"inconclusive."
)


class SemanticGroundingEvalHook(PostTurnHookProtocol):
	"""Fire-and-forget semantic grounding judge for opted-in document-grounded turns."""

	_ALLOWED_VERDICTS={"grounded", "partially_grounded", "ungrounded", "inconclusive"}

	def __init__(
		self,
		*,
		event_store: EvalEventStoreProtocol,
		llm_model: Any,
		enabled: bool = False,
		mode: str = "observe",
		require_policy_opt_in: bool = True,
		timeout_seconds: float = 3.0,
		max_evidence_chars: int = 12000,
		max_answer_chars: int = 8000,
		max_unsupported_claims: int = 8,
		evidence_extractor: Optional[GroundingEvidenceExtractor] = None,
	):
		self.event_store=event_store
		self.llm_model=llm_model
		self.enabled=self._coerce_bool(enabled, default=False)
		self.mode=(mode or "observe").strip().lower()
		self.require_policy_opt_in=self._coerce_bool(require_policy_opt_in, default=True)
		self.timeout_seconds=max(0.001, float(timeout_seconds or 3.0))
		self.max_evidence_chars=max(1000, int(max_evidence_chars or 12000))
		self.max_answer_chars=max(1000, int(max_answer_chars or 8000))
		self.max_unsupported_claims=max(1, int(max_unsupported_claims or 8))
		self.evidence_extractor=evidence_extractor or GroundingEvidenceExtractor(max_evidence_chars=self.max_evidence_chars)

	async def handle(self, *, event_name: str, payload: Dict[str, Any]) -> None:
		"""Run the semantic judge only for gated document-grounded miss-path turns."""
		payload=payload or {}
		if not self._should_run(event_name=event_name, payload=payload):
			return

		evidence=self.evidence_extractor.extract(
			payload.get("tool_results") or [],
			tool_stage_summary=payload.get("tool_stage"),
			request_filters=payload.get("filters"),
		)
		if evidence.usable_evidence_count <= 0:
			return

		start=time.perf_counter()
		try:
			result=await self._judge(payload=payload, evidence_text=evidence.evidence_text)
		except asyncio.TimeoutError:
			result=SemanticGroundingJudgeResult(
				verdict="inconclusive",
				model_label=self._model_label(),
				error="timeout",
			)
		except Exception as e:
			result=SemanticGroundingJudgeResult(
				verdict="inconclusive",
				model_label=self._model_label(),
				error=f"{type(e).__name__}: {e}",
			)
		result.latency_ms=round((time.perf_counter() - start) * 1000, 2)
		await self._write_event(payload=payload, result=result, evidence=evidence)

	def _should_run(self, *, event_name: str, payload: Dict[str, Any]) -> bool:
		if not self.enabled or self.mode != "observe":
			return False
		if event_name != "turn_completed":
			return False
		if self._is_cache_hit(payload):
			return False
		if self.require_policy_opt_in and self._semantic_policy(payload) != "observe":
			return False
		guard_result=self._guard_result(payload.get("grounding_guard_result"), payload.get("context_strategy"))
		return bool(guard_result and guard_result.grounding_mode == GroundingMode.DOCUMENT_GROUNDED)

	async def _judge(self, *, payload: Dict[str, Any], evidence_text: str) -> SemanticGroundingJudgeResult:
		answer=str(payload.get("response_text") or "")[:self.max_answer_chars]
		input_payload={
			"query": str(payload.get("query") or ""),
			"answer": answer,
			"evidence": str(evidence_text or "")[:self.max_evidence_chars],
			"output_schema": {
				"verdict": "grounded|partially_grounded|ungrounded|inconclusive",
				"confidence": "number between 0 and 1",
				"supported_claim_count": "integer",
				"unsupported_claims": [
					{"claim": "short unsupported answer claim", "reason": "why evidence does not support it"}
				],
				"evidence_gaps": ["short missing evidence item"],
			},
		}
		messages=[
			SystemMessage(content=_SYSTEM_PROMPT),
			HumanMessage(content=json.dumps(input_payload, ensure_ascii=True)),
		]
		response=await asyncio.wait_for(self._invoke_llm(messages), timeout=self.timeout_seconds)
		content=getattr(response, "content", response)
		if isinstance(content, dict):
			payload_dict=content
		elif isinstance(content, str):
			payload_dict=json.loads(self._strict_json_text(content))
		else:
			raise ValueError("semantic judge response must be JSON text or object")
		return self._normalize_result(payload_dict)

	async def _invoke_llm(self, messages: List[Any]) -> Any:
		if hasattr(self.llm_model, "ainvoke"):
			return await self.llm_model.ainvoke(messages)
		return await asyncio.to_thread(self.llm_model.invoke, messages)

	def _normalize_result(self, payload: Dict[str, Any]) -> SemanticGroundingJudgeResult:
		if not isinstance(payload, dict):
			raise ValueError("semantic judge JSON must be an object")
		verdict=str(payload.get("verdict") or "inconclusive").strip().lower()
		if verdict not in self._ALLOWED_VERDICTS:
			verdict="inconclusive"
		confidence=self._bounded_float(payload.get("confidence"))
		return SemanticGroundingJudgeResult(
			verdict=verdict,  # type: ignore[arg-type]
			confidence=confidence,
			supported_claim_count=max(0, int(payload.get("supported_claim_count") or 0)),
			unsupported_claims=self._dict_list(payload.get("unsupported_claims"))[:self.max_unsupported_claims],
			evidence_gaps=self._string_list(payload.get("evidence_gaps"))[:self.max_unsupported_claims],
			model_label=self._model_label(),
		)

	async def _write_event(
		self,
		*,
		payload: Dict[str, Any],
		result: SemanticGroundingJudgeResult,
		evidence: Any,
	) -> None:
		try:
			context_strategy=dict(payload.get("context_strategy") or {})
			actual=dict(context_strategy.get("actual") or {})
			filters=dict(payload.get("filters") or {})
			tool_stage=dict(payload.get("tool_stage") or {})
			event=EvalEvent(
				event_name="turn_completed",
				grounding_type="semantic",
				request_id=payload.get("request_id"),
				trace_id=payload.get("trace_id"),
				business_id=payload.get("business_id"),
				session_id=payload.get("session_id"),
				conversation_id=payload.get("conversation_id"),
				user_id=payload.get("user_id"),
				request_scope={
					"business_id": payload.get("business_id"),
					"session_id": payload.get("session_id"),
					"project_id": filters.get("project_id"),
					"document_id": filters.get("document_id"),
					"document_ids": filters.get("document_ids"),
					"filters": filters,
				},
				query_type=payload.get("query_type") or actual.get("query_type"),
				response_mode=payload.get("response_mode"),
				document_scoped=bool(payload.get("document_scoped", False)),
				document_ids=self._string_list(payload.get("document_ids") or evidence.document_ids),
				document_filenames=self._string_list(payload.get("document_filenames")),
				cache_tier=payload.get("cache_tier") or actual.get("cache_tier"),
				guard_result=self._guard_result(payload.get("grounding_guard_result"), context_strategy),
				semantic_judge=result,
				context_strategy_actual=actual,
				evidence_counts={
					"tool_result_count": int(evidence.tool_result_count),
					"usable_evidence_count": int(evidence.usable_evidence_count),
				},
				evidence_refs={
					"document_ids": self._string_list(evidence.document_ids)[:20],
					"project_ids": self._string_list(evidence.project_ids)[:10],
					"source_ids": self._string_list(evidence.source_ids)[:20],
				},
				tools={
					"active_tools": list(payload.get("active_tools") or []),
					"selected_tools": list(tool_stage.get("selected_tools") or []),
					"auto_inserted_tools": list(tool_stage.get("auto_inserted_tools") or []),
					"executed_tools": self._string_list(evidence.executed_tools),
					"empty_tools": list(tool_stage.get("tools_empty_result") or []),
					"selection_source": tool_stage.get("tool_selection_source", "none"),
					"retrieval_recovery_used": bool(tool_stage.get("retrieval_recovery_used", False)),
				},
				kb_entry_ids=self._string_list(payload.get("kb_entry_ids")),
				kb_refinement={
					"triggered": bool(payload.get("kb_refinement_triggered", False)),
					"accepted": bool(payload.get("kb_refinement_accepted", False)),
				},
				token_usage=dict(payload.get("token_usage_by_pass") or payload.get("token_usage") or {}),
				persistence={
					"status": payload.get("persistence_status"),
					"mode": payload.get("persistence_mode"),
					"result": dict(payload.get("persistence_result") or {}),
				},
				answer_text=str(payload.get("response_text") or "")[:self.max_answer_chars],
				evidence_excerpt=str(evidence.evidence_text or "")[:500] or None,
				created_at=datetime.now(timezone.utc),
			)
			await self.event_store.write_event(event)
		except Exception as e:
			logger.warning(
				f"Semantic grounding event write failed open: {e}",
				event="semantic_grounding_event_failed",
				request_id=payload.get("request_id"),
				business_id=payload.get("business_id"),
				session_id=payload.get("session_id"),
				error_type=type(e).__name__,
			)

	def _semantic_policy(self, payload: Dict[str, Any]) -> Optional[str]:
		policy=payload.get("execution_policy")
		if not isinstance(policy, dict):
			metadata=payload.get("metadata")
			if isinstance(metadata, dict):
				policy=metadata.get("execution_policy")
		if not isinstance(policy, dict):
			return None
		value=policy.get("semantic_grounding_mode")
		return str(value).strip().lower() if value is not None else None

	@staticmethod
	def _is_cache_hit(payload: Dict[str, Any]) -> bool:
		if payload.get("event_name") == "cache_hit_served":
			return True
		if payload.get("cache_tier"):
			return True
		context_strategy=payload.get("context_strategy")
		actual=context_strategy.get("actual") if isinstance(context_strategy, dict) else {}
		return bool(isinstance(actual, dict) and actual.get("cache_hit"))

	@staticmethod
	def _guard_result(explicit: Any, context_strategy: Any) -> Optional[GroundingGuardResult]:
		if isinstance(explicit, GroundingGuardResult):
			return explicit
		if isinstance(explicit, dict):
			try:
				return GroundingGuardResult(**explicit)
			except Exception:
				return None
		actual=context_strategy.get("actual") if isinstance(context_strategy, dict) else {}
		required=(
			"grounding_mode",
			"grounding_passed",
			"grounding_action",
			"grounding_reason",
			"guard_schema_version",
		)
		if isinstance(actual, dict) and all(actual.get(key) is not None for key in required):
			try:
				return GroundingGuardResult(
					grounding_mode=actual.get("grounding_mode"),
					grounding_passed=actual.get("grounding_passed"),
					grounding_action=actual.get("grounding_action"),
					grounding_reason=actual.get("grounding_reason"),
					guard_schema_version=actual.get("guard_schema_version"),
				)
			except Exception:
				return None
		return None

	@staticmethod
	def _strict_json_text(content: str) -> str:
		text=content.strip()
		if not text.startswith("```"):
			return text
		lines=text.splitlines()
		if len(lines) < 3 or not lines[0].strip().startswith("```") or lines[-1].strip() != "```":
			return text
		language=lines[0].strip()[3:].strip().lower()
		if language and language != "json":
			return text
		return "\n".join(lines[1:-1]).strip()

	@staticmethod
	def _bounded_float(value: Any) -> Optional[float]:
		try:
			number=float(value)
		except (TypeError, ValueError):
			return None
		return max(0.0, min(1.0, number))

	@staticmethod
	def _dict_list(value: Any) -> List[Dict[str, Any]]:
		if not isinstance(value, list):
			return []
		items=[]
		for item in value:
			if isinstance(item, dict):
				items.append({str(key): str(val)[:500] for key, val in item.items() if val is not None})
			elif item:
				items.append({"claim": str(item)[:500]})
		return items

	@staticmethod
	def _string_list(value: Any) -> List[str]:
		values=value if isinstance(value, list) else [value] if value is not None else []
		seen=set()
		clean=[]
		for item in values:
			text=str(item).strip()
			if text and text not in seen:
				seen.add(text)
				clean.append(text)
		return clean

	def _model_label(self) -> str:
		for name in ("model_name", "model_id", "model", "deployment_name"):
			value=getattr(self.llm_model, name, None)
			if value:
				return str(value)
		return self.llm_model.__class__.__name__

	@staticmethod
	def _coerce_bool(value: Any, *, default: bool) -> bool:
		if isinstance(value, bool):
			return value
		if value is None:
			return default
		text=str(value).strip().lower()
		if text in {"1", "true", "yes", "on"}:
			return True
		if text in {"0", "false", "no", "off"}:
			return False
		return default
