# context_engine/fusion/context_plan_refiner.py
"""
Optional LLM refinement for ContextPlan.

The deterministic detector remains the authority for pre-load decisions. This
refiner runs only after session memory is loaded and only for ambiguous queries,
returning a safer effective query and downstream strategy hints.
"""

import asyncio
import json
import re
from typing import Any, List, Optional

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from context_engine.models.context_strategy import (ActiveFocus, ContextPlan, ContextPlanRefinement,
													QueryType)
from context_engine.observability.safe_payloads import text_log_meta
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine.context-plan-refiner")

_ALLOWED_QUERY_TYPES: set[str]={"factual", "analytical", "comparative", "generative", "follow_up", "conversational", "unknown"}
_ALLOWED_LAYOUT_HINTS: set[str]={"standard", "evidence_first", "brief_plus_evidence", "minimal"}

_SYSTEM_PROMPT=("You refine a context plan for a professional intelligence platform.\n\n"
				"Input includes the user's latest query, the deterministic plan, and short session context.\n"
				"Your job is to make ambiguous references explicit for downstream retrieval and response planning.\n\n"
				"Rules:\n"
				"- Return valid JSON only.\n"
				"- Preserve the user's intent. Do not add facts, names, dates, files, or entities not present in the provided context.\n"
				"- If the query is already clear, keep effective_query close to the original.\n"
				"- When the user refers to prior reviewed material, fold the relevant document names, parties, or entities from context into the effective_query so downstream retrieval can recover the right evidence.\n"
				"- When ACTIVE FOCUS is present with high confidence, treat it as the default anchor for referential phrases like this, that, same one, or this case unless other provided context clearly overrides it.\n"
				"- If the request depends on multiple prior documents, make that multi-document scope explicit instead of collapsing to one record.\n"
				"- Handle regional/non-native English phrasing conservatively; clarify wording without changing the task.\n"
				"- Use neutral, vertical-agnostic wording: item, record, document, output, format, prior discussion.\n"
				"- Do not include chain-of-thought. The reason must be one short operational sentence.\n\n"
				"JSON schema:\n"
				"{"
				'"effective_query": "self-contained query for downstream tool selection and response", '
				'"confidence": 0.0, '
				'"intent": "factual|analytical|comparative|generative|follow_up|conversational|unknown", '
				'"candidate_kb_needed": false, '
				'"layout_hint": "standard|evidence_first|brief_plus_evidence|minimal", '
				'"reason": "short operational reason"'
				"}")


class ContextPlanRefiner:
	"""
	Refines ContextPlan using a fast LLM only when the deterministic plan asks for it.

	The refiner cannot retroactively load cross-session or KB context. It only
	updates downstream strategy and, when safe, provides an effective query for
	tool selection/search/prompting.
	"""

	def __init__(self, language_model: BaseLanguageModel, *, min_confidence: float = 0.6,
				 max_history_messages: int = 4, timeout_seconds: float = 10.0,
				 max_effective_query_chars: int = 600, ) -> None:
		self.language_model=language_model
		self.min_confidence=min_confidence
		self.max_history_messages=max_history_messages
		self.timeout_seconds=timeout_seconds
		self.max_effective_query_chars=max_effective_query_chars

	async def refine(self, *, request: Any, plan: Optional[ContextPlan],
					 conversation_summary: str = "",
					 recent_messages: Optional[List[BaseMessage]] = None,
					 document_filenames: Optional[List[str]] = None,
					 active_focus: Optional[ActiveFocus] = None, ) -> ContextPlan:
		"""Return a refined ContextPlan, or the original plan with rejection metadata."""
		base_plan=plan or ContextPlan()
		query=getattr(request, "query", "") or ""
		if not base_plan.should_refine_with_llm:
			return base_plan.model_copy(update={"original_query": query, "effective_query": query})

		recent_messages=recent_messages or []
		document_filenames=document_filenames or []
		context_text=self._build_context_text(conversation_summary=conversation_summary,
											 recent_messages=recent_messages,
											 document_filenames=document_filenames,
											 active_focus=active_focus)
		if not context_text.strip():
			return self._reject(base_plan, query, "no_context_for_refinement")

		try:
			refinement=await asyncio.wait_for(
				self._refine_with_llm(query=query, plan=base_plan, context_text=context_text),
				timeout=self.timeout_seconds,
			)
			return self._merge_if_safe(base_plan, query, refinement, context_text)
		except asyncio.TimeoutError:
			logger.warning(f"Context plan refinement timed out after {self.timeout_seconds}s")
			return self._reject(base_plan, query, "timeout")
		except Exception as e:
			logger.warning(f"Context plan refinement failed, using original query: {e}")
			return self._reject(base_plan, query, "refinement_error")

	async def _refine_with_llm(self, *, query: str, plan: ContextPlan, context_text: str) -> ContextPlanRefinement:
		messages: List[BaseMessage]=[
			SystemMessage(content=_SYSTEM_PROMPT),
			SystemMessage(content=(
				"DETERMINISTIC PLAN:\n"
				f"query_type={plan.query_type}\n"
				f"candidate_kb_needed={plan.candidate_kb_needed}\n"
				f"layout_hint={plan.layout_hint}\n"
				f"reasons={', '.join(plan.reasons or [])}\n\n"
				f"SESSION CONTEXT:\n{context_text}"
			)),
			HumanMessage(content=f"Refine this query:\n{query}"),
		]
		if hasattr(self.language_model, "ainvoke"):
			response=await self.language_model.ainvoke(messages)
		else:
			response=await asyncio.to_thread(self.language_model.invoke, messages)
		raw_text=getattr(response, "content", str(response)) or ""
		return self._parse_response(raw_text, fallback_plan=plan, fallback_query=query)

	def _merge_if_safe(self, plan: ContextPlan, original_query: str, refinement: ContextPlanRefinement,
					   context_text: str) -> ContextPlan:
		rejected_reason=self._rejection_reason(plan=plan, original_query=original_query, refinement=refinement,
											   context_text=context_text)
		if rejected_reason:
			return self._reject(plan, original_query, rejected_reason, refinement=refinement)

		reasons=list(plan.reasons or [])
		reasons.append("llm_refinement_applied")
		return plan.model_copy(update={
			"query_type": refinement.intent,
			"candidate_kb_needed": bool(plan.candidate_kb_needed or refinement.candidate_kb_needed),
			"layout_hint": refinement.layout_hint,
			"original_query": original_query,
			"effective_query": refinement.effective_query.strip(),
			"refinement_applied": True,
			"refinement_confidence": refinement.confidence,
			"refinement_intent": refinement.intent,
			"refinement_reason": refinement.reason[:240],
			"refinement_rejected_reason": None,
			"reasons": reasons,
		})

	def _reject(self, plan: ContextPlan, original_query: str, reason: str,
				refinement: Optional[ContextPlanRefinement] = None) -> ContextPlan:
		reasons=list(plan.reasons or [])
		reasons.append(f"llm_refinement_rejected:{reason}")
		return plan.model_copy(update={
			"original_query": original_query,
			"effective_query": original_query,
			"refinement_applied": False,
			"refinement_confidence": refinement.confidence if refinement else None,
			"refinement_intent": refinement.intent if refinement else None,
			"refinement_reason": refinement.reason[:240] if refinement else None,
			"refinement_rejected_reason": reason,
			"reasons": reasons,
		})

	def _rejection_reason(self, *, plan: ContextPlan, original_query: str, refinement: ContextPlanRefinement,
						  context_text: str) -> Optional[str]:
		effective=(refinement.effective_query or "").strip()
		if refinement.confidence < self.min_confidence:
			return "low_confidence"
		if len(effective) < 3:
			return "effective_query_too_short"
		if len(effective) > self.max_effective_query_chars:
			return "effective_query_too_long"
		if not self._is_safe_intent_transition(plan.query_type, refinement.intent):
			return "intent_mismatch"
		new_markers=self._new_entity_markers(effective_query=effective,
											 allowed_text=f"{original_query}\n{context_text}")
		if new_markers:
			return "entity_drift"
		return None

	@staticmethod
	def _is_safe_intent_transition(original: QueryType, refined: QueryType) -> bool:
		"""
		Allow only conservative intent changes from LLM refinement.

		The deterministic detector owns the user's task shape. Refinement can
		clarify ambiguous follow-ups, but it must not silently downgrade a
		generative or comparative request into a different behavior.
		"""
		allowed: dict[QueryType, set[QueryType]]={
			"factual": {"factual", "analytical"},
			"analytical": {"analytical", "factual"},
			"comparative": {"comparative", "analytical"},
			"generative": {"generative"},
			"follow_up": {"follow_up", "factual", "analytical", "comparative", "generative"},
			"conversational": {"conversational", "factual"},
			"unknown": {"factual", "analytical", "comparative", "generative", "follow_up", "conversational", "unknown"},
		}
		return refined in allowed.get(original, {original})

	def _build_context_text(self, *, conversation_summary: str,
							recent_messages: List[BaseMessage],
							document_filenames: List[str],
							active_focus: Optional[ActiveFocus]) -> str:
		parts=[]
		if active_focus:
			focus_lines=[
				f"focus_type={active_focus.focus_type}",
				f"source={active_focus.source}",
				f"confidence={active_focus.confidence:.2f}",
			]
			if active_focus.document_filename:
				focus_lines.append(f"document_filename={active_focus.document_filename}")
			if active_focus.document_id:
				focus_lines.append(f"document_id={active_focus.document_id}")
			if active_focus.document_ids:
				focus_lines.append("document_ids=" + ", ".join(active_focus.document_ids[:5]))
			if active_focus.project_id:
				focus_lines.append(f"project_id={active_focus.project_id}")
			if active_focus.document_filenames:
				focus_lines.append("document_filenames=" + ", ".join(active_focus.document_filenames[:5]))
			if active_focus.labels:
				focus_lines.append("labels=" + ", ".join(active_focus.labels[:5]))
			if active_focus.entity_markers:
				focus_lines.append("entity_markers=" + ", ".join(active_focus.entity_markers[:8]))
			parts.append("ACTIVE FOCUS:\n" + "\n".join(focus_lines))
		if conversation_summary:
			parts.append(f"SUMMARY:\n{conversation_summary[:2400]}")
		if recent_messages:
			trimmed=recent_messages[-self.max_history_messages:]
			history_text="\n".join(
				f"{'User' if getattr(m, 'type', '') == 'human' else 'Assistant'}: {(m.content or '')[:500]}"
				for m in trimmed
				if getattr(m, "content", None)
			)
			if history_text:
				parts.append(f"RECENT MESSAGES:\n{history_text}")
		if document_filenames:
			parts.append(f"DOCUMENT NAMES:\n{', '.join(document_filenames[:15])}")
		return "\n\n".join(parts)

	@staticmethod
	def _parse_response(raw_text: str, *, fallback_plan: ContextPlan, fallback_query: str) -> ContextPlanRefinement:
		try:
			text=(raw_text or "").strip()
			if text.startswith("```"):
				text=text.split("\n", 1)[-1]
			if text.endswith("```"):
				text=text.rsplit("```", 1)[0]
			data=json.loads(text.strip())
		except Exception as e:
			logger.warning("Failed to parse context refinement response",
						   error=str(e), **text_log_meta("raw_refinement", raw_text))
			data={}

		intent=data.get("intent") if data.get("intent") in _ALLOWED_QUERY_TYPES else fallback_plan.query_type
		layout_hint=data.get("layout_hint") if data.get("layout_hint") in _ALLOWED_LAYOUT_HINTS else fallback_plan.layout_hint
		return ContextPlanRefinement(
			effective_query=str(data.get("effective_query") or fallback_query),
			confidence=float(data.get("confidence", 0.0) or 0.0),
			intent=intent,  # type: ignore[arg-type]
			candidate_kb_needed=bool(data.get("candidate_kb_needed", fallback_plan.candidate_kb_needed)),
			layout_hint=layout_hint,  # type: ignore[arg-type]
			reason=str(data.get("reason") or ""),
		)

	@classmethod
	def _new_entity_markers(cls, *, effective_query: str, allowed_text: str) -> set[str]:
		effective_markers=cls._entity_markers(effective_query)
		allowed_markers=cls._entity_markers(allowed_text)
		return effective_markers - allowed_markers

	@staticmethod
	def _entity_markers(text: str) -> set[str]:
		"""Extract high-signal entity markers for drift detection."""
		if not text:
			return set()
		markers=set()
		for filename in re.findall(r"\b[\w.-]+\.(?:pdf|docx|doc|txt|csv|xlsx|md)\b", text, flags=re.I):
			markers.add(filename.lower())
		for quoted in re.findall(r"['\"]([^'\"]{3,80})['\"]", text):
			markers.add(quoted.strip().lower())
		for acronym in re.findall(r"\b[A-Z][A-Z0-9&.-]{1,}\b", text):
			markers.add(acronym.lower())
		for phrase in re.findall(r"\b[A-Z][A-Za-z0-9&.-]+(?:\s+[A-Z][A-Za-z0-9&.-]+){1,4}\b", text):
			normalized=phrase.strip().lower()
			if normalized not in {"the user", "recent messages", "document names"}:
				markers.add(normalized)
		return markers
