# context_engine/pipeline/phases/kb_refinement/default_kb_refinement_phase.py
"""
KB Refinement Phase — constrained Pass 2 formatting.

Pass 1 owns grounded synthesis. Pass 2 is allowed to improve structure and
template conformance, but it must not silently make the answer less faithful
than Pass 1. This phase therefore:

- skips non-text/structured response modes
- selects a bounded subset of KB artifacts with deterministic precedence
- carries forward a bounded evidence reference from Pass 1 tool outputs
- requires structured JSON output from the refinement model
- validates critical facts before accepting the refined text
- fails open to the original Pass 1 response on any degradation
"""

import asyncio
import json
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from context_engine.pipeline.phases.protocols import KBRefinementPhaseProtocol
from context_engine.models.phase_results import LLMResult
from shared_layer.logging import StructuredLogger
from shared_layer.model.kb_contracts import ResolvedKBContext
from shared_layer.utils import estimate_text_tokens

logger=StructuredLogger.get_logger("context-engine.kb-refinement")

_DEFAULT_MIN_RESPONSE_LENGTH=300
_DEFAULT_TEMPLATE_MAX_TOKENS=6000
_DEFAULT_EVIDENCE_MAX_TOKENS=2000
_DEFAULT_MAX_TEMPLATES=1
_DEFAULT_MAX_EXEMPLARS=2
_DEFAULT_MAX_CHECKLISTS=1

_NO_RESULT_PATTERNS=[
	re.compile(pattern, re.IGNORECASE)
	for pattern in [
		r"\bno relevant (information|results|content|evidence)\b",
		r"\bno matching (information|results|records|documents)\b",
		r"\bnot enough information\b",
		r"\bunable to (find|locate|determine)\b",
		r"\bcould(?:\s*not|n't) find\b",
		r"\bI (?:could(?:\s*not|n't)|was unable to) find\b",
	]
]

_AMOUNT_PATTERN=re.compile(r"\b(?:[$€£₹]|USD|EUR|GBP|INR|PKR|BDT|IDR)?\s*\d[\d,]*(?:\.\d+)?(?:\s*%|\spercent)?\b")
_DATE_PATTERNS=[
	re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
	re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
	re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b",
			   re.IGNORECASE),
	re.compile(r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*,?\s+\d{4}\b",
			   re.IGNORECASE),
]
_REFERENCE_PATTERN=re.compile(
	r"\b(?:section|clause|article|annex|appendix|schedule|item|page|record)\s+[A-Za-z0-9][A-Za-z0-9.\-()]*\b",
	re.IGNORECASE,
)
# Named entity patterns — captures organization names, proper nouns, and document titles.
# Intentionally conservative to avoid false positives on common words.
_ENTITY_PATTERNS=[
	# Organizations: "Acme Inc.", "XYZ Corporation", "ABC Ltd.", "DEF LLP"
	re.compile(r"\b[A-Z][A-Za-z&\-']+(?:\s+[A-Z][A-Za-z&\-']+)*\s+(?:Inc\.?|Corp\.?|Corporation|Ltd\.?|LLC|LLP|PLC|Pvt\.?\s*Ltd\.?|Limited|Partners|Group|Holdings|International|Enterprises)\b"),
	# Proper names with titles: "Mr. John Smith", "Dr. Jane Doe"
	re.compile(r"\b(?:Mr\.?|Mrs\.?|Ms\.?|Dr\.?|Prof\.?)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b"),
	# Document titles in quotes: "Employment Agreement", "Service Contract"
	re.compile(r'"[A-Z][^"]{3,60}"'),
	# Multi-word capitalized sequences (3+ words, likely proper nouns)
	re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){2,}\b"),
]

_REFINEMENT_SYSTEM_PROMPT=(
	"You are a precision formatting pass. You may improve structure, template conformance, "
	"and readability, but you must preserve the factual meaning of the original draft.\n\n"
	"RULES:\n"
	"- Treat the ORIGINAL DRAFT as the primary source of truth.\n"
	"- Use EVIDENCE REFERENCE only to retain source-grounded details already supported by Pass 1.\n"
	"- Do not invent facts, fields, citations, sources, or values.\n"
	"- If a template field is not supported by the ORIGINAL DRAFT or EVIDENCE REFERENCE, leave it as "
	"[Not found in source].\n"
	"- Return JSON only. No markdown fences, no commentary."
)

_STRUCTURED_REFINEMENT_CONTRACT=(
	'{"refined_text":"string","missing_template_fields":["string"],"used_sources":["string"]}'
)


class KBRefinementPhase(KBRefinementPhaseProtocol):
	"""Conditional KB refinement phase for Pass 2 template application."""

	def __init__(self, llm_model: BaseLanguageModel, timeout_seconds: int = 45,
				 min_response_chars: int = _DEFAULT_MIN_RESPONSE_LENGTH,
				 template_max_tokens: int = _DEFAULT_TEMPLATE_MAX_TOKENS,
				 evidence_max_tokens: int = _DEFAULT_EVIDENCE_MAX_TOKENS,
				 max_templates: int = _DEFAULT_MAX_TEMPLATES,
				 max_exemplars: int = _DEFAULT_MAX_EXEMPLARS,
				 max_checklists: int = _DEFAULT_MAX_CHECKLISTS):
		self.llm_model=llm_model
		self.timeout_seconds=timeout_seconds
		self.min_response_chars=min_response_chars
		self.template_max_tokens=template_max_tokens
		self.evidence_max_tokens=evidence_max_tokens
		self.max_templates=max_templates
		self.max_exemplars=max_exemplars
		self.max_checklists=max_checklists

	def should_refine(self, kb_context: Optional[ResolvedKBContext], response_text: str,
					  response_mode: str = "auto") -> bool:
		"""Run refinement only for substantial textual responses with selective KB artifacts."""
		if not kb_context:
			return False
		if self._is_non_refinable_mode(response_mode):
			return False
		if self._looks_like_structured_payload(response_text):
			return False

		has_refinable_entries=bool(kb_context.templates or kb_context.exemplars or kb_context.checklists)
		has_substantial_response=len((response_text or "").strip()) >= self.min_response_chars
		has_no_result_marker=self._contains_no_result_marker(response_text)

		return has_refinable_entries and has_substantial_response and not has_no_result_marker

	async def execute(self, original_response: str, kb_context: ResolvedKBContext, tracker: Any,
					  response_mode: str = "auto",
					  evidence_messages: Optional[List[BaseMessage]] = None,
					  prior_token_usage: Optional[Dict[str, int]] = None) -> LLMResult:
		"""Execute constrained KB refinement and fail open to Pass 1 on any degradation."""
		base_usage=self._normalize_token_usage(prior_token_usage)
		tracker.start_stage("kb_refinement")

		selected_entries=self._select_refinement_entries(kb_context)
		template_block, template_meta=self._build_template_block(selected_entries)
		if not template_block:
			tracker.end_stage("kb_refinement", metadata={"skipped": "no_selected_kb_entries"})
			return LLMResult(response_text=original_response, token_usage=base_usage)

		evidence_reference, evidence_meta=self._build_evidence_reference(evidence_messages or [])

		messages=[
			SystemMessage(content=_REFINEMENT_SYSTEM_PROMPT),
			SystemMessage(content=f"OUTPUT CONTRACT:\n{_STRUCTURED_REFINEMENT_CONTRACT}"),
			SystemMessage(content=f"<template_context>\n{template_block}\n</template_context>"),
		]
		if evidence_reference:
			messages.append(
				SystemMessage(content=f"<evidence_reference>\n{evidence_reference}\n</evidence_reference>")
			)
		messages.append(
			HumanMessage(content=(
				"Transform the ORIGINAL DRAFT to match the template context. "
				"Preserve facts, values, chronology, and source-grounded conclusions.\n\n"
				f"<original_draft>\n{original_response}\n</original_draft>\n\n"
				"Return JSON only using the OUTPUT CONTRACT."
			))
		)

		pass2_usage={"input": 0, "output": 0, "total": 0}
		try:
			llm_response=await asyncio.wait_for(
				asyncio.to_thread(self.llm_model.invoke, messages),
				timeout=self.timeout_seconds,
			)
			pass2_usage=self._extract_token_usage(llm_response)
			parsed=self._parse_structured_response(getattr(llm_response, "content", str(llm_response)) or "")
			if not parsed or not parsed.get("refined_text"):
				tracker.add_warning(
					"KB_REFINEMENT_PARSE_FAILED",
					"KB refinement returned an invalid structured payload. Returning Pass 1 response.",
					"kb_refinement",
					"degraded",
				)
				tracker.end_stage("kb_refinement", metadata={
					"error": "parse_failed",
					"token_usage": pass2_usage,
					"template_meta": template_meta,
					"evidence_meta": evidence_meta,
				})
				return LLMResult(
					response_text=original_response,
					token_usage=self._sum_token_usage(base_usage, pass2_usage),
				)

			refined_text=str(parsed.get("refined_text", "") or "").strip()
			if not refined_text:
				tracker.add_warning(
					"KB_REFINEMENT_EMPTY",
					"KB refinement produced empty output. Returning Pass 1 response.",
					"kb_refinement",
					"degraded",
				)
				tracker.end_stage("kb_refinement", metadata={
					"error": "empty_refined_text",
					"token_usage": pass2_usage,
					"template_meta": template_meta,
					"evidence_meta": evidence_meta,
				})
				return LLMResult(
					response_text=original_response,
					token_usage=self._sum_token_usage(base_usage, pass2_usage),
				)

			validation_ok, validation_meta=self._validate_refinement(original_response, refined_text)
			if not validation_ok:
				tracker.add_warning(
					"KB_REFINEMENT_VALIDATION_FAILED",
					"KB refinement dropped critical facts from Pass 1. Returning Pass 1 response.",
					"kb_refinement",
					"degraded",
				)
				tracker.end_stage("kb_refinement", metadata={
					"error": "validation_failed",
					"validation": validation_meta,
					"token_usage": pass2_usage,
					"template_meta": template_meta,
					"evidence_meta": evidence_meta,
				})
				return LLMResult(
					response_text=original_response,
					token_usage=self._sum_token_usage(base_usage, pass2_usage),
				)

			combined_usage=self._sum_token_usage(base_usage, pass2_usage)
			
			# Calculate template coverage (how many template fields were filled)
			missing_fields = parsed.get("missing_template_fields", [])
			used_sources = parsed.get("used_sources", [])
			template_field_count = len(missing_fields) + len(used_sources)  # Approximation
			template_coverage_pct = (
				round((template_field_count - len(missing_fields)) / template_field_count, 2)
				if template_field_count > 0 else 1.0
			)
			
			logger.info(
				f"KB refinement complete: {len(original_response)} -> {len(refined_text)} chars",
				extra={
					"pass2_token_usage": pass2_usage,
					"combined_token_usage": combined_usage,
					"template_meta": template_meta,
					"evidence_meta": evidence_meta,
					"validation_confidence": validation_meta.get("confidence", 1.0),
					"template_coverage_pct": template_coverage_pct,
				},
			)
			tracker.end_stage("kb_refinement", metadata={
				"original_length": len(original_response),
				"refined_length": len(refined_text),
				"pass2_token_usage": pass2_usage,
				"combined_token_usage": combined_usage,
				"template_meta": template_meta,
				"evidence_meta": evidence_meta,
				"validation": validation_meta,
				"missing_template_fields": missing_fields,
				"used_sources": used_sources,
				"template_coverage_pct": template_coverage_pct,
				"accepted": True,
			})
			return LLMResult(response_text=refined_text, token_usage=combined_usage)

		except asyncio.TimeoutError:
			logger.warning("KB refinement timed out, returning original response")
			tracker.add_warning(
				"KB_REFINEMENT_TIMEOUT",
				"KB refinement timed out. Returning Pass 1 response.",
				"kb_refinement",
				"degraded",
			)
			tracker.end_stage("kb_refinement", metadata={"error": "timeout", "template_meta": template_meta})
			return LLMResult(response_text=original_response, token_usage=base_usage)
		except Exception as e:
			logger.warning(f"KB refinement failed, returning original response: {e}")
			tracker.add_warning(
				"KB_REFINEMENT_FAILED",
				f"KB refinement failed: {e}. Returning Pass 1 response.",
				"kb_refinement",
				"degraded",
			)
			tracker.end_stage("kb_refinement", metadata={"error": str(e), "template_meta": template_meta})
			return LLMResult(response_text=original_response, token_usage=base_usage)

	@staticmethod
	def _normalize_token_usage(token_usage: Optional[Dict[str, int]]) -> Dict[str, int]:
		base=token_usage or {}
		return {
			"input": int(base.get("input", 0) or 0),
			"output": int(base.get("output", 0) or 0),
			"total": int(base.get("total", 0) or 0),
		}

	@staticmethod
	def _sum_token_usage(base_usage: Optional[Dict[str, int]],
						 additional_usage: Optional[Dict[str, int]]) -> Dict[str, int]:
		left=KBRefinementPhase._normalize_token_usage(base_usage)
		right=KBRefinementPhase._normalize_token_usage(additional_usage)
		return {
			"input": left["input"] + right["input"],
			"output": left["output"] + right["output"],
			"total": left["total"] + right["total"],
		}

	@staticmethod
	def _extract_token_usage(llm_response: Any) -> Dict[str, int]:
		usage_meta=getattr(llm_response, "usage_metadata", None)
		if not usage_meta:
			return {"input": 0, "output": 0, "total": 0}
		if isinstance(usage_meta, dict):
			input_tokens=usage_meta.get("input_tokens", usage_meta.get("prompt_tokens", 0)) or 0
			output_tokens=usage_meta.get("output_tokens", usage_meta.get("completion_tokens", 0)) or 0
			total_tokens=usage_meta.get("total_tokens", input_tokens + output_tokens) or 0
			return {"input": int(input_tokens), "output": int(output_tokens), "total": int(total_tokens)}
		input_tokens=getattr(usage_meta, "input_tokens", getattr(usage_meta, "prompt_tokens", 0)) or 0
		output_tokens=getattr(usage_meta, "output_tokens", getattr(usage_meta, "completion_tokens", 0)) or 0
		total_tokens=getattr(usage_meta, "total_tokens", input_tokens + output_tokens) or 0
		return {"input": int(input_tokens), "output": int(output_tokens), "total": int(total_tokens)}

	@staticmethod
	def _contains_no_result_marker(response_text: str) -> bool:
		text=(response_text or "").strip()
		return any(pattern.search(text) for pattern in _NO_RESULT_PATTERNS)

	@staticmethod
	def _looks_like_structured_payload(response_text: str) -> bool:
		text=(response_text or "").strip()
		if not text or text[0] not in "{[":
			return False
		try:
			json.loads(text)
			return True
		except Exception:
			return False

	@staticmethod
	def _is_non_refinable_mode(response_mode: str) -> bool:
		mode=(response_mode or "auto").strip().lower()
		return mode == "raw_json" or "json" in mode or "structured" in mode

	def _select_refinement_entries(self, kb_context: ResolvedKBContext) -> List[Tuple[str, Dict[str, Any]]]:
		"""Apply deterministic precedence so Pass 2 follows one clear formatting shape."""
		selected: List[Tuple[str, Dict[str, Any]]]=[]
		selected.extend(("template", item) for item in (kb_context.templates or [])[: self.max_templates])
		selected.extend(("checklist", item) for item in (kb_context.checklists or [])[: self.max_checklists])
		selected.extend(("exemplar", item) for item in (kb_context.exemplars or [])[: self.max_exemplars])
		return selected

	def _build_template_block(self, selected_entries: List[Tuple[str, Dict[str, Any]]]) -> Tuple[str, Dict[str, Any]]:
		"""Build a bounded template/checklist/exemplar block for Pass 2."""
		blocks: List[str]=[]
		used_tokens=0
		truncated_entries=0
		used_counts={"template": 0, "checklist": 0, "exemplar": 0}

		for entry_type, entry in selected_entries:
			title=str(entry.get("title", entry_type.title()) or entry_type.title()).strip()
			content=str(entry.get("content", "") or "").strip()
			if not content:
				continue
			header=self._entry_header(entry_type, title)
			block=f"{header}\n{content}"
			block_tokens=estimate_text_tokens(block or "", minimum=0)
			if used_tokens + block_tokens > self.template_max_tokens:
				remaining_tokens=max(0, self.template_max_tokens - used_tokens)
				if remaining_tokens <= 40:
					truncated_entries+=1
					continue
				content_budget=max(0, (remaining_tokens * 4) - len(header) - 4)
				if content_budget <= 0:
					truncated_entries+=1
					continue
				block=f"{header}\n{self._trim_text(content, content_budget)}"
				block_tokens=estimate_text_tokens(block or "", minimum=0)
				truncated_entries+=1
			blocks.append(block)
			used_tokens+=block_tokens
			used_counts[entry_type]=used_counts.get(entry_type, 0) + 1
			if used_tokens >= self.template_max_tokens:
				break

		return "\n\n".join(blocks), {
			"selected_counts": used_counts,
			"template_tokens": used_tokens,
			"truncated_entries": truncated_entries,
		}

	def _build_evidence_reference(self, evidence_messages: List[BaseMessage]) -> Tuple[str, Dict[str, Any]]:
		"""Carry forward a bounded slice of Pass 1 evidence into Pass 2."""
		blocks: List[str]=[]
		used_tokens=0
		used_messages=0
		truncated=False

		for message in evidence_messages[:3]:
			tool_name=str(getattr(message, "name", "") or "tool")
			content=str(getattr(message, "content", "") or "").strip()
			if not content:
				continue
			block_lines=[f"[{tool_name}]"]

			try:
				payload=json.loads(content)
			except (TypeError, json.JSONDecodeError):
				payload=None

			if isinstance(payload, dict):
				summary=str(payload.get("summary", "") or "").strip()
				if summary:
					block_lines.append(f"Summary: {self._trim_text(summary.replace(chr(10), ' '), 300)}")
				sources=self._extract_sources(payload)
				if sources:
					block_lines.append(f"Sources: {', '.join(sources)}")
				for excerpt in self._extract_excerpts(payload, limit=2):
					block_lines.append(f"Excerpt: {excerpt}")
			else:
				block_lines.append(f"Summary: {self._trim_text(content.replace(chr(10), ' '), 320)}")

			block="\n".join(block_lines).strip()
			if not block:
				continue

			block_tokens=estimate_text_tokens(block or "", minimum=0)
			if used_tokens + block_tokens > self.evidence_max_tokens:
				remaining_tokens=max(0, self.evidence_max_tokens - used_tokens)
				if remaining_tokens <= 40:
					truncated=True
					break
				char_budget=max(0, remaining_tokens * 4)
				block=self._trim_text(block, char_budget)
				block_tokens=estimate_text_tokens(block or "", minimum=0)
				truncated=True
			blocks.append(block)
			used_tokens+=block_tokens
			used_messages+=1
			if used_tokens >= self.evidence_max_tokens:
				break

		return "\n\n".join(blocks), {
			"evidence_tokens": used_tokens,
			"evidence_messages_used": used_messages,
			"truncated": truncated,
		}

	@staticmethod
	def _extract_sources(payload: Dict[str, Any]) -> List[str]:
		citations=payload.get("citations")
		if not isinstance(citations, list):
			data=payload.get("data")
			if isinstance(data, dict):
				citations=data.get("citations")
		if not isinstance(citations, list):
			return []

		sources: List[str]=[]
		for citation in citations[:4]:
			if not isinstance(citation, dict):
				continue
			filename=str(
				citation.get("filename")
				or citation.get("document_name")
				or citation.get("source")
				or ""
			).strip()
			page=citation.get("page")
			if filename and page not in (None, ""):
				sources.append(f"{filename} p.{page}")
			elif filename:
				sources.append(filename)
		return sources

	@staticmethod
	def _extract_excerpts(payload: Dict[str, Any], limit: int = 2) -> List[str]:
		"""Extract text excerpts from tool result payload.
		
		Handles various nesting patterns:
		- data.raw_chunks, data.chunks, data.results, data.matches, data.items
		- data.analysis.findings, data.analysis.results
		- data.content (single content block)
		- Recursive search for common content keys
		"""
		data=payload.get("data")
		if not isinstance(data, dict):
			return []
		
		# Try common top-level list keys first
		candidates=None
		for key in ("raw_chunks", "chunks", "results", "matches", "items", "findings", "excerpts"):
			value=data.get(key)
			if isinstance(value, list) and value:
				candidates=value
				break
		
		# Try nested analysis/content structures
		if not candidates:
			for nested_key in ("analysis", "content", "output", "response"):
				nested = data.get(nested_key)
				if isinstance(nested, dict):
					for key in ("findings", "results", "items", "chunks", "excerpts"):
						value = nested.get(key)
						if isinstance(value, list) and value:
							candidates = value
							break
				elif isinstance(nested, list) and nested:
					candidates = nested
				if candidates:
					break
		
		if not candidates:
			return []

		excerpts: List[str]=[]
		for item in candidates:
			if len(excerpts) >= limit:
				break
			if isinstance(item, dict):
				text=str(
					item.get("content")
					or item.get("text")
					or item.get("chunk_text")
					or item.get("snippet")
					or item.get("excerpt")
					or item.get("finding")
					or item.get("summary")
					or ""
				).strip()
			else:
				text=str(item or "").strip()
			if text:
				excerpts.append(KBRefinementPhase._trim_text(text.replace("\n", " "), 220))
		return excerpts

	@staticmethod
	def _entry_header(entry_type: str, title: str) -> str:
		if entry_type == "template":
			return f"[Primary Template: {title}]"
		if entry_type == "checklist":
			return f"[Checklist: {title}]"
		return f"[Exemplar: {title}]"

	@staticmethod
	def _trim_text(text: str, limit: int) -> str:
		text=(text or "").strip()
		if len(text) <= limit:
			return text
		return text[: max(0, limit - 3)].rstrip() + "..."

	@staticmethod
	def _parse_structured_response(response_text: str) -> Optional[Dict[str, Any]]:
		text=(response_text or "").strip()
		if not text:
			return None
		if text.startswith("```"):
			text=re.sub(r"^```(?:json)?\s*", "", text)
			text=re.sub(r"\s*```$", "", text)
		candidates=[text]
		match=re.search(r"\{.*\}", text, re.DOTALL)
		if match:
			candidates.insert(0, match.group(0))
		for candidate in candidates:
			try:
				payload=json.loads(candidate)
			except Exception:
				continue
			if isinstance(payload, dict):
				return payload
		return None

	def _validate_refinement(self, original_response: str, refined_text: str) -> Tuple[bool, Dict[str, Any]]:
		"""Reject refinements that drop critical factual anchors from Pass 1.
		
		Validates preservation of:
		- Monetary amounts and percentages
		- Dates in various formats
		- Section/clause/article references
		- Named entities (organizations, proper names, document titles)
		
		Returns a confidence score (0.0-1.0) based on fact preservation ratio.
		Refinement is accepted if confidence >= 0.85 (configurable via threshold).
		"""
		signals={
			"amounts": self._extract_amount_signals(original_response),
			"references": self._extract_reference_signals(original_response),
			"dates": self._extract_date_signals(original_response),
			"entities": self._extract_entity_signals(original_response),
		}
		refined_signals={
			"amounts": self._extract_amount_signals(refined_text),
			"references": self._extract_reference_signals(refined_text),
			"dates": self._extract_date_signals(refined_text),
			"entities": self._extract_entity_signals(refined_text),
		}

		missing={
			key: [item for item in values if item and item not in refined_signals.get(key, [])]
			for key, values in signals.items()
		}
		
		# Calculate confidence score based on fact preservation
		total_signals = sum(len(v) for v in signals.values())
		total_missing = sum(len(v) for v in missing.values())
		
		if total_signals == 0:
			# No facts to validate — accept refinement
			confidence = 1.0
		else:
			confidence = 1.0 - (total_missing / total_signals)
		
		# Accept if confidence >= 0.85 (allows minor reformatting of facts)
		# Strict mode: any missing critical fact (amount, date) fails
		has_critical_missing = bool(missing.get("amounts") or missing.get("dates"))
		is_valid = confidence >= 0.85 and not has_critical_missing
		
		return is_valid, {
			"signals": signals,
			"refined_signals": refined_signals,
			"missing": missing,
			"confidence": round(confidence, 3),
			"total_signals": total_signals,
			"total_missing": total_missing,
			"has_critical_missing": has_critical_missing,
		}

	@staticmethod
	def _normalize_text(text: str) -> str:
		return re.sub(r"\s+", " ", (text or "").strip().lower())

	@staticmethod
	def _extract_matches(pattern: re.Pattern, text: str, max_items: int = 8) -> List[str]:
		matches=pattern.findall(text)
		if isinstance(matches, list):
			return KBRefinementPhase._dedupe([str(item).strip().lower() for item in matches if str(item).strip()])[:max_items]
		return []

	@staticmethod
	def _dedupe(values: List[str]) -> List[str]:
		seen=set()
		ordered: List[str]=[]
		for value in values:
			if value in seen:
				continue
			seen.add(value)
			ordered.append(value)
		return ordered

	@staticmethod
	def _filter_amount_signals(values: List[str]) -> List[str]:
		filtered: List[str]=[]
		for value in values:
			has_currency=bool(re.search(r"[$€£₹]|usd|eur|gbp|inr|pkr|bdt|idr", value))
			has_percent="%" in value or "percent" in value
			digits_only=re.sub(r"\D", "", value)
			if has_currency or has_percent or len(digits_only) >= 2:
				filtered.append(value)
		return KBRefinementPhase._dedupe(filtered)

	@classmethod
	def _extract_amount_signals(cls, text: str) -> List[str]:
		values=cls._extract_matches(_AMOUNT_PATTERN, cls._normalize_text(text), max_items=20)
		return [cls._canonicalize_amount(value) for value in cls._filter_amount_signals(values)][:8]

	@classmethod
	def _extract_reference_signals(cls, text: str) -> List[str]:
		return cls._extract_matches(_REFERENCE_PATTERN, cls._normalize_text(text), max_items=8)

	@classmethod
	def _extract_date_signals(cls, text: str) -> List[str]:
		source=re.sub(r"\s+", " ", (text or "").strip())
		values: List[str]=[]
		for pattern in _DATE_PATTERNS:
			values.extend([match.group(0).strip() for match in pattern.finditer(source)])
		canonical=[cls._canonicalize_date(value) for value in cls._dedupe(values)]
		return [value for value in canonical if value][:8]

	@classmethod
	def _extract_entity_signals(cls, text: str) -> List[str]:
		"""Extract named entities (organizations, proper names, document titles).
		
		Uses conservative patterns to avoid false positives on common words.
		Entities are normalized to lowercase for comparison.
		"""
		source = (text or "").strip()
		if not source:
			return []
		
		entities: List[str] = []
		for pattern in _ENTITY_PATTERNS:
			for match in pattern.finditer(source):
				entity = match.group(0).strip()
				# Skip very short matches (likely false positives)
				if len(entity) < 4:
					continue
				# Skip common words that might match patterns
				lower = entity.lower()
				if lower in ("the", "this", "that", "these", "those", "which", "where", "when"):
					continue
				entities.append(lower)
		
		return cls._dedupe(entities)[:8]

	@staticmethod
	def _canonicalize_amount(value: str) -> str:
		text=(value or "").lower().replace("percent", "%")
		text=re.sub(r"\s+", "", text)
		text=text.replace(",", "")
		return text

	@staticmethod
	def _canonicalize_date(value: str) -> str:
		text=(value or "").strip()
		if not text:
			return ""
		text=text.replace("Sept ", "Sep ").replace("sept ", "sep ")
		for fmt in (
			"%Y-%m-%d",
			"%m/%d/%Y",
			"%m/%d/%y",
			"%b %d, %Y",
			"%B %d, %Y",
			"%b %d %Y",
			"%B %d %Y",
			"%d %b %Y",
			"%d %B %Y",
			"%d %b, %Y",
			"%d %B, %Y",
		):
			try:
				return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
			except ValueError:
				continue
		return KBRefinementPhase._normalize_text(text)
