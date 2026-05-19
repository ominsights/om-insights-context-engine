# context_engine/pipeline/executors/kb_refinement/default_kb_refinement_executor.py
"""
KB refinement executor — constrained Pass 2 formatting.

Pass 1 owns grounded synthesis. Pass 2 is allowed to improve structure and
template conformance, but it must not silently make the answer less faithful
than Pass 1. This executor therefore:

- skips non-text/structured response modes
- selects a bounded subset of KB artifacts with deterministic precedence
- carries forward a bounded evidence reference from Pass 1 tool outputs
- requires structured JSON output from the refinement model
- validates critical facts before accepting the refined text
- fails open to the original Pass 1 response on any degradation
"""

import asyncio
import json
from typing import Any, Dict, List, Optional

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from context_engine.pipeline.executors.protocols import KBRefinementExecutorProtocol
from context_engine.pipeline.executors.kb_refinement.constants import (
    DEFAULT_EVIDENCE_MAX_TOKENS,
    DEFAULT_MAX_CHECKLISTS,
    DEFAULT_MAX_EXEMPLARS,
    DEFAULT_MAX_TEMPLATES,
    DEFAULT_MIN_RESPONSE_LENGTH,
    DEFAULT_TEMPLATE_MAX_TOKENS,
    NO_RESULT_PATTERNS,
    REFINEMENT_SYSTEM_PROMPT,
    STRUCTURED_REFINEMENT_CONTRACT,
)
from context_engine.pipeline.executors.kb_refinement.context_blocks import (
    build_evidence_reference,
    build_template_block,
    select_refinement_entries,
)
from context_engine.pipeline.executors.kb_refinement.fact_validator import (
    validate_refinement,
)
from context_engine.pipeline.executors.kb_refinement.response_parser import (
    parse_structured_response,
)
from context_engine.models.phase_results import LLMResult
from shared_layer.logging import StructuredLogger
from shared_layer.model.kb_contracts import ResolvedKBContext

logger = StructuredLogger.get_logger("context-engine.kb-refinement")


class DefaultKBRefinementExecutor(KBRefinementExecutorProtocol):
    """Conditional KB refinement executor for Pass 2 template application."""

    def __init__(
        self,
        llm_model: BaseLanguageModel,
        timeout_seconds: int = 45,
        min_response_chars: int = DEFAULT_MIN_RESPONSE_LENGTH,
        template_max_tokens: int = DEFAULT_TEMPLATE_MAX_TOKENS,
        evidence_max_tokens: int = DEFAULT_EVIDENCE_MAX_TOKENS,
        max_templates: int = DEFAULT_MAX_TEMPLATES,
        max_exemplars: int = DEFAULT_MAX_EXEMPLARS,
        max_checklists: int = DEFAULT_MAX_CHECKLISTS,
    ):
        self.llm_model = llm_model
        self.timeout_seconds = timeout_seconds
        self.min_response_chars = min_response_chars
        self.template_max_tokens = template_max_tokens
        self.evidence_max_tokens = evidence_max_tokens
        self.max_templates = max_templates
        self.max_exemplars = max_exemplars
        self.max_checklists = max_checklists

    def should_refine(
        self,
        kb_context: Optional[ResolvedKBContext],
        response_text: str,
        response_mode: str = "auto",
    ) -> bool:
        """Run refinement only for substantial textual responses with selective KB artifacts."""
        if not kb_context:
            return False
        if self._is_non_refinable_mode(response_mode):
            return False
        if self._looks_like_structured_payload(response_text):
            return False

        has_refinable_entries = bool(
            kb_context.templates or kb_context.exemplars or kb_context.checklists
        )
        has_substantial_response = (
            len((response_text or "").strip()) >= self.min_response_chars
        )
        has_no_result_marker = self._contains_no_result_marker(response_text)

        return (
            has_refinable_entries
            and has_substantial_response
            and not has_no_result_marker
        )

    async def execute(
        self,
        original_response: str,
        kb_context: ResolvedKBContext,
        tracker: Any,
        response_mode: str = "auto",
        evidence_messages: Optional[List[BaseMessage]] = None,
        prior_token_usage: Optional[Dict[str, int]] = None,
    ) -> LLMResult:
        """Execute constrained KB refinement and fail open to Pass 1 on any degradation."""
        base_usage = self._normalize_token_usage(prior_token_usage)
        tracker.start_stage("kb_refinement")

        selected_entries = select_refinement_entries(
            kb_context,
            max_templates=self.max_templates,
            max_checklists=self.max_checklists,
            max_exemplars=self.max_exemplars,
        )
        template_block, template_meta = build_template_block(
            selected_entries,
            template_max_tokens=self.template_max_tokens,
        )
        if not template_block:
            tracker.end_stage(
                "kb_refinement", metadata={"skipped": "no_selected_kb_entries"}
            )
            return LLMResult(response_text=original_response, token_usage=base_usage)

        evidence_reference, evidence_meta = build_evidence_reference(
            evidence_messages or [],
            evidence_max_tokens=self.evidence_max_tokens,
        )

        messages = [
            SystemMessage(content=REFINEMENT_SYSTEM_PROMPT),
            SystemMessage(
                content=f"OUTPUT CONTRACT:\n{STRUCTURED_REFINEMENT_CONTRACT}"
            ),
            SystemMessage(
                content=f"<template_context>\n{template_block}\n</template_context>"
            ),
        ]
        if evidence_reference:
            messages.append(
                SystemMessage(
                    content=f"<evidence_reference>\n{evidence_reference}\n</evidence_reference>"
                )
            )
        messages.append(
            HumanMessage(
                content=(
                    "Transform the ORIGINAL DRAFT to match the template context. "
                    "Preserve facts, values, chronology, and source-grounded conclusions.\n\n"
                    f"<original_draft>\n{original_response}\n</original_draft>\n\n"
                    "Return JSON only using the OUTPUT CONTRACT."
                )
            )
        )

        pass2_usage = {"input": 0, "output": 0, "total": 0}
        try:
            llm_response = await asyncio.wait_for(
                asyncio.to_thread(self.llm_model.invoke, messages),
                timeout=self.timeout_seconds,
            )
            pass2_usage = self._extract_token_usage(llm_response)
            parsed = parse_structured_response(
                getattr(llm_response, "content", str(llm_response)) or ""
            )
            if not parsed or not parsed.get("refined_text"):
                tracker.add_warning(
                    "KB_REFINEMENT_PARSE_FAILED",
                    "KB refinement returned an invalid structured payload. Returning Pass 1 response.",
                    "kb_refinement",
                    "degraded",
                )
                tracker.end_stage(
                    "kb_refinement",
                    metadata={
                        "error": "parse_failed",
                        "token_usage": pass2_usage,
                        "template_meta": template_meta,
                        "evidence_meta": evidence_meta,
                    },
                )
                return LLMResult(
                    response_text=original_response,
                    token_usage=self._sum_token_usage(base_usage, pass2_usage),
                )

            refined_text = str(parsed.get("refined_text", "") or "").strip()
            if not refined_text:
                tracker.add_warning(
                    "KB_REFINEMENT_EMPTY",
                    "KB refinement produced empty output. Returning Pass 1 response.",
                    "kb_refinement",
                    "degraded",
                )
                tracker.end_stage(
                    "kb_refinement",
                    metadata={
                        "error": "empty_refined_text",
                        "token_usage": pass2_usage,
                        "template_meta": template_meta,
                        "evidence_meta": evidence_meta,
                    },
                )
                return LLMResult(
                    response_text=original_response,
                    token_usage=self._sum_token_usage(base_usage, pass2_usage),
                )

            validation_ok, validation_meta = validate_refinement(
                original_response, refined_text
            )
            if not validation_ok:
                tracker.add_warning(
                    "KB_REFINEMENT_VALIDATION_FAILED",
                    "KB refinement dropped critical facts from Pass 1. Returning Pass 1 response.",
                    "kb_refinement",
                    "degraded",
                )
                tracker.end_stage(
                    "kb_refinement",
                    metadata={
                        "error": "validation_failed",
                        "validation": validation_meta,
                        "token_usage": pass2_usage,
                        "template_meta": template_meta,
                        "evidence_meta": evidence_meta,
                    },
                )
                return LLMResult(
                    response_text=original_response,
                    token_usage=self._sum_token_usage(base_usage, pass2_usage),
                )

            combined_usage = self._sum_token_usage(base_usage, pass2_usage)

            # Calculate template coverage (how many template fields were filled)
            missing_fields = parsed.get("missing_template_fields", [])
            used_sources = parsed.get("used_sources", [])
            template_field_count = len(missing_fields) + len(
                used_sources
            )  # Approximation
            template_coverage_pct = (
                round(
                    (template_field_count - len(missing_fields)) / template_field_count,
                    2,
                )
                if template_field_count > 0
                else 1.0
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
            tracker.end_stage(
                "kb_refinement",
                metadata={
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
                },
            )
            return LLMResult(response_text=refined_text, token_usage=combined_usage)

        except asyncio.TimeoutError:
            logger.warning("KB refinement timed out, returning original response")
            tracker.add_warning(
                "KB_REFINEMENT_TIMEOUT",
                "KB refinement timed out. Returning Pass 1 response.",
                "kb_refinement",
                "degraded",
            )
            tracker.end_stage(
                "kb_refinement",
                metadata={"error": "timeout", "template_meta": template_meta},
            )
            return LLMResult(response_text=original_response, token_usage=base_usage)
        except Exception as e:
            logger.warning(f"KB refinement failed, returning original response: {e}")
            tracker.add_warning(
                "KB_REFINEMENT_FAILED",
                f"KB refinement failed: {e}. Returning Pass 1 response.",
                "kb_refinement",
                "degraded",
            )
            tracker.end_stage(
                "kb_refinement",
                metadata={"error": str(e), "template_meta": template_meta},
            )
            return LLMResult(response_text=original_response, token_usage=base_usage)

    @staticmethod
    def _normalize_token_usage(token_usage: Optional[Dict[str, int]]) -> Dict[str, int]:
        base = token_usage or {}
        return {
            "input": int(base.get("input", 0) or 0),
            "output": int(base.get("output", 0) or 0),
            "total": int(base.get("total", 0) or 0),
        }

    @staticmethod
    def _sum_token_usage(
        base_usage: Optional[Dict[str, int]], additional_usage: Optional[Dict[str, int]]
    ) -> Dict[str, int]:
        left = DefaultKBRefinementExecutor._normalize_token_usage(base_usage)
        right = DefaultKBRefinementExecutor._normalize_token_usage(additional_usage)
        return {
            "input": left["input"] + right["input"],
            "output": left["output"] + right["output"],
            "total": left["total"] + right["total"],
        }

    @staticmethod
    def _extract_token_usage(llm_response: Any) -> Dict[str, int]:
        usage_meta = getattr(llm_response, "usage_metadata", None)
        if not usage_meta:
            return {"input": 0, "output": 0, "total": 0}
        if isinstance(usage_meta, dict):
            input_tokens = (
                usage_meta.get("input_tokens", usage_meta.get("prompt_tokens", 0)) or 0
            )
            output_tokens = (
                usage_meta.get("output_tokens", usage_meta.get("completion_tokens", 0))
                or 0
            )
            total_tokens = (
                usage_meta.get("total_tokens", input_tokens + output_tokens) or 0
            )
            return {
                "input": int(input_tokens),
                "output": int(output_tokens),
                "total": int(total_tokens),
            }
        input_tokens = (
            getattr(usage_meta, "input_tokens", getattr(usage_meta, "prompt_tokens", 0))
            or 0
        )
        output_tokens = (
            getattr(
                usage_meta, "output_tokens", getattr(usage_meta, "completion_tokens", 0)
            )
            or 0
        )
        total_tokens = (
            getattr(usage_meta, "total_tokens", input_tokens + output_tokens) or 0
        )
        return {
            "input": int(input_tokens),
            "output": int(output_tokens),
            "total": int(total_tokens),
        }

    @staticmethod
    def _contains_no_result_marker(response_text: str) -> bool:
        text = (response_text or "").strip()
        return any(pattern.search(text) for pattern in NO_RESULT_PATTERNS)

    @staticmethod
    def _looks_like_structured_payload(response_text: str) -> bool:
        text = (response_text or "").strip()
        if not text or text[0] not in "{[":
            return False
        try:
            json.loads(text)
            return True
        except Exception:
            return False

    @staticmethod
    def _is_non_refinable_mode(response_mode: str) -> bool:
        mode = (response_mode or "auto").strip().lower()
        return mode == "raw_json" or "json" in mode or "structured" in mode
