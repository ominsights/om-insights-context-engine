# context_engine/phases/kb_refinement/default_kb_refinement_phase.py
"""
KB Refinement Phase — Two-Pass Architecture.

Runs AFTER the main LLM phase when the user has selected KB templates.
Takes the LLM's raw response (Pass 1) and reformats it using the KB
template structure (Pass 2).

Why two passes:
  Pass 1 focuses on understanding the document and extracting facts.
  Pass 2 focuses on formatting those facts into the user's template.
  Splitting these concerns produces dramatically better output than
  trying to do both in a single prompt.

This phase is CONDITIONAL — it only runs when:
  1. KB entries were selected by the user
  2. The KB entries include templates, exemplars, or checklists
  3. The Pass 1 response has meaningful content (not an error)

When conditions aren't met, the phase is a no-op (returns Pass 1 as-is).
"""

import asyncio
from typing import Any, Optional

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import SystemMessage, HumanMessage

from context_engine.core.phases import KBRefinementPhaseProtocol
from context_engine.models.phase_results import LLMResult
from shared_layer.logging import StructuredLogger
from shared_layer.model.kb_contracts import ResolvedKBContext

logger=StructuredLogger.get_logger("context-engine.kb-refinement")

# Minimum response length to trigger refinement (skip for errors/short responses)
_MIN_RESPONSE_LENGTH=100

# Refinement prompt — vertical-agnostic, focuses on reformatting
_REFINEMENT_SYSTEM_PROMPT=("You are a professional document formatter. Your job is to take existing "
						   "content and restructure it to match a specific template or format.\n\n"
						   "RULES:\n"
						   "- Preserve ALL factual content from the original (names, dates, amounts, "
						   "clauses, findings). Do NOT invent or omit any facts.\n"
						   "- Restructure the content to match the template structure exactly.\n"
						   "- Fill in template fields with the corresponding data from the original.\n"
						   "- If a template field has no matching data, mark it as [Not found in source].\n"
						   "- Maintain professional tone and formatting.\n"
						   "- Use the original content as your ONLY source of facts.\n")


class KBRefinementPhase(KBRefinementPhaseProtocol):
	"""
	Conditional KB refinement phase.

	Reformats the LLM's raw response using KB templates/exemplars.
	Only runs when KB templates are present and the response is substantial.
	"""
	
	def __init__(self, llm_model: BaseLanguageModel, timeout_seconds: int = 60):
		self.llm_model=llm_model
		self.timeout_seconds=timeout_seconds
	
	def should_refine(self, kb_context: Optional[ResolvedKBContext], response_text: str) -> bool:
		"""
		Determine if KB refinement should run.

		Returns True only when:
		- KB context exists with templates, exemplars, or checklists
		- The Pass 1 response is substantial (not an error message)
		"""
		if not kb_context:
			return False
		
		has_refinable_entries=bool(kb_context.templates or kb_context.exemplars or kb_context.checklists)
		has_substantial_response=len(response_text or "") >= _MIN_RESPONSE_LENGTH
		
		return has_refinable_entries and has_substantial_response
	
	async def execute(self, original_response: str, kb_context: ResolvedKBContext, tracker: Any, ) -> LLMResult:
		"""
		Execute KB refinement (Pass 2).

		Takes the Pass 1 response and reformats it using KB templates.

		Args:
			original_response: The LLM's Pass 1 output (facts + analysis)
			kb_context: Resolved KB context with templates/exemplars
			tracker: Telemetry tracker

		Returns:
			LLMResult with the refined response
		"""
		tracker.start_stage("kb_refinement")
		
		# Build the refinement prompt
		template_block=self._build_template_block(kb_context)
		
		messages=[SystemMessage(content=_REFINEMENT_SYSTEM_PROMPT),
				  SystemMessage(content=f"TEMPLATE TO FOLLOW:\n{template_block}"),
				  HumanMessage(content=(f"Reformat the following content to match the template above. "
										f"Preserve all facts, names, dates, and details.\n\n"
										f"ORIGINAL CONTENT:\n{original_response}")), ]
		
		try:
			llm_response=await asyncio.wait_for(asyncio.to_thread(self.llm_model.invoke, messages),
												timeout=self.timeout_seconds, )
			
			refined_text=getattr(llm_response, "content", str(llm_response)) or ""
			
			# Extract token usage
			token_usage={"input": 0, "output": 0, "total": 0}
			usage_meta=getattr(llm_response, "usage_metadata", None)
			if usage_meta:
				token_usage={"input": getattr(usage_meta, "input_tokens", 0),
							 "output": getattr(usage_meta, "output_tokens", 0),
							 "total": getattr(usage_meta, "total_tokens", 0), }
			
			logger.info(f"KB refinement complete: {len(original_response)} → {len(refined_text)} chars",
						extra={"token_usage": token_usage}, )
			
			tracker.end_stage("kb_refinement",
							  metadata={"original_length": len(original_response), "refined_length": len(refined_text),
										"token_usage": token_usage, })
			
			return LLMResult(response_text=refined_text, token_usage=token_usage)
		
		except asyncio.TimeoutError:
			logger.warning("KB refinement timed out, returning original response")
			tracker.end_stage("kb_refinement", metadata={"error": "timeout"})
			tracker.add_warning("KB_REFINEMENT_TIMEOUT",
				"KB refinement (Pass 2) timed out, returning Pass 1 response",
				"kb_refinement", "degraded")
			return LLMResult(response_text=original_response)
		
		except Exception as e:
			logger.warning(f"KB refinement failed, returning original response: {e}")
			tracker.end_stage("kb_refinement", metadata={"error": str(e)})
			tracker.add_warning("KB_REFINEMENT_FAILED",
				f"KB refinement (Pass 2) failed: {e}, returning Pass 1 response",
				"kb_refinement", "degraded")
			return LLMResult(response_text=original_response)
	
	@staticmethod
	def _build_template_block(kb_context: ResolvedKBContext) -> str:
		"""Build the template text from KB entries for the refinement prompt."""
		blocks=[]
		
		for t in kb_context.templates:
			blocks.append(f"[{t.get('title', 'Template')}]\n{t.get('content', '')}")
		
		for e in kb_context.exemplars:
			blocks.append(f"[Example: {e.get('title', 'Exemplar')}]\n{e.get('content', '')}")
		
		for c in kb_context.checklists:
			blocks.append(f"[Checklist: {c.get('title', 'Checklist')}]\n{c.get('content', '')}")
		
		return "\n\n".join(blocks)