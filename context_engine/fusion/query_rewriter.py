# context_engine/fusion/query_rewriter.py
"""
Query Rewriter — Expands vague/follow-up queries using conversation context.

Professionals speak in shorthand. On turn 15, a lawyer says "compare the two
clauses" — they mean specific clauses from specific documents discussed earlier.
The rewriter expands that into a precise query that flows through the entire
pipeline: tool selection, tool execution, and the main LLM prompt.

Uses gpt-4o-mini (fast, cheap) — rewriting is expansion, not deep analysis.

Architecture:
  ┌──────────────────────────────────────────────────────────────────┐
  │  User: "what about the penalty?"                                 │
  │                    ↓                                             │
  │  QueryRewriter (gpt-4o-mini, ~200ms)                             │
  │    + conversation_summary                                        │
  │    + recent_messages                                             │
  │    + document_filenames                                          │
  │                    ↓                                             │
  │  RewrittenQuery:                                                 │
  │    rewritten: "Find penalty clause details in the ABC Traders    │
  │               supply agreement from contract_breach.docx"        │
  │    intent: "document_analysis"                                   │
  │    key_entities: ["penalty clause", "ABC Traders",               │
  │                   "contract_breach.docx"]                        │
  │    confidence: 0.95                                              │
  │                    ↓                                             │
  │  Flows to: tool_selection → tool_execution → main LLM prompt     │
  └──────────────────────────────────────────────────────────────────┘
"""

import asyncio
import json
from typing import List, Optional

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage

from context_engine.core.interfaces import QueryRewriterProtocol
from context_engine.models.query_rewrite import RewrittenQuery
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine.query-rewriter")

_SYSTEM_PROMPT=("You are a query expansion assistant for a professional intelligence platform. "
				"Professionals upload documents and use AI tools to analyze them.\n\n"
				"Your job: take the user's latest query and expand it into a precise, "
				"self-contained query using the conversation context provided.\n\n"
				"RULES:\n"
				"- If the query is already clear and self-contained, return it unchanged with confidence 1.0\n"
				"- If the query references prior context ('that clause', 'the other case', 'compare them'), "
				"expand it with specific names, documents, and details from the conversation\n"
				"- If the query is a follow-up ('tell me more', 'what else', 'explain that'), "
				"make explicit what 'that' refers to\n"
				"- NEVER add information that isn't in the conversation context\n"
				"- NEVER change the user's intent — only make it more explicit\n"
				"- Keep the rewritten query concise — expand, don't pad\n\n"
				"Respond with ONLY a JSON object (no markdown, no explanation):\n"
				'{"rewritten": "the expanded query", '
				'"intent": "one of: document_analysis, comparison, drafting, lookup, follow_up, general", '
				'"key_entities": ["entity1", "entity2"], '
				'"confidence": 0.0 to 1.0}\n')


class QueryRewriter(QueryRewriterProtocol):
	"""
	Expands vague queries using conversation context.

	Uses a lightweight LLM (gpt-4o-mini) for fast, cheap rewrites.
	When confidence is below threshold, the original query passes through.
	"""
	
	def __init__(self, language_model: BaseLanguageModel, *, min_confidence: float = 0.6, max_history_messages: int = 6,
			timeout_seconds: float = 10.0, ) -> None:
		self.language_model=language_model
		self.min_confidence=min_confidence
		self.max_history_messages=max_history_messages
		self.timeout_seconds=timeout_seconds
	
	async def rewrite(self, *, query: str, conversation_summary: str = "",
			recent_messages: Optional[List[BaseMessage]] = None, document_filenames: Optional[List[str]] = None,
			domain: str = "all", ) -> RewrittenQuery:
		"""
		Rewrite a query using conversation context.

		For first-turn queries (no history, no summary), returns the original
		unchanged — no LLM call needed.
		"""
		# Fast path: first turn or already-precise query with no context
		has_context=bool(conversation_summary) or bool(recent_messages)
		if not has_context:
			return RewrittenQuery(original=query, rewritten=query, confidence=1.0, was_rewritten=False, )
		
		try:
			result=await asyncio.wait_for(self._rewrite_with_llm(query=query, conversation_summary=conversation_summary,
				recent_messages=recent_messages, document_filenames=document_filenames, domain=domain, ),
				timeout=self.timeout_seconds, )
			
			# Apply confidence threshold
			if result.confidence < self.min_confidence:
				logger.info(f"Rewrite confidence too low ({result.confidence:.2f} < {self.min_confidence}), "
							f"using original query", extra={"original": query, "rewritten": result.rewritten}, )
				return RewrittenQuery(original=query, rewritten=query, intent=result.intent,
					key_entities=result.key_entities, confidence=result.confidence, was_rewritten=False, )
			
			logger.info(f"Query rewritten",
				extra={"original": query, "rewritten": result.rewritten, "intent": result.intent,
					"entities": result.key_entities, "confidence": result.confidence, }, )
			return result
		
		except asyncio.TimeoutError:
			logger.warning(f"Query rewrite timed out after {self.timeout_seconds}s, using original")
			return RewrittenQuery(original=query, rewritten=query, was_rewritten=False)
		except Exception as e:
			logger.warning(f"Query rewrite failed, using original: {e}")
			return RewrittenQuery(original=query, rewritten=query, was_rewritten=False)
	
	async def _rewrite_with_llm(self, *, query: str, conversation_summary: str,
			recent_messages: Optional[List[BaseMessage]], document_filenames: Optional[List[str]],
			domain: str, ) -> RewrittenQuery:
		"""Make the LLM call to rewrite the query."""
		messages: List[BaseMessage]=[SystemMessage(content=_SYSTEM_PROMPT)]
		
		# Build context block
		context_parts=[]
		if conversation_summary:
			context_parts.append(f"CONVERSATION SUMMARY:\n{conversation_summary}")
		if recent_messages:
			trimmed=recent_messages[-self.max_history_messages:]
			history_text="\n".join(f"{'User' if hasattr(m, 'type') and m.type=='human' else 'AI'}: "
								   f"{(m.content or '')[:500]}" for m in trimmed if m.content)
			if history_text:
				context_parts.append(f"RECENT MESSAGES:\n{history_text}")
		if document_filenames:
			context_parts.append(f"USER'S DOCUMENTS: {', '.join(document_filenames[:15])}")
		if domain and domain!="all":
			context_parts.append(f"DOMAIN: {domain}")
		
		if context_parts:
			messages.append(SystemMessage(content="\n\n".join(context_parts)))
		
		messages.append(HumanMessage(content=f"Rewrite this query:\n{query}"))
		
		# Invoke LLM
		response=await asyncio.to_thread(self.language_model.invoke, messages)
		raw_text=getattr(response, "content", str(response)) or ""
		
		# Parse JSON response
		return self._parse_response(query, raw_text)
	
	@staticmethod
	def _parse_response(original_query: str, raw_text: str) -> RewrittenQuery:
		"""Parse the LLM's JSON response into a RewrittenQuery."""
		try:
			# Strip markdown code fences if present
			text=raw_text.strip()
			if text.startswith("```"):
				text=text.split("\n", 1)[-1]
			if text.endswith("```"):
				text=text.rsplit("```", 1)[0]
			text=text.strip()
			
			data=json.loads(text)
			rewritten=data.get("rewritten", original_query)
			
			# If the LLM returned the same query, mark as not rewritten
			is_same=rewritten.strip().lower()==original_query.strip().lower()
			
			return RewrittenQuery(original=original_query, rewritten=rewritten, intent=data.get("intent", "general"),
				key_entities=data.get("key_entities", []), confidence=float(data.get("confidence", 0.8)),
				was_rewritten=not is_same, )
		except (json.JSONDecodeError, ValueError, KeyError) as e:
			logger.warning(f"Failed to parse rewrite response: {e}, raw: {raw_text[:200]}")
			return RewrittenQuery(original=original_query, rewritten=original_query, confidence=0.0,
				was_rewritten=False, )