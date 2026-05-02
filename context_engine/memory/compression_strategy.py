# context_engine/memory/compression_strategy.py
"""
Memory Compression Strategy - Handles compression and rollup of conversation history.

Extracted from PersistenceCoordinator to follow Single Responsibility Principle.
Implements MemoryCompressionProtocol from core/interfaces.py.
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from langchain_classic.memory import ConversationSummaryBufferMemory
from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

from context_engine.core.interfaces import MemoryCompressionProtocol
from context_engine.memory.intelligent_compressor import IntelligentMemoryCompressor
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine")


@dataclass
class CompressionResult:
	"""Result of compression/rollup operation."""
	summary: str
	retained_messages: List[BaseMessage]
	compression_applied: bool
	rollup_applied: bool
	summary_updated: bool
	timings: Dict[str, float]


class DefaultCompressionStrategy(MemoryCompressionProtocol):
	"""
	Default implementation of memory compression strategy.
	
	Handles:
	- Token budget monitoring
	- Unified compress+rollup (single LLM call)
	- Rolling summary updates
	
	OPTIMIZED FLOW (max 1 LLM call per turn):
	┌─────────────────────────────────────────────────────────────────────┐
	│ Check triggers:                                                     │
	│    ├─ Token budget > threshold → Unified Compress+Rollup (LLM call) │
	│    ├─ Turn count >= N         → Unified Compress+Rollup (LLM call)  │
	│    └─ Turn count % 5 == 0     → Rolling Summary only (LLM call)     │
	└─────────────────────────────────────────────────────────────────────┘
	
	Key optimization: Compression and Rollup are merged into ONE operation
	since both do the same thing (summarize older messages).
	"""
	
	def __init__(self, language_model: BaseLanguageModel, *, max_token_limit: int = 1600,
				 compression_threshold: float = 0.8, compression_target: float = 0.6, compression_keep_recent: int = 3,
				 rollup_every_n_turns: int = 10, keep_last_messages: int = 4, max_summary_tokens: int = 1600, ):
		"""
		Initialize compression strategy.
		
		Args:
			language_model: LLM for generating summaries
			max_token_limit: Maximum tokens for buffer memory
			compression_threshold: Token budget threshold to trigger compression (0.8 = 80%)
			compression_target: Target compression ratio (0.6 = 40% reduction)
			compression_keep_recent: Messages to keep in full during compression
			rollup_every_n_turns: Turns before triggering rollup
			keep_last_messages: Messages to keep after rollup
			max_summary_tokens: Hard cap on rolling summary size (default: 1600)
		"""
		self.language_model=language_model
		self.max_token_limit=max_token_limit
		self.compression_threshold=compression_threshold
		self.compression_keep_recent=compression_keep_recent
		self.rollup_every_n_turns=rollup_every_n_turns
		self.keep_last_messages=keep_last_messages
		self.max_summary_tokens=max_summary_tokens
		
		# Initialize intelligent compressor
		self.compressor=IntelligentMemoryCompressor(llm=language_model, compression_target=compression_target)
	
	# ── Summary prompt — narrative-first, professional work session style ──────
	SUMMARY_PROMPT = (
		"You are writing a professional briefing note for a practitioner's work session with an AI assistant. "
		"Write a dense, narrative summary that reads like a handover note — not a transcript.\n\n"
		"WHAT TO CAPTURE:\n"
		"- Every topic or project discussed: parties, key facts, document names, clause/section numbers, amounts, dates\n"
		"- What was found or analyzed in each topic\n"
		"- Decisions made, strategies discussed, next actions identified\n"
		"- Tools used and what they returned (e.g., 'document_search found agreement from 2024')\n\n"
		"WHAT TO DROP:\n"
		"- Greetings, filler phrases, generic AI disclaimers\n"
		"- Repeated questions or tool execution mechanics\n"
		"- Anything that wouldn't help a colleague pick up where this session left off\n\n"
		"FORMAT: Write in flowing paragraphs grouped by topic or project. "
		"Use topic names as headings if multiple topics were discussed. "
		"Be specific — names, numbers, dates, document references matter.\n\n"
		"Existing summary:\n{existing_summary}\n\n"
		"New messages:\n{new_messages}\n\n"
		"Updated briefing note:"
	)
	
	def compress_and_rollup(self, *, messages: List[BaseMessage], prior_summary: str, keep_recent: int,
							max_token_limit: int, ) -> Dict[str, Any]:
		"""
		Compress older messages and generate updated summary.
		
		Protocol method implementation.
		
		Args:
			messages: Current conversation messages
			prior_summary: Existing rolling summary
			keep_recent: Number of recent messages to keep
			max_token_limit: Token budget limit
			
		Returns:
			Dict with: summary, retained_messages, compression_applied, rollup_applied
		"""
		import time
		timings={}
		start=time.time()
		
		if not messages or len(messages) <= keep_recent:
			return {"summary": prior_summary, "retained_messages": messages, "compression_applied": False,
					"rollup_applied": False, "summary_updated": False, "timings": {"compress_rollup_ms": 0.0}}
		
		# Determine cutoff
		cutoff_index=max(0, len(messages) - keep_recent)
		older_messages=messages[:cutoff_index]
		retained_messages=messages[cutoff_index:]
		
		if not older_messages:
			return {"summary": prior_summary, "retained_messages": retained_messages, "compression_applied": False,
					"rollup_applied": False, "summary_updated": False, "timings": {"compress_rollup_ms": 0.0}}
		
		# Single LLM call to summarize older messages with professional-grade prompt
		new_summary=self._generate_professional_summary(older_messages, prior_summary)
		
		# Enforce hard cap on summary size to prevent unbounded growth
		new_summary=self._enforce_summary_cap(new_summary)
		
		timings["compress_rollup_ms"]=(time.time() - start) * 1000
		
		return {"summary": new_summary, "retained_messages": retained_messages, "compression_applied": True,
				"rollup_applied": True, "summary_updated": True, "timings": timings}
	
	def should_compress(self, messages: List[BaseMessage], turn_count: int) -> tuple[bool, str]:
		"""
		Determine if compression/rollup is needed.
		
		Args:
			messages: Current conversation messages
			turn_count: Current turn count in session
			
		Returns:
			Tuple of (should_compress, reason)
		"""
		# Check token budget
		if len(messages) > self.compression_keep_recent:
			current_token_count=self.compressor._count_message_tokens(messages)
			token_budget_threshold=int(self.max_token_limit * self.compression_threshold)
			
			if current_token_count >= token_budget_threshold:
				return True, "token_budget_exceeded"
		
		# Check turn threshold
		if turn_count >= self.rollup_every_n_turns:
			return True, "turn_threshold_reached"
		
		return False, "no_compression_needed"
	
	def generate_rolling_summary(self, user_text: str, ai_text: str, prior_summary: str,
								 full_history: Optional[List[BaseMessage]] = None) -> str:
		"""
		Generate or update the rolling session summary.

		On the first generation (prior_summary is empty), uses the full session
		history so the summary covers everything discussed, not just the last turn.
		On subsequent updates, uses the delta (last turn) to extend the existing summary.

		Args:
			user_text: User's message this turn
			ai_text: AI's response this turn
			prior_summary: Existing rolling summary (empty on first generation)
			full_history: All session messages — used when prior_summary is empty

		Returns:
			Updated summary string
		"""
		if not prior_summary and full_history:
			# First generation — summarize the entire session history
			messages_to_summarize = full_history
		else:
			# Incremental update — only the new turn
			messages_to_summarize = []
			if user_text:
				messages_to_summarize.append(HumanMessage(content=user_text))
			if ai_text:
				messages_to_summarize.append(AIMessage(content=ai_text))

		if not messages_to_summarize:
			return prior_summary

		updated = self._generate_professional_summary(messages_to_summarize, prior_summary)
		return self._enforce_summary_cap(updated)
	
	def _generate_professional_summary(self, messages: List[BaseMessage], prior_summary: str) -> str:
		"""
		Generate a professional-grade summary using our custom prompt.
		
		Unlike LangChain's generic predict_new_summary, this prompt is tuned
		for professional work sessions — preserving document names, findings,
		dates, and decisions while dropping conversational noise.
		
		Args:
			messages: Messages to summarize
			prior_summary: Existing rolling summary
			
		Returns:
			Updated summary string
		"""
		if not messages:
			return prior_summary
		
		# Format messages as readable text
		msg_lines=[]
		for msg in messages:
			role="User" if isinstance(msg, HumanMessage) else "AI"
			content=getattr(msg, "content", "") or ""
			msg_lines.append(f"{role}: {content}")
		new_messages_text="\n".join(msg_lines)
		
		prompt=self.SUMMARY_PROMPT.format(existing_summary=prior_summary or "(no prior summary)",
										  new_messages=new_messages_text, )
		
		try:
			return self._invoke_text(prompt)
		except Exception as e:
			# Fallback to LangChain's default if custom prompt fails
			logger.warning(f"Custom summary prompt failed, falling back to default: {e}")
			temporary_memory=ConversationSummaryBufferMemory(llm=self.language_model, return_messages=True)
			return temporary_memory.predict_new_summary(messages, prior_summary)
	
	def _enforce_summary_cap(self, summary: str) -> str:
		"""
		Enforce hard token cap on rolling summary.
		
		If the summary exceeds max_summary_tokens, asks the LLM to condense it.
		This prevents unbounded growth over long sessions (100+ turns) where
		the rolling summary accumulates new topics without shedding old ones.
		
		The LLM re-compression preserves the most important themes and recent
		context while discarding stale or redundant information.
		
		Args:
			summary: The rolling summary to check
			
		Returns:
			Original summary if within budget, or LLM-condensed version
		"""
		if not summary:
			return summary
		
		token_count=self.compressor._count_tokens_tiktoken(summary)
		
		if token_count <= self.max_summary_tokens:
			return summary
		
		logger.info(f"Rolling summary exceeds cap ({token_count} > {self.max_summary_tokens} tokens), "
					f"re-compressing with LLM")
		
		try:
			condensed=self._invoke_text(
				f"Condense the following conversation summary to its most important themes, "
				f"key facts, and recent context. Preserve names, dates, and specific details "
				f"that would be needed to continue the conversation naturally. "
				f"Target length: under {self.max_summary_tokens} tokens.\n\n"
				f"SUMMARY TO CONDENSE:\n{summary}")
			
			condensed_tokens=self.compressor._count_tokens_tiktoken(condensed)
			logger.info(f"Summary re-compressed: {token_count} → {condensed_tokens} tokens "
						f"({100 - (condensed_tokens / token_count * 100):.0f}% reduction)")
			return condensed
		
		except Exception as e:
			# If LLM call fails, truncate as a last resort (better than unbounded growth)
			logger.warning(f"Summary re-compression failed, falling back to truncation: {e}")
			encoder=self.compressor.encoder
			tokens=encoder.encode(summary)
			if len(tokens) > self.max_summary_tokens:
				truncated_tokens=tokens[:self.max_summary_tokens]
				return encoder.decode(truncated_tokens)
			return summary

	def _invoke_text(self, prompt: str) -> str:
		"""Invoke the configured LLM across LangChain generations safely."""
		if hasattr(self.language_model, "invoke"):
			response=self.language_model.invoke(prompt)
			content=getattr(response, "content", response)
			if isinstance(content, list):
				return "".join(
					part.get("text", "") if isinstance(part, dict) else str(part)
					for part in content
				).strip()
			return str(content or "").strip()

		predict=getattr(self.language_model, "predict", None)
		if callable(predict):
			return str(predict(prompt) or "").strip()

		raise AttributeError("Configured summarization model does not support invoke() or predict().")
