"""
Smart Context Window Manager for intelligent context selection and optimization.

This module provides the SmartContextManager class that optimizes context
to fit within token budgets while maximizing relevance to the current query.
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple, Callable

import tiktoken
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage

from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-manager")


@dataclass
class OptimizedContext:
	"""
	Result of context optimization containing selected elements within token budget.
	"""
	selected_messages: List[BaseMessage]
	selected_summaries: Optional[str]
	selected_tool_results: List[BaseMessage]
	selected_resources: List[Dict[str, Any]]
	total_tokens: int
	ranking_scores: Dict[str, float]
	budget_utilization: float=0.0
	dropped_elements: Dict[str, int]=None
	optimization_warnings: List[Dict[str, str]]=None
	token_breakdown: Dict[str, int]=None
	
	def __post_init__(self):
		"""Initialize mutable defaults if not provided."""
		if self.dropped_elements is None:
			self.dropped_elements={}
		if self.optimization_warnings is None:
			self.optimization_warnings=[]
		if self.token_breakdown is None:
			self.token_breakdown={}
	
	def get_metrics(self) -> Dict[str, Any]:
		"""
		Get optimization metrics for monitoring and debugging.
		
		Returns:
			Dictionary containing optimization metrics including token usage,
			budget utilization, and counts of dropped elements.
		"""
		return {"total_tokens": self.total_tokens, "budget_utilization": self.budget_utilization,
				"budget_utilization_pct": f"{self.budget_utilization * 100:.1f}%",
				"dropped_messages": self.dropped_elements.get("messages", 0),
				"dropped_tool_results": self.dropped_elements.get("tool_results", 0),
				"dropped_resources": self.dropped_elements.get("resources", 0),
				"summary_truncated": self.dropped_elements.get("summary_truncated", False),
				"selected_message_count": len(self.selected_messages),
				"selected_tool_result_count": len(self.selected_tool_results),
				"selected_resource_count": len(self.selected_resources),
				"token_breakdown": self.token_breakdown, }


class SmartContextManager:
	"""
	Manages context window by selecting most relevant content within token budget.
	
	Prioritization strategy:
	1. Recent messages (last N, always included)
	2. Tool results (truncated if needed)
	3. Summaries (handles older context)
	4. Resources (ranked by relevance if reranker available)
	
	Older messages beyond recent_message_count are NOT included -
	the rolling summary captures that context more efficiently.
	"""
	
	def __init__(self, reranker: Optional[Any] = None, token_counter: Optional[Callable[[str], int]] = None,
				 max_tokens: int = 16000, encoding_name: str = "cl100k_base", recent_message_count: int = 10,
				 apply_strategy_budgets: bool = False):
		"""
		Initialize the Smart Context Manager.
		
		Args:
			reranker: Optional reranker for resource relevance scoring
			token_counter: Optional custom token counting function
			max_tokens: Maximum tokens allowed in optimized context
			encoding_name: Tiktoken encoding name for token counting
			recent_message_count: Default recent messages to preserve (default: 10)
								  Adaptive window adjusts this per-query (4-16).
			apply_strategy_budgets: Apply ContextStrategy budget recommendations.
									False keeps the strategy trace-only for safe rollout.
		"""
		self.reranker=reranker
		self.max_tokens=max_tokens
		self.recent_message_count=recent_message_count
		if isinstance(apply_strategy_budgets, str):
			self.apply_strategy_budgets=apply_strategy_budgets.strip().lower() in {"1", "true", "yes", "on"}
		else:
			self.apply_strategy_budgets=bool(apply_strategy_budgets)
		
		# Initialize tiktoken encoder
		try:
			self.encoder=tiktoken.get_encoding(encoding_name)
		except Exception:
			# Fallback to a common encoding if specified one fails
			self.encoder=tiktoken.get_encoding("cl100k_base")
		
		# Use custom token counter if provided, otherwise use tiktoken
		if token_counter:
			self.token_counter=token_counter
		else:
			self.token_counter=self._count_tokens_tiktoken
		
		# Token count cache for performance optimization (bounded to prevent Fargate OOM)
		import collections
		self._token_cache: collections.OrderedDict[str, int]=collections.OrderedDict()
	
	# ── Adaptive History Window ─────────────────────────────────
	# Follow-up queries need more history; standalone queries need less.
	# This optimizes token budget — more room for tool results when
	# history isn't needed, more history when it is.
	_FOLLOWUP_INDICATORS=frozenset(
		{"this", "that", "these", "those", "it", "them", "above", "previous", "earlier", "before", "next", "also",
		 "another", "more", "further", "same", "similar", "again", "continue", "what about", "how about", "and the",
		 "but what", })
	
	@staticmethod
	def _planned_message_count(query_type: str, chat_history_length: int, default_count: int) -> int:
		mapping={
			"conversational": 2,
			"follow_up": 16,
			"comparative": 12,
			"analytical": 8,
			"generative": 8,
			"factual": 6,
		}
		target=mapping.get(str(query_type or "").lower())
		if target is None:
			return min(default_count, chat_history_length)
		return min(target, chat_history_length)

	def _heuristic_message_count(self, query: str, chat_history_length: int) -> Tuple[int, bool]:
		"""
		Dynamically adjust history window based on query type.
		
		- Follow-up queries (short, referential): more history (up to 12)
		- Standalone queries (long, self-contained): less history (4-6)
		- Default: configured recent_message_count
		
		Vertical-agnostic — works for any domain.
		
		Args:
			query: Current user query
			chat_history_length: Number of messages in chat history
			
		Returns:
			Tuple of (number of recent messages to include, detected_followup)
		"""
		if chat_history_length==0:
			return 0, False
		
		query_lower=query.lower().strip()
		query_words=query_lower.split()
		word_count=len(query_words)
		
		# Short query with referential words → follow-up, needs more history
		is_followup=(word_count <= 10 and any(indicator in query_lower for indicator in self._FOLLOWUP_INDICATORS))
		
		if is_followup:
			# Give more history for follow-ups (up to 16 messages = 8 turns)
			return min(16, chat_history_length), True
		
		# Long, self-contained query → standalone, needs less history
		if word_count >= 20:
			return min(6, chat_history_length), False
		
		# Default
		return min(self.recent_message_count, chat_history_length), False

	def _compute_adaptive_message_count(self, query: str, chat_history_length: int,
										context_strategy: Optional[Any] = None) -> int:
		"""
		Use ContextPlan intent when available, with a local heuristic fallback.

		The deterministic planner owns query classification. The local heuristic
		remains as a safety net for obviously referential short follow-ups.
		"""
		heuristic_count, heuristic_followup=self._heuristic_message_count(query, chat_history_length)
		if not context_strategy:
			return heuristic_count

		query_type=str(getattr(context_strategy, "query_type", "") or "").lower()
		if not query_type or query_type == "unknown":
			return heuristic_count

		planned_count=self._planned_message_count(query_type, chat_history_length, self.recent_message_count)
		if heuristic_followup and heuristic_count > planned_count:
			return heuristic_count
		return planned_count

	@staticmethod
	def _summary_budget_limit(max_tokens: int, adaptive_count: int) -> int:
		"""
		Summary is a backfill for conversational memory, not a peer of raw history.
		As the retained raw history window grows, summary budget shrinks.
		"""
		if adaptive_count >= 12:
			pct=0.06
		elif adaptive_count >= 8:
			pct=0.10
		elif adaptive_count >= 4:
			pct=0.16
		else:
			pct=0.20
		return max(200, int(max_tokens * pct))
	
	def _count_tokens_tiktoken(self, text: str) -> int:
		"""
		Count tokens using tiktoken encoder.
		
		Args:
			text: Text to count tokens for
			
		Returns:
			Number of tokens in the text
		"""
		if not text:
			return 0
		return len(self.encoder.encode(text))
	
	def _count_message_tokens(self, message: BaseMessage) -> int:
		"""
		Count tokens in a message including role overhead with caching.
		
		Uses a cache to avoid recounting tokens for the same message content.
		Different message types have different overhead costs.
		
		Args:
			message: Message to count tokens for
			
		Returns:
			Number of tokens including message formatting overhead
		"""
		# Create cache key from message content and type
		content_str=str(message.content)
		message_type=message.__class__.__name__
		cache_key=f"{message_type}:{hash(content_str)}"
		
		# Check cache first
		if cache_key in self._token_cache:
			return self._token_cache[cache_key]
		
		# Count content tokens
		content_tokens=self.token_counter(content_str)
		
		# More accurate overhead based on message type
		# Different message types have different formatting overhead
		overhead_map={"SystemMessage": 4, "HumanMessage": 4, "AIMessage": 4, "FunctionMessage": 7,
					  # Function calls have more overhead
					  "ToolMessage": 7,  # Tool messages have more overhead
					  }
		overhead=overhead_map.get(message_type, 4)
		
		total_tokens=content_tokens + overhead
		
		# Cache the result with LRU bounds
		self._token_cache[cache_key]=total_tokens
		if len(self._token_cache) > 5000:
			self._token_cache.popitem(last=False)
		
		return total_tokens
	
	async def optimize_context(self, query: str, chat_history: List[BaseMessage], summaries: Optional[str],
							   tool_results: List[BaseMessage], resources: List[Dict[str, Any]],
							   kb_entries: Optional[List[Dict[str, Any]]] = None,
							   context_strategy: Optional[Any] = None,
							   tool_metadata_by_name: Optional[Dict[str, Dict[str, Any]]] = None,
							   evidence_brief_token_reserve: int = 0) -> OptimizedContext:
		"""
		Select context elements to fit token budget.
		
		Prioritization:
		1. Recent messages (last N) - immediate context
		2. Tool results - current query data
		3. Summaries - older context (compressed)
		4. Resources - business knowledge
		
		Args:
			query: Current user query
			chat_history: Previous conversation messages
			summaries: Rolling summary of older conversation
			tool_results: Tool execution result messages
			resources: Business resource dictionaries
			kb_entries: Optional list of Knowledge Base entries (pre-budgeted)
			
		Returns:
			OptimizedContext with selected elements within token budget
		"""
		effective_max_tokens=max(256, self.max_tokens - max(0, int(evidence_brief_token_reserve or 0)))
		used_tokens=0
		ranking_scores={}
		dropped_elements={"messages": 0, "tool_results": 0, "resources": 0, "summary_truncated": False}
		
		planned={}
		if self.apply_strategy_budgets:
			planned=getattr(context_strategy, "planned", None) or {}

		def _planned_budget_pct(key: str, default: float) -> float:
			try:
				value=float(planned.get(key, default))
				return max(0.0, min(value, 1.0))
			except (TypeError, ValueError):
				return default

		# Knowledge Base context is pre-budgeted by the Business Service.
		# ContextPlan budget enforcement is rollout-gated. By default the plan
		# remains observability-only and legacy caps are preserved.
		kb_budget_limit=int(effective_max_tokens * _planned_budget_pct("kb_budget_pct", 0.4))
		history_budget_limit=int(effective_max_tokens * _planned_budget_pct("history_budget_pct", 1.0))
		evidence_budget_limit=int(effective_max_tokens * _planned_budget_pct("evidence_budget_pct", 1.0))
		kb_tokens_raw=sum(entry.get("token_count", 0) for entry in (kb_entries or []))
		kb_tokens=min(kb_budget_limit, kb_tokens_raw)
		
		if kb_tokens_raw > kb_budget_limit:
			logger.warning(f"KB context exceeded 40% budget ({kb_tokens_raw} > {kb_budget_limit}). Hard capping.")
			_opt_warnings=[{"code": "CONTEXT_BUDGET_EXCEEDED",
				"message": f"KB context exceeded 40% budget ({kb_tokens_raw} > {kb_budget_limit} tokens)",
				"stage": "context_optimization", "severity": "warning"}]
		else:
			_opt_warnings=[]
		
		used_tokens+=kb_tokens
		
		# Count query tokens (always included)
		query_tokens=self.token_counter(query) + 4
		used_tokens+=query_tokens
		history_tokens=0
		tool_results_tokens=0
		summary_tokens_used=0
		resource_tokens_used=0
		
		# Step 1: Include recent messages (adaptive window based on query type)
		adaptive_count=self._compute_adaptive_message_count(query, len(chat_history), context_strategy)
		if adaptive_count > 0 and chat_history:
			recent_messages=chat_history[-adaptive_count:]
		else:
			recent_messages=[]
		dropped_elements["messages"]=max(0, len(chat_history) - len(recent_messages))
		
		selected_messages=[]
		for msg in recent_messages:
			msg_tokens=self._count_message_tokens(msg)
			if used_tokens + msg_tokens <= effective_max_tokens and history_tokens + msg_tokens <= history_budget_limit:
				selected_messages.append(msg)
				used_tokens+=msg_tokens
				history_tokens+=msg_tokens
				ranking_scores[f"recent_msg_{len(selected_messages)}"]=1.0
			else:
				logger.warning(f"Cannot fit all recent messages. Used: {used_tokens}, Needed: {msg_tokens}")
				dropped_elements["messages"]+=1
				break
		
		# Step 2: Include tool results (prioritize evidence-bearing outputs, truncate if needed)
		selected_tool_results=[]
		if tool_results and used_tokens < effective_max_tokens:
			available_tokens=min(effective_max_tokens - used_tokens, evidence_budget_limit)
			selected_tool_results, dropped_count=self._prioritize_tool_results(
				tool_results, available_tokens, tool_metadata_by_name)
			dropped_elements["tool_results"]=dropped_count
			
			# Count actual tokens used by selected tool results
			tool_results_tokens=sum(self._count_message_tokens(result) for result in selected_tool_results)
			# Ensure we don't exceed budget (safety check)
			if used_tokens + tool_results_tokens <= effective_max_tokens:
				used_tokens+=tool_results_tokens
				for i in range(len(selected_tool_results)):
					ranking_scores[f"tool_result_{i + 1}"]=0.9 - (i * 0.05)  # Decay score for older results
			else:
				# If truncation wasn't perfect, remove tool results
				logger.warning(f"Tool results truncation exceeded budget, skipping tool results")
				dropped_elements["tool_results"]=len(tool_results)
				selected_tool_results=[]
				tool_results_tokens=0
		
		# Step 4: Include summaries if space permits
		selected_summaries=None
		summary_budget_limit=self._summary_budget_limit(effective_max_tokens, adaptive_count)
		if summaries and used_tokens < effective_max_tokens:
			summary_tokens=self.token_counter(summaries)
			if used_tokens + summary_tokens <= effective_max_tokens and summary_tokens <= summary_budget_limit:
				selected_summaries=summaries
				used_tokens+=summary_tokens
				summary_tokens_used=summary_tokens
				ranking_scores["summaries"]=0.7
			else:
				# Truncate summary to fit
				available_tokens=min(effective_max_tokens - used_tokens, summary_budget_limit)
				if available_tokens > 100:  # Only include if we have meaningful space
					truncated_summary=self._truncate_text(summaries, available_tokens)
					truncated_tokens=self.token_counter(truncated_summary)
					# Double-check we don't exceed budget after truncation
					if used_tokens + truncated_tokens <= effective_max_tokens:
						selected_summaries=truncated_summary
						used_tokens+=truncated_tokens
						summary_tokens_used=truncated_tokens
						ranking_scores["summaries_truncated"]=0.6
						dropped_elements["summary_truncated"]=True
		
		# Step 5: Include resources (rank by relevance if reranker available)
		selected_resources=[]
		if resources and used_tokens < effective_max_tokens:
			ranked_resources=self._rank_resources(query, resources)
			
			for resource, score in ranked_resources:
				resource_text=str(resource.get("content", ""))
				# Add overhead for resource formatting (similar to messages)
				resource_tokens=self.token_counter(resource_text) + 2
				
				if used_tokens + resource_tokens <= effective_max_tokens:
					selected_resources.append(resource)
					used_tokens+=resource_tokens
					resource_tokens_used+=resource_tokens
					ranking_scores[f"resource_{len(selected_resources)}"]=score
				else:
					dropped_elements["resources"]+=1
		
		# Calculate budget utilization
		budget_utilization=used_tokens / effective_max_tokens if effective_max_tokens > 0 else 0.0
		
		logger.info(f"Context optimization complete. Used {used_tokens}/{effective_max_tokens} tokens "
					f"({budget_utilization * 100:.1f}% utilization). "
					f"Dropped: {dropped_elements['messages']} messages, "
					f"{dropped_elements['tool_results']} tool results, "
					f"{dropped_elements['resources']} resources")
		
		# Emit warnings for significant truncation events
		if dropped_elements.get("tool_results", 0) > 0:
			_opt_warnings.append({"code": "TOOL_RESULT_TRUNCATED",
				"message": f"{dropped_elements['tool_results']} tool result(s) truncated or dropped",
				"stage": "context_optimization", "severity": "warning"})
		if dropped_elements.get("messages", 0) > 0:
			_opt_warnings.append({"code": "HISTORY_TRUNCATED",
				"message": f"{dropped_elements['messages']} history message(s) dropped",
				"stage": "context_optimization", "severity": "info"})
		if dropped_elements.get("summary_truncated"):
			_opt_warnings.append({"code": "SUMMARY_TRUNCATED",
				"message": "Rolling summary was truncated to fit context budget",
				"stage": "context_optimization", "severity": "info"})
		
		return OptimizedContext(selected_messages=selected_messages, selected_summaries=selected_summaries,
								selected_tool_results=selected_tool_results, selected_resources=selected_resources,
								total_tokens=used_tokens, ranking_scores=ranking_scores,
								budget_utilization=budget_utilization, dropped_elements=dropped_elements,
								optimization_warnings=_opt_warnings,
								token_breakdown={
									"query": query_tokens,
									"kb": kb_tokens,
									"history": history_tokens,
									"tool_results": tool_results_tokens,
									"summary": summary_tokens_used,
									"resources": resource_tokens_used,
								})
	
	def _rank_resources(self, query: str, resources: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], float]]:
		"""
		Rank resources by relevance to current query.
		
		If a reranker is available, uses it for semantic relevance scoring based on
		resource names and summaries. Otherwise, uses original order as relevance proxy.
		
		Args:
			query: Current user query
			resources: List of resource dictionaries
			
		Returns:
			List of (resource, score) tuples sorted by relevance (highest first)
		"""
		if not resources:
			return []
		
		if self.reranker:
			# Use reranker for semantic relevance
			try:
				# Create searchable text from resource name and content preview
				resource_texts=[]
				for resource in resources:
					name=resource.get("name", "")
					content=str(resource.get("content", ""))
					# Use name + first 200 chars of content for ranking
					preview=f"{name}: {content[:200]}"
					resource_texts.append(preview)
				
				scores=self.reranker.rerank(query, resource_texts)
				
				# Combine resources with scores
				ranked=list(zip(resources, scores))
				ranked.sort(key=lambda x: x[1], reverse=True)
				return ranked
			except Exception as e:
				logger.warning(f"Resource reranker failed, using original order: {e}")
		
		# Fallback: Use original order with decreasing scores
		ranked=[]
		for i, resource in enumerate(resources):
			# Score from 0.5 to 0.3 based on position
			score=0.5 - (0.2 * (i / max(len(resources), 1)))
			ranked.append((resource, score))
		
		return ranked
	
	@staticmethod
	def _tool_result_priority(message: BaseMessage,
							  tool_metadata_by_name: Optional[Dict[str, Dict[str, Any]]] = None) -> Tuple[int, int]:
		tool_name=str(getattr(message, "name", "") or "")
		metadata=(tool_metadata_by_name or {}).get(tool_name, {})
		provides=metadata.get("provides") or []
		category=str(metadata.get("category", "") or "").lower()
		category_rank={
			"search": 0,
			"analysis": 1,
			"generation": 2,
			"lookup": 3,
		}.get(category, 4)
		return (0 if provides else 1, category_rank)

	def _prioritize_tool_results(self, tool_results: List[BaseMessage], max_tokens: int,
								 tool_metadata_by_name: Optional[Dict[str, Dict[str, Any]]] = None) -> Tuple[
		List[BaseMessage], int]:
		"""
		Prioritize and truncate tool results to fit token budget.
		
		Strategy:
		1. Provider/evidence tools are prioritized over downstream synthesis tools
		2. Keep the best evidence-bearing results in full when possible
		3. Envelope-aware truncation: drop ``data`` first, keep ``summary`` + ``citations``
		4. Preserve original chronological order in the final prompt
		
		Args:
			tool_results: List of tool result messages
			max_tokens: Maximum tokens available for tool results
			
		Returns:
			Tuple of (selected tool results, count of dropped results)
		"""
		if not tool_results:
			return [], 0
		
		# Calculate total tokens needed
		total_tokens=sum(self._count_message_tokens(msg) for msg in tool_results)
		
		# If all results fit, return them as-is
		if total_tokens <= max_tokens:
			return tool_results, 0
		
		# Otherwise, prioritize irreplaceable evidence providers first, then
		# consumer/synthesis tools. Preserve original order in the final prompt.
		selected: List[Tuple[int, BaseMessage]]=[]
		remaining_tokens=max_tokens
		dropped_count=0
		truncated_once=False
		
		candidates=sorted(
			enumerate(tool_results),
			key=lambda item: (self._tool_result_priority(item[1], tool_metadata_by_name), item[0]),
		)
		for original_index, result in candidates:
			result_tokens=self._count_message_tokens(result)
			
			if result_tokens <= remaining_tokens:
				# Result fits, include as-is
				selected.append((original_index, result))
				remaining_tokens-=result_tokens
			elif not truncated_once and remaining_tokens > 100:  # Truncate if we have meaningful space
				# Envelope-aware truncation: drop data, keep summary + citations
				truncated_msg=self._truncate_envelope_or_raw(result, remaining_tokens)
				selected.append((original_index, truncated_msg))
				remaining_tokens-=self._count_message_tokens(truncated_msg)
				dropped_count+=1
				truncated_once=True
			else:
				# No more space, count as dropped
				dropped_count+=1
		
		selected.sort(key=lambda item: item[0])
		return [result for _, result in selected], dropped_count
	
	def _truncate_envelope_or_raw(self, message: BaseMessage, max_tokens: int) -> BaseMessage:
		"""
		Truncate a tool result message, preferring envelope-aware truncation.
		
		If the content is a ToolResultEnvelope JSON, drops ``data`` first while
		preserving ``summary`` and ``citations``. Falls back to raw truncation.
		"""
		import json
		content=str(message.content)
		
		try:
			parsed=json.loads(content)
			# Check if it's an envelope (has tool_name + status)
			if isinstance(parsed, dict) and "tool_name" in parsed and "status" in parsed:
				# Drop data first — summary + citations are the priority
				parsed["data"]=None
				parsed["truncated"]=True
				slim=json.dumps(parsed)
				slim_tokens=self.token_counter(slim)
				if slim_tokens <= max_tokens:
					return self._create_message_from_type(message, slim)
				# Even without data it's too big — truncate summary
				parsed["summary"]=self._truncate_text(parsed.get("summary", ""), max_tokens // 2)
				return self._create_message_from_type(message, json.dumps(parsed))
		except (json.JSONDecodeError, TypeError):
			pass
		
		# Fallback: raw string truncation
		truncated_content=self._truncate_text(content, max_tokens)
		return self._create_message_from_type(message, truncated_content)
	
	def _create_message_from_type(self, original: BaseMessage, content: str) -> BaseMessage:
		"""Create a new message of the same type with new content."""
		if isinstance(original, HumanMessage):
			return HumanMessage(content=content)
		elif isinstance(original, AIMessage):
			return AIMessage(
				content=content,
				additional_kwargs=getattr(original, "additional_kwargs", {}) or {},
				response_metadata=getattr(original, "response_metadata", {}) or {},
				tool_calls=getattr(original, "tool_calls", []) or [],
				invalid_tool_calls=getattr(original, "invalid_tool_calls", []) or [],
			)
		elif isinstance(original, ToolMessage):
			return ToolMessage(
				content=content,
				tool_call_id=getattr(original, "tool_call_id", ""),
				name=getattr(original, "name", None),
			)
		elif isinstance(original, SystemMessage):
			return SystemMessage(content=content)
		else:
			return AIMessage(content=content)
	
	def _truncate_text(self, text: str, max_tokens: int) -> str:
		"""
		Truncate text to fit within token budget.
		
		Adds ellipsis to indicate truncation.
		
		Args:
			text: Text to truncate
			max_tokens: Maximum tokens allowed
			
		Returns:
			Truncated text with ellipsis if needed
		"""
		if not text:
			return ""
		
		# Encode and truncate
		tokens=self.encoder.encode(text)
		
		if len(tokens) <= max_tokens:
			return text
		
		# Truncate tokens and decode
		# Reserve 3 tokens for ellipsis
		truncated_tokens=tokens[:max_tokens - 3]
		truncated_text=self.encoder.decode(truncated_tokens)
		
		return truncated_text + "..."
