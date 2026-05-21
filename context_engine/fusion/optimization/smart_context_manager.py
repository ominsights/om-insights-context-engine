"""
Smart Context Window Manager for intelligent context selection and optimization.

This module provides the SmartContextManager class that optimizes context
to fit within token budgets while maximizing relevance to the current query.
"""

from typing import List, Optional, Dict, Any, Callable

import tiktoken
from langchain_core.messages import BaseMessage

from context_engine.fusion.optimization.history_window import (
	compute_adaptive_message_count,
	summary_budget_limit as compute_summary_budget_limit,
)
from context_engine.fusion.optimization.models import OptimizedContext
from context_engine.fusion.optimization.resources import rank_resources
from context_engine.fusion.optimization.tool_results import prioritize_tool_results, truncate_envelope_or_raw
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-manager")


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
				 apply_strategy_budgets: bool = False, summary_budget_floor_tokens: int = 200):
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
			summary_budget_floor_tokens: Minimum summary budget when summaries exist.
		"""
		self.reranker=reranker
		self.max_tokens=max_tokens
		self.recent_message_count=recent_message_count
		if isinstance(apply_strategy_budgets, str):
			self.apply_strategy_budgets=apply_strategy_budgets.strip().lower() in {"1", "true", "yes", "on"}
		else:
			self.apply_strategy_budgets=bool(apply_strategy_budgets)
		self.summary_budget_floor_tokens=max(200, int(summary_budget_floor_tokens or 200))
		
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
		adaptive_count=compute_adaptive_message_count(
			query,
			len(chat_history),
			self.recent_message_count,
			context_strategy,
		)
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
			selected_tool_results, dropped_count=prioritize_tool_results(
				tool_results,
				available_tokens,
				count_message_tokens=self._count_message_tokens,
				truncate_message=lambda message, max_tokens: truncate_envelope_or_raw(
					message,
					max_tokens,
					token_counter=self.token_counter,
					truncate_text=self._truncate_text,
				),
				tool_metadata_by_name=tool_metadata_by_name,
			)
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
				logger.warning("Tool results truncation exceeded budget, skipping tool results")
				dropped_elements["tool_results"]=len(tool_results)
				selected_tool_results=[]
				tool_results_tokens=0
		
		# Step 4: Include summaries if space permits
		selected_summaries=None
		summary_budget_limit=compute_summary_budget_limit(
			effective_max_tokens,
			adaptive_count,
			floor_tokens=self.summary_budget_floor_tokens,
		)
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
			ranked_resources=rank_resources(query, resources, self.reranker)
			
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
