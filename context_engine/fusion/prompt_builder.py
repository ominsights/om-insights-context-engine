# context_engine/fusion/prompt_builder.py
from typing import List, Optional

from langchain_core.messages import BaseMessage, HumanMessage

from context_engine.core.interfaces import PromptBuilderProtocol
from context_engine.fusion.message_builder import DefaultMessageBuilder
from context_engine.fusion.smart_context_manager import SmartContextManager
from context_engine.models.mcp_context import MCPContext
from shared_layer.logging import log_operation, StructuredLogger

logger=StructuredLogger.get_logger("prompt-builder")


class PromptBuilder(PromptBuilderProtocol):
	"""
	Builds final chat messages for LLM invocation from context and tool results.
	
	This builder assembles the complete message sequence for LLM consumption:
	- System prefix with instructions and context
	- Conversation history from memory
	- Current user query
	- Tool selection reasoning (if tools were selected)
	- Tool execution results (if tools were executed)
	- Rolling summary for long-term context
	
	The builder focuses solely on prompt assembly and does not handle
	MCP transport operations or LLM invocation.
	"""
	
	def __init__(self, message_builder: DefaultMessageBuilder,
				 context_manager: Optional[SmartContextManager] = None) -> None:
		"""
		Initialize the Prompt Builder with a message builder component.
		
		Args:
			message_builder: Component for constructing system messages and assembling
						   the final message sequence
			context_manager: Optional SmartContextManager for intelligent context optimization
		"""
		self.message_builder=message_builder
		self.context_manager=context_manager
	
	@log_operation(component="PromptBuilder")
	async def synthesize(self, mcp_context: MCPContext, *, chat_history: List[BaseMessage],
						 selection_message: Optional[BaseMessage], tool_result_messages: List[BaseMessage],
						 summary_memory: str, ) -> List[BaseMessage]:
		"""
		Synthesize the complete message sequence for LLM invocation.
		
		Builds the final prompt by assembling all components in the correct order:
		1. System prefix with instructions and context from MCP context
		2. Conversation history from memory (optimized if context manager available)
		3. Current user query
		4. Tool selection message (if tools were selected by MCP client)
		5. Tool result messages (if tools were executed, optimized if context manager available)
		6. Rolling summary for long-term context awareness (optimized if context manager available)
		
		If a SmartContextManager is configured, it will optimize the context to fit
		within token budgets while prioritizing recent messages and relevant content.
		
		The assembled messages are ready for direct invocation by the LLM.
		
		Args:
			mcp_context: Context object containing request, resources, and metadata
			chat_history: List of previous conversation messages from memory
			selection_message: Optional message containing tool selection reasoning
			tool_result_messages: List of messages containing tool execution results
			summary_memory: Rolling summary of older conversation context
			
		Returns:
			List[BaseMessage]: Complete message sequence ready for LLM invocation,
							 ordered appropriately for the conversation flow
		"""
		# Optimize context if context manager is available
		if self.context_manager:
			logger.info("Optimizing context with SmartContextManager")
			
			# Optimize context to fit within token budget
			# Extract raw KB entries from ResolvedKBContext for budget accounting
			# Only count AMBIENT entries for Pass 1 budget.
			# Templates/exemplars/checklists go to Pass 2 (separate LLM call).
			kb_context=getattr(mcp_context, "kb_context", None)
			kb_entries_for_budget=[]
			if kb_context:
				for bucket in [kb_context.policies, kb_context.style_guides, kb_context.terminologies]:
					kb_entries_for_budget.extend(bucket or [])
			
			optimized=await self.context_manager.optimize_context(query=mcp_context.request.query,
																  chat_history=chat_history, summaries=summary_memory,
																  tool_results=tool_result_messages,
																  resources=mcp_context.resources,
																  kb_entries=kb_entries_for_budget,
																  context_strategy=getattr(mcp_context, "context_strategy", None), )
			
			# Use optimized context
			chat_history=optimized.selected_messages
			summary_memory=optimized.selected_summaries or ""
			tool_result_messages=optimized.selected_tool_results
			mcp_context.resources=optimized.selected_resources
			
			# Log optimization metrics for monitoring
			metrics=optimized.get_metrics()
			logger.info(f"Context optimized: {optimized.total_tokens} tokens "
						f"({metrics['budget_utilization_pct']} utilization), "
						f"{len(optimized.selected_messages)} messages, "
						f"{len(optimized.selected_tool_results)} tool results, "
						f"{len(optimized.selected_resources)} resources. "
						f"Dropped: {metrics['dropped_messages']} messages, "
						f"{metrics['dropped_tool_results']} tool results, "
						f"{metrics['dropped_resources']} resources")
			
			# Store optimization warnings on the per-request MCPContext (not on the singleton PromptBuilder)
			mcp_context._optimization_warnings=getattr(optimized, "optimization_warnings", []) or []
			strategy=getattr(mcp_context, "context_strategy", None)
			if strategy:
				dropped=getattr(optimized, "dropped_elements", {}) or {}
				breakdown=getattr(optimized, "token_breakdown", {}) or {}
				strategy.mark_actual(
					evidence_tokens_used=breakdown.get("tool_results", 0),
					history_tokens_used=breakdown.get("history", 0),
					kb_tokens_used=breakdown.get("kb", 0),
					summary_tokens_used=breakdown.get("summary", 0),
					resource_tokens_used=breakdown.get("resources", 0),
					total_context_tokens_used=optimized.total_tokens,
					tool_results_truncated=dropped.get("tool_results", 0) > 0,
					history_truncated=dropped.get("messages", 0) > 0,
					summary_truncated=bool(dropped.get("summary_truncated")),
				)
		
		# Build the system prefix from MCP context
		# Domain-specific instructions + business description are handled by message_builder
		system_prefix=self.message_builder.build_system_prefix(mcp_context)
		
		# Delegate to message builder for final assembly to maintain separation of concerns
		# The message builder handles the complex ordering logic and ensures proper message formatting
		# This allows for easy modification of prompt structure without changing synthesis logic
		messages=self.message_builder.assemble_final(system_prefix=system_prefix, chat_history=chat_history,
													 current_user_turn=HumanMessage(content=mcp_context.request.query),
													 tool_selection_message=selection_message,
													 tool_result_messages=tool_result_messages,
													 summary_memory=summary_memory, )
		return messages
