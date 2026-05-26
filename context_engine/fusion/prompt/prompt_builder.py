# context_engine/fusion/prompt/prompt_builder.py
import json
from typing import Any, Dict, List, Optional

from langchain_core.messages import BaseMessage, HumanMessage

from context_engine.adapters.mcp_server.postprocessing.tool_result_prompt_safety import prompt_safe_tool_message
from context_engine.fusion.protocols import PromptBuilderProtocol
from context_engine.fusion.prompt.message_builder import DefaultMessageBuilder
from context_engine.fusion.optimization.smart_context_manager import SmartContextManager
from context_engine.models.mcp_context import MCPContext
from context_engine.scope import (
	record_context_has_non_document_sources,
	record_context_resources,
)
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
		self._evidence_brief_char_limit=900
		self._evidence_brief_token_reserve=250

	@staticmethod
	def _display_label(name: str) -> str:
		return name.replace("_", " ").strip().title()

	def _build_variable_context_resources(self, mcp_context: MCPContext) -> List[Dict[str, Any]]:
		"""
		Normalize variable per-request context into budgetable blocks.

		Stable prompt instructions and ambient KB stay in the system prefix.
		Session memory, cross-session memory, and ad hoc resources are routed through the
		SmartContextManager so they are honestly budgeted.
		"""
		items: List[Dict[str, Any]]=[]

		items.extend(record_context_resources(mcp_context.request))

		for key, value in (mcp_context.memory or {}).items():
			text=str(value or "").strip()
			if not text:
				continue
			items.append({
				"name": key,
				"content": text,
				"source_kind": "memory",
			})

		for resource in mcp_context.resources or []:
			if not isinstance(resource, dict):
				continue
			if resource.get("name") == "business_description":
				continue
			text=str(resource.get("content", "") or "").strip()
			if not text:
				continue
			items.append({
				"name": resource.get("name", "resource"),
				"content": text,
				"source_kind": resource.get("source_kind", "resource"),
			})

		return items

	def _format_variable_context_blocks(self, variable_resources: List[Dict[str, Any]]) -> List[str]:
		blocks: List[str]=[]
		for resource in variable_resources:
			name=str(resource.get("name", "resource") or "resource")
			content=str(resource.get("content", "") or "").strip()
			if not content:
				continue
			source_kind=str(resource.get("source_kind", "resource") or "resource")
			header=f"{source_kind.upper()}: {self._display_label(name)}"
			blocks.append(f"{header}\n{content}")
		return blocks

	@staticmethod
	def _extract_list_count(payload: Dict[str, Any]) -> Optional[int]:
		data=payload.get("data")
		if not isinstance(data, dict):
			return None
		for key in ("raw_chunks", "chunks", "results", "matches", "items"):
			value=data.get(key)
			if isinstance(value, list):
				return len(value)
		return None

	@staticmethod
	def _extract_citation_labels(payload: Dict[str, Any]) -> List[str]:
		citations=payload.get("citations")
		if not isinstance(citations, list):
			data=payload.get("data")
			if isinstance(data, dict):
				citations=data.get("citations")
		if not isinstance(citations, list):
			return []

		labels: List[str]=[]
		for citation in citations[:3]:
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
				labels.append(f"{filename} p.{page}")
			elif filename:
				labels.append(filename)
		return labels

	@staticmethod
	def _trim_text(text: str, limit: int) -> str:
		text=text.strip()
		if len(text) <= limit:
			return text
		return text[: max(0, limit - 3)].rstrip() + "..."

	def _build_evidence_brief(self, tool_result_messages: List[BaseMessage],
							  tool_metadata_by_name: Optional[Dict[str, Dict[str, Any]]] = None,
							  *, record_context_first: bool = False) -> str:
		"""
		Build a compact evidence preview and attach it close to the user query.

		This gives the model a late-position grounding cue without breaking the
		assistant-tool adjacency required by provider tool-call contracts.
		"""
		if not tool_result_messages:
			return ""

		lines: List[str]=[]
		for message in tool_result_messages[:3]:
			tool_name=str(getattr(message, "name", "") or "tool")
			metadata=(tool_metadata_by_name or {}).get(tool_name, {})
			category=str(metadata.get("category", "") or "").strip()
			label=tool_name if not category else f"{tool_name} ({category})"
			content=str(getattr(message, "content", "") or "").strip()
			if not content:
				continue

			summary=""
			sources: List[str]=[]
			match_count: Optional[int]=None
			try:
				payload=json.loads(content)
				if isinstance(payload, dict):
					summary=str(payload.get("summary", "") or "").strip()
					sources=self._extract_citation_labels(payload)
					match_count=self._extract_list_count(payload)
			except (TypeError, json.JSONDecodeError):
				summary=content

			details: List[str]=[]
			if match_count:
				details.append(f"{match_count} result(s)")
			if sources:
				details.append(f"sources: {', '.join(sources)}")
			if summary:
				details.append(self._trim_text(summary.replace("\n", " "), 160))
			if details:
				lines.append(f"- {label}: " + " | ".join(details))

		if not lines:
			return ""

		instruction=(
			"Use the retrieved tool evidence below when it directly answers the question. "
			"For selected-record facts, check the record context in REFERENCE MATERIALS first."
			if record_context_first
			else "Use the retrieved tool evidence below as the primary basis for your answer."
		)
		brief=(
			"Retrieved evidence preview (system-appended for grounding):\n"
			+ "\n".join(lines)
			+ f"\n{instruction}"
		)
		return self._trim_text(brief, self._evidence_brief_char_limit)
	
	@log_operation(component="PromptBuilder")
	async def synthesize(self, mcp_context: MCPContext, *, chat_history: List[BaseMessage],
						 selection_message: Optional[BaseMessage], tool_result_messages: List[BaseMessage],
						 summary_memory: str,
						 tool_metadata_by_name: Optional[Dict[str, Dict[str, Any]]] = None, ) -> List[BaseMessage]:
		"""
		Synthesize the complete message sequence for LLM invocation.
		
		Builds the final prompt by assembling all components in the correct order:
		1. System prefix with instructions and context from MCP context
		2. Conversation history from memory (optimized if context manager available)
		3. Current user query
		4. Tool selection message (if tools were selected by the MCP Server adapter)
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
		variable_context_resources=self._build_variable_context_resources(mcp_context)
		selected_variable_context=variable_context_resources
		prompt_tool_result_messages=[
			prompt_safe_tool_message(message)
			for message in (tool_result_messages or [])
		]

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
																  tool_results=prompt_tool_result_messages,
																  resources=variable_context_resources,
																  kb_entries=kb_entries_for_budget,
																	  context_strategy=getattr(mcp_context, "context_strategy", None),
																	  tool_metadata_by_name=tool_metadata_by_name,
																	  evidence_brief_token_reserve=(
																		  self._evidence_brief_token_reserve
																		  if prompt_tool_result_messages else 0
																	  ), )
			
			# Use optimized context
			chat_history=optimized.selected_messages
			summary_memory=optimized.selected_summaries or ""
			prompt_tool_result_messages=optimized.selected_tool_results
			selected_variable_context=optimized.selected_resources
			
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
		evidence_brief=self._build_evidence_brief(
			prompt_tool_result_messages,
			tool_metadata_by_name,
			record_context_first=record_context_has_non_document_sources(mcp_context.request),
		)
		evidence_brief_tokens=0
		if evidence_brief:
			if self.context_manager:
				evidence_brief_tokens=self.context_manager.token_counter(evidence_brief)
			else:
				evidence_brief_tokens=max(1, len(evidence_brief) // 4)
		current_user_content=mcp_context.request.query
		if evidence_brief:
			current_user_content+=f"\n\n{evidence_brief}"
		strategy=getattr(mcp_context, "context_strategy", None)
		if strategy and evidence_brief_tokens:
			current_total=getattr(strategy.actual, "total_context_tokens_used", 0) or 0
			strategy.mark_actual(
				evidence_brief_tokens_used=evidence_brief_tokens,
				total_context_tokens_used=current_total + evidence_brief_tokens,
			)
		
		# Delegate to message builder for final assembly to maintain separation of concerns
		# The message builder handles the complex ordering logic and ensures proper message formatting
		# This allows for easy modification of prompt structure without changing synthesis logic
		messages=self.message_builder.assemble_final(system_prefix=system_prefix, chat_history=chat_history,
													 current_user_turn=HumanMessage(content=current_user_content),
													 tool_selection_message=selection_message,
													 tool_result_messages=prompt_tool_result_messages,
													 summary_memory=summary_memory,
													 variable_context_blocks=self._format_variable_context_blocks(
														 selected_variable_context), )
		return messages
