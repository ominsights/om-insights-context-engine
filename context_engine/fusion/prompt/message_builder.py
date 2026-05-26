# context_engine/fusion/prompt/message_builder.py
"""
Message Builder - Constructs system messages and assembles final prompt sequence.

Uses PromptComposer for layered, YAML-driven system prompts.
Implements MessageBuilderProtocol from context_engine.fusion.protocols.
"""

from typing import List, Optional

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage

from context_engine.fusion.protocols import MessageBuilderProtocol
from context_engine.fusion.prompt.prompt_composer import PromptComposer
from context_engine.scope import (
	SCOPE_MODE_DOCUMENT,
	record_context_has_sources,
	record_context_has_non_document_sources,
	request_scope_mode,
)
from shared_layer.model.kb_contracts import ResolvedKBContext


class DefaultMessageBuilder(MessageBuilderProtocol):
	"""
	Message builder powered by PromptComposer.

	Composes a layered system prompt from YAML templates,
	then assembles the full message sequence for LLM invocation.
	"""
	
	def __init__(self, prompt_composer: PromptComposer, use_domain_overlays: bool = False) -> None:
		self._composer=prompt_composer
		self._use_domain_overlays=use_domain_overlays
	
	def build_system_prefix(self, mcp_context) -> List[BaseMessage]:
		domain=(getattr(mcp_context.request, "domain", "all") or "all") if self._use_domain_overlays else "all"
		response_mode=getattr(mcp_context.request, "response_mode", "auto") or "auto"
		
		# Extract business description from resources.
		# Only truly stable business-scoped context belongs in the cached prefix.
		# Per-request/session memory and ad hoc resources are routed through the
		# variable context block after SmartContextManager budgeting.
		business_description=""
		for resource in mcp_context.resources or []:
			name=resource.get("name", "resource")
			content=resource.get("content", "")
			if name=="business_description" and content:
				business_description=content
		
		# Format Knowledge Base entries from the typed ResolvedKBContext
		# KB templates/exemplars are NOT injected into Pass 1 prompt.
		# They flow to the KB Refinement Phase (Pass 2) instead.
		# Only ambient entries (policies, style rules, terminology) go here.
		kb_context=getattr(mcp_context, "kb_context", None)
		kb_entries_block=""
		if kb_context:
			# Only inject ambient entries (policies, style guides, terminology)
			# Templates, exemplars, checklists go to Pass 2 refinement
			ambient_only=ResolvedKBContext(policies=kb_context.policies, style_guides=kb_context.style_guides,
										   terminologies=kb_context.terminologies,
										   # Deliberately exclude: templates, exemplars, checklists
										   )
			if ambient_only.policies or ambient_only.style_guides or ambient_only.terminologies:
				kb_entries_block=ambient_only
		
		# Compose layered system prompt
		system_prompt=self._composer.compose(domain=domain, response_mode=response_mode,
											 business_description=business_description,
											 kb_entries_block=kb_entries_block, )
		
		# Enforce citation requirement from execution policy
		policy=getattr(mcp_context, "policy", None)
		if policy and policy.must_cite:
			system_prompt+=("\n\nCITATION REQUIREMENT:\n"
							"You MUST cite the specific source document(s) for every factual claim. "
							"Use the document name or filename from the tool results. "
							"If a fact cannot be attributed to a source, say so explicitly.")
		
		# Detect document-scoped chat (vertical-agnostic).
		# When filters contain document_id/document_ids, tool results are scoped to
		# a specific document record rather than the full workspace.
		# Add context so the LLM knows to focus on that document's content.
		filters=getattr(mcp_context.request, "filters", None) or {}
		doc_id=filters.get("document_id")
		doc_ids=filters.get("document_ids")
		if request_scope_mode(mcp_context.request) == SCOPE_MODE_DOCUMENT and (doc_id or doc_ids):
			system_prompt+=("\n\nDOCUMENT-SCOPED CONTEXT:\n"
							"The user is chatting about a specific document record. All tool results are "
							"scoped to the selected document content. Answer based on what the tool results "
							"provide. For broad questions like 'help me with this' or 'tell me about "
							"this', give an overview of the key topics, parties, dates, and "
							"important details found in the retrieved content.")

		if record_context_has_sources(mcp_context.request):
			system_prompt+=("\n\nRECORD-SCOPED CONTEXT:\n"
							"The user selected a business record. Use the record context in "
							"REFERENCE MATERIALS for record facts, events, actions, and document "
							"availability. Treat record facts, events, and actions as authoritative "
							"for questions about the selected record. Use linked-document tool evidence "
							"only when the user asks about document contents or when it directly answers "
							"the requested fact. "
							"If a requested fact is not present in the selected record context or "
							"retrieved tool evidence, say it was not found in the selected record sources.")
			if record_context_has_non_document_sources(mcp_context.request):
				system_prompt+=("\nFor party names, record identity, status, dates, events, or actions, "
								"do not say the answer is missing merely because linked documents omit it; "
								"check the selected record context first.")

		if (getattr(mcp_context, "memory", None) or {}).get("previous_session_context"):
			system_prompt+=("\n\nPREVIOUS-SESSION CONTEXT:\n"
							"When the user asks what was discussed, flagged, reviewed, or decided in an "
							"earlier session, treat the previous-session context as the relevant evidence. "
							"Do not let missing current document evidence override a clear prior-session "
							"memory fact; cite that it comes from prior session context when appropriate.")
		
		return [SystemMessage(content=system_prompt)]
	
	def assemble_final(self, system_prefix: List[BaseMessage], chat_history: List[BaseMessage],
					   current_user_turn: BaseMessage, tool_selection_message: Optional[BaseMessage],
					   tool_result_messages: List[BaseMessage], summary_memory: str,
					   variable_context_blocks: Optional[List[str]] = None, ) -> List[BaseMessage]:
		"""
		Assemble the final message sequence for LLM invocation.

		Message order (optimized for provider prefix caching):
		  [SystemMessage]     — STABLE system prompt (Layers 1-7, cached by OpenAI/Anthropic)
		  [SystemMessage]     — VARIABLE context (summary + session context + tool frame, changes per turn)
		  [chat history]
		  [HumanMessage]      — current user turn (+ evidence brief suffix when available)
		  [AIMessage]         — tool_selection_message (has tool_calls)
		  [ToolMessage(s)]    — must IMMEDIATELY follow AIMessage (OpenAI contract)

		Layer 0 (Provider Prefix Caching):
		  OpenAI and Anthropic automatically cache the KV computation for the
		  leading prefix of the message sequence. By keeping the system prompt
		  (identity, persona, domain expertise, behavioral rules, response mode)
		  as a separate, stable SystemMessage BEFORE the variable context (summary,
		  tool frame), we maximize the prefix that gets cached.

		  The stable prefix (~800+ tokens) is identical across all turns in a session
		  and across all sessions for the same domain. This saves 50-90% on input
		  token costs for those tokens on every single request — automatically,
		  with zero application-level cache code.

		  Anthropic: 90% cost reduction, 85% latency reduction on cached prefix.
		  OpenAI: 50% cost reduction, automatic, no configuration needed.
		"""
		# Split system prefix into stable and variable parts.
		# The stable part (Layers 1-7 from PromptComposer) is identical across turns.
		# The variable part (summary, tool frame) changes every turn.
		stable_parts: list[str] = []
		for msg in system_prefix:
			if isinstance(msg, SystemMessage) and msg.content:
				stable_parts.append(str(msg.content))

		# Variable context: summary/session context change every turn, tool frame is conditional
		variable_parts: list[str] = []
		if variable_context_blocks:
			variable_parts.append("REFERENCE MATERIALS:\n" + "\n\n".join(variable_context_blocks))
		if summary_memory:
			variable_parts.append(f"Conversation Summary: {summary_memory}")
		if tool_result_messages:
			frame = self._composer.get_tool_result_frame()
			if frame:
				variable_parts.append(frame)

		# Build message sequence with stable prefix first (maximizes provider cache hit)
		messages: list[BaseMessage] = []

		if stable_parts:
			messages.append(SystemMessage(content="\n\n".join(stable_parts)))

		if variable_parts:
			messages.append(SystemMessage(content="\n\n".join(variable_parts)))

		messages += chat_history
		messages.append(current_user_turn)

		# Ensure AIMessage → ToolMessage adjacency (OpenAI contract).
		if tool_result_messages:
			tool_selection_message = self._normalize_tool_selection_message(tool_selection_message, tool_result_messages)
			messages.append(tool_selection_message)
			messages += tool_result_messages
		elif tool_selection_message and not tool_result_messages:
			# No tool results — drop the AIMessage with tool_calls entirely
			pass

		return messages

	def _normalize_tool_selection_message(self, tool_selection_message: Optional[BaseMessage],
										  tool_result_messages: List[BaseMessage]) -> AIMessage:
		"""Guarantee an AIMessage with tool_calls matching the returned ToolMessages."""
		matched_tool_calls=[]
		if tool_selection_message:
			existing_tool_calls=getattr(tool_selection_message, "tool_calls", None) or []
			result_ids={getattr(msg, "tool_call_id", None) for msg in tool_result_messages}
			matched_tool_calls=[
				self._public_tool_call(tc)
				for tc in existing_tool_calls
				if tc.get("id") in result_ids
			]
		
		# OpenAI requires every ToolMessage to directly follow an assistant message
		# that declares the exact tool_call ids. Rebuild that frame from the actual
		# tool results whenever the original selection message is missing or mismatched.
		if len(matched_tool_calls) != len(tool_result_messages):
			matched_tool_calls=[
				{
					"name": getattr(msg, "name", "tool"),
					"args": {},
					"id": getattr(msg, "tool_call_id", ""),
				}
				for msg in tool_result_messages
			]
		
		content=""
		if isinstance(tool_selection_message, AIMessage):
			content=str(tool_selection_message.content or "")
		
		return AIMessage(content=content, tool_calls=matched_tool_calls)

	@staticmethod
	def _public_tool_call(tool_call: dict) -> dict:
		"""Strip CE-internal orchestration keys before constructing LangChain tool calls."""
		args = tool_call.get("args") or {}
		return {
			"name": str(tool_call.get("name") or ""),
			"args": args if isinstance(args, dict) else {},
			"id": str(tool_call.get("id") or ""),
		}
