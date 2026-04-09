# context_engine/fusion/message_builder.py
"""
Message Builder - Constructs system messages and assembles final prompt sequence.

Uses PromptComposer for layered, YAML-driven system prompts.
Implements MessageBuilderProtocol from core/interfaces.py.
"""

from typing import List, Optional

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage

from context_engine.core.interfaces import MessageBuilderProtocol
from context_engine.fusion.prompt_composer import PromptComposer


class DefaultMessageBuilder(MessageBuilderProtocol):
	"""
	Message builder powered by PromptComposer.

	Composes a rich, domain-aware system prompt from YAML templates,
	then assembles the full message sequence for LLM invocation.
	"""
	
	def __init__(self, prompt_composer: PromptComposer) -> None:
		self._composer=prompt_composer
	
	def build_system_prefix(self, mcp_context) -> List[BaseMessage]:
		domain=getattr(mcp_context.request, "domain", "all") or "all"
		response_mode=getattr(mcp_context.request, "response_mode", "auto") or "auto"
		
		# Extract business description from resources
		business_description=""
		resource_chunks: list[str]=[]
		
		for resource in mcp_context.resources or []:
			name=resource.get("name", "resource")
			content=resource.get("content", "")
			if name=="business_description" and content:
				business_description=content
			elif content:
				resource_chunks.append(f"[{name}]: {content}")
		
		for key, value in (mcp_context.memory or {}).items():
			if value:
				resource_chunks.append(f"[{key.replace('_', ' ').title()}]: {value}")
		
		# Format Knowledge Base entries from the typed ResolvedKBContext
		# KB templates/exemplars are NOT injected into Pass 1 prompt.
		# They flow to the KB Refinement Phase (Pass 2) instead.
		# Only ambient entries (policies, style rules, terminology) go here.
		kb_context=getattr(mcp_context, "kb_context", None)
		kb_entries_block=""
		if kb_context:
			# Only inject ambient entries (policies, style guides, terminology)
			# Templates, exemplars, checklists go to Pass 2 refinement
			from shared_layer.model.kb_contracts import ResolvedKBContext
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
		
		# Detect document-scoped chat (vertical-agnostic)
		# When filters contain document_id, the user is chatting about a specific document.
		# Add context so the LLM knows to focus on that document's content.
		filters=getattr(mcp_context.request, "filters", None) or {}
		doc_id=filters.get("document_id")
		if doc_id:
			system_prompt+=("\n\nDOCUMENT-SCOPED CONTEXT:\n"
							"The user is chatting about a specific document. All tool results are "
							"scoped to that document's content. Answer based on what the tool results "
							"provide. For broad questions like 'help me with this' or 'tell me about "
							"this document', give an overview of the key topics, parties, dates, and "
							"important details found in the retrieved content.")
		
		# Append resource chunks if any
		if resource_chunks:
			system_prompt+="\n\nREFERENCE MATERIALS:\n" + "\n".join(resource_chunks)
		
		return [SystemMessage(content=system_prompt)]
	
	def assemble_final(self, system_prefix: List[BaseMessage], chat_history: List[BaseMessage],
					   current_user_turn: BaseMessage, tool_selection_message: Optional[BaseMessage],
					   tool_result_messages: List[BaseMessage], summary_memory: str, ) -> List[BaseMessage]:
		"""
		Assemble the final message sequence for LLM invocation.

		Message order:
		  [SystemMessage(s)]  — system prefix + optional summary + optional tool frame
		  [chat history]
		  [HumanMessage]      — current user turn
		  [AIMessage]         — tool_selection_message (has tool_calls)
		  [ToolMessage(s)]    — must IMMEDIATELY follow AIMessage (OpenAI contract)

		The tool-result framing text (Layer 7) is placed in the system prefix
		area so it never breaks the AIMessage → ToolMessage adjacency rule.
		"""
		messages: list[BaseMessage]=[]
		messages+=system_prefix
		
		if summary_memory:
			messages.append(SystemMessage(content=f"Conversation Summary: {summary_memory}"))
		
		# Layer 7: tool result frame goes in system area, NOT between AI+Tool messages
		if tool_result_messages:
			frame=self._composer.get_tool_result_frame()
			if frame:
				messages.append(SystemMessage(content=frame))
		
		messages+=chat_history
		messages.append(current_user_turn)
		
		# Ensure AIMessage → ToolMessage adjacency (OpenAI contract).
		# If SmartContextManager dropped some ToolMessages, only keep
		# tool_calls that still have a matching ToolMessage response.
		if tool_result_messages:
			if not tool_selection_message:
				# active_tools path: frontend specified tools, so no LLM selection
				# happened and selection_message is None. Synthesize an AIMessage
				# with matching tool_calls so the OpenAI contract is satisfied.
				tool_selection_message=AIMessage(content="", tool_calls=[
					{"name": getattr(msg, "name", "tool"), "args": {}, "id": getattr(msg, "tool_call_id", ""), } for msg
					in tool_result_messages], )
			
			result_ids={getattr(msg, "tool_call_id", None) for msg in tool_result_messages}
			tool_calls=getattr(tool_selection_message, "tool_calls", None)
			if tool_calls:
				matched=[tc for tc in tool_calls if tc.get("id") in result_ids]
				if len(matched) < len(tool_calls):
					# Rebuild AIMessage with only the matched tool_calls
					tool_selection_message=tool_selection_message.copy()
					tool_selection_message.tool_calls=matched
			
			messages.append(tool_selection_message)
			messages+=tool_result_messages
		elif tool_selection_message and not tool_result_messages:
			# No tool results — drop the AIMessage with tool_calls entirely
			# to avoid the "must be followed by tool messages" error
			pass
		
		return messages