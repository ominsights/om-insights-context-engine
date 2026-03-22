# context_engine/fusion/message_builder.py
"""
Message Builder - Constructs system messages and assembles final prompt sequence.

Uses PromptComposer for layered, YAML-driven system prompts.
Implements MessageBuilderProtocol from core/interfaces.py.
"""

from typing import List, Optional

from langchain_core.messages import BaseMessage, SystemMessage

from context_engine.core.interfaces import MessageBuilderProtocol
from context_engine.fusion.prompt_composer import PromptComposer


class DefaultMessageBuilder(MessageBuilderProtocol):
    """
    Message builder powered by PromptComposer.

    Composes a rich, domain-aware system prompt from YAML templates,
    then assembles the full message sequence for LLM invocation.
    """

    def __init__(self, prompt_composer: PromptComposer) -> None:
        self._composer = prompt_composer

    def build_system_prefix(self, mcp_context) -> List[BaseMessage]:
        domain = getattr(mcp_context.request, "domain", "all") or "all"
        response_mode = getattr(mcp_context.request, "response_mode", "auto") or "auto"

        # Extract business description from resources
        business_description = ""
        resource_chunks: list[str] = []

        for resource in mcp_context.resources or []:
            name = resource.get("name", "resource")
            content = resource.get("content", "")
            if name == "business_description" and content:
                business_description = content
            elif content:
                resource_chunks.append(f"[{name}]: {content}")

        for key, value in (mcp_context.memory or {}).items():
            if value:
                resource_chunks.append(
                    f"[{key.replace('_', ' ').title()}]: {value}"
                )

        # Compose layered system prompt
        system_prompt = self._composer.compose(
            domain=domain,
            response_mode=response_mode,
            business_description=business_description,
        )

        # Append resource chunks if any
        if resource_chunks:
            system_prompt += "\n\nREFERENCE MATERIALS:\n" + "\n".join(resource_chunks)

        return [SystemMessage(content=system_prompt)]

    def assemble_final(
        self,
        system_prefix: List[BaseMessage],
        chat_history: List[BaseMessage],
        current_user_turn: BaseMessage,
        tool_selection_message: Optional[BaseMessage],
        tool_result_messages: List[BaseMessage],
        summary_memory: str,
    ) -> List[BaseMessage]:
        """
        Assemble the final message sequence for LLM invocation.

        Injects a tool-result framing SystemMessage before tool results
        so the LLM knows how to interpret the raw JSON.
        """
        messages: list[BaseMessage] = []
        messages += system_prefix

        if summary_memory:
            messages.append(
                SystemMessage(content=f"Conversation Summary: {summary_memory}")
            )

        messages += chat_history
        messages.append(current_user_turn)

        if tool_selection_message:
            messages.append(tool_selection_message)

        # Layer 7: inject tool result frame before tool messages
        if tool_result_messages:
            frame = self._composer.get_tool_result_frame()
            if frame:
                messages.append(SystemMessage(content=frame))
            messages += tool_result_messages

        return messages
