# context_engine/client/mcp/message_builder.py
from typing import List, Optional
from langchain_core.messages import BaseMessage, SystemMessage

from context_engine.client.mcp.interfaces.interfaces import MessageBuilder


class DefaultMessageBuilder(MessageBuilder):
    def build_system_prefix(self, mcp_context) -> List[BaseMessage]:
        resource_chunks = []
        for resource in (mcp_context.resources or []):
            resource_name = resource.get("name", "resource")
            resource_content = resource.get("content", "")
            if resource_content: 
                resource_chunks.append(f"[{resource_name}]: {resource_content}")
        for memory_key, memory_value in (mcp_context.memory or {}).items():
            if memory_value: 
                resource_chunks.append(f"[{memory_key.replace('_',' ').title()}]: {memory_value}")
        system_prompt = (
            "You are OmniInsights AI.\n"
            "Use the following reference materials and business context to answer precisely.\n"
            + ("\n\n".join(resource_chunks) if resource_chunks else "")
        )
        return [SystemMessage(content=system_prompt)]

    def assemble_final(
        self,
        system_prefix: List[BaseMessage],
        chat_history: List[BaseMessage],
        current_user_turn: BaseMessage,
        tool_selection_message: Optional[BaseMessage],
        tool_result_messages: List[BaseMessage],
        summary_memory: str
    ) -> List[BaseMessage]:
        messages = []
        messages += system_prefix
        messages += chat_history
        messages += summary_memory
        messages += [current_user_turn]
        if tool_selection_message: 
            messages += [tool_selection_message]
        messages += tool_result_messages
        return messages