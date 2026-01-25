# context_engine/client/mcp/message_builder.py
from typing import List, Optional

from langchain_core.messages import BaseMessage, SystemMessage

from context_engine.fusion.interfaces.interfaces import MessageBuilder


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
                resource_chunks.append(f"[{memory_key.replace('_', ' ').title()}]: {memory_value}")
        system_prompt = ("You are OmniInsights AI.\n"
                         "Use the following reference materials and business context to answer precisely.\n" + (
                             "\n\n".join(resource_chunks) if resource_chunks else ""))
        return [SystemMessage(content=system_prompt)]

    def assemble_final(self, system_prefix: List[BaseMessage], chat_history: List[BaseMessage],
            current_user_turn: BaseMessage, tool_selection_message: Optional[BaseMessage],
            tool_result_messages: List[BaseMessage], summary_memory: str) -> List[BaseMessage]:
        """
        Assemble the final message sequence for LLM invocation.
        
        Args:
            system_prefix: System messages with instructions and context
            chat_history: Previous conversation messages
            current_user_turn: Current user query message
            tool_selection_message: Optional tool selection reasoning
            tool_result_messages: Tool execution results
            summary_memory: Rolling summary of older conversation (string)
            
        Returns:
            Complete ordered message list ready for LLM
        """
        messages = []
        messages += system_prefix
        
        # Add summary memory as a system message if present (FIX: was adding string directly)
        if summary_memory:
            messages.append(SystemMessage(content=f"Conversation Summary: {summary_memory}"))
        
        messages += chat_history
        messages += [current_user_turn]
        
        if tool_selection_message:
            messages += [tool_selection_message]
        
        messages += tool_result_messages
        return messages
