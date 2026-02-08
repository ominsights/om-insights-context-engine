# context_engine/fusion/message_builder.py
"""
Message Builder - Constructs system messages and assembles final prompt sequence.

Implements MessageBuilderProtocol from core/interfaces.py.
"""

from typing import List, Optional, Dict

from langchain_core.messages import BaseMessage, SystemMessage

from context_engine.core.interfaces import MessageBuilderProtocol


class DefaultMessageBuilder(MessageBuilderProtocol):
    """
    Default implementation of message building.
    
    Builds system prefix with domain instructions and business context,
    then assembles the final message sequence for LLM invocation.
    """

    def __init__(self, domain_instructions: Optional[Dict[str, str]] = None):
        """
        Initialize message builder.
        
        Args:
            domain_instructions: Domain-specific instructions from config
        """
        self.domain_instructions = domain_instructions or {}

    def build_system_prefix(self, mcp_context) -> List[BaseMessage]:
        domain = getattr(mcp_context.request, 'domain', 'all')

        # Base prompt
        base = "You are OmniInsights AI."

        # Add domain-specific instructions from config
        domain_instruction = self.domain_instructions.get(domain, "")
        if domain_instruction:
            base = f"{base} {domain_instruction}"

        # Collect resources and business context
        resource_chunks = []
        business_description = ""

        for resource in (mcp_context.resources or []):
            resource_name = resource.get("name", "resource")
            resource_content = resource.get("content", "")

            # Check for business description (from registration)
            if resource_name == "business_description" and resource_content:
                business_description = resource_content
            elif resource_content:
                resource_chunks.append(f"[{resource_name}]: {resource_content}")

        for memory_key, memory_value in (mcp_context.memory or {}).items():
            if memory_value:
                resource_chunks.append(f"[{memory_key.replace('_', ' ').title()}]: {memory_value}")

        # Build final system prompt
        parts = [base]

        if business_description:
            parts.append(f"Business context: {business_description}")

        parts.append("Use the following reference materials to answer precisely.")

        if resource_chunks:
            parts.append("\n".join(resource_chunks))

        system_prompt = "\n".join(parts)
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
