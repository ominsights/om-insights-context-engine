# context_engine/fusion/prompt_builder.py
from typing import List, Optional
from langchain_core.messages import BaseMessage, HumanMessage

from context_engine.client.mcp.message_builder import DefaultMessageBuilder


from typing import Any


class PromptBuilder:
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

    def __init__(self, message_builder: DefaultMessageBuilder) -> None:
        """
        Initialize the Prompt Builder with a message builder component.
        
        Args:
            message_builder: Component for constructing system messages and assembling
                           the final message sequence
        """
        self.message_builder = message_builder

    def synthesize(
        self,
        mcp_context: Any,
        *,
        chat_history: List[BaseMessage],
        selection_message: Optional[BaseMessage],
        tool_result_messages: List[BaseMessage],
        summary_memory: str,
    ) -> List[BaseMessage]:
        """
        Synthesize the complete message sequence for LLM invocation.
        
        Builds the final prompt by assembling all components in the correct order:
        1. System prefix with instructions and context from MCP context
        2. Conversation history from memory
        3. Current user query
        4. Tool selection message (if tools were selected by MCP client)
        5. Tool result messages (if tools were executed)
        6. Rolling summary for long-term context awareness
        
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
        # Build the system prefix from MCP context to provide instructions and domain knowledge
        # This is separated from the message builder to allow for context-specific customization
        system_prefix = self.message_builder.build_system_prefix(mcp_context)
        
        # Delegate to message builder for final assembly to maintain separation of concerns
        # The message builder handles the complex ordering logic and ensures proper message formatting
        # This allows for easy modification of prompt structure without changing synthesis logic
        messages = self.message_builder.assemble_final(
            system_prefix=system_prefix,
            chat_history=chat_history,
            current_user_turn=HumanMessage(content=mcp_context.request.query),
            tool_selection_message=selection_message,
            tool_result_messages=tool_result_messages,
            summary_memory=summary_memory,
        )
        return messages