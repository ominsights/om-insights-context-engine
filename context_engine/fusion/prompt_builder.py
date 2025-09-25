# context_engine/fusion/prompt_builder.py
from typing import List, Optional
from langchain_core.messages import BaseMessage, HumanMessage

from context_engine.client.mcp.message_builder import DefaultMessageBuilder


class PromptBuilder:
    """Builds the final chat messages (system + history + current turn + tool msgs).
    No MCP transport, no LLM invocation.
    """

    def __init__(self, message_builder: DefaultMessageBuilder):
        self.message_builder = message_builder

    def synthesize(
        self,
        mcp_context,
        *,
        chat_history: List[BaseMessage],
        selection_message: Optional[BaseMessage],
        tool_result_messages: List[BaseMessage],
        summary_memory: str,
    ) -> List[BaseMessage]:
        system_prefix = self.message_builder.build_system_prefix(mcp_context)
        # Assemble final messages (system prefix + chat history + current turn + tool messages), Add here for prompt engineering accordingly
        messages = self.message_builder.assemble_final(
            system_prefix=system_prefix,
            chat_history=chat_history,
            current_user_turn=HumanMessage(content=mcp_context.request.query),
            tool_selection_msg=selection_message,
            tool_result_msgs=tool_result_messages,
            summary_memory = summary_memory,
        )
        return messages