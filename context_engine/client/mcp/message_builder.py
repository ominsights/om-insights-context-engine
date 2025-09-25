# context_engine/client/mcp/message_builder.py
from typing import List, Optional
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage

from context_engine.client.mcp.interfaces.interfaces import MessageBuilder


class DefaultMessageBuilder(MessageBuilder):
    def build_system_prefix(self, mcp_context) -> List[BaseMessage]:
        resource_chunks = []
        for r in (mcp_context.resources or []):
            name = r.get("name", "resource"); content = r.get("content", "")
            if content: resource_chunks.append(f"[{name}]: {content}")
        for k, v in (mcp_context.memory or {}).items():
            if v: resource_chunks.append(f"[{k.replace('_',' ').title()}]: {v}")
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
        tool_selection_msg: Optional[BaseMessage],
        tool_result_msgs: List[BaseMessage],
        summary_memory: str
    ) -> List[BaseMessage]:
        msgs = []
        msgs += system_prefix
        msgs += chat_history
        msgs += summary_memory
        msgs += [current_user_turn]
        if tool_selection_msg: msgs += [tool_selection_msg]
        msgs += tool_result_msgs
        return msgs