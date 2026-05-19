# context_engine/fusion/assembly/mcp_context_assembler.py
"""
MCP Context Assembler - Assembles MCPContext from loaded components.

This is an injectable sub-component used by the pre-LLM phase.
Lives in fusion/ because it's about context assembly, not phase orchestration.
"""

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from context_engine.fusion.protocols import MCPContextAssemblerProtocol
from context_engine.fusion.assembly.kb_resolution_mapper import (
    map_raw_kb_to_resolved_context,
)
from context_engine.models.execution_policy import ExecutionPolicy
from context_engine.models.mcp_context import MCPContext
from context_engine.models.request import Request


class DefaultMCPContextAssembler(MCPContextAssemblerProtocol):
    """
    Default implementation of MCP context assembly.

    Assembles MCPContext from request, memory, and business resources.

    To extend:
            class CustomAssembler(MCPContextAssemblerProtocol):
                    def __init__(self, base: MCPContextAssemblerProtocol, enricher: Enricher):
                            self.base = base
                            self.enricher = enricher

                    def assemble(self, request, langchain_memory, business_resources, tracker):
                            context = self.base.assemble(request, langchain_memory, business_resources, tracker)
                            # Add custom enrichment
                            context.resources.extend(self.enricher.get_extra_resources())
                            return context
    """

    @staticmethod
    def _is_tool_call_ai_message(message: AIMessage) -> bool:
        """Return True when an AIMessage carries provider tool-call payloads."""
        additional_kwargs = getattr(message, "additional_kwargs", {}) or {}
        return bool(
            getattr(message, "tool_calls", None)
            or getattr(message, "invalid_tool_calls", None)
            or additional_kwargs.get("tool_calls")
        )

    @classmethod
    def _build_selector_history(cls, messages: list[BaseMessage]) -> list[BaseMessage]:
        """
        Keep conversational turns useful for follow-up tool selection while
        excluding system, tool, and tool-call messages that add noise or can
        break provider message contracts.
        """
        history = []
        for message in messages:
            if isinstance(message, HumanMessage):
                history.append(message)
            elif isinstance(message, AIMessage) and not cls._is_tool_call_ai_message(
                message
            ):
                history.append(message)
        return history

    def assemble(
        self,
        request: Request,
        langchain_memory: Any,
        business_resources: Any,
        tracker: Any,
    ) -> MCPContext:
        """
        Assemble MCP context from components.

        Args:
                request: The incoming Request object
                langchain_memory: Loaded LangChain memory with chat history
                business_resources: Loaded business resources (ParallelLoadResult)
                tracker: Telemetry tracker

        Returns:
                MCPContext ready for tool execution
        """
        tracker.start_stage("context_assembly")

        # Extract provider-safe conversational turns for tool selection.
        chat_memory = getattr(langchain_memory, "chat_memory", None)
        history = self._build_selector_history(
            list(getattr(chat_memory, "messages", []) or [])
        )

        # Resources slot — currently empty, ready for future data sources
        # (e.g., business profile from registration, admin-configured knowledge base)
        resources = []

        # Extract KB entries and map to strict type
        kb_entries_raw = getattr(business_resources, "kb_entries", [])
        kb_context = map_raw_kb_to_resolved_context(kb_entries_raw)

        # Inject cross-session memory into MCPContext.memory.
        # Step 9 treats memory as variable per-request context and routes it
        # through SmartContextManager budgeting before prompt assembly.
        memory = {}
        cross_session_memory = getattr(business_resources, "cross_session_memory", None)
        if cross_session_memory and isinstance(cross_session_memory, dict):
            cross_session = cross_session_memory.get("cross_session_context", "")
            if cross_session:
                memory["previous_session_context"] = cross_session

        mcp_context = MCPContext(
            request=request,
            session_id=request.session_id,
            conversation_id=request.conversation_id,
            history=history,
            summary_memory=getattr(langchain_memory, "moving_summary_buffer", "") or "",
            resources=resources,
            memory=memory,
            kb_context=kb_context,
            policy=ExecutionPolicy.from_metadata(request.metadata),
            response_mode=request.response_mode or "auto",
        )

        tracker.end_stage(
            "context_assembly",
            metadata={
                "resource_count": len(mcp_context.resources),
                "kb_entries_count": len(kb_entries_raw),
            },
        )

        return mcp_context
