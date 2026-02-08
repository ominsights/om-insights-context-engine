# context_engine/fusion/mcp_context_assembler.py
"""
MCP Context Assembler - Assembles MCPContext from loaded components.

This is an injectable sub-component used by the pre-LLM phase.
Lives in fusion/ because it's about context assembly, not phase orchestration.
"""

from typing import Any

from langchain_core.messages import HumanMessage

from context_engine.core.phases import MCPContextAssemblerProtocol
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

    def assemble(self, request: Request, langchain_memory: Any, business_resources: Any, tracker: Any) -> MCPContext:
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

        # Extract human messages from history
        history = [m for m in langchain_memory.chat_memory.messages if isinstance(m, HumanMessage)]

        # Get resources from parallel load result
        resources = []
        if business_resources and hasattr(business_resources, 'business_resources'):
            resources = business_resources.business_resources or []

        mcp_context = MCPContext(request=request, session_id=request.session_id,
            conversation_id=request.conversation_id, history=history,
            summary_memory=langchain_memory.moving_summary_buffer or "", resources=resources)

        tracker.end_stage("context_assembly", metadata={"resource_count": len(mcp_context.resources)})

        return mcp_context
