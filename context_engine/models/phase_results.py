# context_engine/models/phase_results.py
"""
Immutable result models for phase pipeline.

These dataclasses represent the output of each phase, providing
clear contracts for data flow between phases.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from langchain_core.messages import BaseMessage


@dataclass
class PreLLMResult:
    """
    Result from pre-LLM phase.
    
    Contains all data needed for LLM invocation and post-processing.
    
    Attributes:
        final_messages: Assembled prompt messages for LLM
        mcp_context: MCPContext with request, resources, and tool results
        langchain_memory: LangChain memory instance for persistence
        session_context: Optional session context from storage
        debug_logs: Debug information collected during processing
    """
    final_messages: List[BaseMessage]
    mcp_context: Any  # MCPContext - using Any to avoid circular import
    langchain_memory: Any  # ConversationSummaryBufferMemory
    session_context: Optional[Any] = None
    debug_logs: List[str] = field(default_factory=list)


@dataclass
class LLMResult:
    """
    Result from LLM phase.
    
    Contains the LLM response and usage metrics.
    
    Attributes:
        response_text: Generated response from LLM
        token_usage: Token counts (input, output, total)
    """
    response_text: str
    token_usage: Dict[str, int] = field(default_factory=lambda: {"input": 0, "output": 0, "total": 0})
