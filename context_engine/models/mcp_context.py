from typing import List, Optional, Dict, Any

from langchain_core.messages import HumanMessage
from pydantic import BaseModel
from context_engine.models.request import Request
from context_engine.models.session import ChatMessage


class MCPContext(BaseModel):
    """
    Unified Context Model for OmniInsights Client → MCP Server agent execution.
    Used to track session-level memory, prompt, resources, and tool orchestration.
    """

    # Request and Session Info
    request: Request
    session_id: str
    conversation_id: Optional[str] = None

    # Memory and Prompt History
    history: List[HumanMessage] = [] # Session History
    memory: Dict[str, Any] = {}  # Long-term memory (e.g., AI summaries)
    summary_memory: str = {}  # Summary pruned memory (e.g., AI summaries)
    # Runtime adapters (e.g., lc_memory)
    adapters: Dict[str, Any] = {}
    prompt: Optional[str] = None  # Final constructed prompt

    # Resources and Agent Planning
    resources: List[Dict[str, Any]] = []  # Attached domain/context resources
    active_tools: List[str] = []  # Tools allowed to be called

    # Detected by planner or LLM
    intent: Optional[str] = None
    entities: List[str] = []

    # Retrieved data (tool results)
    retrieved_chunks: List[Dict[str, Any]] = []

    # Final output
    response: Optional[str] = None
    response_mode: Optional[str] = "text"

    # For debug + logs
    debug_logs: List[str] = []

    class Config:
        arbitrary_types_allowed = True