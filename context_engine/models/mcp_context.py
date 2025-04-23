# MCP Context
#
# The mcp_context.py file defines the evolving context object, which includes memory and other contextual information.
#
# Key Responsibilities:
#   • Context Management: Maintains and updates the context as interactions occur, ensuring that relevant information is retained.
#   • Memory Integration: Incorporates memory into the context, allowing for more informed and contextually aware interactions.
#   • Contextual Consistency: Ensures that the context remains consistent and accurate throughout the interaction lifecycle.
#
# Future Enhancements:
#   • Enhanced Memory Models: Develop more sophisticated memory models to improve context retention and relevance.
#   • Contextual Analytics: Integrate analytics tools to gain insights into context usage and evolution.
#   • Dynamic Context Adaptation: Implement mechanisms to dynamically adapt the context based on interaction patterns and user preferences.

from typing import Optional, Dict, List, Any, Literal
from pydantic import BaseModel, Field, constr
from enum import Enum
from .mcp_request import MCPRequest


class Role(str, Enum):
    """Roles involved in chat history."""
    USER = "user"
    AI = "ai"


class Source(str, Enum):
    """Sources from where chunks are retrieved."""
    DYNAMODB = "dynamodb"
    OPENSEARCH = "opensearch"
    MONGODB = "mongodb"
    PINECONE = "pinecone"
    EXTERNAL = "external"


class ChatMessage(BaseModel):
    """
    Single interaction in the chat history.
    """
    role: Role
    content: constr(strip_whitespace=True, min_length=1)


class RetrievedChunk(BaseModel):
    """
    Represents a retrieved context chunk from any source.
    """
    source: Source
    data: Any


class MCPContext(BaseModel):
    """
    Captures the entire state of an MCP Execution.
    Tracks request, memory, retrievals, agents/tools used, etc.
    """
    request: MCPRequest

    # Complete chat history (multi-turn)
    history: List[ChatMessage] = Field(default_factory=list)

    # Retrieved data chunks per retriever/tool
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)

    # Persisted memory (summaries, facts, AI-generated insights)
    memory: Dict[str, Any] = Field(default_factory=dict)

    # Tools invoked in this context run (retrievers, summarizers, planners etc.)
    active_tools: List[str] = Field(default_factory=list)

    # Entities detected across context (products, locations, dates etc.)
    entities: List[str] = Field(default_factory=list)

    # Extracted user intent (ex: sales_drop_analysis, product_feedback, etc.)
    intent: Optional[str] = None

    # Requested or computed response mode
    response_mode: Optional[Literal["auto", "summary", "tabular", "chart", "raw_json"]] = "auto"

    # Final response text from LLM
    response: Optional[str] = None

    # Execution trace logs (if debug enabled)
    debug_logs: List[str] = Field(default_factory=list)

    # Context identifiers for continuity
    session_id: Optional[str] = None
    conversation_id: Optional[str] = None