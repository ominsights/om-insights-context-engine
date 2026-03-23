from typing import List, Optional, Dict, Any

from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field
from context_engine.models.request import Request


class MCPContext(BaseModel):
    """
    Unified context model for Context Engine request processing and MCP tool orchestration.
    
    This model serves as the central data structure that flows through the entire request lifecycle,
    accumulating state, memory, tool results, and processing artifacts. It bridges the gap between
    the incoming request, session memory, MCP tool execution, LLM interaction, and final response
    generation.
    
    The context model is designed to be mutable and grows throughout request processing:
    1. Initialized with request and session information
    2. Populated with session history and long-term memory
    3. Enhanced with resources and active tools
    4. Updated with tool execution results
    5. Enriched with LLM-generated response
    6. Finalized with debug logs and metadata
    
    This model enables stateful processing while maintaining clear separation between different
    types of context (request, memory, tools, results, output).
    
    Attributes:
        request: The original incoming request containing query and metadata
        session_id: Unique identifier for the conversation session
        conversation_id: Optional identifier for the specific conversation thread within a session
        history: List of previous messages in the conversation (LangChain HumanMessage format)
        memory: Dictionary containing long-term memory such as AI-generated summaries and business context
        summary_memory: Compressed/pruned version of memory for efficient prompt construction
        adapters: Runtime adapters for integration with external systems (e.g., LangChain memory adapters)
        prompt: Final constructed prompt that will be sent to the LLM
        resources: List of domain-specific resources and context data attached to the request
        active_tools: List of MCP tool names that are available for execution in this context
        intent: Detected user intent (e.g., "query_sales", "analyze_trends") identified by planner or LLM
        entities: List of extracted entities from the query (e.g., product names, date ranges, regions)
        retrieved_chunks: Results from MCP tool execution, containing retrieved data chunks
        response: Final generated response from the LLM
        response_mode: Format mode for the response (text, summary, tabular, chart, raw_json)
        debug_logs: List of debug messages collected during request processing
    
    Example:
        ```python
        context = MCPContext(
            request=request,
            session_id="session_123",
            conversation_id="conv_456",
            history=[HumanMessage(content="Previous query")],
            memory={"user_preferences": {...}, "business_context": {...}},
            active_tools=["search_sales", "analyze_trends"],
            response_mode="summary"
        )
        ```
    
    Note:
        This model allows arbitrary types (like LangChain messages) to support integration
        with the LangChain framework and other external libraries.
    """

    # Request and Session Info
    request: Request = Field(
        ..., 
        description="The original incoming request containing query, filters, and metadata"
    )
    session_id: str = Field(
        ..., 
        description="Unique identifier for the conversation session"
    )
    conversation_id: Optional[str] = Field(
        None, 
        description="Optional identifier for the specific conversation thread within a session"
    )

    # Memory and Prompt History
    history: List[HumanMessage] = Field(
        default_factory=list, 
        description="List of previous messages in the conversation (LangChain HumanMessage format)"
    )
    memory: Dict[str, Any] = Field(
        default_factory=dict, 
        description="Dictionary containing long-term memory such as AI-generated summaries and business context"
    )
    summary_memory: str = Field(
        default_factory=dict, 
        description="Compressed/pruned version of memory for efficient prompt construction"
    )
    adapters: Dict[str, Any] = Field(
        default_factory=dict, 
        description="Runtime adapters for integration with external systems (e.g., LangChain memory adapters)"
    )
    prompt: Optional[str] = Field(
        None, 
        description="Final constructed prompt that will be sent to the LLM"
    )

    # Resources and Agent Planning
    resources: List[Dict[str, Any]] = Field(
        default_factory=list, 
        description="List of domain-specific resources and context data attached to the request"
    )
    active_tools: List[str] = Field(
        default_factory=list, 
        description="List of MCP tool names that are available for execution in this context"
    )

    # Detected by planner or LLM
    intent: Optional[str] = Field(
        None, 
        description="Detected user intent (e.g., 'query_sales', 'analyze_trends') identified by planner or LLM"
    )
    entities: List[str] = Field(
        default_factory=list, 
        description="List of extracted entities from the query (e.g., product names, date ranges, regions)"
    )

    # Retrieved data (tool results)
    retrieved_chunks: List[Dict[str, Any]] = Field(
        default_factory=list, 
        description="Results from MCP tool execution, containing retrieved data chunks and tool outputs"
    )

    # Final output
    response: Optional[str] = Field(
        None, 
        description="Final generated response from the LLM"
    )
    response_mode: Optional[str] = Field(
        "auto", 
        description="Format mode for the response (auto, summary, tabular, detailed, raw_json)"
    )

    # For debug + logs
    debug_logs: List[str] = Field(
        default_factory=list, 
        description="List of debug messages collected during request processing for troubleshooting"
    )

    class Config:
        arbitrary_types_allowed = True