# context_engine/core/interfaces.py
"""
Protocol interfaces for Context Engine components.

These define contracts that allow any component to be swapped.
Implementations can be injected via DI container.

For phase protocols (PreLLM, LLM, PostLLM), see core/phases.py
"""

from typing import Protocol, Dict, List, Any, Optional, Tuple, runtime_checkable

from langchain_core.messages import BaseMessage


@runtime_checkable
class ContextLoaderProtocol(Protocol):
    """Loads session context from storage."""

    # Expose store for fallback memory creation
    store: Any
    language_model: Any

    async def load_session_context(self, *, business_id: str, session_id: str, data_type: str = "general", ) -> Tuple[
        Any, Optional[Any]]:
        """Load session memory and context."""
        ...


@runtime_checkable
class ParallelLoaderProtocol(Protocol):
    """Loads business resources in parallel."""

    async def load_all(self, *, business_id: str, session_id: str, data_type: str, ) -> Any:
        """Load all business resources."""
        ...


@runtime_checkable
class ToolExecutorProtocol(Protocol):
    """Executes MCP tools based on context."""

    async def run_tools_async(self, mcp_context: Any) -> Any:
        """Execute tools and return results."""
        ...


@runtime_checkable
class PromptBuilderProtocol(Protocol):
    """Builds prompts for LLM invocation."""

    async def synthesize(self, mcp_context: Any, *, chat_history: List[BaseMessage],
            selection_message: Optional[Any] = None, tool_result_messages: List[BaseMessage], summary_memory: str, ) -> \
    List[BaseMessage]:
        """Build final prompt messages."""
        ...


@runtime_checkable
class PersistenceCoordinatorProtocol(Protocol):
    """Coordinates persistence of session and business data."""

    async def persist_turn_async(self, *, business_id: str, session_id: str, user_query: str, ai_response: str,
            langchain_memory: Any, mcp_context: Any, session_context: Optional[Any] = None, ) -> Dict[str, Any]:
        """Persist turn data to storage."""
        ...


@runtime_checkable
class TelemetryProtocol(Protocol):
    """Telemetry and observability."""

    def track_request(self, request: Any, trace_id: Optional[str] = None) -> Any:
        """Track request lifecycle."""
        ...
