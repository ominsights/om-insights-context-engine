# context_engine/client/mcp/tool_selector.py
from typing import Any, Dict, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage

from context_engine.client.mcp.interfaces.interfaces import ToolSelector

class LLMToolSelector(ToolSelector):
    """
    LLM-based tool selector with conversation context awareness.
    
    This selector uses an LLM to intelligently choose which tools to call based on:
    - Current user query
    - Conversation history (for follow-up questions and context)
    - Conversation summary (for long-term context understanding)
    
    The context-aware approach significantly improves tool selection accuracy for:
    - Follow-up questions ("Show me more", "Break it down by region")
    - Ambiguous queries that reference previous conversation
    - Multi-turn workflows where context builds over time
    """
    
    def __init__(
        self, 
        language_model: BaseChatModel,
        max_history_messages: int = 6,
        include_summary: bool = True
    ) -> None:
        """
        Initialize the LLM tool selector.
        
        Args:
            language_model: LangChain chat model that supports .bind_tools() and .ainvoke()
            max_history_messages: Maximum number of recent messages to include for context (default: 6)
            include_summary: Whether to include conversation summary in context (default: True)
        """
        self.language_model = language_model
        self.max_history_messages = max_history_messages
        self.include_summary = include_summary

    @staticmethod
    def _merge_metadata(config: Optional[Dict[str, Any]], **ids: Any) -> Dict[str, Any]:
        """Merge identifiers into config metadata for tracing and observability."""
        cfg = dict(config or {})
        md = dict(cfg.get("metadata") or {})
        # only include non-empty ids
        md.update({k: v for k, v in ids.items() if v})
        cfg["metadata"] = md
        return cfg

    def _build_context_aware_messages(
        self,
        user_query: str,
        conversation_history: Optional[List[BaseMessage]] = None,
        conversation_summary: Optional[str] = None
    ) -> List[BaseMessage]:
        """
        Build context-aware message list for tool selection.
        
        Constructs a message sequence that includes:
        1. System message with tool selection instructions
        2. Conversation summary (if available and enabled)
        3. Recent conversation history (last N messages)
        4. Current user query
        
        This provides the LLM with sufficient context to understand follow-up
        questions and maintain conversation continuity.
        
        Args:
            user_query: Current user query
            conversation_history: List of previous messages in the conversation
            conversation_summary: Compressed summary of earlier conversation
            
        Returns:
            List of messages to send to the LLM for tool selection
        """
        messages = []
        
        # System message with tool selection guidance
        system_content = (
            "You are a tool selection assistant. Your job is to analyze the user's query "
            "and select the most appropriate tools to answer their question.\n\n"
            "Consider the conversation context when making your selection:\n"
            "- For follow-up questions, reference what was discussed previously\n"
            "- For ambiguous queries, use context to infer the user's intent\n"
            "- Select tools that logically continue the conversation flow"
        )
        messages.append(SystemMessage(content=system_content))
        
        # Add conversation summary if available and enabled
        if self.include_summary and conversation_summary:
            summary_msg = SystemMessage(
                content=f"Conversation Summary: {conversation_summary}"
            )
            messages.append(summary_msg)
        
        # Add recent conversation history (last N messages)
        if conversation_history:
            # Take the most recent messages up to max_history_messages
            recent_history = conversation_history[-self.max_history_messages:]
            messages.extend(recent_history)
        
        # Add current user query
        messages.append(HumanMessage(content=user_query))
        
        return messages

    async def select_tool(self, user_query: str, tools: List[Any], **kwargs) -> Dict[str, Any]:
        """
        Select appropriate tools based on user query and conversation context.
        
        This method enhances tool selection by considering:
        - The current user query
        - Recent conversation history (for follow-up questions)
        - Conversation summary (for long-term context)
        
        Args:
            user_query: Current user query string
            tools: List of available tools to choose from
            **kwargs: Additional context including:
                - conversation_history: List of recent messages
                - conversation_summary: Summary of earlier conversation
                - config: LangChain runnable config
                - request_id, business_id, session_id, conversation_id: Identifiers for tracing
                
        Returns:
            Dictionary containing:
                - selection_message: LLM's response with tool selection
                - tool_calls: List of selected tool calls
                - debug_error: Error message if selection failed (optional)
        """
        # Pull the LC runnable config (may have callbacks/tags/etc.)
        config = kwargs.pop("config", None)

        # Pull conversation context (NEW - for context-aware selection)
        conversation_history = kwargs.pop("conversation_history", None)
        conversation_summary = kwargs.pop("conversation_summary", None)

        # Pull known identifiers (if present)
        request_id = kwargs.pop("request_id", None)
        business_id = kwargs.pop("business_id", None)
        session_id = kwargs.pop("session_id", None)
        conversation_id = kwargs.pop("conversation_id", None)

        # Merge IDs into config.metadata so they travel with the run (works with Langfuse too)
        merged_config = self._merge_metadata(
            config,
            request_id=request_id,
            business_id=business_id,
            session_id=session_id,
            conversation_id=conversation_id,
        )

        # Bind tools to the language model
        language_model_with_tools = self.language_model.bind_tools(tools)  # type: ignore[attr-defined]

        try:
            # Build context-aware messages if conversation context is available
            if conversation_history or conversation_summary:
                messages = self._build_context_aware_messages(
                    user_query,
                    conversation_history,
                    conversation_summary
                )
                # Use message list for context-aware selection
                tool_call_info: BaseMessage = await language_model_with_tools.ainvoke(
                    messages, 
                    config=merged_config
                )
            else:
                # Fallback to simple query-only selection (backward compatible)
                tool_call_info: BaseMessage = await language_model_with_tools.ainvoke(
                    user_query, 
                    config=merged_config
                )
            
            return {
                "selection_message": tool_call_info,
                "tool_calls": getattr(tool_call_info, "tool_calls", []) or [],
            }
        except Exception as error:
            # Surface a debuggable payload while allowing the pipeline to continue
            return {
                "selection_message": None,
                "tool_calls": [],
                "debug_error": f"{type(error).__name__}: {error}",
            }