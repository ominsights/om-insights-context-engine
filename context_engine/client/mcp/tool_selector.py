# context_engine/client/mcp/tool_selector.py
import asyncio
from typing import Any, Dict, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_core.tools import BaseTool

from context_engine.client.mcp.interfaces.interfaces import ToolSelector
from shared_layer.logging import StructuredLogger

# Timeout for tool selection LLM call (seconds)
TOOL_SELECTION_TIMEOUT = 30.0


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

    def __init__(self, language_model: BaseChatModel, max_history_messages: int = 6,
            include_summary: bool = True) -> None:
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

    def _build_context_aware_messages(self, user_query: str, conversation_history: Optional[List[BaseMessage]] = None,
            conversation_summary: Optional[str] = None, business_id: Optional[str] = None) -> List[BaseMessage]:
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
            business_id: Current business context identifier
            
        Returns:
            List of messages to send to the LLM for tool selection
        """
        messages = []

        # System message with tool selection guidance
        # NOTE: This prompt is VERTICAL-AGNOSTIC. The Context Engine doesn't know
        # about legal, CA, or any specific domain. Tool descriptions (loaded from DB)
        # contain selection_hint and usage_examples that guide vertical-specific routing.
        system_content = (
            "You are a tool selection assistant for a professional intelligence platform. "
            "Users are professionals who have uploaded their own documents. "
            "Your ONLY job is to select which tools to call. You must ALWAYS call at least one tool.\n\n"

            "TOOL SELECTION DECISION TREE:\n"
            "Ask yourself these questions IN ORDER:\n\n"

            "1. Is the user asking to CREATE/DRAFT/WRITE something new?\n"
            "   -> YES: call draft_generator\n\n"

            "2. Is the user asking about a SPECIFIC document they have already identified "
            "(by name, ID, or from a previous message)?\n"
            "   -> YES: call document_analyzer with that document_id\n"
            "   -> If you do not have the document_id, call document_search first to find it\n\n"

            "3. Is the user asking a GENERAL KNOWLEDGE question that is NOT about their "
            "uploaded documents? (e.g., legal concepts, tax rules, industry standards)\n"
            "   -> YES: check if a specialized knowledge tool is available (look at tool descriptions). "
            "If one matches, call it. If none match, call document_search as fallback\n\n"

            "4. For EVERYTHING ELSE, call document_search.\n"
            "   This includes:\n"
            "   - 'What documents do I have?'\n"
            "   - 'Tell me about my work'\n"
            "   - 'Summarize what I am working on'\n"
            "   - Any question about the user's uploaded content\n"
            "   - Any vague or broad question\n"
            "   - When in doubt\n\n"

            "HARD RULES:\n"
            "- NEVER call the same tool twice with the same arguments\n"
            "- NEVER call document_analyzer without a document_id. Use document_search instead\n"
            "- NEVER respond with just text. You MUST call at least one tool\n"
            "- NEVER ask the user for more information. Just pick the best tool\n"
            "- If the query could match multiple tools, call the most specific one. "
            "Do NOT call all of them unless they serve genuinely different purposes\n"
            "- For follow-up questions like 'tell me more', 'explain that', 'break it down', "
            "use conversation history to determine which tool was used before and call it again "
            "with refined arguments\n\n"

            "The user has uploaded documents to the platform. Your tools can search and analyze those documents."
        )

        # Add business context if available
        if business_id:
            system_content += f"\n\nContext: You are operating for business_id='{business_id}'. Use this when calling tools."

        messages.append(SystemMessage(content=system_content))

        # Add conversation summary if available and enabled
        if self.include_summary and conversation_summary:
            summary_msg = SystemMessage(content=f"Conversation Summary: {conversation_summary}")
            messages.append(summary_msg)

        # Add recent conversation history (last N messages)
        # Filter out None values and ensure we have valid messages
        if conversation_history:
            valid_history = [msg for msg in conversation_history if msg is not None and isinstance(msg, BaseMessage)]
            if valid_history and self.max_history_messages:
                recent_history = valid_history[-self.max_history_messages:]
                messages.extend(recent_history)

        # Add current user query
        messages.append(HumanMessage(content=user_query))

        return messages

    async def select_tool(self, user_query: str, tools: List[BaseTool], **kwargs) -> Dict[str, Any]:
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
        logger = StructuredLogger.get_logger("mcp-client")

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
        merged_config = self._merge_metadata(config, request_id=request_id, business_id=business_id,
            session_id=session_id, conversation_id=conversation_id, )

        logger.info(f"Tool selection starting",
                    extra={"query": user_query, "available_tools": [t.name for t in tools], "tool_count": len(tools),
                        "has_history": bool(conversation_history), "has_summary": bool(conversation_summary),
                        "business_id": business_id})

        # Bind tools to the language model
        language_model_with_tools = self.language_model.bind_tools(tools)  # type: ignore[attr-defined]

        try:
            # Always build context-aware messages (includes system prompt with tool selection rules)
            messages = self._build_context_aware_messages(user_query, conversation_history, conversation_summary,
                business_id=business_id
            )
            tool_call_info: BaseMessage = await asyncio.wait_for(
                language_model_with_tools.ainvoke(messages, config=merged_config),
                timeout=TOOL_SELECTION_TIMEOUT
            )

            tool_calls = getattr(tool_call_info, "tool_calls", []) or []

            logger.info(f"Tool selection completed", extra={"query": user_query,
                "selected_tools": [tc.get("name") for tc in tool_calls] if tool_calls else [],
                "tool_call_count": len(tool_calls),
                "response_content": str(tool_call_info.content)[:200] if tool_call_info else None})

            return {"selection_message": tool_call_info, "tool_calls": tool_calls, }
        except asyncio.TimeoutError:
            logger.error(f"Tool selection timed out after {TOOL_SELECTION_TIMEOUT}s",
                         extra={"query": user_query, "business_id": business_id})
            return {"selection_message": None, "tool_calls": [], "debug_error": f"Tool selection timed out after {TOOL_SELECTION_TIMEOUT}s", }
        except Exception as error:
            logger.error(f"Tool selection failed: {error}",
                         extra={"query": user_query, "error_type": type(error).__name__})
            # Surface a debuggable payload while allowing the pipeline to continue
            return {"selection_message": None, "tool_calls": [], "debug_error": f"{type(error).__name__}: {error}", }
