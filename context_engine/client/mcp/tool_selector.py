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
            conversation_summary: Optional[str] = None, business_id: Optional[str] = None,
            domain: str = "all", document_filenames: Optional[List[str]] = None) -> List[BaseMessage]:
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
            "Users are professionals who have uploaded their own documents (case files, contracts, "
            "financial statements, compliance docs, etc.). "
            "Your ONLY job is to select which tools to call. You must ALWAYS call at least one tool.\n\n"

            "TOOL SELECTION DECISION TREE:\n"
            "Ask yourself these questions IN ORDER:\n\n"

            "1. Is the user asking to CREATE/DRAFT/WRITE something new?\n"
            "   -> YES: call draft_generator\n\n"

            "2. Is the user asking about a SPECIFIC document they have already identified "
            "(by name, ID, or from a previous message)?\n"
            "   -> YES: call document_analyzer (the system will auto-find the right document)\n\n"

            "3. Is the user asking for RISK ASSESSMENT or due diligence or similar words?\n"
            "   -> YES: call risk_analyzer (the system will auto-find the right document)\n\n"

            "4. Is the user asking for CONTRACT REVIEW, clause analysis, or obligation mapping?\n"
            "   -> YES: call contract_analyzer (the system will auto-find the right document)\n\n"

            "5. Is the user asking for FINANCIAL ANALYSIS, ratios, or audit checks?\n"
            "   -> YES: call financial_analyzer (the system will auto-find the right document)\n\n"

            "6. Is the user asking a GENERAL KNOWLEDGE question about law, tax, or regulations "
            "(NOT about their specific documents)?\n"
            "   -> Legal question: call legal_research\n"
            "   -> Tax question: call tax_advisor\n\n"

            "7. For EVERYTHING ELSE, call document_search.\n"
            "   This includes:\n"
            "   - 'What documents do I have?'\n"
            "   - 'Tell me about my work'\n"
            "   - Any question about the user's uploaded content\n"
            "   - Any vague or broad question\n"
            "   - When in doubt\n\n"

            "HARD RULES:\n"
            "- NEVER call the same tool twice with the same arguments\n"
            "- NEVER respond with just text. You MUST call at least one tool\n"
            "- NEVER ask the user for more information. Just pick the best tool\n"
            "- You do NOT need to provide document_id — the system auto-resolves it\n"
            "- For follow-up questions like 'tell me more', 'explain that', use conversation "
            "history to determine which tool was used before and call it again\n"
        )

        # Add business and document context
        context_parts = []
        if business_id:
            context_parts.append(f"Business: {business_id}")
        if domain and domain != "all":
            context_parts.append(f"Domain: {domain}")
        if document_filenames:
            doc_list = ", ".join(document_filenames[:15])
            context_parts.append(f"User's uploaded documents: {doc_list}")
        if context_parts:
            system_content += "\n\nCONTEXT:\n" + "\n".join(f"- {p}" for p in context_parts)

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

        # Pull document and domain context
        domain = kwargs.pop("domain", "all")
        document_filenames = kwargs.pop("document_filenames", [])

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
                business_id=business_id, domain=domain, document_filenames=document_filenames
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