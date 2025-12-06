# context_engine/client/mcp/tool_selector.py
from typing import Any, Dict, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage

from context_engine.client.mcp.interfaces.interfaces import ToolSelector

class LLMToolSelector(ToolSelector):
    def __init__(self, language_model: BaseChatModel) -> None:
        self.language_model = language_model  # Must support .bind_tools([...]).ainvoke(...)

    @staticmethod
    def _merge_metadata(config: Optional[Dict[str, Any]], **ids: Any) -> Dict[str, Any]:
        cfg = dict(config or {})
        md = dict(cfg.get("metadata") or {})
        # only include non-empty ids
        md.update({k: v for k, v in ids.items() if v})
        cfg["metadata"] = md
        return cfg

    async def select_tool(self, user_query: str, tools: List[Any], **kwargs) -> Dict[str, Any]:
        # Pull the LC runnable config (may have callbacks/tags/etc.)
        config = kwargs.pop("config", None)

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

        language_model_with_tools = self.language_model.bind_tools(tools)  # type: ignore[attr-defined]

        try:
            tool_call_info: BaseMessage = await language_model_with_tools.ainvoke(user_query, config=merged_config)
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