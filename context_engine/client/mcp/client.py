# context_engine/client/mcp/client.py
import asyncio
from typing import Dict, List, Optional
from langchain_core.messages import HumanMessage, BaseMessage
from langchain.memory.chat_memory import BaseChatMemory

from context_engine.client.mcp.interfaces.interfaces import (
    ToolLoader, ToolSelector, ToolExecutor,
    MessageBuilder, PostProcessor, Tracer, LLMClient, MCPTransport
)
from .models import ExecuteResult

class MCPClient:
    """
    Orchestrates the flow using injected strategies.
    Swapping MCP transport, LLM, selection, postprocessors requires no code changes here.
    """

    def __init__(
        self,
        *,
        transport: MCPTransport,
        llm: LLMClient,
        tool_loader: ToolLoader,
        tool_selector: ToolSelector,
        tool_executor: ToolExecutor,
        message_builder: MessageBuilder,
        postprocessors: Optional[List[PostProcessor]] = None,
        tracer: Optional[Tracer] = None,
        timeout: int = 60,
    ) -> None:
        self.transport = transport
        self.llm = llm
        self.tool_loader = tool_loader
        self.tool_selector = tool_selector
        self.tool_executor = tool_executor
        self.message_builder = message_builder
        self.postprocessors = postprocessors or []
        self.tracer = tracer
        self.timeout = timeout

    def execute(self, mcp_context, memory: Optional[BaseChatMemory] = None) -> Dict:
        return asyncio.run(self._execute_async(mcp_context, memory))

    async def _execute_async(self, mcp_context, memory: Optional[BaseChatMemory]) -> Dict:
        # Optional tracing
        span = None
        if self.tracer:
            req = mcp_context.request
            span = self.tracer.start(
                name="mcp_client_session",
                user_id=req.user_id, session_id=req.session_id,
                tags=["mcp","om"], input={"request": req.dict() if hasattr(req,"dict") else str(req)}
            )

        try:
            async with self.transport:
                # 1) Load tools
                tools = await self.tool_loader.load()

                # 2) Select tools via LLM strategy
                selection = await self.tool_selector.select_tool(
                    mcp_context.request.query, tools,
                    config=getattr(mcp_context, "langchain_config", None)
                )
                selection_msg = selection.get("selection_message")
                tool_calls = selection.get("tool_calls", [])

                # 3) Execute requested tools
                tool_msgs = await self.tool_executor.execute(tool_calls, tools,
                    config=getattr(mcp_context, "langchain_config", None)
                )

                # 4) Post-process tool messages
                for pp in self.postprocessors:
                    tool_msgs = pp.process_tool_messages(tool_msgs)

                # 5) Build messages
                system_prefix = self.message_builder.build_system_prefix(mcp_context)
                chat_history: List[BaseMessage] = (
                    memory.load_memory_variables({})["chat_history"] if memory else []
                )
                messages = self.message_builder.assemble_final(
                    system_prefix=system_prefix,
                    chat_history=chat_history,
                    current_user_turn=HumanMessage(content=mcp_context.request.query),
                    tool_selection_msg=selection_msg,
                    tool_result_msgs=tool_msgs,
                )

                # 6) Produce final answer (fallback if no tool signal)
                final_resp = await self.llm.ainvoke(messages,
                    config=getattr(mcp_context, "langchain_config", None)
                )
                text = getattr(final_resp, "content", str(final_resp))

                # 7) Persist short-term memory
                if memory:
                    memory.save_context({"input": mcp_context.request.query}, {"output": text})

                # 8) Trace + return
                if span: self.tracer.update(output={"final_response": text})  # type: ignore[arg-type]
                return ExecuteResult(final_response=text, tool_calls=getattr(final_resp, "tool_calls", None)).__dict__

        except Exception as e:
            if span: self.tracer.update(output={"error": str(e)})
            return ExecuteResult(final_response=f"Error: {e}", error=str(e)).__dict__
        finally:
            if self.tracer: self.tracer.flush()