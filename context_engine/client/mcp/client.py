import asyncio
from typing import Optional
from context_engine.client.mcp.interfaces.interfaces import (
    ToolLoader, ToolSelector, ToolExecutor, PostProcessor, Tracer, MCPTransport, LLMClient
)
from .models import ToolStageResult

class MCPClient:
    """MCP-only: discover + select + execute tools. No LLM synthesis, no memory."""

    def __init__(
        self,
        *,
        transport: MCPTransport,
        llm: LLMClient,
        tool_loader: ToolLoader,
        tool_selector: ToolSelector,
        tool_executor: ToolExecutor,
        postprocessors: Optional[list[PostProcessor]] = None,
        tracer: Optional[Tracer] = None,
        timeout: int = 60,
    ) -> None:
        self.transport = transport
        self.llm = llm
        self.tool_loader = tool_loader
        self.tool_selector = tool_selector
        self.tool_executor = tool_executor
        self.postprocessors = postprocessors or []
        self.tracer = tracer
        self.timeout = timeout

    def run_tools(self, mcp_context) -> ToolStageResult:
        return asyncio.run(self._run_tools_async(mcp_context))

    async def _run_tools_async(self, mcp_context) -> ToolStageResult:
        span = None
        if self.tracer:
            req = mcp_context.request
            span = self.tracer.start(
                name="mcp_tool_stage",
                user_id=req.user_id, session_id=req.session_id,
                tags=["mcp","tools"],
                input={"query": mcp_context.request.query}
            )
        try:
            async with self.transport:
                # 1) Load tools
                tools = await self.tool_loader.load()

                # 2) Select tools via LLM strategy
                #TODO: Add businessId and business_type as context variables in kwargs
                selection = await self.tool_selector.select_tool(
                    mcp_context.request.query, tools,
                    config=getattr(mcp_context, "langchain_config", None),
                    business_id=mcp_context.request.business_id,
                    session_id=mcp_context.session_id,
                    conversation_id=mcp_context.conversation_id,
                )
                selection_msg = selection.get("selection_message")
                tool_calls = selection.get("tool_calls", [])

                # 3) Execute requested tools
                tool_msgs = await self.tool_executor.execute(tool_calls, tools,
                    config=getattr(mcp_context, "langchain_config", None),
                    business_id=mcp_context.request.business_id,
                    session_id=mcp_context.session_id,
                    conversation_id=mcp_context.conversation_id,
                )

                # 4) Post-process tool messages
                for pp in self.postprocessors:
                    tool_msgs = pp.process_tool_messages(tool_msgs)

                if span: self.tracer.update(output={"tool_calls": tool_calls})
                return ToolStageResult(
                    selection_message=selection_msg,
                    tool_calls=tool_calls,
                    tool_result_messages=tool_msgs,
                )
        except Exception as e:
            if span: self.tracer.update(output={"error": str(e)})
            # Surface empty result; service can decide fallback behavior
            return ToolStageResult(selection_message=None, tool_calls=[], tool_result_messages=[], debug_logs=[str(e)])
        finally:
            if self.tracer: self.tracer.flush()