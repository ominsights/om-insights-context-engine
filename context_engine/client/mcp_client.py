import asyncio
import json
import logging
import os
from typing import Dict, List
from copy import deepcopy
from typing import Dict, List
from langchain_core.globals import set_debug
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from context_engine.models.session import ChatMessage
from langchain_core.messages.tool import ToolMessage
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_openai import ChatOpenAI
from langfuse import observe

from context_engine.models.mcp_context import MCPContext
from shared_layer.logging.langfuse_logger import LangfuseTracing

set_debug(True)
logger = logging.getLogger(__name__)
# ✅ Set your OpenAI API key securely
os.environ["OPENAI_API_KEY"] = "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"

class MCPClient:
    """
    Wraps MultiServerMCPClient to execute agent calls against LangChain MCP server.
    Instrumented with LangfuseTracing (v3)
    """

    def __init__(self, mcp_server_path: str, timeout: int = 60):
        self.mcp_server_path = mcp_server_path
        self.timeout = timeout
        # 1) Initialize Langfuse once (env: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST, etc.)
        LangfuseTracing.init_from_env()
        # 2) LLM (make configurable as you like; no hardcoded keys in code)
        self.llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

    def execute(self, mcp_context: MCPContext, memory=None) -> Dict:
        """
        Synchronous wrapper.
        """
        memory = memory or getattr(mcp_context, "runtime", {}).get("lc_memory")
        return asyncio.run(self._execute_async(mcp_context, memory))

    @observe()  # Automatically log function as a trace to Langfuse
    async def _execute_async(self, mcp_context: MCPContext, memory) -> Dict:
        logger.info("🔌 Connecting to MCP Server")
        # We can add multiple MCP servers paths if needed
        client = MultiServerMCPClient({
            "default": {
                "url": self.mcp_server_path,  # e.g., http://localhost:8000/retrieval
                "transport": "sse",
            }
        })
        # ——— derive request attributes for llm tracing ———
        req = mcp_context.request
        user_id = req.user_id
        session_id = req.session_id
        business_id = req.business_id
        tags = ["mcp", "ominsights"]
        if business_id:
            tags.append(f"tenant:{business_id}")

        # optional deterministic trace id
        external_req_id = (
                req.request_id
                or __import__("uuid").uuid4().hex  # fallback
        )
        predefined_trace_id = LangfuseTracing.create_trace_id(external_req_id) if external_req_id else None
        lf_handler = LangfuseTracing.langchain_handler()
        try:
            async with client:
                #Group the whole run in one trace/span
                with LangfuseTracing.start_trace(
                    name="mcp_client_session",
                    trace_id=predefined_trace_id,
                    user_id=user_id,
                    session_id=session_id,
                    tags=tags,
                    input={"request": req},
                ) as span:

                    #Default config for every LangChain call
                    default_cfg = LangfuseTracing.build_chain_config(
                        handler=lf_handler,
                        user_id=user_id,
                        session_id=session_id,
                        tags=tags,
                        extra_metadata={"business_id": business_id} if business_id else None,
                    )

                    try:
                        # Discover tools from all sessions
                        all_tools: List[BaseTool] = []
                        for _, session in client.sessions.items():
                            all_tools.extend(await self.load_mcp_tools_client(session, client))
                        logger.info(f"🛠️ Loaded {len(all_tools)} tools from MCP Server")

                        # Trim noisy tool descriptions to keep prompts clean
                        final_session_tools: List[BaseTool] = []
                        for tool in all_tools:
                            desc = getattr(tool, "description", "") or ""
                            for cutoff in ("### Responses:", "**Output Schema:**", "**Example Response:**"):
                                if cutoff in desc:
                                    desc = desc.split(cutoff)[0].strip()
                            try:
                                tool.description = desc
                            except Exception:
                                pass
                            final_session_tools.append(tool)

                        # Step 1: Let LLM select tools
                        llm_with_tools = self.llm.bind_tools(final_session_tools)
                        user_query = req.query
                        tool_call_info = await llm_with_tools.ainvoke(user_query, config=default_cfg)

                        # Step 2: Inject runtime args (e.g., business_id) into each tool call
                        injected_tool_calls = []
                        for tc in (tool_call_info.tool_calls or []):
                            tc_copy = deepcopy(tc)
                            args = tc_copy.get("args") or {}
                            filters = args.get("filters") or {}
                            filters["business_id"] = business_id
                            args["filters"] = filters
                            tc_copy["args"] = args
                            injected_tool_calls.append(tc_copy)

                        # Step 3: Execute only requested tools
                        tool_map = {t.name: t for t in all_tools}
                        tool_msgs: List[ToolMessage] = []
                        for call in injected_tool_calls:
                            tool_func = tool_map[call["name"]]
                            tool_result = await tool_func.ainvoke(call["args"], config=default_cfg)
                            tool_msgs.append(ToolMessage(content=tool_result, tool_call_id=call["id"], name=call["name"]))

                        # Optional AOSS score filter
                        AOSS_SCORE_THRESHOLD = 80.0
                        all_empty = True
                        for msg in tool_msgs:
                            try:
                                result = json.loads(msg.content)
                                if isinstance(result, dict) and "raw_chunks" in result:
                                    # keep only chunks above threshold
                                    filtered = [c for c in result["raw_chunks"] if c.get("score", 0) >= AOSS_SCORE_THRESHOLD]
                                    result["raw_chunks"] = filtered
                                    if "sources" in result:
                                        # optionally keep sources in sync
                                        result["sources"] = [
                                            src for src, chunk in zip(result["sources"], filtered)
                                            if chunk.get("score", 0) >= AOSS_SCORE_THRESHOLD
                                        ]
                                    msg.content = json.dumps(result)
                                    if filtered:
                                        all_empty = False
                            except Exception:
                                continue

                        # Build full message list for final answer
                        chat_history = memory.load_memory_variables({})["chat_history"] if memory else []

                        # Use your existing builder to get system/resources,
                        # then drop the trailing current query it appends (we'll re-add after chat_history)
                        messages_prefix = self._build_message_history(mcp_context)
                        if messages_prefix and isinstance(messages_prefix[-1], HumanMessage) and messages_prefix[-1].content == mcp_context.request.query:
                            messages_prefix.pop()

                        prompt_fusion_messages = (
                                messages_prefix  # system + resources
                                + chat_history  # <-- LC memory-backed history (Human/AI BaseMessages)
                                + [HumanMessage(content=mcp_context.request.query)]  # current user turn
                                + [tool_call_info]  # tool-selection message from the LLM
                                + tool_msgs  # tool results
                        )
                        if all_empty:
                            # --- FALLBACK path (no tool results) ---
                            fallback_response = await self.llm.ainvoke(prompt_fusion_messages, config=default_cfg)

                            # ⬇️ NEW: persist memory for this session
                            if memory:
                                memory.save_context(
                                    {"input": mcp_context.request.query},
                                    {"output": fallback_response.content},
                                )

                            span.update_trace(output={"final_response": fallback_response.content})
                            return {
                                "final_response": fallback_response.content,
                                "tool_calls": None,
                                "note": "Answered from LLM's own knowledge as fallback",
                            }

                        # --- TOOL path ---
                        result = await llm_with_tools.ainvoke(prompt_fusion_messages, config=default_cfg)

                        # ⬇️ NEW: persist memory for this session
                        if memory:
                            memory.save_context(
                                {"input": mcp_context.request.query},
                                {"output": result.content},
                            )

                        span.update_trace(output={"final_response": result.content})
                        LangfuseTracing.flush()
                        return {
                            "final_response": result.content,
                            "tool_calls": getattr(result, "tool_calls", None),
                        }
                    except Exception as e:
                        # Put error on trace output (still inside the span)
                        span.update_trace(output={"error": str(e)})
                        logger.exception("Error during agent execution")
                        return {
                            "final_response": f"I encountered an error: {str(e)}",
                            "error": str(e),
                            "debug_logs": [],
                        }
        except Exception as e:
            # Outside of trace context (connection/setup error)
            logger.exception("Error connecting to MCP server")
            return {
                "final_response": "I'm sorry, I couldn't connect to the required services.",
                "error": str(e),
                "debug_logs": [],
            }


    async def load_mcp_tools_client(self, session, client) -> List[BaseTool]:
        """
        Load MCP tools and keep only LangChain BaseTool instances.
        """
        _ = client.get_tools()  # optional visibility
        session_tools = await load_mcp_tools(session)
        return [t for t in session_tools if isinstance(t, BaseTool)]

    def _build_message_prefix(self, mcp_context) -> List:
        """
        Build ONLY the system message from resources + long-term memory.
        History & current user turn are supplied elsewhere (LC memory + request).
        """
        resource_chunks: List[str] = []

        # Resources (glossary, constraints, etc.)
        for r in (mcp_context.resources or []):
            name = r.get("name", "resource")
            content = r.get("content", "")
            if content:
                resource_chunks.append(f"[{name}]: {content}")

        # Long-term summaries (business memory)
        for k, v in (mcp_context.memory or {}).items():
            if v:
                resource_chunks.append(f"[{k.replace('_', ' ').title()}]: {v}")

        system_prompt = (
                "You are OmniInsights AI.\n"
                "Use the following reference materials and business context to answer the user's question precisely.\n"
                + ("\n\n".join(resource_chunks) if resource_chunks else "")
        )
        return [SystemMessage(content=system_prompt)]