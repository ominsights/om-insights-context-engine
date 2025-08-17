import asyncio
import logging
import os
from typing import Dict, List
from copy import deepcopy
import json

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.messages.tool import tool_call, ToolMessage
from rich import print as rprint
from langchain_core.globals import set_debug
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_openai import ChatOpenAI
from langfuse.openai import openai
from langgraph.prebuilt import create_react_agent
from shared_layer.logging.langfuse_logger import LangfuseLogger
from mcp import ClientSession

from shared_layer.logging.langfuse_util import count_tokens

set_debug(True)
logger = logging.getLogger(__name__)
# ✅ Set your OpenAI API key securely
os.environ["OPENAI_API_KEY"] = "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"
# TODO : get file name as sources we need it in the frontend
# TODO : Segregate the code to smaller modular flows
# TODO : Standardize empty responses on tool side
# TODO : try to pefrom a knn + semantic search on AOSS
# TODO : create a tool for structured data retrieval
# TODO : Create a tool for document summarizer (aoss integration - fetch document and summarize )
# TODO : In File processor accept docs and pdf

class MCPClient:
    """
    Wraps MultiServerMCPClient to execute agent calls against LangChain MCP server.
    """

    def __init__(self, mcp_server_path: str, timeout: int = 60):
        self.mcp_server_path = mcp_server_path
        self.timeout = timeout

        # Hardcoded for now, can be made DI-configurable
        self.llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0
        )

    def execute(self, mcp_context: Dict, trace=None) -> Dict:
        """
        Executes a single agent session with the given context.
        Converts context.history → LangChain agent format under the hood.
        """
        return asyncio.run(self._execute_async(mcp_context, trace=None))

    # ✅ Load MCP tools from the server and convert them to LangChain tools
    async def load_mcp_tools_client(self, session: ClientSession, client: MultiServerMCPClient) -> List[BaseTool]:
        tools = client.get_tools()


        session_tools = await load_mcp_tools(session)
        print("🚀 Raw tools from server:", tools)
        print("🔧 MCP tools loaded:", session_tools)


        converted_tools = []
        for tool in session_tools:
            if isinstance(tool, BaseTool):
                converted_tools.append(tool)
            else:
                print(f"⚠️ Skipping tool {getattr(tool, 'name', 'unknown')} - not a BaseTool")

        return converted_tools

    async def _execute_async(self, mcp_context: Dict, trace=None) -> Dict:
        """
        Executes a single agent session with the given context (asynchronous version).
        """
        logger.info("🔌 Connecting to MCP Server")

        # We can add multiple MCP servers paths if needed
        client = MultiServerMCPClient({
            "default": {
                "url": self.mcp_server_path,
                "transport": "sse"
            }
        })

        try:
            async with client:
                try:
                    # Get the client session
                    all_tools = []
                    for session_name, session in client.sessions.items():
                        session_tools = await self.load_mcp_tools_client(session, client)
                        all_tools.extend(session_tools)
                    logger.info(f"🛠️ Loaded {len(all_tools)} tools from MCP Server")
                    final_session_tools = []
                    for tool in all_tools:
                        # Most tools are langchain.tools.StructuredTool or similar
                        # They have a .description and .name
                        desc = getattr(tool, 'description', '')
                        # Keep only up to the first OpenAPI response marker, or a max length
                        cutoffs = [
                            "### Responses:",
                            "**Output Schema:**",
                            "**Example Response:**"
                        ]
                        for cutoff in cutoffs:
                            if cutoff in desc:
                                desc = desc.split(cutoff)[0].strip()
                        # Optionally, enforce a max character length
                        # if len(desc) > 350:
                        #     desc = desc[:347] + "..."
                        # Now, set the trimmed description back
                        try:
                            tool.description = desc
                        except Exception:
                            pass  # Some tool types may be immutable
                        final_session_tools.append(tool)
                    # Step 1: LLM generates tool calls
                    llm_with_tools = self.llm.bind_tools(final_session_tools)
                    user_query = mcp_context["request"]["query"]
                    business_id = mcp_context["request"]["business_id"]
                    tool_call_info = await llm_with_tools.ainvoke(user_query)
                    print("LLM generated tool calls:", tool_call_info.tool_calls)
                    input_tokens = count_tokens(str(user_query), "gpt-3.5-turbo")
                    output_tokens = count_tokens(tool_call_info.content, "gpt-3.5-turbo")
                    # log first LLM call
                    LangfuseLogger.log_llm_call( trace, model_id="gpt-3.5-turbo", input_text=user_query,
                                                 output_text=str(tool_call_info.tool_calls),
                                                 input_tokens=input_tokens, output_tokens=output_tokens)
                    # Step 2: Inject runtime-only args into each tool call
                    injected_tool_calls = []
                    for tool_call in tool_call_info.tool_calls:
                        tool_call_copy = deepcopy(tool_call)
                        tool_call_copy["args"]["filters"]["business_id"] = business_id
                        injected_tool_calls.append(tool_call_copy)

                        # Step 3: Execute only the tools requested by the LLM
                    tool_map = {tool.name: tool for tool in all_tools}
                    tool_msgs = []
                    for call in injected_tool_calls:
                        tool_func = tool_map[call["name"]]
                        tool_result = await tool_func.ainvoke(call["args"])
                        tool_msgs.append(ToolMessage(content=tool_result, tool_call_id=call["id"], name=call["name"]))
                        LangfuseLogger.log_step(trace, f"tool_call:{call['name']}", call["args"], tool_result)

                    print("Tool execution results:", [msg.content for msg in tool_msgs])
                    AOSS_SCORE_THRESHOLD = 80.0
                    all_empty = True
                    for msg in tool_msgs:
                        try:
                            result = json.loads(msg.content)
                            # If this tool returns raw_chunks, filter them by score
                            if isinstance(result, dict) and 'raw_chunks' in result:
                                filtered_chunks = [chunk for chunk in result['raw_chunks'] if
                                                   chunk.get('score', 0) >= AOSS_SCORE_THRESHOLD]
                                result['raw_chunks'] = filtered_chunks
                                # Optionally filter sources array as well if you want to keep sources in sync:
                                if 'sources' in result:
                                    # If each chunk has a corresponding source (by index)
                                    result['sources'] = [
                                        src for src, chunk in zip(result['sources'], result['raw_chunks'])
                                        if chunk.get('score', 0) >= AOSS_SCORE_THRESHOLD
                                    ]
                                # Put the filtered result back to msg.content for further pipeline steps
                                msg.content = json.dumps(result)
                                if len(filtered_chunks) > 0:
                                    all_empty = False
                        except Exception:
                            continue
                    prompt_fusion = self._build_message_history(mcp_context)
                    messages = prompt_fusion + [tool_call_info] + tool_msgs
                    if all_empty:
                        # Fallback to LLM-only answer (no tools)
                        print("🟠 No tool results found, falling back to LLM's own knowledge.")
                        fallback_messages = prompt_fusion  # No tool calls, no tool_msgs
                        fallback_response = await self.llm.ainvoke(fallback_messages)
                        return {
                            "final_response": fallback_response.content,
                            "tool_calls": None,
                            "note": "Answered from LLM's own knowledge as fallback"
                        }

                    result = await llm_with_tools.ainvoke(messages)
                    # agent: Runnable = create_react_agent(self.llm, all_tools)
                    # prompt_fusion = self._build_message_history(mcp_context)
                    # logger.info(f"🗣️ Running agent on {len(prompt_fusion)} messages")
                    #
                    # result = await agent.ainvoke({"messages": prompt_fusion}, debug=True)

                    logger.info("✅ Agent Execution Complete")
                    input_tokens = count_tokens(str(messages), "gpt-3.5-turbo")
                    output_tokens = count_tokens(result.content, "gpt-3.5-turbo")
                    LangfuseLogger.log_llm_call(
                        trace,
                        model_id="gpt-3.5-turbo",
                        input_text=str(messages),
                        output_text=result.content,
                        input_tokens=input_tokens,
                        output_tokens=output_tokens
                    )
                    # Format and return agent messages
                    # messages = [{m.type: m.content} for m in result["messages"] if m.content]
                    # rprint("\n📬 [bold green]Agent Final Messages:[/bold green]")
                    # rprint(messages)
                    # Return structured response
                    return {
                        "final_response": result.content,
                        "tool_calls": getattr(result, "tool_calls", None),
                    }
                except Exception as e:
                    if trace:
                        LangfuseLogger.log_error(trace, e, step_name="mcp_client_execute")
                    logger.error(f"Error during agent execution: {str(e)}")
                    return {
                        "final_response": f"I encountered an error: {str(e)}",
                        "error": str(e),
                        "debug_logs": []
                    }
        except Exception as e:
            if trace:
                LangfuseLogger.log_error(trace, e, step_name="mcp_client_execute")
            logger.error(f"Error connecting to MCP server: {str(e)}")
            return {
                "final_response": "I'm sorry, I couldn't connect to the required services.",
                "error": str(e),
                "debug_logs": []
            }
    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

    def _build_message_history(self, mcp_context: Dict) -> list:
        """
        Converts MCPContext into a LangChain-compatible message history,
        including:
        - System prompt with resources & summaries
        - Last N history turns
        - Final user query
        """

        messages = []

        # Step 1: System Message — Inject Resources & Summaries
        resource_chunks = []
        resources = mcp_context.get("resources", [])
        memory = mcp_context.get("memory", {})

        if resources:
            for r in resources:
                resource_chunks.append(f"[{r.get('name')}]: {r.get('content')}")

        if memory:
            for key, value in memory.items():
                resource_chunks.append(f"[{key.replace('_', ' ').title()}]: {value}")

        system_prompt = (
                "You are OmniInsights AI.\n"
                "Use the following reference materials and business context to answer the user's question precisely.\n"
                + "\n\n".join(resource_chunks)
        )

        messages.append(SystemMessage(content=system_prompt))

        # Step 2: Recent Chat History (Limit N turns)
        history = mcp_context.get("history", [])[-2:]  # You can config max history
        for msg in history:
            role = msg["role"]
            content = msg["content"]
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))

        # Step 3: Add Current Query (Final message from user)
        if "request" in mcp_context and "query" in mcp_context["request"]:
            messages.append(HumanMessage(content=mcp_context["request"]["query"]))

        return messages