import asyncio
import logging
import os
from typing import Dict, List
from rich import print as rprint
from langchain_core.globals import set_debug
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from mcp import ClientSession
set_debug(True)
logger = logging.getLogger(__name__)
# ✅ Set your OpenAI API key securely
os.environ["OPENAI_API_KEY"] = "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"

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

    def execute(self, mcp_context: Dict) -> Dict:
        """
        Executes a single agent session with the given context.
        Converts context.history → LangChain agent format under the hood.
        """
        return asyncio.run(self._execute_async(mcp_context))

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

    async def _execute_async(self, mcp_context: Dict) -> Dict:
        logger.info("🔌 Connecting to MCP Server")

        client = MultiServerMCPClient({
            "default": {
                "url": self.mcp_server_path,
                "transport": "sse"
            }
        })

        async with client:
            # Get the client session
            all_tools = []
            for session_name, session in client.sessions.items():
                session_tools = await self.load_mcp_tools_client(session, client)
                all_tools.extend(session_tools)

            logger.info(f"🛠️ Loaded {len(all_tools)} tools from MCP Server")

            agent: Runnable = create_react_agent(self.llm, all_tools)

            # Prepare message format
            prompt_fusion = self._build_message_history(mcp_context)

            logger.info(f"🗣️ Running agent on {len(prompt_fusion)} messages")

            result = await agent.ainvoke({"messages": prompt_fusion}, debug=True)

            logger.info("✅ Agent Execution Complete")
            # Format and return agent messages
            messages = [{m.type: m.content} for m in result["messages"] if m.content]
            rprint("\n📬 [bold green]Agent Final Messages:[/bold green]")
            rprint(messages)
            # Return structured response
            return {
                "final_response": result.get("messages")[-1].content if result.get("messages") else None,
                "intent": result.get("intent", None),
                "entities": result.get("entities", []),
                "response_mode": result.get("response_mode", "text"),
                "debug_logs": result.get("intermediate_steps", [])
            }

    def _build_message_history(self, mcp_context: Dict) -> list:
        """
        Converts MCPContext.history to LangChain-compatible format.
        """
        history = mcp_context.get("history", [])
        messages = []

        for msg in history:
            role = msg["role"]
            content = msg["content"]
            messages.append((role, content))

        # Add current query
        if "request" in mcp_context and "query" in mcp_context["request"]:
            messages.append(("user", mcp_context["request"]["query"]))

        return messages