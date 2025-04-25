# client_server.py

import asyncio
import os
from typing import Dict, Any, List

from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_core.runnables import Runnable
from rich import print as rprint
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI  # ✅ Use OpenAI LLM
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.prebuilt import create_react_agent
from mcp import ClientSession
from pydantic import BaseModel
from langchain_core.globals import set_debug
set_debug(True)
# ✅ Load environment variables from .env file
load_dotenv()

# ✅ Set your OpenAI API key securely
os.environ["OPENAI_API_KEY"] = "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"

# ✅ Initialize OpenAI LLM
llm = ChatOpenAI(
    model="gpt-3.5-turbo",  # Least version that supports tool calling
    temperature=0
)

# ✅ FastAPI app
app = FastAPI(title="Research Assistant API")

# ✅ Request model
class ResearchRequest(BaseModel):
    prompt: str

# ✅ Load MCP tools from the server and convert them to LangChain tools
async def load_mcp_tools_client(session: ClientSession, client: MultiServerMCPClient) -> List[BaseTool]:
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

# ✅ Main processing logic
async def process_prompt(prompt: str) -> Dict[str, Any]:
    mcp_client = MultiServerMCPClient({
        "sample": {
            "url": "http://localhost:8000/mcp",  # 🔗 Your MCP server endpoint
            "transport": "sse",
        }
    })

    async with mcp_client as client:
        all_tools = []
        for session_name, session in client.sessions.items():
            session_tools = await load_mcp_tools_client(session, client)
            all_tools.extend(session_tools)

        agent: Runnable = create_react_agent(llm, all_tools)
        response = await agent.ainvoke({"messages": [("user", prompt)]}, debug=True)

        # Format and return agent messages
        messages = [{m.type: m.content} for m in response["messages"] if m.content]
        rprint("\n📬 [bold green]Agent Final Messages:[/bold green]")
        rprint(messages)

        rprint("\n🔧 [bold cyan]Intermediate Steps:[/bold cyan]")
        intermediate_steps = response.get("intermediate_steps", [])

        if intermediate_steps:
            rprint("\n🔧 [bold cyan]Intermediate Steps:[/bold cyan]")
            for action, observation in intermediate_steps:
                rprint({
                    "🛠️ Tool": action.tool,
                    "📥 Input": action.tool_input,
                    "📤 Output": observation
                })
        else:
            rprint("\n⚠️ [bold yellow]No intermediate steps found. Agent may not have used any tools.[/bold yellow]")
        return {"messages": messages}

# ✅ Optional: REST endpoint to call via frontend/postman
@app.post("/research")
async def research(request: ResearchRequest):
    return await process_prompt(request.prompt)

# ✅ Run the function directly for testing
if __name__ == "__main__":
    asyncio.run(process_prompt("Tell me what are all tools are available to call from my MCP server"))