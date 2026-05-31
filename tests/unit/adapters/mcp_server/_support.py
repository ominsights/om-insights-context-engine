import asyncio
import json
from types import SimpleNamespace

from langchain_core.messages import ToolMessage

from context_engine.adapters.mcp_server.adapter import MCPServerToolStageAdapter


class _RecordingToolExecutor:
    def __init__(self):
        self.calls = []

    async def execute(self, tool_calls, tools, **kwargs):
        self.calls.append((tool_calls, kwargs))
        return []


class _EchoToolExecutor:
    def __init__(self):
        self.calls = []

    async def execute(self, tool_calls, tools, **kwargs):
        self.calls.append((tool_calls, kwargs))
        return [
            ToolMessage(
                content=json.dumps({"success": True, "data": {"tool": call["name"]}}),
                tool_call_id=call["id"],
                name=call["name"],
            )
            for call in tool_calls
        ]


class _EvidenceGraphToolExecutor:
    def __init__(self):
        self.calls = []

    async def execute(self, tool_calls, tools, **kwargs):
        self.calls.append((tool_calls, kwargs))
        messages = []
        for call in tool_calls:
            if call["name"] == "document_search":
                content = {
                    "success": True,
                    "data": [
                        {
                            "content": "The order requires compliance affidavit before next date.",
                            "score": 0.91,
                        }
                    ],
                }
            else:
                content = {
                    "success": True,
                    "data": {
                        "received_evidence": bool(
                            call.get("args", {}).get("evidence_chunks")
                        )
                    },
                }
            messages.append(
                ToolMessage(
                    content=json.dumps(content),
                    tool_call_id=call["id"],
                    name=call["name"],
                )
            )
        return messages


class _AuthorityGraphToolExecutor:
    def __init__(self, authority_count=1):
        self.calls = []
        self.authority_count = authority_count

    async def execute(self, tool_calls, tools, **kwargs):
        self.calls.append((tool_calls, kwargs))
        messages = []
        for call in tool_calls:
            if call["name"] == "legal_authority_search":
                content = {
                    "success": True,
                    "data": {
                        "results": [
                            {"title": f"Authority {index}", "score": 0.9 - index / 10}
                            for index in range(self.authority_count)
                        ]
                    },
                }
            else:
                content = {
                    "success": True,
                    "data": {
                        "received_authorities": bool(
                            call.get("args", {}).get("authority_results")
                        )
                    },
                }
            messages.append(
                ToolMessage(
                    content=json.dumps(content),
                    tool_call_id=call["id"],
                    name=call["name"],
                )
            )
        return messages


class _RecoveryToolExecutor:
    def __init__(self):
        self.calls = []

    async def execute(self, tool_calls, tools, **kwargs):
        self.calls.append((tool_calls, kwargs))
        if len(self.calls) == 1:
            return [
                ToolMessage(
                    content="{}",
                    tool_call_id=tool_calls[0]["id"],
                    name=tool_calls[0]["name"],
                )
            ]
        return [
            ToolMessage(
                content=json.dumps(
                    {"success": True, "data": {"answer": "Alternative evidence found"}}
                ),
                tool_call_id=tool_calls[0]["id"],
                name=tool_calls[0]["name"],
            )
        ]


class _AlternativeQueryLLM:
    def invoke(self, _messages):
        return SimpleNamespace(
            content=json.dumps(["alternative payment terms", "invoice timing"])
        )


class _FailingAlternativeQueryLLM:
    def invoke(self, _messages):
        raise RuntimeError("llm unavailable")


class _SlowToolSelector:
    async def select_tool(self, *args, **kwargs):
        await asyncio.sleep(1)
        return {"selection_message": None, "tool_calls": []}


class _ReturningToolSelector:
    def __init__(self, tool_calls):
        self.tool_calls = tool_calls

    async def select_tool(self, *args, **kwargs):
        return {"selection_message": None, "tool_calls": list(self.tool_calls)}


class _FailingToolSelector:
    async def select_tool(self, *args, **kwargs):
        raise RuntimeError("selector down")


class _FailingEvidencePlanner:
    async def plan(self, **_kwargs):
        raise RuntimeError("planner down")


def _client_for_preparation_tests():
    client = object.__new__(MCPServerToolStageAdapter)
    client.retrieval_tool_categories = set()
    client.retrieval_tool_fallbacks = []
    client.auto_materialization_enabled = True
    client.auto_materialization_max_insertions = 2
    client.auto_materialization_allowed_side_effects = {"none", "read"}
    client._initialize_delegates()
    return client
