import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from context_engine.adapters.mcp_server.discovery.loader import MCPToolLoader
from context_engine.adapters.mcp_server.models import BusinessContext


class _FakeSession:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class _FakeTransport:
    def __init__(self, sessions):
        self.sessions = sessions
        self.disconnect_calls = 0

    async def disconnect(self):
        self.disconnect_calls += 1


def _tool_definition(**overrides):
    definition = {
        "name": "document_search",
        "slug": "document-search",
        "description": "Search scoped documents",
        "selection_hint": "Use only with trusted document or project scope",
        "usage_examples": [
            "summarize selected documents",
            "find payment terms",
            "compare uploaded contracts",
            "extract dates",
            "ignored fifth example",
        ],
        "similar_tools_note": "Use precedent search for external authorities.",
        "success_criteria": "Grounded excerpts with citations.",
        "category": "search",
        "tier": "pro",
        "vertical": "all",
        "tags": ["retrieval"],
        "input_schema": {
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "limit": {"type": "integer", "default": 5},
                "filters": {"type": "object"},
                "document_ids": {"type": ["array", "null"]},
            }
        },
        "output_schema": {"type": "object"},
        "input_contract": {"accepted_context": {}},
        "provides": ["evidence_chunks"],
        "requires": [],
        "timeout_class": "fast",
        "side_effect": "none",
        "contract_role": "evidence_provider",
        "selection_visibility": "auto_selectable",
    }
    definition.update(overrides)
    return definition


@pytest.mark.asyncio
async def test_tool_loader_loads_tools_from_gateway_and_builds_prompt_metadata():
    session = _FakeSession({"tools": [_tool_definition()]})
    transport = _FakeTransport({"primary": session})
    loader = MCPToolLoader(transport, discovery_cache_ttl_seconds=0)

    tools = await loader.load(BusinessContext("biz-123", domain="legal", tier="pro"))

    assert len(tools) == 1
    tool = tools[0]
    assert tool.name == "document_search"
    assert (
        "When to use: Use only with trusted document or project scope"
        in tool.description
    )
    assert "ignored fifth example" not in tool.description
    assert tool.metadata["mcp_tool"]["provides"] == ["evidence_chunks"]
    assert tool.metadata["mcp_tool"]["side_effect"] == "none"
    assert tool.args_schema.model_fields["query"].default is None
    assert tool.args_schema.model_fields["limit"].default == 5
    assert session.calls == [
        (
            "get_available_tools",
            {"domain": "legal", "tier": "pro", "business_id": "biz-123"},
        )
    ]


@pytest.mark.asyncio
async def test_tool_loader_discovery_cache_is_tenant_scoped_and_deep_copied():
    first_definition = _tool_definition(name="first_tool")
    session = _FakeSession({"tools": [first_definition]})
    transport = _FakeTransport({"primary": session})
    loader = MCPToolLoader(
        transport,
        discovery_cache_ttl_seconds=60,
        discovery_cache_max_entries=2,
    )
    context = BusinessContext("biz-123", domain="legal", tier="pro")

    first = await loader.load(context)
    first_definition["name"] = "mutated_after_cache_write"
    second = await loader.load(context)

    assert [tool.name for tool in first] == ["first_tool"]
    assert [tool.name for tool in second] == ["first_tool"]
    assert len(session.calls) == 1


@pytest.mark.asyncio
async def test_tool_loader_cache_eviction_preserves_max_entries():
    session = _FakeSession({"tools": [_tool_definition(name="tool")]})
    loader = MCPToolLoader(
        _FakeTransport({"primary": session}),
        discovery_cache_ttl_seconds=60,
        discovery_cache_max_entries=1,
    )

    await loader.load(BusinessContext("biz-1", domain="all", tier="free"))
    await loader.load(BusinessContext("biz-2", domain="all", tier="free"))
    await loader.load(BusinessContext("biz-1", domain="all", tier="free"))

    assert len(session.calls) == 3


@pytest.mark.asyncio
async def test_tool_loader_resets_transport_after_transport_error():
    session = _FakeSession(httpx.ReadTimeout("stale stream"))
    transport = _FakeTransport({"primary": session})
    loader = MCPToolLoader(transport)

    tools = await loader.load(BusinessContext("biz-123"))

    assert tools == []
    assert transport.disconnect_calls == 1


def test_tool_loader_extracts_gateway_response_shapes_safely():
    loader = MCPToolLoader(_FakeTransport({}))

    assert loader._extract_tool_data({"tools": [{"name": "direct"}]}) == {
        "tools": [{"name": "direct"}]
    }
    assert loader._extract_tool_data(
        SimpleNamespace(content=[SimpleNamespace(text='{"tools": [{"name": "text"}]}')])
    ) == {"tools": [{"name": "text"}]}
    assert loader._extract_tool_data(
        SimpleNamespace(content=[SimpleNamespace(text=" ")])
    ) == {"tools": []}
    assert loader._extract_tool_data(
        SimpleNamespace(content=[SimpleNamespace(text="{not-json}")])
    ) == {"tools": []}
    assert loader._extract_tool_data(
        SimpleNamespace(content=[SimpleNamespace(value="x")])
    ) == {"tools": []}
    assert loader._extract_tool_data(SimpleNamespace(content=[])) == {"tools": []}
    assert loader._extract_tool_data(object()) == {"tools": []}


@pytest.mark.asyncio
async def test_tool_wrapper_executes_gateway_with_trace_and_idempotency_metadata():
    session = _FakeSession(
        SimpleNamespace(content=[SimpleNamespace(text=json.dumps({"ok": True}))])
    )
    loader = MCPToolLoader(_FakeTransport({}))
    tool = loader._build_tool_wrapper(
        _tool_definition(name="risk_tool"),
        session,
        BusinessContext("biz-123", domain="legal", tier="pro"),
        "primary",
    )

    result = await tool.coroutine(
        query="review risk",
        _mcp_trace_id="trace-123",
        _mcp_idempotency_key="idem-123",
    )

    assert json.loads(result) == {"ok": True}
    assert session.calls == [
        (
            "execute_tool",
            {
                "tool_name": "risk_tool",
                "arguments": {"query": "review risk"},
                "domain": "legal",
                "tier": "pro",
                "business_id": "biz-123",
                "session_id": None,
                "query_id": None,
                "trace_id": "trace-123",
                "idempotency_key": "idem-123",
            },
        )
    ]


def test_tool_loader_type_mapping_handles_schema_unions_and_unknown_types():
    loader = MCPToolLoader(_FakeTransport({}))

    assert loader._json_type_to_python(["array", "null"]) is list
    assert loader._json_type_to_python(["string", "integer"]) is Any
    assert loader._json_type_to_python("unknown") is str
