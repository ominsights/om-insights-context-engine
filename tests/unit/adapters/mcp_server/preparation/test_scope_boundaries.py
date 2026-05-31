from types import SimpleNamespace


from context_engine.models.context_strategy import ContextStrategyTrace
from tests.unit.adapters.mcp_server._support import (
    _client_for_preparation_tests,
)


def test_prepare_tool_calls_does_not_treat_filename_provenance_as_scope():
    client = _client_for_preparation_tests()
    tool = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "input_schema": {"properties": {"query": {}, "document_ids": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        context_strategy=None,
        request=SimpleNamespace(
            document_filenames=[
                "General Packet.pdf",
                "Evidence Notes.txt",
                "General Packet.pdf",
            ],
            metadata={"document_scope_origin": "explicit_user_selection"},
        ),
        memory={},
    )

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="summarize my docs",
        tool_calls=[
            {
                "name": "document_search",
                "args": {"query": "summarize my docs"},
                "id": "call-1",
            }
        ],
        tools=[tool],
        tool_by_name={"document_search": tool},
        active_tools=None,
        request_filters={},
        policy=None,
        context_strategy=None,
        mcp_context=mcp_context,
        business_id="biz-123",
    )

    assert warnings == []
    assert "document_ids" not in prepared[0]["args"]


def test_prepare_tool_calls_allows_workspace_search_intent():
    client = _client_for_preparation_tests()
    tool = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "provides": ["evidence_chunks"],
                "contract_role": "evidence_provider",
                "input_schema": {"properties": {"query": {}, "document_ids": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        context_strategy=ContextStrategyTrace(query_type="factual"),
        request=SimpleNamespace(
            filters={},
            metadata={
                "scope_mode": "workspace_search",
                "workspace_search_intent": True,
            },
        ),
        memory={},
    )

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="search all workspace documents for limitation periods",
        tool_calls=[
            {
                "name": "document_search",
                "args": {"query": "limitation periods"},
                "id": "call-1",
            }
        ],
        tools=[tool],
        tool_by_name={"document_search": tool},
        active_tools=None,
        request_filters={},
        policy=None,
        context_strategy=mcp_context.context_strategy,
        mcp_context=mcp_context,
        business_id="biz-123",
    )

    assert warnings == []
    assert [call["name"] for call in prepared] == ["document_search"]
    assert mcp_context.context_strategy.actual.broad_document_search_allowed is True


def test_prepare_tool_calls_empty_record_never_falls_back_to_broad_search():
    client = _client_for_preparation_tests()
    tool = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "provides": ["evidence_chunks"],
                "contract_role": "evidence_provider",
                "input_schema": {"properties": {"query": {}, "document_ids": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        context_strategy=ContextStrategyTrace(query_type="factual"),
        request=SimpleNamespace(
            filters={"document_ids": []}, metadata={"scope_mode": "empty_record"}
        ),
        memory={},
    )

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="summarize this record",
        tool_calls=[
            {
                "name": "document_search",
                "args": {"query": "summarize this record"},
                "id": "call-1",
            }
        ],
        tools=[tool],
        tool_by_name={"document_search": tool},
        active_tools=["document_search"],
        request_filters={"document_ids": []},
        policy=None,
        context_strategy=mcp_context.context_strategy,
        mcp_context=mcp_context,
        business_id="biz-123",
    )

    assert prepared == []
    assert warnings[0]["code"] == "RECORD_SCOPE_EMPTY"
    assert "document_search" in mcp_context.context_strategy.actual.blocked_tools


def test_prepare_tool_calls_does_not_inject_passive_uploaded_document_inventory():
    client = _client_for_preparation_tests()
    tool = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "provides": ["evidence_chunks"],
                "contract_role": "evidence_provider",
                "input_schema": {"properties": {"query": {}, "document_ids": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        context_strategy=None,
        request=SimpleNamespace(
            document_filenames=["Passive Inventory.pdf"], metadata={}
        ),
        memory={},
    )

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="what is the law on delay condonation?",
        tool_calls=[
            {
                "name": "document_search",
                "args": {"query": "what is the law on delay condonation?"},
                "id": "call-1",
            }
        ],
        tools=[tool],
        tool_by_name={"document_search": tool},
        active_tools=None,
        request_filters={},
        policy=None,
        context_strategy=None,
        mcp_context=mcp_context,
        business_id="biz-123",
    )

    assert prepared == []
    assert warnings[0]["code"] == "BROAD_DOCUMENT_SEARCH_NOT_REQUESTED"


def test_prepare_tool_calls_does_not_inject_document_ids_into_undeclared_schema():
    client = _client_for_preparation_tests()
    client.retrieval_tool_categories = {"search"}
    tool = SimpleNamespace(
        name="retrieval_without_scope",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "provides": ["evidence_chunks"],
                "input_schema": {"properties": {"query": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        context_strategy=None,
        request=SimpleNamespace(
            document_filenames=["A.pdf", "B.pdf"],
            metadata={"document_scope_origin": "explicit_user_selection"},
        ),
        memory={},
    )

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="summarize these docs",
        tool_calls=[
            {
                "name": "retrieval_without_scope",
                "args": {"query": "summarize these docs"},
                "id": "call-1",
            }
        ],
        tools=[tool],
        tool_by_name={tool.name: tool},
        active_tools=None,
        request_filters={},
        policy=None,
        context_strategy=None,
        mcp_context=mcp_context,
        business_id="biz-123",
    )

    assert warnings == []
    assert "document_ids" not in prepared[0]["args"]


def test_prepare_tool_calls_injects_single_document_id_only_when_declared():
    client = _client_for_preparation_tests()
    tool = SimpleNamespace(
        name="single_doc_tool",
        metadata={
            "mcp_tool": {
                "category": "analysis",
                "side_effect": "read",
                "input_schema": {"properties": {"query": {}, "document_id": {}}},
            }
        },
    )
    mcp_context = SimpleNamespace(
        context_strategy=None,
        request=SimpleNamespace(
            filters={"document_id": "doc-only"},
            document_filenames=["Only.pdf"],
            metadata={"document_scope_origin": "explicit_user_selection"},
        ),
        memory={},
    )

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="summarize this file",
        tool_calls=[
            {
                "name": "single_doc_tool",
                "args": {"query": "summarize this file"},
                "id": "call-1",
            }
        ],
        tools=[tool],
        tool_by_name={tool.name: tool},
        active_tools=None,
        request_filters={"document_id": "doc-only"},
        policy=None,
        context_strategy=None,
        mcp_context=mcp_context,
        business_id="biz-123",
    )

    assert warnings == []
    assert prepared[0]["args"]["document_id"] == "doc-only"


def test_prepare_tool_calls_trusted_document_ids_remove_selector_document_id():
    client = _client_for_preparation_tests()
    tool = SimpleNamespace(
        name="document_search",
        metadata={
            "mcp_tool": {
                "category": "search",
                "side_effect": "read",
                "input_schema": {
                    "properties": {"query": {}, "document_id": {}, "document_ids": {}}
                },
            }
        },
    )

    prepared, warnings = client.preparation._prepare_tool_calls(
        query="Compare clauses across selected agreements",
        tool_calls=[
            {
                "name": "document_search",
                "args": {
                    "query": "Compare clauses",
                    "document_id": "selector-guessed-doc",
                },
                "id": "call-1",
            }
        ],
        tools=[tool],
        tool_by_name={tool.name: tool},
        active_tools=None,
        request_filters={"document_ids": ["doc-1", "doc-2"]},
        policy=None,
        context_strategy=None,
        mcp_context=SimpleNamespace(context_strategy=None),
        business_id="biz-123",
    )

    assert warnings == []
    assert prepared[0]["args"]["document_ids"] == ["doc-1", "doc-2"]
    assert "document_id" not in prepared[0]["args"]
