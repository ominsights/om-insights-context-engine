from types import SimpleNamespace


from context_engine.adapters.mcp_server.adapter import MCPServerToolStageAdapter


def test_available_tools_by_identifier_accepts_name_and_slug():
    tool = SimpleNamespace(
        name="Risk Review Tool",
        metadata={"mcp_tool": {"slug": "custom_biz_risk_review_tool"}},
    )

    by_identifier = MCPServerToolStageAdapter._available_tools_by_identifier([tool])

    assert by_identifier["Risk Review Tool"] is tool
    assert by_identifier["custom_biz_risk_review_tool"] is tool


def test_adapter_defaults_match_transitive_artifact_chain_policy():
    client = MCPServerToolStageAdapter(
        transport=None,
        language_model_client=None,
        tool_loader=None,
        tool_selector=None,
        tool_executor=None,
    )

    assert client.auto_materialization_max_insertions == 4


def test_adapter_honors_explicit_zero_auto_materialization_cap():
    client = MCPServerToolStageAdapter(
        transport=None,
        language_model_client=None,
        tool_loader=None,
        tool_selector=None,
        tool_executor=None,
        auto_materialization_max_insertions=0,
    )

    assert client.auto_materialization_max_insertions == 0
