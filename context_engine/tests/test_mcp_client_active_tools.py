from types import SimpleNamespace

from context_engine.client.mcp.client import MCPClient


def test_available_tools_by_identifier_accepts_name_and_slug():
	tool=SimpleNamespace(
		name="Risk Review Tool",
		metadata={"mcp_tool": {"slug": "custom_biz_risk_review_tool"}},
	)

	by_identifier=MCPClient._available_tools_by_identifier([tool])

	assert by_identifier["Risk Review Tool"] is tool
	assert by_identifier["custom_biz_risk_review_tool"] is tool
