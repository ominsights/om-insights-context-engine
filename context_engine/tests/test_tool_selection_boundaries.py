from pathlib import Path


SELECTION_RUNTIME_FILES = [
    "context_engine/adapters/mcp_server/selection/selection.py",
    "context_engine/adapters/mcp_server/selection/selector.py",
    "context_engine/llm/local_deterministic.py",
]


def test_ce_tool_selection_runtime_has_no_vertical_keyword_routing():
    repo_root = Path(__file__).parents[2]
    banned_fragments = {
        "_looks_court_order_obligation_query",
        "_looks_direct_document_lookup_query",
        "_infer_analysis_type",
        "_infer_draft_tool_args",
        "court order",
        "bail order",
        "injunction order",
        "cheque",
        "gst",
        "crpc",
        "cpc",
        "signatory",
        "notice period",
    }

    for relative_path in SELECTION_RUNTIME_FILES:
        source = (repo_root / relative_path).read_text(encoding="utf-8").lower()
        matches = sorted(fragment for fragment in banned_fragments if fragment in source)
        assert matches == [], f"{relative_path} contains vertical-specific routing fragments: {matches}"
