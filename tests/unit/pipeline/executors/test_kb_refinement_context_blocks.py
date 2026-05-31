import json

from langchain_core.messages import ToolMessage
from shared_layer.model.kb_contracts import ResolvedKBContext

from context_engine.pipeline.executors.kb_refinement.context_blocks import (
    build_evidence_reference,
    build_template_block,
    entry_header,
    extract_excerpts,
    extract_sources,
    select_refinement_entries,
    trim_text,
)


def test_select_refinement_entries_uses_template_checklist_exemplar_precedence_and_caps():
    context = ResolvedKBContext(
        templates=[
            {"title": "Template 1", "content": "T1"},
            {"title": "Template 2", "content": "T2"},
        ],
        checklists=[
            {"title": "Checklist 1", "content": "C1"},
            {"title": "Checklist 2", "content": "C2"},
        ],
        exemplars=[
            {"title": "Exemplar 1", "content": "E1"},
            {"title": "Exemplar 2", "content": "E2"},
        ],
    )

    selected = select_refinement_entries(
        context,
        max_templates=1,
        max_checklists=1,
        max_exemplars=2,
    )

    assert [(kind, entry["title"]) for kind, entry in selected] == [
        ("template", "Template 1"),
        ("checklist", "Checklist 1"),
        ("exemplar", "Exemplar 1"),
        ("exemplar", "Exemplar 2"),
    ]


def test_build_template_block_skips_empty_content_and_reports_counts():
    block, meta = build_template_block(
        [
            (
                "template",
                {"title": "Drafting Format", "content": "Use numbered reliefs."},
            ),
            ("checklist", {"title": "Empty", "content": "   "}),
            ("exemplar", {"title": "", "content": "Keep party names exact."}),
        ],
        template_max_tokens=200,
    )

    assert "[Primary Template: Drafting Format]\nUse numbered reliefs." in block
    assert "[Exemplar: Exemplar]\nKeep party names exact." in block
    assert "Empty" not in block
    assert meta["selected_counts"] == {"template": 1, "checklist": 0, "exemplar": 1}
    assert meta["truncated_entries"] == 0
    assert meta["template_tokens"] > 0


def test_build_template_block_truncates_or_skips_when_budget_is_tight():
    block, meta = build_template_block(
        [
            ("template", {"title": "Huge", "content": "A" * 1200}),
            ("checklist", {"title": "Later", "content": "B" * 1200}),
        ],
        template_max_tokens=80,
    )

    assert block.startswith("[Primary Template: Huge]")
    assert block.endswith("...")
    assert "Later" not in block
    assert meta["selected_counts"]["template"] == 1
    assert meta["truncated_entries"] >= 1


def test_build_evidence_reference_extracts_summary_sources_and_excerpts():
    evidence = ToolMessage(
        name="document_search",
        tool_call_id="call-1",
        content=json.dumps(
            {
                "summary": "Found relevant clauses.\nSecond line.",
                "citations": [
                    {"filename": "agreement.pdf", "page": 4},
                    {"source": "notice.pdf"},
                    "bad",
                ],
                "data": {
                    "raw_chunks": [
                        {"content": "Payment is due in 30 days."},
                        {"text": "Late fee applies after grace period."},
                        {"content": "Ignored by limit."},
                    ]
                },
            }
        ),
    )

    block, meta = build_evidence_reference([evidence], evidence_max_tokens=200)

    assert "[document_search]" in block
    assert "Summary: Found relevant clauses. Second line." in block
    assert "Sources: agreement.pdf p.4, notice.pdf" in block
    assert "Excerpt: Payment is due in 30 days." in block
    assert "Excerpt: Late fee applies after grace period." in block
    assert "Ignored by limit" not in block
    assert meta["evidence_messages_used"] == 1
    assert meta["truncated"] is False


def test_build_evidence_reference_handles_plain_text_and_tight_budget():
    plain = ToolMessage(name="plain_tool", tool_call_id="call-1", content="X" * 1000)

    block, meta = build_evidence_reference([plain], evidence_max_tokens=80)

    assert "[plain_tool]" in block
    assert "Summary:" in block
    assert block.endswith("...")
    assert meta["evidence_messages_used"] == 1
    assert meta["truncated"] is True


def test_build_evidence_reference_skips_empty_messages_and_stops_on_tiny_remaining_budget():
    first = ToolMessage(name="first", tool_call_id="call-1", content="A" * 120)
    empty = ToolMessage(name="empty", tool_call_id="call-2", content=" ")
    second = ToolMessage(name="second", tool_call_id="call-3", content="B" * 1200)

    block, meta = build_evidence_reference(
        [first, empty, second], evidence_max_tokens=50
    )

    assert "[first]" in block
    assert "[empty]" not in block
    assert meta["evidence_messages_used"] == 1
    assert meta["truncated"] is True


def test_extract_sources_supports_nested_data_citations_and_ignores_invalid_shapes():
    assert extract_sources({"citations": "not-list"}) == []
    assert extract_sources(
        {
            "data": {
                "citations": [
                    {"document_name": "order.pdf", "page": 2},
                    {"filename": "reply.pdf"},
                    {},
                    "bad",
                ]
            }
        }
    ) == ["order.pdf p.2", "reply.pdf"]


def test_extract_excerpts_supports_nested_result_shapes_and_limit():
    assert extract_excerpts({"data": "not-dict"}) == []
    assert extract_excerpts(
        {"data": {"analysis": {"findings": [{"finding": "F1"}]}}}
    ) == ["F1"]
    assert extract_excerpts({"data": {"response": ["R1", "R2", "R3"]}}, limit=2) == [
        "R1",
        "R2",
    ]
    assert extract_excerpts({"data": {"items": [{"snippet": "S1\nS2"}]}}) == ["S1 S2"]


def test_entry_header_and_trim_text_are_deterministic():
    assert entry_header("template", "Draft") == "[Primary Template: Draft]"
    assert entry_header("checklist", "QA") == "[Checklist: QA]"
    assert entry_header("exemplar", "Good") == "[Exemplar: Good]"
    assert trim_text(" short ", 20) == "short"
    assert trim_text("abcdef", 5) == "ab..."
