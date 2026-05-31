from context_engine.fusion.assembly.kb_resolution_mapper import (
    build_ambient_prompt_block,
    map_raw_kb_to_resolved_context,
)


def _entry(entry_type, entry_id, title, content, **overrides):
    entry = {
        "entry_type": entry_type,
        "entry_id": entry_id,
        "title": title,
        "content": content,
        "scope": "business",
        "priority": 10,
        "auto_apply": True,
        "token_count": 7,
    }
    entry.update(overrides)
    return entry


def test_map_raw_kb_to_resolved_context_routes_every_supported_shape_and_skips_unknown():
    resolved = map_raw_kb_to_resolved_context(
        [
            _entry("policy", "policy-1", "Policy", "Follow policy."),
            _entry("style_guide", "style-1", "Style", "Use plain English."),
            _entry("terminology", "term-1", "Glossary", "Define terms."),
            _entry("template_schema", "template-1", "Template", "Use this format."),
            _entry("checklist", "checklist-1", "Checklist", "Check facts."),
            _entry("exemplar", "exemplar-1", "Exemplar", "Good example."),
            _entry("boilerplate", "boiler-1", "Boilerplate", "Standard clause."),
            _entry("unknown", "bad-1", "Bad", "Ignore me."),
            {"entry_id": "missing-type", "title": "Missing"},
        ]
    )

    assert [entry["entry_id"] for entry in resolved.policies] == ["policy-1"]
    assert [entry["entry_id"] for entry in resolved.style_guides] == ["style-1"]
    assert [entry["entry_id"] for entry in resolved.terminologies] == ["term-1"]
    assert [entry["entry_id"] for entry in resolved.templates] == [
        "template-1",
        "boiler-1",
    ]
    assert [entry["entry_id"] for entry in resolved.checklists] == ["checklist-1"]
    assert [entry["entry_id"] for entry in resolved.exemplars] == ["exemplar-1"]
    assert [trace.entry_id for trace in resolved.trace] == [
        "policy-1",
        "style-1",
        "term-1",
        "template-1",
        "checklist-1",
        "exemplar-1",
        "boiler-1",
    ]
    assert resolved.total_token_cost == 49
    assert resolved.trace[0].scope_matched == "business"
    assert resolved.trace[0].ambient is True


def test_build_ambient_prompt_block_renders_only_ambient_shapes():
    resolved = map_raw_kb_to_resolved_context(
        [
            _entry("policy", "policy-1", "Policy", "Follow policy."),
            _entry("style_guide", "style-1", "Style", "Use plain English."),
            _entry("terminology", "term-1", "Glossary", "Define terms."),
            _entry("template_schema", "template-1", "Template", "Do not render here."),
            _entry("checklist", "checklist-1", "Checklist", "Do not render here."),
            _entry("exemplar", "exemplar-1", "Exemplar", "Do not render here."),
        ]
    )

    block = build_ambient_prompt_block(resolved)

    assert "## Policies & Instructions" in block
    assert "[Policy]\nFollow policy." in block
    assert "## Tone & Style Requirements" in block
    assert "[Style]\nUse plain English." in block
    assert "## Glossary & Terminology" in block
    assert "[Glossary]\nDefine terms." in block
    assert "Template" not in block
    assert "Checklist" not in block
    assert "Exemplar" not in block


def test_build_ambient_prompt_block_returns_empty_string_without_ambient_entries():
    resolved = map_raw_kb_to_resolved_context(
        [_entry("template_schema", "template-1", "Template", "Only pass-two.")]
    )

    assert build_ambient_prompt_block(resolved) == ""
