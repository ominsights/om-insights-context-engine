"""Template and evidence context builders for KB refinement."""

import json
from typing import Any

from langchain_core.messages import BaseMessage

from shared_layer.model.kb_contracts import ResolvedKBContext
from shared_layer.utils import estimate_text_tokens


def select_refinement_entries(
    kb_context: ResolvedKBContext,
    *,
    max_templates: int,
    max_checklists: int,
    max_exemplars: int,
) -> list[tuple[str, dict[str, Any]]]:
    """Apply deterministic precedence so Pass 2 follows one clear formatting shape."""
    selected: list[tuple[str, dict[str, Any]]] = []
    selected.extend(
        ("template", item) for item in (kb_context.templates or [])[:max_templates]
    )
    selected.extend(
        ("checklist", item) for item in (kb_context.checklists or [])[:max_checklists]
    )
    selected.extend(
        ("exemplar", item) for item in (kb_context.exemplars or [])[:max_exemplars]
    )
    return selected


def build_template_block(
    selected_entries: list[tuple[str, dict[str, Any]]],
    *,
    template_max_tokens: int,
) -> tuple[str, dict[str, Any]]:
    """Build a bounded template/checklist/exemplar block for Pass 2."""
    blocks: list[str] = []
    used_tokens = 0
    truncated_entries = 0
    used_counts = {"template": 0, "checklist": 0, "exemplar": 0}

    for entry_type, entry in selected_entries:
        title = str(
            entry.get("title", entry_type.title()) or entry_type.title()
        ).strip()
        content = str(entry.get("content", "") or "").strip()
        if not content:
            continue
        header = entry_header(entry_type, title)
        block = f"{header}\n{content}"
        block_tokens = estimate_text_tokens(block or "", minimum=0)
        if used_tokens + block_tokens > template_max_tokens:
            remaining_tokens = max(0, template_max_tokens - used_tokens)
            if remaining_tokens <= 40:
                truncated_entries += 1
                continue
            content_budget = max(0, (remaining_tokens * 4) - len(header) - 4)
            if content_budget <= 0:
                truncated_entries += 1
                continue
            block = f"{header}\n{trim_text(content, content_budget)}"
            block_tokens = estimate_text_tokens(block or "", minimum=0)
            truncated_entries += 1
        blocks.append(block)
        used_tokens += block_tokens
        used_counts[entry_type] = used_counts.get(entry_type, 0) + 1
        if used_tokens >= template_max_tokens:
            break

    return "\n\n".join(blocks), {
        "selected_counts": used_counts,
        "template_tokens": used_tokens,
        "truncated_entries": truncated_entries,
    }


def build_evidence_reference(
    evidence_messages: list[BaseMessage],
    *,
    evidence_max_tokens: int,
) -> tuple[str, dict[str, Any]]:
    """Carry forward a bounded slice of Pass 1 evidence into Pass 2."""
    blocks: list[str] = []
    used_tokens = 0
    used_messages = 0
    truncated = False

    for message in evidence_messages[:3]:
        tool_name = str(getattr(message, "name", "") or "tool")
        content = str(getattr(message, "content", "") or "").strip()
        if not content:
            continue
        block_lines = [f"[{tool_name}]"]

        try:
            payload = json.loads(content)
        except (TypeError, json.JSONDecodeError):
            payload = None

        if isinstance(payload, dict):
            summary = str(payload.get("summary", "") or "").strip()
            if summary:
                block_lines.append(
                    f"Summary: {trim_text(summary.replace(chr(10), ' '), 300)}"
                )
            sources = extract_sources(payload)
            if sources:
                block_lines.append(f"Sources: {', '.join(sources)}")
            for excerpt in extract_excerpts(payload, limit=2):
                block_lines.append(f"Excerpt: {excerpt}")
        else:
            block_lines.append(
                f"Summary: {trim_text(content.replace(chr(10), ' '), 320)}"
            )

        block = "\n".join(block_lines).strip()
        if not block:
            continue

        block_tokens = estimate_text_tokens(block or "", minimum=0)
        if used_tokens + block_tokens > evidence_max_tokens:
            remaining_tokens = max(0, evidence_max_tokens - used_tokens)
            if remaining_tokens <= 40:
                truncated = True
                break
            char_budget = max(0, remaining_tokens * 4)
            block = trim_text(block, char_budget)
            block_tokens = estimate_text_tokens(block or "", minimum=0)
            truncated = True
        blocks.append(block)
        used_tokens += block_tokens
        used_messages += 1
        if used_tokens >= evidence_max_tokens:
            break

    return "\n\n".join(blocks), {
        "evidence_tokens": used_tokens,
        "evidence_messages_used": used_messages,
        "truncated": truncated,
    }


def extract_sources(payload: dict[str, Any]) -> list[str]:
    citations = payload.get("citations")
    if not isinstance(citations, list):
        data = payload.get("data")
        if isinstance(data, dict):
            citations = data.get("citations")
    if not isinstance(citations, list):
        return []

    sources: list[str] = []
    for citation in citations[:4]:
        if not isinstance(citation, dict):
            continue
        filename = str(
            citation.get("filename")
            or citation.get("document_name")
            or citation.get("source")
            or ""
        ).strip()
        page = citation.get("page")
        if filename and page not in (None, ""):
            sources.append(f"{filename} p.{page}")
        elif filename:
            sources.append(filename)
    return sources


def extract_excerpts(payload: dict[str, Any], limit: int = 2) -> list[str]:
    data = payload.get("data")
    if not isinstance(data, dict):
        return []

    candidates = None
    for key in (
        "raw_chunks",
        "chunks",
        "results",
        "matches",
        "items",
        "findings",
        "excerpts",
    ):
        value = data.get(key)
        if isinstance(value, list) and value:
            candidates = value
            break

    if not candidates:
        for nested_key in ("analysis", "content", "output", "response"):
            nested = data.get(nested_key)
            if isinstance(nested, dict):
                for key in ("findings", "results", "items", "chunks", "excerpts"):
                    value = nested.get(key)
                    if isinstance(value, list) and value:
                        candidates = value
                        break
            elif isinstance(nested, list) and nested:
                candidates = nested
            if candidates:
                break

    if not candidates:
        return []

    excerpts: list[str] = []
    for item in candidates:
        if len(excerpts) >= limit:
            break
        if isinstance(item, dict):
            text = str(
                item.get("content")
                or item.get("text")
                or item.get("chunk_text")
                or item.get("snippet")
                or item.get("excerpt")
                or item.get("finding")
                or item.get("summary")
                or ""
            ).strip()
        else:
            text = str(item or "").strip()
        if text:
            excerpts.append(trim_text(text.replace("\n", " "), 220))
    return excerpts


def entry_header(entry_type: str, title: str) -> str:
    if entry_type == "template":
        return f"[Primary Template: {title}]"
    if entry_type == "checklist":
        return f"[Checklist: {title}]"
    return f"[Exemplar: {title}]"


def trim_text(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."
