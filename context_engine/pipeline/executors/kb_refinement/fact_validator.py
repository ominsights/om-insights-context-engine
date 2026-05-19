"""Deterministic factual-anchor validation for KB refinement."""

import re
from datetime import datetime
from typing import Any

from context_engine.pipeline.executors.kb_refinement.constants import (
    AMOUNT_PATTERN,
    DATE_PATTERNS,
    ENTITY_PATTERNS,
    REFERENCE_PATTERN,
)


def validate_refinement(
    original_response: str, refined_text: str
) -> tuple[bool, dict[str, Any]]:
    """Reject refinements that drop critical factual anchors from Pass 1."""
    signals = {
        "amounts": extract_amount_signals(original_response),
        "references": extract_reference_signals(original_response),
        "dates": extract_date_signals(original_response),
        "entities": extract_entity_signals(original_response),
    }
    refined_signals = {
        "amounts": extract_amount_signals(refined_text),
        "references": extract_reference_signals(refined_text),
        "dates": extract_date_signals(refined_text),
        "entities": extract_entity_signals(refined_text),
    }

    missing = {
        key: [
            item for item in values if item and item not in refined_signals.get(key, [])
        ]
        for key, values in signals.items()
    }
    total_signals = sum(len(v) for v in signals.values())
    total_missing = sum(len(v) for v in missing.values())
    confidence = 1.0 if total_signals == 0 else 1.0 - (total_missing / total_signals)
    has_critical_missing = bool(missing.get("amounts") or missing.get("dates"))
    is_valid = confidence >= 0.85 and not has_critical_missing

    return is_valid, {
        "signals": signals,
        "refined_signals": refined_signals,
        "missing": missing,
        "confidence": round(confidence, 3),
        "total_signals": total_signals,
        "total_missing": total_missing,
        "has_critical_missing": has_critical_missing,
    }


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def extract_matches(pattern: re.Pattern, text: str, max_items: int = 8) -> list[str]:
    matches = pattern.findall(text)
    if isinstance(matches, list):
        return dedupe(
            [str(item).strip().lower() for item in matches if str(item).strip()]
        )[:max_items]
    return []


def dedupe(values: list[str]) -> list[str]:
    seen = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def filter_amount_signals(values: list[str]) -> list[str]:
    filtered: list[str] = []
    for value in values:
        has_currency = bool(re.search(r"[$€£₹]|usd|eur|gbp|inr|pkr|bdt|idr", value))
        has_percent = "%" in value or "percent" in value
        digits_only = re.sub(r"\D", "", value)
        if has_currency or has_percent or len(digits_only) >= 2:
            filtered.append(value)
    return dedupe(filtered)


def extract_amount_signals(text: str) -> list[str]:
    values = extract_matches(AMOUNT_PATTERN, normalize_text(text), max_items=20)
    return [canonicalize_amount(value) for value in filter_amount_signals(values)][:8]


def extract_reference_signals(text: str) -> list[str]:
    return extract_matches(REFERENCE_PATTERN, normalize_text(text), max_items=8)


def extract_date_signals(text: str) -> list[str]:
    source = re.sub(r"\s+", " ", (text or "").strip())
    values: list[str] = []
    for pattern in DATE_PATTERNS:
        values.extend([match.group(0).strip() for match in pattern.finditer(source)])
    canonical = [canonicalize_date(value) for value in dedupe(values)]
    return [value for value in canonical if value][:8]


def extract_entity_signals(text: str) -> list[str]:
    source = (text or "").strip()
    if not source:
        return []

    entities: list[str] = []
    for pattern in ENTITY_PATTERNS:
        for match in pattern.finditer(source):
            entity = match.group(0).strip()
            if len(entity) < 4:
                continue
            lower = entity.lower()
            if lower in (
                "the",
                "this",
                "that",
                "these",
                "those",
                "which",
                "where",
                "when",
            ):
                continue
            entities.append(lower)

    return dedupe(entities)[:8]


def canonicalize_amount(value: str) -> str:
    text = (value or "").lower().replace("percent", "%")
    text = re.sub(r"\s+", "", text)
    return text.replace(",", "")


def canonicalize_date(value: str) -> str:
    text = (value or "").strip()
    if not text:
        return ""
    text = text.replace("Sept ", "Sep ").replace("sept ", "sep ")
    for fmt in (
        "%Y-%m-%d",
        "%m/%d/%Y",
        "%m/%d/%y",
        "%b %d, %Y",
        "%B %d, %Y",
        "%b %d %Y",
        "%B %d %Y",
        "%d %b %Y",
        "%d %B %Y",
        "%d %b, %Y",
        "%d %B, %Y",
    ):
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return normalize_text(text)
