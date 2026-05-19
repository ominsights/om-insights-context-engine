"""Structured response parsing for KB refinement."""

import json
import re
from typing import Any


def parse_structured_response(response_text: str) -> dict[str, Any] | None:
    """Parse the refinement model's JSON-only response."""
    text = (response_text or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    candidates = [text]
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        candidates.insert(0, match.group(0))
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except Exception:
            continue
        if isinstance(payload, dict):
            return payload
    return None
