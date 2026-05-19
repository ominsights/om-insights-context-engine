"""Constants and deterministic patterns for KB refinement."""

import re

DEFAULT_MIN_RESPONSE_LENGTH = 300
DEFAULT_TEMPLATE_MAX_TOKENS = 6000
DEFAULT_EVIDENCE_MAX_TOKENS = 2000
DEFAULT_MAX_TEMPLATES = 1
DEFAULT_MAX_EXEMPLARS = 2
DEFAULT_MAX_CHECKLISTS = 1

NO_RESULT_PATTERNS = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"\bno relevant (information|results|content|evidence)\b",
        r"\bno matching (information|results|records|documents)\b",
        r"\bnot enough information\b",
        r"\bunable to (find|locate|determine)\b",
        r"\bcould(?:\s*not|n't) find\b",
        r"\bI (?:could(?:\s*not|n't)|was unable to) find\b",
    ]
]

AMOUNT_PATTERN = re.compile(
    r"\b(?:[$€£₹]|USD|EUR|GBP|INR|PKR|BDT|IDR)?\s*\d[\d,]*(?:\.\d+)?(?:\s*%|\spercent)?\b"
)
DATE_PATTERNS = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    re.compile(
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*,?\s+\d{4}\b",
        re.IGNORECASE,
    ),
]
REFERENCE_PATTERN = re.compile(
    r"\b(?:section|clause|article|annex|appendix|schedule|item|page|record)\s+[A-Za-z0-9][A-Za-z0-9.\-()]*\b",
    re.IGNORECASE,
)
ENTITY_PATTERNS = [
    re.compile(
        r"\b[A-Z][A-Za-z&\-']+(?:\s+[A-Z][A-Za-z&\-']+)*\s+(?:Inc\.?|Corp\.?|Corporation|Ltd\.?|LLC|LLP|PLC|Pvt\.?\s*Ltd\.?|Limited|Partners|Group|Holdings|International|Enterprises)\b"
    ),
    re.compile(
        r"\b(?:Mr\.?|Mrs\.?|Ms\.?|Dr\.?|Prof\.?)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b"
    ),
    re.compile(r'"[A-Z][^"]{3,60}"'),
    re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){2,}\b"),
]

REFINEMENT_SYSTEM_PROMPT = (
    "You are a precision formatting pass. You may improve structure, template conformance, "
    "and readability, but you must preserve the factual meaning of the original draft.\n\n"
    "RULES:\n"
    "- Treat the ORIGINAL DRAFT as the primary source of truth.\n"
    "- Use EVIDENCE REFERENCE only to retain source-grounded details already supported by Pass 1.\n"
    "- Do not invent facts, fields, citations, sources, or values.\n"
    "- If a template field is not supported by the ORIGINAL DRAFT or EVIDENCE REFERENCE, leave it as "
    "[Not found in source].\n"
    "- Return JSON only. No markdown fences, no commentary."
)

STRUCTURED_REFINEMENT_CONTRACT = '{"refined_text":"string","missing_template_fields":["string"],"used_sources":["string"]}'
