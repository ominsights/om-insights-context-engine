# context_engine/pipeline/executors/kb_refinement/style_extractor.py
"""
Style Extractor — Level 2 KB Architecture.

Analyzes an exemplar document and extracts reusable style rules:
- Document structure (sections, headings, ordering)
- Tone and voice (formal/informal, active/passive, person)
- Terminology preferences (specific words and phrases used)
- Formatting patterns (bullet styles, citation format, numbering)
- Length and density patterns

These extracted rules become auto-generated KB entries that shape
future AI outputs to match the firm's style.

This is vertical-agnostic — works for any professional document type.

Usage:
    extractor = StyleExtractor(llm_model)
    style_entries = await extractor.extract(document_text, document_type)
    # Returns: List[Dict] ready to be stored as KB entries
"""

import asyncio
from typing import Any, Dict, List

from langchain_core.language_models import BaseLanguageModel
from langchain_core.messages import SystemMessage, HumanMessage

from context_engine.observability.safe_payloads import text_log_meta
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine.style-extractor")

_EXTRACTION_PROMPT = (
    "You are a professional writing analyst. Analyze the following document "
    "and extract the author's writing style as a set of reusable rules.\n\n"
    "Extract these categories:\n\n"
    "1. STRUCTURE: How is the document organized? What sections exist? "
    "What's the ordering pattern? How are headings formatted?\n\n"
    "2. TONE: Is it formal or informal? Active or passive voice? "
    "First person, second person, or third person? Assertive or cautious?\n\n"
    "3. TERMINOLOGY: What specific terms, phrases, or jargon does the author "
    "prefer? Any terms they consistently use instead of alternatives?\n\n"
    "4. FORMATTING: How are lists formatted (bullets, numbers, letters)? "
    "How are citations done? How are dates formatted? Currency format?\n\n"
    "5. DENSITY: Are paragraphs long or short? Are sentences complex or simple? "
    "How detailed are explanations?\n\n"
    "Return your analysis as a structured set of rules that another writer "
    "could follow to produce documents in the same style. Be specific and "
    "actionable — not vague observations.\n\n"
    "Format each rule as a clear instruction starting with a verb "
    "(Use, Write, Format, Structure, Include, Avoid, etc.)."
)


class StyleExtractor:
    """
    Extracts reusable style rules from exemplar documents.

    Level 2 KB primitive: instead of users manually writing style guides,
    they upload a document they're proud of and the system extracts the
    style rules automatically.
    """

    def __init__(self, llm_model: BaseLanguageModel, timeout_seconds: int = 60):
        self.llm_model = llm_model
        self.timeout_seconds = timeout_seconds

    async def extract(
        self,
        document_text: str,
        document_title: str = "Uploaded Document",
        max_input_chars: int = 12000,
    ) -> List[Dict[str, Any]]:
        """
        Extract style rules from a document.

        Args:
                document_text: The exemplar document content
                document_title: Title for reference
                max_input_chars: Max chars to analyze (truncate long docs)

        Returns:
                List of KB entry dicts ready for storage:
                [
                        {"entry_type": "style_guide", "title": "...", "content": "..."},
                        {"entry_type": "terminology", "title": "...", "content": "..."},
                ]
        """
        # Truncate if needed
        text = document_text[:max_input_chars]
        if len(document_text) > max_input_chars:
            text += "\n[...document truncated for analysis]"

        messages = [
            SystemMessage(content=_EXTRACTION_PROMPT),
            HumanMessage(content=f"DOCUMENT: {document_title}\n\n{text}"),
        ]

        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(self.llm_model.invoke, messages),
                timeout=self.timeout_seconds,
            )

            extracted_text = getattr(response, "content", "") or ""

            # Parse into KB entry format
            entries = self._parse_to_entries(extracted_text, document_title)

            logger.info(
                "Extracted style rules from exemplar document",
                extra={
                    "entry_count": len(entries),
                    **text_log_meta("document_title", document_title),
                },
            )

            return entries

        except Exception as e:
            logger.warning(f"Style extraction failed: {e}")
            return []

    @staticmethod
    def _parse_to_entries(
        extracted_text: str, source_title: str
    ) -> List[Dict[str, Any]]:
        """
        Parse the LLM's extraction output into KB entry dicts.

        Creates two entries:
        1. A style_guide entry with tone/structure/formatting rules
        2. A terminology entry with preferred terms (if found)
        """
        entries = []

        # The full extraction becomes a style guide entry
        if extracted_text.strip():
            entries.append(
                {
                    "entry_type": "style_guide",
                    "title": f"Style Rules (from {source_title})",
                    "content": extracted_text.strip(),
                    "auto_apply": False,
                    "scope": "business",
                    "source_document": source_title,
                }
            )

        return entries
