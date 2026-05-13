"""Structured extraction endpoint support.

This package owns the service-to-service structured extraction helpers so the
canonical ContextEngineService can stay focused on the normal AI turn pipeline.
"""

from context_engine.structured_extraction.models import StructuredExtractionRequest
from context_engine.structured_extraction.request_builder import (
    build_structured_extraction_request,
    metadata_with_execution_policy,
)
from context_engine.structured_extraction.response_builder import (
    build_structured_passthrough_response,
    is_raw_structured_extraction,
)
from context_engine.structured_extraction.result_extractor import (
    StructuredToolResultExtractor,
)

__all__ = [
    "StructuredExtractionRequest",
    "StructuredToolResultExtractor",
    "build_structured_extraction_request",
    "build_structured_passthrough_response",
    "is_raw_structured_extraction",
    "metadata_with_execution_policy",
]
