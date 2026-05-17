"""Evidence-scope policy helpers for Context Engine."""

from context_engine.scope.evidence_scope import (
    has_active_document_scope,
    has_concrete_evidence_scope,
    has_explicit_document_intent,
    has_filter_scope,
    has_trusted_document_scope,
    request_filters,
    trusted_document_filenames,
)

__all__ = [
    "request_filters",
    "has_filter_scope",
    "has_active_document_scope",
    "has_trusted_document_scope",
    "has_concrete_evidence_scope",
    "trusted_document_filenames",
    "has_explicit_document_intent",
]
