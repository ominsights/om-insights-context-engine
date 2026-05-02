# context_engine/cache/session/__init__.py
"""
Session Semantic Cache Layer (Tier 2).

Provides multi-turn conversational caching by comparing query and recent context.
Skips expensive tool executions while maintaining output freshness.
"""

from .session_semantic_cache import SessionSemanticCache

__all__ = ["SessionSemanticCache"]
