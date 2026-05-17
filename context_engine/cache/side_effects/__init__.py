"""Helpers for response-cache side effects and payload shaping."""

from context_engine.cache.side_effects.cache_hit_hooks import build_cache_hit_hook_payload, run_cache_hit_hooks
from context_engine.cache.side_effects.citation_scorer import score_tool_results
from context_engine.cache.side_effects.interceptor_helpers import inject_recent_messages, should_cache

__all__ = [
    "build_cache_hit_hook_payload",
    "inject_recent_messages",
    "run_cache_hit_hooks",
    "score_tool_results",
    "should_cache",
]
