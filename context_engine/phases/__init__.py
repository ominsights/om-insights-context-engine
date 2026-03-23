# context_engine/phases/__init__.py
"""
Phase implementations for Context Engine pipeline.

This package contains the default implementations of the three main phases:
- pre_llm: Context loading, assembly, tool execution, prompt building
- llm: Language model invocation
- post_llm: Persistence and cleanup

Each phase implements its corresponding protocol from core/phases.py
and can be extended or replaced via dependency injection.
"""

from context_engine.phases.pre_llm import DefaultPreLLMPhase
from context_engine.phases.llm import DefaultLLMPhase
from context_engine.phases.post_llm import DefaultPostLLMPhase

__all__ = [
    "DefaultPreLLMPhase",
    "DefaultLLMPhase",
    "DefaultPostLLMPhase",
]
