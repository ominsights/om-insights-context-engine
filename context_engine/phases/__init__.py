"""Phase implementations for Context Engine pipeline.

This package contains the default implementations of the three main phases:
- pre_llm: Context loading, assembly, tool execution, prompt building
- llm: Language model invocation
- post_llm: Persistence and cleanup

Each phase implements its corresponding contract from context_engine.phases.protocols.
and can be extended or replaced via dependency injection.
"""

__all__: list[str] = []
