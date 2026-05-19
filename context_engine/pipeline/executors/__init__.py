"""Coarse executors for Context Engine pipeline recipes.

Pipeline recipes own orchestration. These executors preserve the stable
Pre-LLM, LLM, KB-refinement, and Post-LLM contracts while delegating newer
step-level composition to ``context_engine.pipeline.steps`` where appropriate.

Each executor implements its corresponding contract from
``context_engine.pipeline.executors.protocols`` and is replaceable through DI.
"""

__all__: list[str] = []
