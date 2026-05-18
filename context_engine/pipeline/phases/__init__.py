"""Coarse phase adapters for Context Engine pipeline recipes.

Pipeline recipes own orchestration. These phase adapters preserve the stable
Pre-LLM, LLM, KB-refinement, and Post-LLM contracts while delegating newer
step-level composition to ``context_engine.pipeline.steps`` where appropriate.

Each phase implements its corresponding contract from
``context_engine.pipeline.phases.protocols`` and is replaceable through DI.
"""

__all__: list[str] = []
