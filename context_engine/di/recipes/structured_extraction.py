"""Dependency wiring for the structured extraction recipe."""

from dependency_injector import containers, providers

from context_engine.pipeline.processor import RecipeRequestProcessor
from context_engine.pipeline.recipes.structured_extraction import (
    StructuredExtractionRecipe,
    build_structured_extraction_pre_llm_runner,
)


class StructuredExtractionContainer(containers.DeclarativeContainer):
    """Owns the lean tool-only structured extraction route recipe."""

    wiring_config = containers.WiringConfiguration()

    config = providers.Configuration()
    telemetry = providers.Dependency()
    mcp_context_assembler = providers.Dependency()
    tool_executor = providers.Dependency()
    scope_validator = providers.Dependency()
    context_needs_detector = providers.Dependency()

    pre_llm_runner = providers.Singleton(
        build_structured_extraction_pre_llm_runner,
        mcp_assembler=mcp_context_assembler,
        tool_executor=tool_executor,
        scope_validator=scope_validator,
        scope_validation_enabled=config.kb.scope_validation_enabled,
        context_needs_detector=context_needs_detector,
    )

    recipe = providers.Singleton(
        StructuredExtractionRecipe,
        pre_llm_runner=pre_llm_runner,
    )

    processor = providers.Singleton(
        RecipeRequestProcessor,
        recipe=recipe,
        telemetry=telemetry,
    )
