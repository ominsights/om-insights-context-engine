"""Structured extraction recipe for `/v1/context-engine/extract`."""

from context_engine.models.mcp_response import InternalResponseBundle
from context_engine.models.request import Request
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.response_builder import context_strategy_with_recipe_name
from context_engine.pipeline.runner import PipelineRunner
from context_engine.pipeline.steps.run_pre_llm_profile import (
    PreLLMProfileOutputContract,
    RunPreLLMProfileStep,
)
from context_engine.pipeline.steps.structured_response import StructuredResponseStep


class StructuredExtractionRecipe:
    """Run tool-backed structured extraction without conversational answer synthesis."""

    name = "structured_extraction"

    def __init__(self, *, pre_llm_runner: PipelineRunner):
        self.pre_llm_runner = pre_llm_runner
        self._runner = PipelineRunner(
            name=self.name,
            steps=[
                RunPreLLMProfileStep(
                    pre_llm_runner,
                    name="structured_extraction_pre_llm",
                    output_contract=PreLLMProfileOutputContract(
                        required_context_fields=frozenset(
                            {"mcp_context", "tool_result"}
                        ),
                        required_result_fields=frozenset({"mcp_context"}),
                    ),
                ),
                StructuredResponseStep(),
            ],
        )

    async def run(self, *, request: Request, tracker) -> InternalResponseBundle:
        """Execute the structured extraction recipe."""

        context = await self._runner.run(
            PipelineContext(request=request, tracker=tracker, recipe_name=self.name)
        )
        if context.response_bundle is None:
            raise RuntimeError(
                "Structured extraction recipe completed without a response bundle"
            )
        context.response_bundle.public.context_strategy = (
            context_strategy_with_recipe_name(
                context.response_bundle.public.context_strategy,
                self.name,
            )
        )
        return context.response_bundle
