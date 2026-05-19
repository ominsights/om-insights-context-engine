"""Conversational semantic-cache continuation recipe."""

from context_engine.models.mcp_response import InternalResponseBundle
from context_engine.models.request import Request
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.executors.grounding import GroundingGuardExecutor
from context_engine.pipeline.executors.protocols import (
    LLMExecutorProtocol,
    PostLLMExecutorProtocol,
)
from context_engine.pipeline.response_builder import context_strategy_with_recipe_name
from context_engine.pipeline.runner import PipelineRunner
from context_engine.pipeline.steps.answer_grounding import AnswerGroundingStep
from context_engine.pipeline.steps.llm_synthesis import LLMSynthesisStep
from context_engine.pipeline.steps.post_llm import PostLLMStep
from context_engine.pipeline.steps.public_response import PublicResponseStep
from context_engine.pipeline.steps.run_pre_llm_profile import (
    PreLLMProfileOutputContract,
    RunPreLLMProfileStep,
)


class ConversationalSemanticCacheContinuationRecipe:
    """Continue `/v1/context-engine` from a trusted session semantic-cache hit."""

    name = "conversational_semantic_cache_continuation"

    def __init__(
        self,
        *,
        pre_llm_runner: PipelineRunner,
        llm_executor: LLMExecutorProtocol,
        post_llm_executor: PostLLMExecutorProtocol,
        grounding_guard_executor: GroundingGuardExecutor,
    ):
        self.pre_llm_runner = pre_llm_runner
        self.llm_executor = llm_executor
        self.post_llm_executor = post_llm_executor
        self.grounding_guard_executor = grounding_guard_executor
        self._runner = PipelineRunner(
            name=self.name,
            steps=[
                RunPreLLMProfileStep(
                    pre_llm_runner,
                    name="conversational_semantic_cache_pre_llm",
                    output_contract=PreLLMProfileOutputContract(
                        required_context_fields=frozenset(
                            {"mcp_context", "final_messages"}
                        ),
                        required_result_fields=frozenset(
                            {"mcp_context", "final_messages"}
                        ),
                        non_empty_result_fields=frozenset({"final_messages"}),
                    ),
                ),
                LLMSynthesisStep(llm_executor),
                AnswerGroundingStep(grounding_guard_executor),
                PostLLMStep(post_llm_executor),
                PublicResponseStep(),
            ],
        )

    async def run(self, *, request: Request, tracker) -> InternalResponseBundle:
        """Execute the semantic-cache continuation recipe."""

        context = await self._runner.run(
            PipelineContext(request=request, tracker=tracker, recipe_name=self.name)
        )
        if context.response_bundle is None:
            raise RuntimeError(
                "Conversational semantic-cache continuation recipe completed without a response bundle"
            )
        context.response_bundle.public.context_strategy = (
            context_strategy_with_recipe_name(
                context.response_bundle.public.context_strategy,
                self.name,
            )
        )
        return context.response_bundle
