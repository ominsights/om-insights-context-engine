"""Conversational Ask/Chat query recipe for Context Engine."""

from context_engine.models.mcp_response import InternalResponseBundle
from context_engine.models.request import Request
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.executors.protocols import (
    KBRefinementExecutorProtocol,
    LLMExecutorProtocol,
    PostLLMExecutorProtocol,
)
from context_engine.pipeline.runner import PipelineRunner
from context_engine.pipeline.response_builder import context_strategy_with_recipe_name
from context_engine.pipeline.steps.answer_grounding import AnswerGroundingStep
from context_engine.pipeline.executors.grounding import (
    GroundingGuardExecutor,
)
from context_engine.pipeline.steps.kb_refinement import KBRefinementStep
from context_engine.pipeline.steps.llm_synthesis import LLMSynthesisStep
from context_engine.pipeline.steps.post_llm import PostLLMStep
from context_engine.pipeline.steps.run_pre_llm_profile import (
    PreLLMProfileOutputContract,
    RunPreLLMProfileStep,
)
from context_engine.pipeline.steps.public_response import PublicResponseStep
from context_engine.pipeline.steps.semantic_cache_continuation import (
    SemanticCacheContinuationStep,
)


class ConversationalQueryRecipe:
    """Run the full conversational query path for `/v1/context-engine`."""

    name = "conversational_query"

    def __init__(
        self,
        *,
        pre_llm_runner: PipelineRunner,
        llm_executor: LLMExecutorProtocol,
        post_llm_executor: PostLLMExecutorProtocol,
        kb_refinement_executor: KBRefinementExecutorProtocol | None,
        grounding_guard_executor: GroundingGuardExecutor,
        session_memory_store,
        summarization_language_model,
    ):
        self.pre_llm_runner = pre_llm_runner
        self.llm_executor = llm_executor
        self.post_llm_executor = post_llm_executor
        self.kb_refinement_executor = kb_refinement_executor
        self.grounding_guard_executor = grounding_guard_executor
        self._runner = PipelineRunner(
            name=self.name,
            steps=[
                SemanticCacheContinuationStep(
                    llm_executor=llm_executor,
                    post_llm_executor=post_llm_executor,
                    session_memory_store=session_memory_store,
                    summarization_language_model=summarization_language_model,
                    grounding_guard_executor=grounding_guard_executor,
                ),
                RunPreLLMProfileStep(
                    pre_llm_runner,
                    name="conversational_query_pre_llm",
                    output_contract=PreLLMProfileOutputContract(
                        required_context_fields=frozenset(
                            {
                                "mcp_context",
                                "tool_result",
                                "langchain_memory",
                            }
                        ),
                        required_result_fields=frozenset(
                            {
                                "mcp_context",
                                "langchain_memory",
                                "final_messages",
                            }
                        ),
                        non_empty_result_fields=frozenset({"final_messages"}),
                    ),
                ),
                LLMSynthesisStep(llm_executor),
                KBRefinementStep(kb_refinement_executor),
                AnswerGroundingStep(grounding_guard_executor),
                PostLLMStep(post_llm_executor),
                PublicResponseStep(),
            ],
        )

    async def run(self, *, request: Request, tracker) -> InternalResponseBundle:
        """Execute the conversational query recipe."""

        context = await self._runner.run(
            PipelineContext(request=request, tracker=tracker, recipe_name=self.name)
        )
        if context.response_bundle is None:
            raise RuntimeError(
                "Conversational query recipe completed without a response bundle"
            )
        context.response_bundle.public.context_strategy = (
            context_strategy_with_recipe_name(
                context.response_bundle.public.context_strategy,
                self.name,
            )
        )
        return context.response_bundle
