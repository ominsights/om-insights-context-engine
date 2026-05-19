"""Conversational Ask/Chat query recipe for Context Engine."""

from context_engine.models.mcp_response import InternalResponseBundle
from context_engine.models.request import Request
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.phases.protocols import (
    KBRefinementPhaseProtocol,
    LLMPhaseProtocol,
    PostLLMPhaseProtocol,
)
from context_engine.pipeline.runner import PipelineRunner
from context_engine.pipeline.steps.answer_grounding import AnswerGroundingStep
from context_engine.pipeline.steps.grounded_answer import GroundedAnswerStep
from context_engine.pipeline.steps.kb_refinement import KBRefinementStep
from context_engine.pipeline.steps.llm_synthesis import LLMSynthesisStep
from context_engine.pipeline.steps.post_llm import PostLLMStep
from context_engine.pipeline.steps.pre_llm_profile import PreLLMProfileStep
from context_engine.pipeline.steps.public_response import PublicResponseStep
from context_engine.pipeline.steps.semantic_cache_continuation import SemanticCacheContinuationStep


class ConversationalQueryRecipe:
    """Run the full conversational query path for `/v1/context-engine`."""

    name = "conversational_query"

    def __init__(
        self,
        *,
        pre_llm_runner: PipelineRunner,
        llm_phase: LLMPhaseProtocol,
        post_llm_phase: PostLLMPhaseProtocol,
        kb_refinement_phase: KBRefinementPhaseProtocol | None,
        grounding_step: AnswerGroundingStep,
        session_memory_store,
        summarization_language_model,
    ):
        self.pre_llm_runner = pre_llm_runner
        self.llm_phase = llm_phase
        self.post_llm_phase = post_llm_phase
        self.kb_refinement_phase = kb_refinement_phase
        self.grounding_step = grounding_step
        self._runner = PipelineRunner(
            name=self.name,
            steps=[
                SemanticCacheContinuationStep(
                    llm_phase=llm_phase,
                    post_llm_phase=post_llm_phase,
                    session_memory_store=session_memory_store,
                    summarization_language_model=summarization_language_model,
                    grounding_step=grounding_step,
                ),
                PreLLMProfileStep(pre_llm_runner, name="conversational_query_pre_llm"),
                LLMSynthesisStep(llm_phase),
                KBRefinementStep(kb_refinement_phase),
                GroundedAnswerStep(grounding_step),
                PostLLMStep(post_llm_phase),
                PublicResponseStep(),
            ],
        )

    async def run(self, *, request: Request, tracker) -> InternalResponseBundle:
        """Execute the conversational query recipe."""

        context = await self._runner.run(PipelineContext(request=request, tracker=tracker))
        if context.response_bundle is None:
            raise RuntimeError("Conversational query recipe completed without a response bundle")
        return context.response_bundle
