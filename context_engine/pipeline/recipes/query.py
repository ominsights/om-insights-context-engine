"""Canonical single-turn query recipe for the Context Engine pipeline."""

from context_engine.models.mcp_response import InternalResponseBundle
from context_engine.models.request import Request
from context_engine.pipeline.phases.protocols import (
    KBRefinementPhaseProtocol,
    LLMPhaseProtocol,
    PostLLMPhaseProtocol,
    PreLLMPhaseProtocol,
)
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.runner import PipelineRunner
from context_engine.pipeline.steps.answer_grounding import AnswerGroundingStep
from context_engine.pipeline.steps.query import (
    QueryAnswerGroundingStep,
    QueryKBRefinementStep,
    QueryLLMSynthesisStep,
    QueryPostLLMStep,
    QueryPreLLMStep,
    QueryPublicResponseStep,
    QueryStructuredPassthroughStep,
)


class QueryPipelineRecipe:
    """Run the main query path in the same order as the historical orchestrator."""

    def __init__(
        self,
        *,
        pre_llm_phase: PreLLMPhaseProtocol,
        llm_phase: LLMPhaseProtocol,
        post_llm_phase: PostLLMPhaseProtocol,
        kb_refinement_phase: KBRefinementPhaseProtocol | None,
        grounding_step: AnswerGroundingStep,
    ):
        self.pre_llm_phase = pre_llm_phase
        self.llm_phase = llm_phase
        self.post_llm_phase = post_llm_phase
        self.kb_refinement_phase = kb_refinement_phase
        self.grounding_step = grounding_step
        self._runner = PipelineRunner(
            name="query",
            steps=[
                QueryPreLLMStep(pre_llm_phase),
                QueryStructuredPassthroughStep(),
                QueryLLMSynthesisStep(llm_phase),
                QueryKBRefinementStep(kb_refinement_phase),
                QueryAnswerGroundingStep(grounding_step),
                QueryPostLLMStep(post_llm_phase),
                QueryPublicResponseStep(),
            ],
        )

    async def run(self, *, request: Request, tracker) -> InternalResponseBundle:
        """Execute Pre-LLM, LLM, optional KB refinement, grounding, and PostLLM."""
        context = await self._runner.run(PipelineContext(request=request, tracker=tracker))
        if context.response_bundle is None:
            raise RuntimeError("Query pipeline completed without a response bundle")
        return context.response_bundle
