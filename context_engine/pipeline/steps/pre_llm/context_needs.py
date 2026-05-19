"""Pre-LLM context-needs detection step."""

from context_engine.fusion.protocols import ContextNeedsDetectorProtocol
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.protocols import PipelineStepProtocol, StepContract
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


class ContextNeedsStep(PipelineStepProtocol):
    """Detect optional context needs before expensive loaders run."""

    name = "context_needs"
    contract = StepContract(
        name=name,
        requires=frozenset({"request", "tracker"}),
        provides=frozenset({"context_needs"}),
        stage_name="context_needs_detection",
    )

    def __init__(self, context_needs_detector: ContextNeedsDetectorProtocol | None):
        self.context_needs_detector = context_needs_detector

    def should_run(self, context: PipelineContext) -> bool:
        return True

    async def execute(self, context: PipelineContext) -> PipelineContext:
        if not self.context_needs_detector:
            context.context_needs = None
            return context

        tracker = context.tracker
        tracker.start_stage("context_needs_detection")
        try:
            context.context_needs = self.context_needs_detector.detect(context.request)
            tracker.end_stage(
                "context_needs_detection", metadata=context.context_needs.model_dump()
            )
        except Exception as e:
            logger.warning(
                f"Context needs detection failed, using minimal context: {e}"
            )
            tracker.end_stage("context_needs_detection", metadata={"error": str(e)})
            context.context_needs = None
        return context
