"""Route-facing processor that runs exactly one named pipeline recipe."""

from typing import Optional

from context_engine.exceptions.base import ContextEngineException
from context_engine.models.mcp_response import InternalResponseBundle
from context_engine.models.request import Request
from context_engine.observability.protocols import TelemetryProtocol
from context_engine.pipeline.protocols import PipelineRecipeProtocol
from shared_layer.logging import log_operation


class RecipeRequestProcessor:
    """Track a request and delegate it to one named recipe."""

    def __init__(
        self,
        *,
        recipe: PipelineRecipeProtocol,
        telemetry: TelemetryProtocol,
    ):
        self.recipe = recipe
        self.telemetry = telemetry

    @log_operation(component="ContextEngineService")
    async def process_request(
        self, request: Request, trace_id: Optional[str] = None
    ) -> InternalResponseBundle:
        """Process one request through the configured recipe."""

        with self.telemetry.track_request(request, trace_id=trace_id) as tracker:
            try:
                return await self.recipe.run(request=request, tracker=tracker)
            except ContextEngineException:
                tracker.complete(status="error")
                raise
            except Exception as e:
                tracker.log_error(e, stage=self.recipe.name)
                tracker.complete(status="error")
                raise ContextEngineException(
                    message=f"{self.recipe.name} processing failed: {str(e)}",
                    stage=self.recipe.name,
                    component="ContextEngineService",
                    cause=e,
                )
