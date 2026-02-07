# context_engine/handler.py
"""
Request handler - entry point for processing requests.

Bridges API layer to service layer.
"""

from context_engine.di.container_manager import ContainerManager
from context_engine.models.request import Request
from shared_layer.logging import setup_request_context


async def process_request(request: Request, trace_id: str = None) -> dict:
    """
    Handle incoming request.

    Sets up logging context and delegates to service.
    """
    setup_request_context(trace_id=trace_id, business_id=request.business_id, session_id=request.session_id, )

    container = ContainerManager.get_container()
    service = container.context_engine_service()

    return await service.process_request(request, trace_id=trace_id)
