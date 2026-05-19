# context_engine/handler.py
"""
Request handler - entry point for processing requests.

Bridges API layer to service layer.
"""

from context_engine.di.container_manager import ContainerManager
from context_engine.models.mcp_response import InternalResponseBundle
from context_engine.models.request import Request
from shared_layer.logging import setup_request_context


async def process_request(request: Request, trace_id: str = None) -> InternalResponseBundle:
	"""Compatibility alias for the conversational query route."""
	return await process_conversational_query_request(request, trace_id)


async def process_conversational_query_request(request: Request, trace_id: str = None) -> InternalResponseBundle:
	"""
	Handle an incoming conversational query request.

	Sets up logging context and delegates to service.
	"""
	setup_request_context(
		trace_id=trace_id,
		business_id=request.business_id,
		session_id=request.session_id,
		user_id=request.user_id,
		request_id=request.request_id,
	)
	
	container=ContainerManager.get_container()
	# Use cache_interceptor to wrap service with semantic caching
	# This checks cache before running the full pipeline (saves ~15-20s on cache hits)
	service=container.cache_interceptor()
	
	return await service.process_request(request, trace_id=trace_id)


async def process_structured_extraction_request(request: Request, trace_id: str = None) -> InternalResponseBundle:
	"""
	Handle an incoming structured extraction request through its named recipe.

	Structured extraction bypasses conversational response caching and synthesis.
	"""
	setup_request_context(
		trace_id=trace_id,
		business_id=request.business_id,
		session_id=request.session_id,
		user_id=request.user_id,
		request_id=request.request_id,
	)
	container=ContainerManager.get_container()
	service=container.structured_extraction_processor()

	return await service.process_request(request, trace_id=trace_id)
