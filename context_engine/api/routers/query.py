# context_engine/api/routers/query.py
"""Query endpoints for Context Engine."""

from fastapi import APIRouter, Request as FastAPIRequest

from context_engine.di.container_manager import ContainerManager
from context_engine.handler import process_request
from context_engine.models.mcp_response import MCPResponse
from context_engine.models.request import Request
from context_engine.models.style_extraction import StyleExtractionRequest
from shared_layer.exceptions import api_handler
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine")

router=APIRouter(tags=["query"])


@router.post("/v1/context-engine", response_model=MCPResponse)
@api_handler(debug=False)
async def context_engine_handler(mcp_request: Request, request: FastAPIRequest):
	"""
	Main query endpoint for Context Engine.

	Flow: PRE-LLM → LLM → POST-LLM (background)
	"""
	trace_id=request.state.trace_id
	logger.info(f"[{trace_id}] Incoming request received")
	
	response=await process_request(mcp_request, trace_id)
	
	return MCPResponse(success=True, data=response)


@router.delete("/v1/context-engine/cache/{business_id}")
async def invalidate_business_cache(business_id: str):
	"""
	Invalidate all cached responses for a business (both tiers).
	
	Call after document upload/deletion to ensure fresh answers.
	Also useful for manual cache clearing during development.
	"""
	container=ContainerManager.get_container()
	interceptor=container.cache_interceptor()
	success=await interceptor.invalidate_business(business_id)
	return MCPResponse(success=success, data={"business_id": business_id, "cache_cleared": success})


@router.get("/v1/context-engine/cache/stats")
async def get_cache_stats():
	"""Get tiered cache statistics (Tier 1 exact + Tier 2 semantic)."""
	container=ContainerManager.get_container()
	interceptor=container.cache_interceptor()
	stats=await interceptor.get_cache_stats()
	return MCPResponse(success=True, data=stats)


@router.post("/v1/context-engine/extract-style")
async def extract_style(body: StyleExtractionRequest):
	"""
	Extract reusable style rules from a document via StyleExtractor.

	Internal service-to-service endpoint called by Business Service.
	Returns extracted KB entry suggestions (style_guide, terminology, etc.).
	Graceful degradation: returns empty entries list on any extraction failure.
	"""
	try:
		container = ContainerManager.get_container()
		extractor = container.style_extractor()
		result = await extractor.extract(body.document_text, body.document_title)
		return MCPResponse(success=True, data={"entries": result})
	except Exception as e:
		logger.warning(f"Style extraction endpoint error: {e}")
		return MCPResponse(success=True, data={"entries": []})
