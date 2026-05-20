# context_engine/api/routers/query.py
"""Query endpoints for Context Engine."""

from types import SimpleNamespace

from fastapi import APIRouter, Depends, Request as FastAPIRequest

from context_engine.config.cors import build_preflight_headers
from context_engine.di.container_manager import ContainerManager
from context_engine.handler import process_conversational_query_request
from context_engine.models.mcp_response import ContextEngineQueryResponse, MCPResponse
from context_engine.models.request import Request
from context_engine.security.auth import verify_api_key
from context_engine.security.request_guards import require_concrete_user_identity
from shared_layer.exceptions import api_handler
from shared_layer.logging import StructuredLogger
from shared_layer.model.kb_contracts import StyleExtractionRequest

logger=StructuredLogger.get_logger("context-engine")

router=APIRouter(tags=["query"])

@router.post("/v1/context-engine", response_model=ContextEngineQueryResponse, dependencies=[Depends(verify_api_key)])
@api_handler(debug=False)
async def context_engine_handler(mcp_request: Request, request: FastAPIRequest):
	"""
	Main query endpoint for Context Engine.

	Flow: conversational query recipe -> response -> Post-LLM background dispatch
	Requires X-API-Key header in production.
	"""
	trace_id=request.state.trace_id
	require_concrete_user_identity(mcp_request, route_name="conversational_query")
	logger.info(f"[{trace_id}] Incoming request received")
	
	response_bundle=await process_conversational_query_request(mcp_request, trace_id)
	
	return ContextEngineQueryResponse(success=True, data=response_bundle.public)


@router.options("/v1/context-engine")
async def context_engine_options(request: FastAPIRequest):
	"""
	Explicit OPTIONS handler for CORS preflight.

	API Gateway HTTP API with CfnRoute-based integrations may not
	reliably inject CORS headers on preflight responses routed through
	VPC Link → ALB. This handler ensures the browser always gets a
	valid preflight response directly from CE.
	"""
	from fastapi.responses import Response
	return Response(
		status_code=200,
		headers=build_preflight_headers(request.headers.get("origin")),
	)


@router.delete("/v1/context-engine/cache/{business_id}", dependencies=[Depends(verify_api_key)])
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


@router.get("/v1/context-engine/cache/stats", dependencies=[Depends(verify_api_key)])
async def get_cache_stats():
	"""Get tiered cache statistics (Tier 1 exact + Tier 2 semantic)."""
	container=ContainerManager.get_container()
	interceptor=container.cache_interceptor()
	stats=await interceptor.get_cache_stats()
	return MCPResponse(success=True, data=stats)


@router.post("/v1/context-engine/extract-style", dependencies=[Depends(verify_api_key)])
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


@router.get("/v1/context-engine/session/{session_id}/summary", dependencies=[Depends(verify_api_key)])
@api_handler(debug=False)
async def get_session_summary(session_id: str, business_id: str = None, user_id: str = None):
	"""
	Get the AI-generated rolling summary from a session checkpoint.

	Returns the rolling LLM-compressed summary for a session, including
	turn count and last update time. Used by the UI to show a quick
	preview of what a session was about (eye icon in session sidebar).

	This reads from the context-engine MongoDB session checkpoint collection,
	NOT from the business-service chat_sessions collection.
	"""
	import asyncio
	require_concrete_user_identity(
		SimpleNamespace(business_id=business_id, user_id=user_id, request_id=None),
		route_name="session_summary",
	)
	container = ContainerManager.get_container()
	session_checkpoint_store = container.session_checkpoint_store()

	try:
		# Session summaries are uniquely identified by (business_id, session_id).
		# The data_type field may be None for older sessions, so we query without
		# it first and fall back to the typed query for forward compatibility.
		summary_kwargs={
			"business_id": business_id,
			"data_type": None,
			"session_id": session_id,
			"user_id": user_id,
		}
		doc = await asyncio.to_thread(session_checkpoint_store.get_checkpoint, **summary_kwargs)
		if not doc:
			summary_kwargs["data_type"]="general"
			doc = await asyncio.to_thread(session_checkpoint_store.get_checkpoint, **summary_kwargs)

		if not doc:
			return MCPResponse(success=True, data={
				"session_id": session_id,
				"summary": None,
				"turn_count": 0,
				"has_summary": False,
			})

		return MCPResponse(success=True, data={
			"session_id": session_id,
			"summary": doc.get("session_summary") or doc.get("user_intent_summary", ""),
			"turn_count": doc.get("turn_count", 0),
			"last_updated": str(doc.get("last_updated", "")),
			"has_summary": True,
		})
	except Exception as e:
		logger.warning(f"Session summary fetch failed for {session_id}: {e}")
		return MCPResponse(success=True, data={
			"session_id": session_id,
			"summary": None,
			"turn_count": 0,
			"has_summary": False,
		})
