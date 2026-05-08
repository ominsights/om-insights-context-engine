# context_engine/api/routers/query.py
"""Query endpoints for Context Engine."""

import os

from fastapi import APIRouter, Depends, Header, HTTPException, Request as FastAPIRequest

from context_engine.config.cors import build_preflight_headers
from context_engine.di.container_manager import ContainerManager
from context_engine.handler import process_request
from context_engine.models.mcp_response import ContextEngineQueryResponse, MCPResponse
from context_engine.models.request import Request
from context_engine.models.style_extraction import StyleExtractionRequest
from shared_layer.exceptions import api_handler
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine")

router=APIRouter(tags=["query"])

# ── Lightweight API key auth for public-facing endpoints ──────────────
# CE_API_KEY env var must be set in production (injected via ECS task def).
# In local dev, if unset, auth is skipped for convenience.
_CE_API_KEY = os.environ.get("CE_API_KEY", "")


async def _verify_api_key(x_api_key: str = Header(default="", alias="X-API-Key")):
	"""
	Verify the caller provided a valid API key.

	In production (CE_API_KEY is set): rejects requests without a matching key.
	In local dev (CE_API_KEY is empty): allows all requests (no auth overhead).
	"""
	if _CE_API_KEY and x_api_key != _CE_API_KEY:
		raise HTTPException(status_code=401, detail="Unauthorized — missing or invalid X-API-Key header")


@router.post("/v1/context-engine", response_model=ContextEngineQueryResponse, dependencies=[Depends(_verify_api_key)])
@api_handler(debug=False)
async def context_engine_handler(mcp_request: Request, request: FastAPIRequest):
	"""
	Main query endpoint for Context Engine.

	Flow: PRE-LLM → LLM → POST-LLM (background)
	Requires X-API-Key header in production.
	"""
	trace_id=request.state.trace_id
	logger.info(f"[{trace_id}] Incoming request received")
	
	response_bundle=await process_request(mcp_request, trace_id)
	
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


@router.delete("/v1/context-engine/cache/{business_id}", dependencies=[Depends(_verify_api_key)])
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


@router.get("/v1/context-engine/cache/stats", dependencies=[Depends(_verify_api_key)])
async def get_cache_stats():
	"""Get tiered cache statistics (Tier 1 exact + Tier 2 semantic)."""
	container=ContainerManager.get_container()
	interceptor=container.cache_interceptor()
	stats=await interceptor.get_cache_stats()
	return MCPResponse(success=True, data=stats)


@router.post("/v1/context-engine/extract-style", dependencies=[Depends(_verify_api_key)])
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


@router.get("/v1/context-engine/session/{session_id}/summary", dependencies=[Depends(_verify_api_key)])
@api_handler(debug=False)
async def get_session_summary(session_id: str, business_id: str = None, user_id: str = None):
	"""
	Get the AI-generated session summary from longterm_summaries.

	Returns the rolling LLM-compressed summary for a session, including
	turn count and last update time. Used by the UI to show a quick
	preview of what a session was about (eye icon in session sidebar).

	This reads from the context-engine MongoDB (longterm_summaries),
	NOT from the business-service chat_sessions collection.
	"""
	import asyncio
	container = ContainerManager.get_container()
	summary_store = container.summary_store()

	try:
		# Session summaries are uniquely identified by (business_id, session_id).
		# The data_type field may be None for older sessions, so we query without
		# it first and fall back to the typed query for forward compatibility.
		summary_kwargs={
			"business_id": business_id or "unknown",
			"data_type": None,
			"session_id": session_id,
		}
		if user_id:
			summary_kwargs["user_id"]=user_id
		doc = await asyncio.to_thread(summary_store.get_summaries, **summary_kwargs)
		if not doc:
			summary_kwargs["data_type"]="general"
			doc = await asyncio.to_thread(summary_store.get_summaries, **summary_kwargs)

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
