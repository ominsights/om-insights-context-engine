# context_engine/app.py
"""
FastAPI application for Context Engine.
"""

import uuid

from fastapi import FastAPI, Request as FastAPIRequest
from fastapi.middleware.cors import CORSMiddleware

from context_engine.api.routers import query_router, health_router
from context_engine.config.cors import (
	ALLOW_CREDENTIALS,
	ALLOWED_HEADERS,
	ALLOWED_METHODS,
	ALLOWED_ORIGINS,
	EXPOSE_HEADERS,
	MAX_AGE_SECONDS,
)
from context_engine.di.container_manager import ContainerManager
from context_engine.exceptions import register_context_engine_errors
from shared_layer.exceptions import register_exception_handlers
from shared_layer.logging import StructuredLogger, LoggingMiddleware, DevLoggingMiddleware

logger=StructuredLogger.get_logger("context-engine")

app=FastAPI(title="OmInsights Context Engine", version="2.1.0", )

_LOCAL_ENVIRONMENTS={"", "local", "dev", "development", "test", "testing"}


def _is_local_environment(environment: str) -> bool:
	"""Return whether startup may use local-dev security defaults."""
	return str(environment or "local").strip().lower() in _LOCAL_ENVIRONMENTS


def _enforce_startup_security(*, environment: str, ce_api_key: str) -> None:
	"""Fail startup before serving an unauthenticated CE in deployed environments."""
	if _is_local_environment(environment):
		return
	if not str(ce_api_key or "").strip():
		raise RuntimeError("CE_API_KEY is required when ENVIRONMENT is not local/development/test")


@app.on_event("startup")
async def startup_event():
	"""Initialize DI container, exception handling, and persistent connections."""
	import time
	startup_start = time.perf_counter()

	logger.info("Initializing DI container")
	ContainerManager.initialize()

	logger.info("Registering error codes")
	register_context_engine_errors()

	logger.info("Registering exception handlers")
	register_exception_handlers(app, debug_mode=False, logger=None)

	# ── Fail-loud if CE_API_KEY is missing in non-dev environments ────────
	import os as _startup_os
	_env = _startup_os.getenv("ENVIRONMENT", "local").lower()
	_ce_key = _startup_os.getenv("CE_API_KEY", "")
	try:
		_enforce_startup_security(environment=_env, ce_api_key=_ce_key)
	except RuntimeError:
		logger.critical("CE_API_KEY is empty in a non-dev environment — CE is running unauthenticated",
						environment=_env)
		raise

	container = ContainerManager.get_container()

	# ── Eagerly warm up singletons so first user request is fast ──────────
	# Without this, the first request pays ~800ms for MongoDB + Redis connections.
	try:
		logger.info("Warming up infrastructure connections")
		warm_start = time.perf_counter()
		# Touch each singleton to force lazy initialization
		_ = container.mongo_adapter()
		_ = container.session_memory_store()
		_ = container.summary_store()
		_ = container.async_redis_client()
		_ = container.llm()
		warm_ms = (time.perf_counter() - warm_start) * 1000
		logger.info("Infrastructure warm-up complete", duration_ms=round(warm_ms, 2))
	except Exception as e:
		logger.warning(f"Infrastructure warm-up failed (non-fatal, will retry on first request): {e}")

	# ── Open persistent MCP transport connection ───────────────────────────
	try:
		transport = container.mcp.transport()
		await transport.connect()
		logger.info("MCP transport persistent connection established")
	except Exception as e:
		logger.warning(f"MCP transport startup connection failed (will retry on first request): {e}")

	# ── Initialize tiered cache ────────────────────────────────────────────
	try:
		cache_enabled = container.config.caching.semantic_cache.enabled()
		tier2_enabled = container.config.caching.semantic_cache.tier2_enabled()

		if cache_enabled:
			logger.info("Tiered cache enabled (Tier 1: exact match)")

			if tier2_enabled:
				# Just check if it initializes
				sem_cache = container.session_semantic_cache()
				logger.info("Tier 2 (session semantic) cache ready")
			else:
				logger.info("Tier 2 (session semantic) disabled by feature flag — Tier 1 only")
		else:
			logger.info("Tiered cache disabled — skipping all cache setup")

		# Preload embedding model for Layer 1 semantic tool cache.
		# The SimilarityEvaluator uses LocalEmbeddingService which lazy-loads
		# the model (~2-3s). Preloading here avoids cold-start on first query.
		try:
			evaluator = container.similarity_evaluator()
			if evaluator:
				embedding_svc = container.embedding_service()
				embedding_svc.preload()
				logger.info("Embedding model preloaded for Layer 1 semantic tool cache")
		except Exception as e:
			logger.warning(f"Embedding preload failed (non-fatal, will lazy-load on first query): {e}")

	except Exception as e:
		logger.warning(f"Tiered cache startup failed (non-fatal): {e}")

	total_ms = (time.perf_counter() - startup_start) * 1000
	logger.info("Context Engine startup complete", startup_duration_ms=round(total_ms, 2))


@app.on_event("shutdown")
async def shutdown_event():
	"""Clean up persistent connections."""
	try:
		if ContainerManager.is_initialized():
			container=ContainerManager.get_container()
			transport=container.mcp.transport()
			await transport.disconnect()
			logger.info("MCP transport disconnected on shutdown")
	except Exception as e:
		logger.warning(f"MCP transport shutdown error (non-fatal): {e}")


# CORS
app.add_middleware(
	CORSMiddleware,
	allow_origins=ALLOWED_ORIGINS,
	allow_credentials=ALLOW_CREDENTIALS,
	allow_methods=ALLOWED_METHODS,
	allow_headers=ALLOWED_HEADERS,
	expose_headers=EXPOSE_HEADERS,
	max_age=MAX_AGE_SECONDS,
)


@app.middleware("http")
async def add_trace_id(request: FastAPIRequest, call_next):
	"""Add trace ID to every request."""
	request.state.trace_id=str(uuid.uuid4())
	response=await call_next(request)
	response.headers["X-Trace-Id"]=request.state.trace_id
	return response


# Logging middleware
app.add_middleware(LoggingMiddleware, service="context-engine")

# Dev request/response logging (local only — logs full bodies)
import os as _os

if _os.getenv("ENVIRONMENT", "local").lower() not in {"prod", "production"}:
	app.add_middleware(DevLoggingMiddleware, service_name="context-engine")

# Include routers
app.include_router(query_router)
app.include_router(health_router)

if __name__=="__main__":
	import uvicorn
	
	uvicorn.run("context_engine.app:app", host="0.0.0.0", port=8000, reload=True, )
