# context_engine/api/routers/health.py
"""Health and version endpoints."""

from fastapi import APIRouter

from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine")

router=APIRouter(tags=["health"])


@router.get("/ping")
def ping():
	"""Shallow health check for ALB/ECS probing. Returns 200 without checking dependencies."""
	return {"status": "ok"}


@router.get("/health")
def health_check():
	"""Deep health check — verifies MongoDB and Redis connectivity."""
	checks={"status": "healthy", "service": "context-engine"}
	
	# Check MongoDB
	try:
		from context_engine.di.container_manager import ContainerManager
		container=ContainerManager.get_container()
		mongo_adapter=container.mongo_adapter()
		mongo_adapter.client.admin.command("ping")
		checks["mongodb"]="connected"
	except Exception as e:
		checks["status"]="unhealthy"
		checks["mongodb"]=f"error: {str(e)[:100]}"
		logger.error("Health check: MongoDB failed", error=str(e))
	
	# Check Redis — use container's pooled client, not a new connection
	try:
		from context_engine.di.container_manager import ContainerManager
		container=ContainerManager.get_container()
		redis_client=container.core.aws_clients().redis_client
		if redis_client:
			redis_client.ping()
			checks["redis"]="connected"
		else:
			checks["redis"]="not_configured"
	except Exception as e:
		checks["status"]="unhealthy"
		checks["redis"]=f"error: {str(e)[:100]}"
		logger.error("Health check: Redis failed", error=str(e))
	
	# Check Tiered Cache status
	try:
		from context_engine.di.container_manager import ContainerManager
		container=ContainerManager.get_container()
		cache_enabled=container.config.caching.semantic_cache.enabled()
		tier2_enabled=container.config.caching.session_cache.enabled()
		tier2_requires_opt_in=container.config.caching.session_cache.require_policy_opt_in()
		checks["cache"]={
			"tier1_exact_enabled": bool(cache_enabled),
			"tier2_session_semantic_enabled": bool(tier2_enabled),
			"tier2_requires_policy_opt_in": bool(tier2_requires_opt_in),
			"tool_semantic_cache_enabled": bool(container.config.caching.tool_cache.semantic_enabled()),
		}
	except Exception:
		checks["cache"]={"tier1_exact_enabled": False, "tier2_session_semantic_enabled": False}

	# Check launch admission-control config
	try:
		from context_engine.security.admission_control import admission_controller
		checks["admission_control"]={
			"enabled": bool(admission_controller.enabled),
			"max_concurrent_requests": int(admission_controller.max_concurrent_requests),
			"retry_after_seconds": int(admission_controller.retry_after_seconds),
		}
	except Exception:
		checks["admission_control"]={"enabled": False}
	
	if checks["status"]=="unhealthy":
		from fastapi.responses import JSONResponse
		return JSONResponse(status_code=503, content=checks)
	
	return checks


@router.get("/version")
def version():
	"""Version information."""
	return {"service": "OmInsights Context Engine", "version": "2.1.0"}
