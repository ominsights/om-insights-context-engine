"""Runtime startup and shutdown tasks for Context Engine."""

import os
import time
from typing import Any

from context_engine.di.container_manager import ContainerManager
from context_engine.security.admission_control import admission_controller
from context_engine.security.startup_guards import enforce_startup_security
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


async def startup_runtime() -> None:
    """Initialize DI and warm runtime collaborators before serving traffic."""
    startup_start = time.perf_counter()

    _enforce_security_guards()

    logger.info("Initializing DI container")
    ContainerManager.initialize()
    container = ContainerManager.get_container()

    _configure_admission_control(container)
    _warm_infrastructure_connections(container)
    await _connect_mcp_transport(container)
    _warm_cache_components(container)

    total_ms = (time.perf_counter() - startup_start) * 1000
    logger.info("Context Engine startup complete", startup_duration_ms=round(total_ms, 2))


async def shutdown_runtime() -> None:
    """Clean up persistent runtime connections."""
    try:
        if ContainerManager.is_initialized():
            container = ContainerManager.get_container()
            transport = container.mcp.transport()
            await transport.disconnect()
            logger.info("MCP transport disconnected on shutdown")
    except Exception as exc:
        logger.warning(f"MCP transport shutdown error (non-fatal): {exc}")


def _enforce_security_guards() -> None:
    environment = os.getenv("ENVIRONMENT", "local").lower()
    ce_api_key = os.getenv("CE_API_KEY", "")
    try:
        enforce_startup_security(environment=environment, ce_api_key=ce_api_key)
    except RuntimeError:
        logger.critical(
            "CE_API_KEY is empty in a non-dev environment; CE would run unauthenticated",
            environment=environment,
        )
        raise


def _warm_infrastructure_connections(container: Any) -> None:
    try:
        logger.info("Warming up infrastructure connections")
        warm_start = time.perf_counter()
        container.mongo_adapter()
        container.session_memory_store()
        container.session_checkpoint_store()
        container.async_redis_client()
        container.llm()
        warm_ms = (time.perf_counter() - warm_start) * 1000
        logger.info("Infrastructure warm-up complete", duration_ms=round(warm_ms, 2))
    except Exception as exc:
        logger.warning(f"Infrastructure warm-up failed (non-fatal, will retry on first request): {exc}")


def _configure_admission_control(container: Any) -> None:
    try:
        config = container.config.admission_control()
        admission_controller.configure(
            enabled=bool(config.get("enabled", False)),
            max_concurrent_requests=int(config.get("max_concurrent_requests", 50)),
            retry_after_seconds=int(config.get("retry_after_seconds", 2)),
            protected_path_prefixes=config.get("protected_path_prefixes") or ["/v1/context-engine"],
        )
    except Exception as exc:
        logger.critical(f"Admission control configuration failed: {exc}")
        raise


async def _connect_mcp_transport(container: Any) -> None:
    try:
        transport = container.mcp.transport()
        await transport.connect()
        logger.info("MCP transport persistent connection established")
    except Exception as exc:
        logger.warning(f"MCP transport startup connection failed (will retry on first request): {exc}")


def _warm_cache_components(container: Any) -> None:
    try:
        cache_enabled = container.config.caching.semantic_cache.enabled()
        tier2_enabled = container.config.caching.session_cache.enabled()
        tier2_requires_opt_in = container.config.caching.session_cache.require_policy_opt_in()

        if cache_enabled:
            logger.info("Tiered cache enabled (Tier 1: exact match)")
            if tier2_enabled:
                container.session_semantic_cache()
                logger.info(
                    "Tier 2 (session semantic) cache ready",
                    requires_policy_opt_in=bool(tier2_requires_opt_in),
                )
            else:
                logger.info("Tier 2 (session semantic) disabled by feature flag; Tier 1 only")
        else:
            logger.info("Tiered cache disabled; skipping all cache setup")

        _preload_tool_cache_embeddings(container)
    except Exception as exc:
        logger.warning(f"Tiered cache startup failed (non-fatal): {exc}")


def _preload_tool_cache_embeddings(container: Any) -> None:
    try:
        tool_semantic_enabled = container.config.caching.tool_cache.semantic_enabled()
        session_semantic_enabled = container.config.caching.session_cache.enabled()
        if not tool_semantic_enabled and not session_semantic_enabled:
            logger.info("Local embedding preload skipped; semantic cache features disabled")
            return

        evaluator = container.similarity_evaluator()
        if evaluator:
            embedding_service = container.embedding_service()
            embedding_service.preload()
            logger.info("Embedding model preloaded for Layer 1 semantic tool cache")
    except Exception as exc:
        logger.warning(f"Embedding preload failed (non-fatal, will lazy-load on first query): {exc}")
