"""Session-memory and async-client provider factories."""

from typing import Any

from context_engine.memory.record_context import (
    InMemoryRecordContextMemoryStore,
    RedisRecordContextMemoryStore,
)
from context_engine.memory.session_memory.inmemory_session_memory_store import InMemorySessionMemoryStore
from context_engine.memory.session_memory.redis_session_memory_store import RedisSessionMemoryStore
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


def provide_async_redis_client(core):
    """Provide async Redis client from core container."""
    return core.async_redis_client()


def provide_session_memory_store(core, config: Any):
    """Provide session memory store based on configuration."""
    session_mem_cfg = config.get("session_memory", {})

    if session_mem_cfg.get("use_inmemory_store", False):
        logger.info("Using InMemorySessionMemoryStore")
        return InMemorySessionMemoryStore(
            ttl_seconds=session_mem_cfg.get("ttl_seconds", 3600),
            max_messages=session_mem_cfg.get("max_messages", 40),
        )

    redis_client = core.redis_client()
    logger.info("Using RedisSessionMemoryStore with shared Redis client")
    return RedisSessionMemoryStore(
        redis_client,
        ttl_seconds=session_mem_cfg.get("ttl_seconds", 86400),
        max_messages=session_mem_cfg.get("max_messages", 50),
    )


def provide_record_context_memory_store(core, config: Any):
    """Provide selected-record memory without using the session prompt loaders."""

    record_cfg = config.get("record_context_memory", {})
    if not record_cfg.get("enabled", True):
        logger.info("Selected-record memory disabled")
        return None
    session_cfg = config.get("session_memory", {})
    ttl_seconds = record_cfg.get("ttl_seconds") or session_cfg.get("ttl_seconds", 86400)
    if record_cfg.get("use_inmemory_store", session_cfg.get("use_inmemory_store", False)):
        logger.info("Using InMemoryRecordContextMemoryStore")
        return InMemoryRecordContextMemoryStore(ttl_seconds=ttl_seconds)

    redis_client = core.redis_client()
    logger.info("Using RedisRecordContextMemoryStore with shared Redis client")
    return RedisRecordContextMemoryStore(
        redis_client,
        ttl_seconds=ttl_seconds,
    )
