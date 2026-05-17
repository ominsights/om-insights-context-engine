"""Session-memory and async-client provider factories."""

from typing import Any

from context_engine.memory.session_memory.inmemory_session_memory_store import InMemorySessionMemoryStore
from context_engine.memory.session_memory.redis_session_memory_store import RedisSessionMemoryStore
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-engine")


def provide_async_redis_client(core):
    """Provide async Redis client from core container."""
    aws_clients_instance = core.aws_clients()
    return aws_clients_instance.async_redis_client


def provide_session_memory_store(core, config: Any):
    """Provide session memory store based on configuration."""
    session_mem_cfg = config.get("session_memory", {})

    if session_mem_cfg.get("use_inmemory_store", False):
        logger.info("Using InMemorySessionMemoryStore")
        return InMemorySessionMemoryStore(
            ttl_seconds=session_mem_cfg.get("ttl_seconds", 3600),
            max_messages=session_mem_cfg.get("max_messages", 40),
        )

    redis_client = core.aws_clients().redis_client
    logger.info("Using RedisSessionMemoryStore with shared Redis client")
    return RedisSessionMemoryStore(
        redis_client,
        ttl_seconds=session_mem_cfg.get("ttl_seconds", 86400),
        max_messages=session_mem_cfg.get("max_messages", 50),
    )
