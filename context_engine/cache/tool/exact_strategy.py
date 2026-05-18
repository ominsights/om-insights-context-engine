"""Exact-argument matching strategy for MCP tool cache."""

import json
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, Optional

from redis.asyncio import Redis as AsyncRedis

from context_engine.cache.tool.key_builder import compute_exact_cache_key, sanitize_args_for_cache_entry
from context_engine.cache.tool.models import ToolCacheEntry
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("mcp-tool-cache")


class ExactToolCacheStrategy:
	"""Stores and loads deterministic tool-cache entries by hashed arguments."""

	def __init__(
		self,
		redis_client: AsyncRedis,
		cache_prefix: str,
		*,
		check_redis_health: Callable[[], Awaitable[bool]],
		record_hit: Callable[[], Awaitable[None]],
		record_miss: Callable[[], Awaitable[None]],
	) -> None:
		self.redis_client=redis_client
		self.cache_prefix=cache_prefix
		self._check_redis_health=check_redis_health
		self._record_hit=record_hit
		self._record_miss=record_miss

	async def get(
		self,
		tool_name: str,
		tool_args: Dict[str, Any],
		business_id: Optional[str],
		user_id: Optional[str],
	) -> Optional[Any]:
		"""Return an exact-match tool result, or None on miss."""
		if not business_id:
			logger.warning(
				f"Tool cache without business_id for {tool_name}",
				extra={"tool_name": tool_name, "security_warning": True},
			)
		cache_key=compute_exact_cache_key(self.cache_prefix, tool_name, tool_args, business_id, user_id)
		redis_ok=await self._check_redis_health()
		if not redis_ok:
			await self._record_miss()
			return None

		data=await self.redis_client.get(cache_key)
		if data:
			entry=ToolCacheEntry(**json.loads(data))
			await self._record_hit()
			logger.info(f"Tool cache hit (exact) for {tool_name}", extra={"business_id": business_id})
			return entry.result

		await self._record_miss()
		return None

	async def set(
		self,
		tool_name: str,
		tool_args: Dict[str, Any],
		result: Any,
		ttl: int,
		business_id: Optional[str],
		user_id: Optional[str],
	) -> bool:
		"""Persist an exact-match tool result."""
		if not business_id:
			logger.warning(
				f"Tool cache without business_id for {tool_name}",
				extra={"tool_name": tool_name, "security_warning": True},
			)
		cache_key=compute_exact_cache_key(self.cache_prefix, tool_name, tool_args, business_id, user_id)
		redis_ok=await self._check_redis_health()
		if not redis_ok:
			return False

		entry=ToolCacheEntry(
			tool_name=tool_name,
			tool_args=sanitize_args_for_cache_entry(tool_args),
			result=result,
			timestamp=datetime.now(timezone.utc),
			ttl=ttl,
			hit_count=0,
		)
		await self.redis_client.setex(cache_key, ttl, json.dumps(entry.model_dump(), default=str))
		return True
