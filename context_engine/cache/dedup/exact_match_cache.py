# context_engine/cache/exact_match_cache.py
"""
Layer 2: Dedup Guard — sub-millisecond exact-match cache.

Purpose: Catch page refreshes, double-submits, and browser back/forward.
NOT an intelligence layer. Hit rate: ~5% of organic traffic. That's fine —
it costs <1ms per check and saves 15-20s + $0.03 on the rare hit.

Key: SHA256(normalized_query) scoped by business_id + session_id.
TTL: 180 seconds (3 minutes). Just long enough for dedup, short enough
     to never serve stale answers for evolving conversations.

Previous design used 30-minute TTL and business-wide scope. That was
over-engineered for a use case that doesn't exist (same user, same query,
same tools, same documents, within 30 minutes).
"""

import hashlib
import json
import re
from typing import Optional, Dict, Any

from redis.asyncio import Redis as AsyncRedis

from context_engine.cache.core.cache_scope import CacheScope
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("dedup-cache")

# Short TTL — dedup guard, not intelligence layer
_DEFAULT_TTL = 180  # 3 minutes


class ExactMatchCache:
	"""
	Deterministic hash-based dedup cache.

	Key structure: cache:dedup:{scope_key}:{query_hash}
	Value: JSON-serialized response dict
	"""

	PREFIX = "cache:dedup"

	def __init__(self, redis_client: AsyncRedis, default_ttl: int = _DEFAULT_TTL):
		"""
		Initialize dedup cache.

		Args:
			redis_client: Async Redis client
			default_ttl: Default TTL in seconds (default: 180 = 3 minutes)
		"""
		self.redis = redis_client
		self.default_ttl = default_ttl

	@staticmethod
	def _normalize(query: str) -> str:
		"""
		Normalize query for deterministic matching.

		Handles: case, whitespace, trailing punctuation.
		"What are GST deadlines?" == "what are gst deadlines" == "  What are GST deadlines?? "
		"""
		q = query.lower().strip()
		q = re.sub(r"\s+", " ", q)
		q = q.rstrip("?.!,;:")
		return q

	def _build_key(self, query: str, scope: CacheScope) -> str:
		"""Build deterministic Redis key from normalized query + scope."""
		normalized = self._normalize(query)
		query_hash = hashlib.sha256(normalized.encode()).hexdigest()[:16]
		return f"{self.PREFIX}:{scope.scope_key}:{query_hash}"

	async def get(self, query: str, scope: CacheScope) -> Optional[Dict[str, Any]]:
		"""
		Look up exact match.

		Args:
			query: User query text
			scope: Cache scope (business + session)

		Returns:
			Cached response dict if found, None otherwise
		"""
		try:
			key = self._build_key(query, scope)
			data = await self.redis.get(key)
			if data:
				return json.loads(data)
			return None
		except Exception as e:
			logger.warning(f"Dedup cache read failed: {e}")
			return None

	async def set(self, query: str, scope: CacheScope, response_data: Dict[str, Any],
				  ttl: Optional[int] = None) -> bool:
		"""
		Store dedup entry.

		Args:
			query: User query text
			scope: Cache scope
			response_data: Response dict to cache
			ttl: Optional TTL override

		Returns:
			True if stored successfully
		"""
		try:
			key = self._build_key(query, scope)
			await self.redis.setex(
				key, ttl or self.default_ttl,
				json.dumps(response_data, default=str),
			)
			return True
		except Exception as e:
			logger.warning(f"Dedup cache write failed: {e}")
			return False

	async def invalidate_business(self, business_id: str) -> int:
		"""
		Delete all dedup entries for a business.

		Args:
			business_id: Business identifier

		Returns:
			Number of keys deleted
		"""
		try:
			pattern = f"{self.PREFIX}:{business_id}:*"
			keys = []
			async for key in self.redis.scan_iter(match=pattern, count=500):
				keys.append(key)
			if keys:
				for key in keys:
					await self.redis.delete(key)
				logger.info(f"Invalidated {len(keys)} dedup entries for business {business_id}")
			return len(keys)
		except Exception as e:
			logger.warning(f"Dedup cache invalidation failed: {e}")
			return 0

	async def clear(self) -> bool:
		"""Clear all dedup cache entries."""
		try:
			keys = []
			async for key in self.redis.scan_iter(match=f"{self.PREFIX}:*", count=500):
				keys.append(key)
			if keys:
				for key in keys:
					await self.redis.delete(key)
			return True
		except Exception as e:
			logger.warning(f"Dedup cache clear failed: {e}")
			return False
