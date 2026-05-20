"""
MCP Tool Result Cache — Layer 1.

Two matching strategies:
  1. Search tools (document_search): semantic similarity via SimilarityEvaluator when enabled.
  2. All other paths, including search tools when semantic mode is disabled: exact args hash.

Storage architecture for semantic tools (fixes P0/P1 issues):
  - METADATA hash: small entries (query hash/length, query_embedding, created_at, payload_key)
    Key: tool_cache:sem_meta:{business_id}:{tool_name}:scope_{doc_id}
  - PAYLOAD keys: full tool results stored separately
    Key: tool_cache:sem_data:{entry_id}
  This separation means HGETALL on metadata fetches only embeddings (~1.5KB each),
  NOT multi-megabyte tool result payloads. Payload is fetched only on confirmed hit.

Atomicity: Eviction uses a Lua script to guarantee bounded growth under concurrency.
Type safety: Payloads are JSON-serialized on write and JSON-deserialized on read,
  preserving the original Python data structures (list/dict) through the round-trip.
"""

import asyncio
import json
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List

from redis.asyncio import Redis as AsyncRedis

from context_engine.cache.tool.exact_strategy import ExactToolCacheStrategy
from context_engine.cache.tool.key_builder import (
	build_meta_key,
	build_payload_key,
	compute_exact_cache_key,
	normalized_scope_values,
	query_hash,
	sanitize_args_for_cache_entry,
	semantic_scope_suffix,
	tenant_cache_scope,
)
from context_engine.cache.tool.semantic_strategy import SemanticToolCacheStrategy
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("mcp-tool-cache")


class MCPToolCache:
	"""
	Layer 1 tool result cache with semantic matching for search tools.

	Search tools: semantic similarity on query embeddings within document scope.
	Non-search tools: exact args hash (deterministic, zero false positives).
	"""

	def __init__(self, redis_client: AsyncRedis, default_ttl: int = 300,
				 tool_ttl_config: Optional[Dict[str, int]] = None,
				 similarity_evaluator: Optional[Any] = None,
				 similarity_threshold: float = 0.85,
				 max_entries_per_scope: int = 10,
				 semantic_enabled: bool = False,
				 semantic_tools: Optional[List[str]] = None):
		self.redis_client = redis_client
		self.default_ttl = default_ttl
		self.tool_ttl_config = tool_ttl_config or {}
		self._evaluator = similarity_evaluator
		self._similarity_threshold = similarity_threshold
		self._max_entries_per_scope = max_entries_per_scope
		self._semantic_enabled = semantic_enabled
		self._semantic_tools = frozenset(semantic_tools or ("document_search",))

		self.cache_prefix = "tool_cache"
		self.stats_key = f"{self.cache_prefix}:stats"

		self._redis_available = True
		self._last_health_check = datetime.now(timezone.utc)
		self._health_check_interval = 60

		self._exact_strategy=ExactToolCacheStrategy(
			self.redis_client,
			self.cache_prefix,
			check_redis_health=self._check_redis_health,
			record_hit=self._record_hit,
			record_miss=self._record_miss,
		)
		self._semantic_strategy=SemanticToolCacheStrategy(
			self.redis_client,
			self.cache_prefix,
			self._evaluator,
			similarity_threshold=self._similarity_threshold,
			max_entries_per_scope=self._max_entries_per_scope,
			check_redis_health=self._check_redis_health,
			record_hit=self._record_hit,
			record_miss=self._record_miss,
		)

	# ═══════════════════════════════════════════════════════════════════
	# KEY BUILDERS
	# ═══════════════════════════════════════════════════════════════════

	def _compute_cache_key(self, tool_name: str, tool_args: Dict[str, Any],
						   business_id: Optional[str] = None, user_id: Optional[str] = None) -> str:
		"""Deterministic key for exact-match tools: business + tool + hash(args)."""
		if not business_id:
			logger.warning(f"Tool cache without business_id for {tool_name}",
						   extra={"tool_name": tool_name, "security_warning": True})
		return compute_exact_cache_key(self.cache_prefix, tool_name, tool_args, business_id, user_id)

	def _build_meta_key(self, tool_name: str, tool_args: Dict[str, Any],
						business_id: str, user_id: Optional[str] = None) -> str:
		"""Metadata hash key for semantic scope: embeddings + timestamps only."""
		return build_meta_key(self.cache_prefix, tool_name, tool_args, business_id, user_id)

	@staticmethod
	def _tenant_cache_scope(business_id: Optional[str], user_id: Optional[str] = None) -> str:
		return tenant_cache_scope(business_id, user_id)

	def _semantic_scope_suffix(self, tool_args: Dict[str, Any]) -> str:
		"""Scope semantic search-tool cache by retrieval-affecting filters."""
		return semantic_scope_suffix(tool_args)

	@staticmethod
	def _normalized_scope_values(value: Any) -> list[str]:
		return normalized_scope_values(value)

	@staticmethod
	def _build_payload_key(entry_id: str) -> str:
		"""Separate key for the heavy tool result payload."""
		return build_payload_key(entry_id)

	def _get_ttl_for_tool(self, tool_name: str) -> int:
		return self.tool_ttl_config.get(tool_name, self.default_ttl)

	def _is_semantic_tool(self, tool_name: str) -> bool:
		return self._semantic_enabled and self._evaluator is not None and tool_name in self._semantic_tools

	@staticmethod
	def _query_hash(query_text: str) -> str:
		return query_hash(query_text)

	@staticmethod
	def _sanitize_args_for_cache_entry(tool_args: Dict[str, Any]) -> Dict[str, Any]:
		"""Keep exact-cache records useful without storing raw free text inputs."""
		return sanitize_args_for_cache_entry(tool_args)

	# ═══════════════════════════════════════════════════════════════════
	# REDIS HEALTH
	# ═══════════════════════════════════════════════════════════════════

	async def _check_redis_health(self) -> bool:
		now = datetime.now(timezone.utc)
		if (now - self._last_health_check).total_seconds() < self._health_check_interval:
			return self._redis_available
		self._last_health_check = now
		try:
			await asyncio.wait_for(self.redis_client.ping(), timeout=1.0)
			if not self._redis_available:
				logger.info("Redis restored for tool cache")
			self._redis_available = True
			return True
		except Exception as e:
			if self._redis_available:
				logger.warning(f"Redis unavailable for tool cache: {e}")
			self._redis_available = False
			return False

	# ═══════════════════════════════════════════════════════════════════
	# STATS
	# ═══════════════════════════════════════════════════════════════════

	async def _record_hit(self) -> None:
		try:
			await self.redis_client.hincrby(self.stats_key, "hits", 1)
		except Exception:
			pass

	async def _record_miss(self) -> None:
		try:
			await self.redis_client.hincrby(self.stats_key, "misses", 1)
		except Exception:
			pass

	# ═══════════════════════════════════════════════════════════════════
	# PUBLIC API: get_tool_result / set_tool_result
	# ═══════════════════════════════════════════════════════════════════

	async def get_tool_result(self, tool_name: str, tool_args: Dict[str, Any],
							  business_id: Optional[str] = None,
							  user_id: Optional[str] = None) -> Optional[Any]:
		"""
		Get cached tool result. Returns native Python objects (list/dict),
		never raw JSON strings. Contract: return type matches what was passed
		to set_tool_result().
		"""
		if not self._has_concrete_cache_identity(tool_name, business_id, user_id):
			await self._record_miss()
			return None
		try:
			if self._is_semantic_tool(tool_name):
				return await self._get_semantic(tool_name, tool_args, business_id, user_id)
			return await self._get_exact(tool_name, tool_args, business_id, user_id)
		except Exception as e:
			logger.warning(f"Tool cache get failed for {tool_name}: {e}",
						   extra={"business_id": business_id})
			await self._record_miss()
			return None

	async def set_tool_result(self, tool_name: str, tool_args: Dict[str, Any],
							  result: Any, ttl: Optional[int] = None,
							  business_id: Optional[str] = None,
							  user_id: Optional[str] = None) -> bool:
		"""Cache tool result. Preserves Python type through JSON round-trip."""
		if not self._has_concrete_cache_identity(tool_name, business_id, user_id):
			return False
		try:
			if ttl is None:
				ttl = self._get_ttl_for_tool(tool_name)
			if self._is_semantic_tool(tool_name):
				return await self._set_semantic(tool_name, tool_args, result, ttl, business_id, user_id)
			return await self._set_exact(tool_name, tool_args, result, ttl, business_id, user_id)
		except Exception as e:
			logger.warning(f"Tool cache set failed for {tool_name}: {e}",
						   extra={"business_id": business_id})
			return False

	@staticmethod
	def _has_concrete_cache_identity(
		tool_name: str,
		business_id: Optional[str],
		user_id: Optional[str],
	) -> bool:
		if str(business_id or "").strip() and str(user_id or "").strip():
			return True
		logger.warning(
			"Tool cache skipped because tenant/user identity was incomplete",
			event="tool_cache_identity_incomplete",
			tool_name=tool_name,
			business_id_present=bool(business_id),
			user_id_present=bool(user_id),
			security_warning=True,
		)
		return False

	# ═══════════════════════════════════════════════════════════════════
	# EXACT-MATCH PATH (non-search tools)
	# ═══════════════════════════════════════════════════════════════════

	async def _get_exact(self, tool_name: str, tool_args: Dict[str, Any],
						 business_id: Optional[str], user_id: Optional[str]) -> Optional[Any]:
		return await self._exact_strategy.get(tool_name, tool_args, business_id, user_id)

	async def _set_exact(self, tool_name: str, tool_args: Dict[str, Any],
						 result: Any, ttl: int, business_id: Optional[str],
						 user_id: Optional[str]) -> bool:
		return await self._exact_strategy.set(tool_name, tool_args, result, ttl, business_id, user_id)

	# ═══════════════════════════════════════════════════════════════════
	# SEMANTIC PATH (search tools)
	#
	# Architecture:
	#   METADATA hash (small): query hash/length + query_embedding + payload_key + created_at
	#   PAYLOAD key (large): the actual tool result, stored separately
	#
	# On read: HGETALL metadata (tiny), compare embeddings, fetch payload only on hit.
	# On write: Lua script for atomic evict-and-insert (bounded growth guarantee).
	# ═══════════════════════════════════════════════════════════════════

	async def _get_semantic(self, tool_name: str, tool_args: Dict[str, Any],
							business_id: Optional[str], user_id: Optional[str]) -> Optional[Any]:
		return await self._semantic_strategy.get(tool_name, tool_args, business_id, user_id)

	async def _set_semantic(self, tool_name: str, tool_args: Dict[str, Any],
							result: Any, ttl: int, business_id: Optional[str],
							user_id: Optional[str]) -> bool:
		return await self._semantic_strategy.set(tool_name, tool_args, result, ttl, business_id, user_id)

	# ═══════════════════════════════════════════════════════════════════
	# Generic key-value compatibility helpers.
	# ═══════════════════════════════════════════════════════════════════

	async def get(self, key: str) -> Optional[Any]:
		try:
			data = await self.redis_client.get(key)
			return json.loads(data) if data else None
		except Exception as e:
			logger.error(f"Cache get failed for {key}: {e}")
			return None

	async def set(self, key: str, value: Any, ttl: Optional[int] = None,
				  metadata: Optional[Dict[str, Any]] = None) -> bool:
		try:
			await self.redis_client.setex(key, ttl or self.default_ttl, json.dumps(value, default=str))
			return True
		except Exception as e:
			logger.error(f"Cache set failed for {key}: {e}")
			return False

	async def delete(self, key: str) -> bool:
		try:
			return (await self.redis_client.delete(key)) > 0
		except Exception as e:
			logger.error(f"Cache delete failed for {key}: {e}")
			return False

	async def exists(self, key: str) -> bool:
		try:
			return (await self.redis_client.exists(key)) > 0
		except Exception as e:
			logger.error(f"Cache exists failed for {key}: {e}")
			return False

	async def clear(self) -> bool:
		try:
			keys = []
			async for key in self.redis_client.scan_iter(match=f"{self.cache_prefix}:*", count=500):
				keys.append(key)
			for key in keys:
				await self.redis_client.delete(key)
			await self.redis_client.delete(self.stats_key)
			return True
		except Exception as e:
			logger.error(f"Cache clear failed: {e}")
			return False

	async def get_stats(self) -> Dict[str, Any]:
		try:
			count = 0
			async for _ in self.redis_client.scan_iter(match=f"{self.cache_prefix}:*", count=500):
				count += 1
			raw = await self.redis_client.hgetall(self.stats_key)
			hits = int(raw.get("hits", 0)) if raw else 0
			misses = int(raw.get("misses", 0)) if raw else 0
			total = hits + misses
			return {
				"tool_cache_hits": hits, "tool_cache_misses": misses,
				"hit_rate": hits / total if total > 0 else 0.0,
				"current_size": count,
				"timestamp": datetime.now(timezone.utc).isoformat(),
			}
		except Exception as e:
			logger.error(f"Cache stats failed: {e}")
			return {}

	async def _update_stats(self) -> None:
		pass  # Stats tracked atomically via HINCRBY
