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
import hashlib
import json
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List

from redis.asyncio import Redis as AsyncRedis

from context_engine.models.cache_models import ToolCacheEntry
from context_engine.observability.safe_payloads import query_log_meta, text_log_meta
from context_engine.cache.core.base_cache import BaseCache
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("mcp-tool-cache")

# Lua script for atomic evict-and-insert on semantic scope hashes.
# Guarantees bounded growth even under concurrent writes.
# KEYS[1] = metadata hash key
# ARGV[1] = max_entries, ARGV[2] = entry_id, ARGV[3] = entry_json
_LUA_EVICT_AND_INSERT = """
local current = redis.call('HLEN', KEYS[1])
local max_entries = tonumber(ARGV[1])
if current >= max_entries then
    -- Find and remove the oldest entry by created_at
    local all = redis.call('HGETALL', KEYS[1])
    local oldest_key = nil
    local oldest_time = nil
    for i = 1, #all, 2 do
        local ok, entry = pcall(cjson.decode, all[i+1])
        if ok and entry then
            local ct = entry['created_at'] or ''
            if oldest_time == nil or ct < oldest_time then
                oldest_time = ct
                oldest_key = all[i]
            end
        else
            -- Unparseable entry: remove immediately
            oldest_key = all[i]
            break
        end
    end
    if oldest_key then
        -- Also extract payload_key to clean up the separate payload
        local ok, old_entry = pcall(cjson.decode, redis.call('HGET', KEYS[1], oldest_key) or '{}')
        redis.call('HDEL', KEYS[1], oldest_key)
        if ok and old_entry and old_entry['payload_key'] then
            redis.call('DEL', old_entry['payload_key'])
        end
    end
end
redis.call('HSET', KEYS[1], ARGV[2], ARGV[3])
return 1
"""


class MCPToolCache(BaseCache):
	"""
	Layer 1 tool result cache with semantic matching for search tools.

	Search tools: semantic similarity on query embeddings within document scope.
	Non-search tools: exact args hash (deterministic, zero false positives).
	"""

	_SEMANTIC_TOOLS = frozenset({"document_search"})

	def __init__(self, redis_client: AsyncRedis, default_ttl: int = 300,
				 tool_ttl_config: Optional[Dict[str, int]] = None,
				 similarity_evaluator: Optional[Any] = None,
				 similarity_threshold: float = 0.85,
				 max_entries_per_scope: int = 10,
				 semantic_enabled: bool = False):
		self.redis_client = redis_client
		self.default_ttl = default_ttl
		self.tool_ttl_config = tool_ttl_config or {}
		self._evaluator = similarity_evaluator
		self._similarity_threshold = similarity_threshold
		self._max_entries_per_scope = max_entries_per_scope
		self._semantic_enabled = semantic_enabled

		self.cache_prefix = "tool_cache"
		self.stats_key = f"{self.cache_prefix}:stats"

		# In-memory fallback (covers both exact and semantic paths when Redis is down)
		self._fallback_cache: OrderedDict[str, tuple[Any, float]] = OrderedDict()
		self._redis_available = True
		self._last_health_check = datetime.now(timezone.utc)
		self._health_check_interval = 60
		self._max_fallback_entries = 1000

		# Pre-register Lua script (registered lazily on first use)
		self._lua_evict_sha: Optional[str] = None

	# ═══════════════════════════════════════════════════════════════════
	# KEY BUILDERS
	# ═══════════════════════════════════════════════════════════════════

	def _compute_cache_key(self, tool_name: str, tool_args: Dict[str, Any],
						   business_id: Optional[str] = None, user_id: Optional[str] = None) -> str:
		"""Deterministic key for exact-match tools: business + tool + hash(args)."""
		biz = self._tenant_cache_scope(business_id, user_id)
		if not business_id:
			logger.warning(f"Tool cache without business_id for {tool_name}",
						   extra={"tool_name": tool_name, "security_warning": True})
		args_str = json.dumps(tool_args, sort_keys=True)
		args_hash = hashlib.sha256(args_str.encode()).hexdigest()[:16]
		return f"{self.cache_prefix}:{biz}:{tool_name}:{args_hash}"

	def _build_meta_key(self, tool_name: str, tool_args: Dict[str, Any],
						business_id: str, user_id: Optional[str] = None) -> str:
		"""Metadata hash key for semantic scope: embeddings + timestamps only."""
		scope = self._tenant_cache_scope(business_id, user_id)
		return f"{self.cache_prefix}:sem_meta:{scope}:{tool_name}:{self._semantic_scope_suffix(tool_args)}"

	@staticmethod
	def _tenant_cache_scope(business_id: Optional[str], user_id: Optional[str] = None) -> str:
		biz = business_id or "_global_"
		if not user_id:
			return biz
		user_hash = hashlib.sha256(str(user_id).encode("utf-8")).hexdigest()[:16]
		return f"{biz}:user_{user_hash}"

	def _semantic_scope_suffix(self, tool_args: Dict[str, Any]) -> str:
		"""Scope semantic search-tool cache by retrieval-affecting filters."""
		scope_payload={
			"document_id": tool_args.get("document_id"),
			"document_ids": self._normalized_scope_values(tool_args.get("document_ids")),
			"project_id": tool_args.get("project_id"),
		}
		payload=json.dumps(scope_payload, sort_keys=True, default=str, separators=(",", ":"))
		return f"scope_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"

	@staticmethod
	def _normalized_scope_values(value: Any) -> list[str]:
		if value is None:
			return []
		if isinstance(value, (list, tuple, set)):
			values=value
		else:
			values=[value]
		return sorted({str(item).strip() for item in values if str(item).strip()})

	@staticmethod
	def _build_payload_key(entry_id: str) -> str:
		"""Separate key for the heavy tool result payload."""
		return f"tool_cache:sem_data:{entry_id}"

	def _get_ttl_for_tool(self, tool_name: str) -> int:
		return self.tool_ttl_config.get(tool_name, self.default_ttl)

	def _is_semantic_tool(self, tool_name: str) -> bool:
		return self._semantic_enabled and self._evaluator is not None and tool_name in self._SEMANTIC_TOOLS

	@staticmethod
	def _query_hash(query_text: str) -> str:
		return hashlib.sha256((query_text or "").encode("utf-8")).hexdigest()[:16]

	@staticmethod
	def _sanitize_args_for_cache_entry(tool_args: Dict[str, Any]) -> Dict[str, Any]:
		"""Keep exact-cache records useful without storing raw free text inputs."""
		safe: Dict[str, Any] = {}
		for key, value in (tool_args or {}).items():
			if key in {"query", "prompt", "document_text", "content", "text"} and isinstance(value, str):
				safe.update(text_log_meta(key, value))
			elif isinstance(value, str):
				if len(value) > 120:
					safe.update(text_log_meta(key, value))
				else:
					safe[key] = value
			elif isinstance(value, (int, float, bool)) or value is None:
				safe[key] = value
			elif isinstance(value, list):
				safe[f"{key}_count"] = len(value)
			elif isinstance(value, dict):
				safe[f"{key}_keys"] = sorted(str(k) for k in value.keys())[:20]
			else:
				safe[f"{key}_type"] = type(value).__name__
		return safe

	# ═══════════════════════════════════════════════════════════════════
	# REDIS HEALTH + FALLBACK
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

	def _fallback_get(self, cache_key: str) -> Optional[Any]:
		if cache_key not in self._fallback_cache:
			return None
		result, expiry = self._fallback_cache[cache_key]
		if datetime.now(timezone.utc).timestamp() > expiry:
			del self._fallback_cache[cache_key]
			return None
		self._fallback_cache.move_to_end(cache_key)
		return result

	def _fallback_set(self, cache_key: str, result: Any, ttl: int) -> bool:
		try:
			if len(self._fallback_cache) >= self._max_fallback_entries:
				self._fallback_cache.popitem(last=False)
			expiry = datetime.now(timezone.utc).timestamp() + ttl
			self._fallback_cache[cache_key] = (result, expiry)
			return True
		except Exception as e:
			logger.error(f"Fallback cache set failed: {e}")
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

	# ═══════════════════════════════════════════════════════════════════
	# EXACT-MATCH PATH (non-search tools)
	# ═══════════════════════════════════════════════════════════════════

	async def _get_exact(self, tool_name: str, tool_args: Dict[str, Any],
						 business_id: Optional[str], user_id: Optional[str]) -> Optional[Any]:
		cache_key = self._compute_cache_key(tool_name, tool_args, business_id, user_id)
		redis_ok = await self._check_redis_health()
		if not redis_ok:
			result = self._fallback_get(cache_key)
			if result is not None:
				await self._record_hit()
				return result
			await self._record_miss()
			return None

		data = await self.redis_client.get(cache_key)
		if data:
			entry = ToolCacheEntry(**json.loads(data))
			await self._record_hit()
			logger.info(f"Tool cache hit (exact) for {tool_name}",
						extra={"business_id": business_id})
			return entry.result

		await self._record_miss()
		return None

	async def _set_exact(self, tool_name: str, tool_args: Dict[str, Any],
						 result: Any, ttl: int, business_id: Optional[str],
						 user_id: Optional[str]) -> bool:
		cache_key = self._compute_cache_key(tool_name, tool_args, business_id, user_id)
		redis_ok = await self._check_redis_health()
		if not redis_ok:
			return self._fallback_set(cache_key, result, ttl)

		entry = ToolCacheEntry(
			tool_name=tool_name, tool_args=self._sanitize_args_for_cache_entry(tool_args), result=result,
			timestamp=datetime.now(timezone.utc), ttl=ttl, hit_count=0)
		await self.redis_client.setex(cache_key, ttl, json.dumps(entry.model_dump(), default=str))
		return True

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
		"""
		Semantic lookup: embed query → compare against cached embeddings → fetch payload on hit.
		Embedding computation is offloaded to a thread pool (CPU-bound, ~5ms).
		"""
		biz = business_id or "_global_"
		scope = self._tenant_cache_scope(biz, user_id)
		meta_key = self._build_meta_key(tool_name, tool_args, biz, user_id)
		query_text = tool_args.get("query", "")
		fallback_key = f"sem:{scope}:{tool_name}:{self._semantic_scope_suffix(tool_args)}:{self._query_hash(query_text)}"

		if not query_text:
			return None

		redis_ok = await self._check_redis_health()
		if not redis_ok:
			# P1 fix: fallback for semantic tools too
			result = self._fallback_get(fallback_key)
			if result is not None:
				await self._record_hit()
				return result
			await self._record_miss()
			return None

		try:
			# Fetch ONLY metadata (embeddings + timestamps, NOT payloads)
			raw_meta = await self.redis_client.hgetall(meta_key)
			if not raw_meta:
				await self._record_miss()
				return None

			# Parse metadata entries — lightweight, no payload parsing
			meta_entries: List[Dict] = []
			embeddings: List[List[float]] = []
			for _eid, meta_json in raw_meta.items():
				try:
					meta = json.loads(meta_json)
					emb = meta.get("query_embedding")
					if emb and isinstance(emb, list):
						meta_entries.append(meta)
						embeddings.append(emb)
				except (json.JSONDecodeError, TypeError):
					# P1 fix: clean up corrupted entries instead of ignoring
					try:
						await self.redis_client.hdel(meta_key, _eid)
					except Exception:
						pass
					continue

			if not embeddings:
				await self._record_miss()
				return None

			# P1 fix: offload CPU-bound embedding to thread pool
			query_embedding = await asyncio.to_thread(self._evaluator.embed, query_text)
			if not query_embedding:
				await self._record_miss()
				return None

			match = self._evaluator.find_best_match(
				query_embedding, embeddings, threshold=self._similarity_threshold)

			if match and match.matched:
				matched_meta = meta_entries[match.index]
				payload_key = matched_meta.get("payload_key")
				if not payload_key:
					await self._record_miss()
					return None

				# Fetch the actual payload (only on confirmed hit)
				raw_payload = await self.redis_client.get(payload_key)
				if not raw_payload:
					await self._record_miss()
					return None

				# P0 fix: deserialize JSON back to native Python types
				try:
					result = json.loads(raw_payload)
				except (json.JSONDecodeError, TypeError):
					result = raw_payload  # Last resort: return as string

				await self._record_hit()
				logger.info(
					f"Tool cache hit (semantic, score={match.score:.3f}) for {tool_name}",
					extra={
						"business_id": business_id,
						"cached_query_hash": matched_meta.get("query_hash")
							or self._query_hash(matched_meta.get("query_text", "")),
						"cached_query_length": matched_meta.get("query_length"),
						"similarity": match.score,
					},
				)
				return result

			await self._record_miss()
			return None

		except Exception as e:
			logger.warning(f"Semantic cache get failed for {tool_name}: {e}",
						   extra={"business_id": business_id})
			await self._record_miss()
			return None

	async def _set_semantic(self, tool_name: str, tool_args: Dict[str, Any],
							result: Any, ttl: int, business_id: Optional[str],
							user_id: Optional[str]) -> bool:
		"""
		Store tool result with query embedding. Uses Lua script for atomic eviction.
		Metadata and payload stored in separate Redis keys.
		"""
		import uuid as _uuid

		biz = business_id or "_global_"
		scope = self._tenant_cache_scope(biz, user_id)
		meta_key = self._build_meta_key(tool_name, tool_args, biz, user_id)
		query_text = tool_args.get("query", "")
		fallback_key = f"sem:{scope}:{tool_name}:{self._semantic_scope_suffix(tool_args)}:{self._query_hash(query_text)}"

		if not query_text:
			return False

		redis_ok = await self._check_redis_health()
		if not redis_ok:
			# P1 fix: fallback for semantic tools
			return self._fallback_set(fallback_key, result, ttl)

		try:
			# P1 fix: offload CPU-bound embedding to thread pool
			query_embedding = await asyncio.to_thread(self._evaluator.embed, query_text)
			if not query_embedding:
				return False

			entry_id = f"e_{_uuid.uuid4().hex[:10]}"
			payload_key = self._build_payload_key(entry_id)

			# Store payload separately — P0 fix: always JSON-serialize for type-safe round-trip
			payload_json = json.dumps(result, default=str)
			await self.redis_client.setex(payload_key, ttl, payload_json)

			# Build lightweight metadata entry (no payload, just pointer)
			qmeta = query_log_meta(query_text)
			meta_entry = {
				"query_hash": qmeta["query_hash"],
				"query_length": qmeta["query_length"],
				"query_token_est": qmeta["query_token_est"],
				"query_embedding": query_embedding,
				"payload_key": payload_key,
				"created_at": datetime.now(timezone.utc).isoformat(),
			}
			meta_json = json.dumps(meta_entry, default=str)

			# P0 fix: atomic evict-and-insert via Lua script
			if self._lua_evict_sha is None:
				self._lua_evict_sha = await self.redis_client.script_load(_LUA_EVICT_AND_INSERT)

			await self.redis_client.evalsha(
				self._lua_evict_sha, 1, meta_key,
				str(self._max_entries_per_scope), entry_id, meta_json,
			)
			await self.redis_client.expire(meta_key, ttl)

			logger.info(
				f"Cached tool result (semantic) for {tool_name} TTL={ttl}s",
				extra={"business_id": business_id, **qmeta},
			)
			return True

		except Exception as e:
			logger.warning(f"Semantic cache set failed for {tool_name}: {e}",
						   extra={"business_id": business_id})
			return False

	# ═══════════════════════════════════════════════════════════════════
	# BaseCache interface (generic key-value, used by other components)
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
