"""Semantic query-matching strategy for MCP search tool cache."""

import asyncio
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional

from redis.asyncio import Redis as AsyncRedis

from context_engine.cache.tool.key_builder import build_meta_key, build_payload_key, query_hash
from context_engine.observability.safe_payloads import query_log_meta
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("mcp-tool-cache")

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


class SemanticToolCacheStrategy:
	"""Stores semantic metadata separately from heavyweight cached payloads."""

	def __init__(
		self,
		redis_client: AsyncRedis,
		cache_prefix: str,
		similarity_evaluator: Any,
		*,
		similarity_threshold: float,
		max_entries_per_scope: int,
		check_redis_health: Callable[[], Awaitable[bool]],
		record_hit: Callable[[], Awaitable[None]],
		record_miss: Callable[[], Awaitable[None]],
	) -> None:
		self.redis_client=redis_client
		self.cache_prefix=cache_prefix
		self._evaluator=similarity_evaluator
		self._similarity_threshold=similarity_threshold
		self._max_entries_per_scope=max_entries_per_scope
		self._check_redis_health=check_redis_health
		self._record_hit=record_hit
		self._record_miss=record_miss
		self._lua_evict_sha: Optional[str]=None

	async def get(
		self,
		tool_name: str,
		tool_args: Dict[str, Any],
		business_id: Optional[str],
		user_id: Optional[str],
	) -> Optional[Any]:
		"""Embed query, compare cached embeddings, and fetch payload on confirmed hit."""
		biz=business_id or "_global_"
		meta_key=build_meta_key(self.cache_prefix, tool_name, tool_args, biz, user_id)
		query_text=tool_args.get("query", "")

		if not query_text:
			return None

		redis_ok=await self._check_redis_health()
		if not redis_ok:
			await self._record_miss()
			return None

		try:
			raw_meta=await self.redis_client.hgetall(meta_key)
			if not raw_meta:
				await self._record_miss()
				return None

			meta_entries: List[Dict] = []
			embeddings: List[List[float]] = []
			for _eid, meta_json in raw_meta.items():
				try:
					meta=json.loads(meta_json)
					emb=meta.get("query_embedding")
					if emb and isinstance(emb, list):
						meta_entries.append(meta)
						embeddings.append(emb)
				except (json.JSONDecodeError, TypeError):
					try:
						await self.redis_client.hdel(meta_key, _eid)
					except Exception:
						pass
					continue

			if not embeddings:
				await self._record_miss()
				return None

			query_embedding=await asyncio.to_thread(self._evaluator.embed, query_text)
			if not query_embedding:
				await self._record_miss()
				return None

			match=self._evaluator.find_best_match(
				query_embedding,
				embeddings,
				threshold=self._similarity_threshold,
			)

			if match and match.matched:
				matched_meta=meta_entries[match.index]
				payload_key=matched_meta.get("payload_key")
				if not payload_key:
					await self._record_miss()
					return None

				raw_payload=await self.redis_client.get(payload_key)
				if not raw_payload:
					await self._record_miss()
					return None

				try:
					result=json.loads(raw_payload)
				except (json.JSONDecodeError, TypeError):
					result=raw_payload

				await self._record_hit()
				logger.info(
					f"Tool cache hit (semantic, score={match.score:.3f}) for {tool_name}",
					extra={
						"business_id": business_id,
						"cached_query_hash": matched_meta.get("query_hash")
							or query_hash(matched_meta.get("query_text", "")),
						"cached_query_length": matched_meta.get("query_length"),
						"similarity": match.score,
					},
				)
				return result

			await self._record_miss()
			return None

		except Exception as e:
			logger.warning(f"Semantic cache get failed for {tool_name}: {e}", extra={"business_id": business_id})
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
		"""Store tool result with query embedding and bounded metadata growth."""
		biz=business_id or "_global_"
		meta_key=build_meta_key(self.cache_prefix, tool_name, tool_args, biz, user_id)
		query_text=tool_args.get("query", "")

		if not query_text:
			return False

		redis_ok=await self._check_redis_health()
		if not redis_ok:
			return False

		try:
			query_embedding=await asyncio.to_thread(self._evaluator.embed, query_text)
			if not query_embedding:
				return False

			entry_id=f"e_{uuid.uuid4().hex[:10]}"
			payload_key=build_payload_key(entry_id)
			payload_json=json.dumps(result, default=str)
			await self.redis_client.setex(payload_key, ttl, payload_json)

			qmeta=query_log_meta(query_text)
			meta_entry={
				"query_hash": qmeta["query_hash"],
				"query_length": qmeta["query_length"],
				"query_token_est": qmeta["query_token_est"],
				"query_embedding": query_embedding,
				"payload_key": payload_key,
				"created_at": datetime.now(timezone.utc).isoformat(),
			}
			meta_json=json.dumps(meta_entry, default=str)

			if self._lua_evict_sha is None:
				self._lua_evict_sha=await self.redis_client.script_load(_LUA_EVICT_AND_INSERT)

			await self.redis_client.evalsha(
				self._lua_evict_sha,
				1,
				meta_key,
				str(self._max_entries_per_scope),
				entry_id,
				meta_json,
			)
			await self.redis_client.expire(meta_key, ttl)

			logger.info(
				f"Cached tool result (semantic) for {tool_name} TTL={ttl}s",
				extra={"business_id": business_id, **qmeta},
			)
			return True

		except Exception as e:
			logger.warning(f"Semantic cache set failed for {tool_name}: {e}", extra={"business_id": business_id})
			return False
