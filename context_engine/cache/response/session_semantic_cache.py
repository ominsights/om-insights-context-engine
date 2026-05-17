# context_engine/cache/response/session_semantic_cache.py
import asyncio
import json
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
import uuid

from redis.asyncio import Redis as AsyncRedis

from context_engine.cache.core.cache_scope import CacheScope
from context_engine.cache.protocols import SimilarityEvaluatorProtocol
from context_engine.observability.safe_payloads import query_log_meta, text_log_meta
from shared_layer.logging import StructuredLogger
from context_engine.models.request import Request
from context_engine.cache.response.eligibility import (
	extract_hard_constraints,
	is_safe_semantic_match,
	is_safe_semantic_match_against_constraints,
)

logger = StructuredLogger.get_logger("session-cache")

_LUA_EVICT_AND_INSERT = """
local current = redis.call('HLEN', KEYS[1])
local max_entries = tonumber(ARGV[1])
if current >= max_entries then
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
            oldest_key = all[i]
            break
        end
    end
    if oldest_key then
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

class SessionSemanticCache:
	"""
	Tier 2 Semantic Cache, specific to a user's conversational session.
	Caches the context (tool results + response) to skip tools on follow-ups.
	"""

	def __init__(self, redis_client: AsyncRedis, similarity_evaluator: SimilarityEvaluatorProtocol,
				 similarity_threshold: float = 0.80, max_entries_per_scope: int = 20,
				 ttl_seconds: int = 3600):
		self.redis_client = redis_client
		self._evaluator = similarity_evaluator
		self._similarity_threshold = similarity_threshold
		self._max_entries_per_scope = max_entries_per_scope
		self._ttl = ttl_seconds

		self.cache_prefix = "cache:session"
		self._lua_evict_sha: Optional[str] = None
		
		# Used to avoid multiple availability checks overhead
		self._redis_available = True
		self._last_health_check = datetime.now(timezone.utc)

	async def _check_redis_health(self) -> bool:
		now = datetime.now(timezone.utc)
		if (now - self._last_health_check).total_seconds() < 60:
			return self._redis_available
		self._last_health_check = now
		try:
			await asyncio.wait_for(self.redis_client.ping(), timeout=1.0)
			self._redis_available = True
			return True
		except Exception:
			self._redis_available = False
			return False

	def _build_meta_key(self, scope: CacheScope) -> str:
		return f"{self.cache_prefix}:{scope.scope_key}:meta"

	def _build_payload_key(self, entry_id: str) -> str:
		return f"{self.cache_prefix}:payload:{entry_id}"

	def _build_context_string(self, request: Request) -> str:
		"""
		Build the context-aware matching string.

		Combines the current query with recent conversational context to capture
		the user's working state, not just the current question.

		Context sources (in priority order):
		1. metadata.recent_user_messages — injected by CacheInterceptor from session memory
		2. Query only — fallback when no conversation context is available

		The context string is what gets embedded for similarity matching.
		"Tell me more about that" with context "discussing clause 4.2" produces
		a very different embedding than "Tell me more about that" with context
		"discussing termination provisions".
		"""
		parts = [request.query]

		# Check for conversation context injected by the interceptor
		metadata = getattr(request, "metadata", None) or {}
		recent_msgs = metadata.get("recent_user_messages")
		if recent_msgs and isinstance(recent_msgs, list):
			# Take last 2 user messages for context window
			parts.extend(recent_msgs[-2:])

		return " | ".join(parts)

	async def get(self, request: Request, scope: CacheScope) -> Optional[Dict[str, Any]]:
		"""
		Check session cache for semantic similarity.
		Returns payload if found.
		"""
		if not await self._check_redis_health():
			logger.warning("Session cache skipped — Redis unhealthy",
						  business_id=scope.business_id, session_id=scope.session_id)
			return None

		meta_key = self._build_meta_key(scope)
		context_str = self._build_context_string(request)

		logger.debug("Session cache lookup started",
					 business_id=scope.business_id, session_id=scope.session_id,
					 **query_log_meta(request.query), context_length=len(context_str),
					 meta_key=meta_key)

		try:
			raw_meta = await self.redis_client.hgetall(meta_key)
			if not raw_meta:
				logger.debug("Session cache — no entries in meta hash (cold session)",
							business_id=scope.business_id, session_id=scope.session_id,
							meta_key=meta_key)
				return None

			logger.debug("Session cache — meta hash entries found",
						business_id=scope.business_id, session_id=scope.session_id,
						entry_count=len(raw_meta))

			meta_entries: List[Dict] = []
			embeddings: List[List[float]] = []
			for _eid, meta_json in raw_meta.items():
				try:
					meta = json.loads(meta_json)
					emb = meta.get("context_embedding")
					if emb and isinstance(emb, list):
						meta_entries.append(meta)
						embeddings.append(emb)
				except (json.JSONDecodeError, TypeError):
					continue

			if not embeddings:
				logger.debug("Session cache — meta entries present but no valid embeddings",
							business_id=scope.business_id, session_id=scope.session_id,
							raw_entry_count=len(raw_meta))
				return None

			# Offload embedding generation
			context_embedding = await asyncio.to_thread(self._evaluator.embed, context_str)
			if not context_embedding:
				logger.warning("Session cache — failed to embed query context",
							  business_id=scope.business_id, session_id=scope.session_id)
				return None

			matches = self._evaluator.find_all_matches(
				context_embedding, embeddings, threshold=self._similarity_threshold)

			logger.debug("Session cache — similarity search result",
						business_id=scope.business_id, session_id=scope.session_id,
						candidate_count=len(embeddings),
						match_count=len(matches),
						threshold=self._similarity_threshold,
						top_scores=[round(m.score, 3) for m in matches[:3]] if matches else [])

			if not matches:
				return None

			merged_payload = {
				"response": "",
				"response_mode": None,
				"tool_results": [],
				"context_strategy": None,
			}
			
			merged_responses = []
			
			# We will collect all tool_results (which are typically lists of dicts or serialized objects)
			# To deduplicate chunks/evidence, we will use a naive content hash or rely on JSON equivalence
			seen_chunks = {}
			merged_tools = []
			
			valid_matches = []
			payload_keys = []
			
			for match in matches:
				matched_meta = meta_entries[match.index]
				
				# Lexical Boundary Guard: Ensure the user hasn't pivoted to a new hard entity.
				# New entries store only constraints; legacy entries may still contain query_text.
				cached_constraints = set(matched_meta.get("query_constraints") or [])
				cached_query_text = matched_meta.get("query_text", "")
				if cached_constraints:
					safe = is_safe_semantic_match_against_constraints(request.query, cached_constraints)
				else:
					safe = is_safe_semantic_match(request.query, cached_query_text)
				logger.debug("Session cache — guardrail check",
							 business_id=scope.business_id, session_id=scope.session_id,
							 **text_log_meta("new_query", request.query),
							 cached_query_hash=matched_meta.get("query_hash"),
							 cached_query_length=matched_meta.get("query_length"),
							 cached_constraint_count=len(cached_constraints),
							 similarity_score=round(match.score, 3), guardrail_passed=safe)
				if not safe:
					continue
					
				payload_key = matched_meta.get("payload_key")
				if payload_key:
					valid_matches.append((match, matched_meta))
					payload_keys.append(payload_key)

			if not payload_keys:
				logger.debug("Session cache — all matches rejected by guardrail or missing payload_key",
							business_id=scope.business_id, session_id=scope.session_id,
							match_count=len(matches))
				return None

			# P0 FIX: Batch retrieval (MGET) instead of N+1 sequential awaited gets
			raw_payloads = await self.redis_client.mget(payload_keys)

			for i, raw_payload in enumerate(raw_payloads):
				if not raw_payload:
					continue
				
				match, matched_meta = valid_matches[i]

				try:
					payload = json.loads(raw_payload)
					
					# Merge response
					resp = payload.get("response", "")
					if resp:
						merged_responses.append(f"[Score: {match.score:.2f} | Turn Context]\n{resp}")
					
					if merged_payload["response_mode"] is None:
						merged_payload["response_mode"] = payload.get("response_mode")
					if merged_payload["context_strategy"] is None:
						merged_payload["context_strategy"] = payload.get("context_strategy")
						
					# Merge tool_results with deduplication and citation score aggregation
					t_results = payload.get("tool_results")
					if isinstance(t_results, list):
						for item in t_results:
							if isinstance(item, str):
								# Legacy stringified chunks (no scoring applied)
								if item not in seen_chunks:
									seen_chunks[item] = len(merged_tools)
									merged_tools.append({"content": item, "citation_score": 0})
							elif isinstance(item, dict):
								# Deduplicate by a chunk_id or id if present, otherwise json hash
								chunk_id = item.get("chunk_id") or item.get("id")
								cache_key = chunk_id if chunk_id else json.dumps(item.get("content", ""), sort_keys=True)
								
								score_to_add = item.get("citation_score", 0)
								
								if cache_key in seen_chunks:
									# Add score to existing chunk
									idx = seen_chunks[cache_key]
									merged_tools[idx]["citation_score"] = merged_tools[idx].get("citation_score", 0) + score_to_add
								else:
									seen_chunks[cache_key] = len(merged_tools)
									merged_tools.append(item)
					
				except json.JSONDecodeError:
					continue
					
			if not merged_responses:
				return None
				
			# Sort the successfully merged chunks by citation_score descending to rank by LLM-curated utility
			merged_tools.sort(key=lambda x: x.get("citation_score", 0), reverse=True)
				
			merged_payload["response"] = "\n\n".join(merged_responses)
			merged_payload["tool_results"] = merged_tools
			return merged_payload

		except Exception as e:
			logger.warning(f"Session cache get failed: {e}")
			return None

	async def set_payload(self, request: Request, scope: CacheScope, payload: Dict[str, Any]) -> bool:
		"""
		Store a turn in the session cache.
		Payload should contain tool_results and response_text.
		"""
		if not await self._check_redis_health():
			logger.warning("Session cache set skipped — Redis unhealthy",
						  business_id=scope.business_id, session_id=scope.session_id)
			return False

		context_str = self._build_context_string(request)
		
		try:
			context_embedding = await asyncio.to_thread(self._evaluator.embed, context_str)
			if not context_embedding:
				logger.warning("Session cache set — failed to generate embedding, skipping write",
							  business_id=scope.business_id, session_id=scope.session_id)
				return False

			entry_id = f"s_{uuid.uuid4().hex[:10]}"
			payload_key = self._build_payload_key(entry_id)
			meta_key = self._build_meta_key(scope)

			# Ensure we can JSON serialize the payload safely
			payload_json = json.dumps(payload, default=str)
			await self.redis_client.setex(payload_key, self._ttl, payload_json)

			meta_entry = {
				**query_log_meta(request.query),
				"query_constraints": sorted(extract_hard_constraints(request.query)),
				"request_signature": scope.response_signature.signature_hash,
				"request_signature_components": list(scope.response_signature.component_names),
				"context_embedding": context_embedding,
				"payload_key": payload_key,
				"created_at": datetime.now(timezone.utc).isoformat(),
			}
			meta_json = json.dumps(meta_entry, default=str)

			if self._lua_evict_sha is None:
				self._lua_evict_sha = await self.redis_client.script_load(_LUA_EVICT_AND_INSERT)

			try:
				await self.redis_client.evalsha(
					self._lua_evict_sha, 1, meta_key,
					str(self._max_entries_per_scope), entry_id, meta_json
				)
			except Exception as e:
				# P0 Fix: Handle 'NOSCRIPT' if AWS ElastiCache flushes the script cache
				if "NOSCRIPT" in str(e):
					self._lua_evict_sha = await self.redis_client.script_load(_LUA_EVICT_AND_INSERT)
					await self.redis_client.evalsha(
						self._lua_evict_sha, 1, meta_key,
						str(self._max_entries_per_scope), entry_id, meta_json
					)
				else:
					raise e

			await self.redis_client.expire(meta_key, self._ttl)
			logger.debug("Session cache — turn written successfully",
						 business_id=scope.business_id, session_id=scope.session_id,
						 entry_id=entry_id, payload_key=payload_key,
						 **query_log_meta(request.query), ttl_seconds=self._ttl)
			return True

		except Exception as e:
			logger.warning("Session cache set failed",
						  business_id=scope.business_id, session_id=scope.session_id,
						  error=str(e))
			return False

	@property
	def is_available(self) -> bool:
		"""Whether the session cache is operational (Redis reachable)."""
		return self._redis_available

	async def invalidate_business(self, business_id: str) -> int:
		"""
		Delete all session cache entries for a business.
		Scans for all metadata hashes and their associated payload keys.
		"""
		return await self._invalidate_meta_keys(
			pattern=f"{self.cache_prefix}:{business_id}:*:meta",
			label=f"business {business_id}",
		)

	async def invalidate_session(self, session_id: str) -> int:
		"""Delete all session semantic response-cache entries for one session."""
		if not session_id:
			return 0
		return await self._invalidate_meta_keys(
			pattern=f"{self.cache_prefix}:*:*:{session_id}:*:meta",
			label=f"session {session_id}",
		)

	async def _invalidate_meta_keys(self, *, pattern: str, label: str) -> int:
		"""Delete matching metadata hashes and their associated payload keys."""
		try:
			deleted = 0
			async for meta_key in self.redis_client.scan_iter(match=pattern, count=100):
				# Fetch all entries to find payload keys before deleting
				entries = await self.redis_client.hgetall(meta_key)
				for _eid, entry_json in entries.items():
					try:
						entry = json.loads(entry_json)
						pk = entry.get("payload_key")
						if pk:
							await self.redis_client.delete(pk)
					except (json.JSONDecodeError, TypeError):
						pass
				await self.redis_client.delete(meta_key)
				deleted += 1
			if deleted:
				logger.debug(f"Invalidated {deleted} session cache scopes for {label}")
			return deleted
		except Exception as e:
			logger.warning(f"Session cache invalidation failed for {label}: {e}")
			return 0
