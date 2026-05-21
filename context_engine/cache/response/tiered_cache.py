# context_engine/cache/response/tiered_cache.py
"""
Tiered Cache Orchestrator — Tier 1 (exact) → Tier 2 (semantic) → miss.

Single entry point for CacheInterceptor. Coordinates both tiers,
handles promotion (semantic hit → exact write), and delegates
invalidation to both tiers.

Design:
- If Tier 2 is unavailable (Redis doesn't support vector search),
  only Tier 1 runs. Still a massive win over no cache.
- All operations are best-effort — failures never block the request.
- Stats are recorded via distributed Redis counters.
"""

import time
from typing import Optional, Dict, Any

from context_engine.cache.core.cache_scope import CacheScope
from context_engine.cache.protocols import ResponseCacheProtocol
from context_engine.cache.response.stats import CacheStats
from context_engine.cache.response.exact_cache import ExactMatchCache
from context_engine.cache.response.session_semantic_cache import SessionSemanticCache
from context_engine.cache.response.strategy_metadata import cache_safe_context_strategy
from context_engine.cache.response.tool_result_projection import cache_safe_tool_results
from context_engine.cache.response.eligibility import is_cacheable
from context_engine.observability.safe_payloads import query_log_meta
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("tiered-cache")


class TieredResponseCache(ResponseCacheProtocol):
	"""
	Orchestrates 2-tier cache lookup and write-through.

	Tier 1: Exact match — deterministic hash, < 1ms
	Tier 2: Semantic match — HNSW vector search, < 10ms

	On Tier 2 hit, the result is promoted to Tier 1 so subsequent
	identical queries get the faster exact-match path.
	"""
	
	def __init__(self, exact_cache: ExactMatchCache, semantic_cache: SessionSemanticCache, stats: CacheStats,
				 enabled: bool = True, tier2_enabled: bool = False,
				 tier2_requires_policy_opt_in: bool = True, ):
		"""
		Initialize tiered cache.

		Args:
			exact_cache: Tier 1 exact match cache
			semantic_cache: Tier 2 session semantic cache
			stats: Distributed statistics tracker
			enabled: Master switch — controls Tier 1 (default: True)
			tier2_enabled: Feature flag for Tier 2 semantic search (default: False)
		"""
		self.exact=exact_cache
		self.semantic=semantic_cache
		self.stats=stats
		self.enabled=enabled
		self.tier2_enabled=tier2_enabled
		self.tier2_requires_policy_opt_in=tier2_requires_policy_opt_in
	
	async def get(self, request: Any, scope: CacheScope) -> Optional[Dict[str, Any]]:
		"""
		Look up query in Tier 1, then Tier 2.

		Args:
			request: Request object containing the query
			scope: Cache scope (business + session)

		Returns:
			Cached response dict with cache_tier indicator, or None
		"""
		if not self.enabled:
			logger.debug("TieredResponseCache disabled — skipping lookup",
						business_id=scope.business_id, session_id=scope.session_id)
			return None
		
		start=time.time()
		
		# ── Tier 1: Exact Match (Dedup) ─────────────────────────
		result=await self.exact.get(request.query, scope)
		if result:
			result["cache_tier"]="exact"
			elapsed_ms=(time.time() - start) * 1000
			await self.stats.record_hit("exact", scope.business_id)
			logger.debug("Tier 1 (exact) cache hit",
						   business_id=scope.business_id, session_id=scope.session_id,
						   elapsed_ms=round(elapsed_ms, 1))
			return result
		
		# ── Tier 2: Session Semantic Match ───────────────────────
		logger.debug("Tier 1 miss — evaluating Tier 2 eligibility",
					business_id=scope.business_id, session_id=scope.session_id,
					tier2_enabled=self.tier2_enabled)
		
		if self.tier2_enabled:
			from context_engine.cache.response.eligibility import is_cacheable as _is_cacheable
			if self.tier2_requires_policy_opt_in and not self._semantic_policy_opted_in(request):
				logger.debug("Tier 2 skipped — request did not opt in to semantic response cache",
							business_id=scope.business_id, session_id=scope.session_id,
							**query_log_meta(request.query))
				cacheable = False
			elif not getattr(request, "session_id", None):
				logger.debug("Tier 2 skipped — no concrete session_id on request",
							business_id=scope.business_id, session_id=scope.session_id,
							**query_log_meta(request.query))
				cacheable = False
			else:
				cacheable = _is_cacheable(request, session_has_history=True)
			logger.debug("Tier 2 eligibility check",
						business_id=scope.business_id, session_id=scope.session_id,
						**query_log_meta(request.query), is_cacheable=cacheable)
			
			if cacheable:
				result=await self.semantic.get(request, scope)
				if result:
					result["cache_tier"]="semantic"
					elapsed_ms=(time.time() - start) * 1000
					await self.stats.record_hit("semantic", scope.business_id)
					logger.debug("Tier 2 (semantic) cache hit",
							 business_id=scope.business_id, session_id=scope.session_id,
							 elapsed_ms=round(elapsed_ms, 1))
					return result
				else:
					logger.debug("Tier 2 (semantic) cache miss — no match above threshold",
								business_id=scope.business_id, session_id=scope.session_id,
								**query_log_meta(request.query))
			else:
				logger.debug("Tier 2 skipped — query not eligible",
							business_id=scope.business_id, session_id=scope.session_id,
							**query_log_meta(request.query))
		else:
			logger.debug("Tier 2 disabled by feature flag",
						business_id=scope.business_id, session_id=scope.session_id)
		
		# ── Miss ─────────────────────────────────────────────────
		elapsed_ms=(time.time() - start) * 1000
		await self.stats.record_miss(scope.business_id)
		logger.debug("Cache miss (all tiers)",
					business_id=scope.business_id, session_id=scope.session_id,
					elapsed_ms=round(elapsed_ms, 1))
		return None
	
	async def set(self, request: Any, scope: CacheScope, response: str, response_mode: str = None,
				  metadata: Optional[Dict[str, Any]] = None, ttl: Optional[int] = None,
				  tool_results: Optional[Any] = None,
				  context_strategy: Optional[Dict[str, Any]] = None) -> None:
		"""
		Write response to both tiers.

		Args:
			request: User request
			scope: Cache scope
			response: LLM response text
			response_mode: Response format mode
			metadata: Optional metadata
			ttl: Optional TTL override
			tool_results: Execution results attached
		"""
		if not self.enabled:
			return
		context_strategy = cache_safe_context_strategy(context_strategy)
		tool_results = cache_safe_tool_results(tool_results or [], response or "")
		
		# Write to Tier 1 (exact dedup)
		cache_data={
			"response": response,
			"response_mode": response_mode,
			"tool_results": tool_results,
			"context_strategy": context_strategy,
			"request_signature": scope.response_signature.signature_hash,
		}
		await self.exact.set(request.query, scope, cache_data, ttl=ttl)
		
		# Write to Tier 2 (semantic) — only if feature flag is on and it's eligible
		if (
			self.tier2_enabled
			and (
				not self.tier2_requires_policy_opt_in
				or self._semantic_policy_opted_in(request)
			)
			and getattr(request, "session_id", None)
			and is_cacheable(request, session_has_history=True)
		):
			payload = {
				"response": response,
				"response_mode": response_mode,
				"tool_results": tool_results,
				"context_strategy": context_strategy,
			}
			await self.semantic.set_payload(request, scope, payload)
	
	async def invalidate_business(self, business_id: str) -> Dict[str, int]:
		"""
		Invalidate all cache entries for a business across both tiers.

		Args:
			business_id: Business identifier

		Returns:
			Dict with count of deleted entries per tier
		"""
		exact_count=await self.exact.invalidate_business(business_id)
		semantic_count=await self.semantic.invalidate_business(business_id)
		logger.debug(f"Invalidated cache for business {business_id}: "
					f"exact={exact_count}, semantic={semantic_count}")
		return {"exact": exact_count, "semantic": semantic_count}

	async def invalidate_session(self, session_id: str) -> Dict[str, int]:
		"""Invalidate response-cache entries for one session across both tiers."""
		exact_count=await self.exact.invalidate_session(session_id)
		semantic_count=await self.semantic.invalidate_session(session_id)
		logger.debug(f"Invalidated cache for session {session_id}: "
					f"exact={exact_count}, semantic={semantic_count}")
		return {"exact": exact_count, "semantic": semantic_count}
	
	async def get_stats(self) -> Dict[str, Any]:
		"""Get combined cache statistics."""
		stats=await self.stats.get_global_stats()
		stats["enabled"]=self.enabled
		stats["tier2_enabled"]=self.tier2_enabled
		stats["tier2_available"]=self.tier2_enabled and self.semantic.is_available
		stats["tier2_requires_policy_opt_in"]=self.tier2_requires_policy_opt_in
		return stats
	
	async def clear(self) -> bool:
		"""Clear all entries from Tier 1."""
		t1=await self.exact.clear()
		await self.stats.reset()
		return t1

	@staticmethod
	def _semantic_policy_opted_in(request: Any) -> bool:
		metadata = getattr(request, "metadata", None) or {}
		policy = metadata.get("execution_policy") if isinstance(metadata, dict) else {}
		if isinstance(policy, dict) and policy.get("allow_semantic_response_cache") is True:
			return True
		if isinstance(metadata, dict) and metadata.get("allow_semantic_response_cache") is True:
			return True
		return False
