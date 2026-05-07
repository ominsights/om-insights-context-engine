# context_engine/cache/cache_interceptor.py
"""
Cache Interceptor — Three-layer caching architecture for the Context Engine.

Layer 0: Provider Prefix Cache (automatic — OpenAI/Anthropic handle it)
  → Handled by message ordering in MessageBuilder, not here.

Layer 1: Retrieval Cache (tool result caching in MCPToolCache)
  → Handled inside ToolInvoker during Phase 1c, not here.

Layer 2: Dedup Guard (this interceptor)
  → Catches page refreshes, double-submits, browser back/forward.
  → Session-scoped, 3-minute TTL, exact match only.

Design principles:
- Cache is a performance optimization, not a reliability layer.
- On cache failure: skip cache, hit LLM (never return stale/approximate answers).
- Professionals make legal/financial decisions — wrong answers are worse than slow.
- When disabled, acts as a transparent passthrough with zero overhead.
- Dedup guard is the ONLY layer that skips the full pipeline.
  Layer 0 and Layer 1 reduce cost/latency within the pipeline, not around it.
"""

import asyncio
import time
from typing import Any, Dict, List, Optional

from context_engine.cache.core.cache_scope import CacheScope
from context_engine.cache.dedup.tiered_cache import TieredCache
from context_engine.core.interfaces import PostTurnHookProtocol
from context_engine.models.context_strategy import ContextStrategyTrace
from context_engine.models.grounding import GroundingAction, GroundingGuardResult, GroundingMode
from context_engine.models.mcp_response import (
	CacheMetadata,
	CEResponseData,
	InternalResponseBundle,
	TokenUsageSummary,
	build_structured_data,
	extract_source_refs,
	extract_tools_used,
)
from context_engine.models.request import Request
from context_engine.service.context_engine_service import ContextEngineService
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("cache-interceptor")

# Heuristic phrases indicating a tool failure / fallback response.
# These should NOT be cached — they'd poison the cache with unhelpful answers.
_FALLBACK_PHRASES = (
	"please upload", "please ensure that the documents", "please provide",
	"i will need to review", "could not find a relevant document", "unable to access",
	"i need to analyze the specific document",
)


class CacheInterceptor:
	"""
	Wraps ContextEngineService with Layer 2 dedup guard.

	On any cache error, falls through to the real service — never returns
	degraded answers.

	When ``enabled=False``, acts as a zero-overhead passthrough.
	"""

	def __init__(
		self,
		service: ContextEngineService,
		tiered_cache: Optional[TieredCache] = None,
		enabled: bool = True,
		session_memory_store: Optional[Any] = None,
		post_turn_hooks: Optional[List[PostTurnHookProtocol]] = None,
		post_turn_hook_timeout_seconds: float = 5.0,
	):
		self.service = service
		self.cache = tiered_cache
		self.enabled = enabled and tiered_cache is not None
		self._session_store = session_memory_store
		self.post_turn_hooks=list(post_turn_hooks or [])
		self.post_turn_hook_timeout_seconds=max(0.1, float(post_turn_hook_timeout_seconds or 5.0))

		if not self.enabled:
			logger.info("Cache DISABLED — passthrough mode (zero overhead)")
		else:
			logger.info("Cache enabled (Layer 2: dedup + session semantic)")

	async def process_request(self, request: Request, trace_id: str = None) -> InternalResponseBundle:
		"""Process request with dedup guard check."""
		trace_id = trace_id or "unknown"
		interceptor_warnings = []

		# ── PASSTHROUGH MODE (cache disabled) ────────────────────
		if not self.enabled:
			service_start = time.time()
			result = await self.service.process_request(request, trace_id)
			service_time = time.time() - service_start
			result.public.cache = CacheMetadata(
				hit=False,
				tier=None,
				check_time_ms=0.0,
				service_time_ms=service_time * 1000,
			)
			self._merge_cache_strategy(result.public, cache_hit=False, cache_tier=None)
			result.public.execution_warnings = list(result.public.execution_warnings or [])
			return result

		# ── CACHE-ENABLED MODE ───────────────────────────────────
		scope = CacheScope.from_request(request)
		cache_check_time = 0.0

		# Allow per-request cache bypass via execution policy or legacy metadata flag
		policy_raw = (request.metadata or {}).get("execution_policy")
		if isinstance(policy_raw, dict) and policy_raw.get("skip_cache"):
			skip_cache = True
		else:
			skip_cache = (request.metadata or {}).get("skip_cache", False)
		if skip_cache:
			logger.info(f"[{trace_id}] Cache bypassed via skip_cache flag")
			interceptor_warnings.append({
				"code": "CACHE_BYPASSED",
				"message": "Cache bypassed via execution policy",
				"stage": "cache_intercept",
				"severity": "info",
			})

		# ── DEDUP CHECK (Layer 2) ────────────────────────────────
		if not skip_cache:
			try:
				# Inject recent user messages for context-aware session cache matching.
				# This is a lightweight Redis read (~1ms) that enables the session cache
				# to distinguish "Tell me more about clause 4.2" from "Tell me more about termination".
				await self._inject_recent_messages(request)

				cache_start = time.time()
				cached = await self.cache.get(request, scope)
				cache_check_time = time.time() - cache_start

				if cached:
					tier = cached.get("cache_tier", "dedup")
					logger.info(
						f"[{trace_id}] Cache hit ({tier}) for business {request.business_id} "
						f"session {request.session_id} "
						f"(check_time: {cache_check_time * 1000:.2f}ms)"
					)
					
					if tier == "exact":
						bundle=InternalResponseBundle(
							public=CEResponseData(
								request_id=getattr(request, "request_id", None),
								trace_id=trace_id,
								response=cached.get("response", ""),
								response_mode=cached.get("response_mode") or "auto",
								structured_data=build_structured_data(
									cached.get("response", ""),
									cached.get("response_mode"),
								),
								tools_used=extract_tools_used(cached.get("tool_results", [])),
								sources=extract_source_refs(cached.get("tool_results", [])),
								token_usage=TokenUsageSummary(),
								context_strategy=self._cache_context_strategy(
									cache_tier=tier,
									cache_hit=True,
									base=cached.get("context_strategy"),
									request=request,
									cached=cached,
								),
								execution_warnings=[],
								debug_logs=["Exact cache hit - full pipeline skipped"] if request.debug else [],
								cache=CacheMetadata(
									hit=True,
									tier=tier,
									check_time_ms=cache_check_time * 1000,
									service_time_ms=0.0,
								),
							),
							tool_messages=[],
						)
						self._schedule_cache_hit_hooks(
							request=request,
							trace_id=trace_id,
							tier=tier,
							cached=cached,
							response=bundle.public,
						)
						return bundle
					elif tier == "semantic":
						# Pass through to service with payload attached so it bypasses Phase 1
						if getattr(request, "metadata", None) is None:
							request.metadata = {}
						request.metadata["session_cache_payload"] = cached
						# Do not return here! Let ContextEngineService run Phase 2 and 3.

				logger.debug(
					f"[{trace_id}] Dedup miss for business {request.business_id} "
					f"(check_time: {cache_check_time * 1000:.2f}ms)"
				)

			except Exception as e:
				logger.warning(f"[{trace_id}] Cache read failed, skipping: {e}")
				interceptor_warnings.append({
					"code": "CACHE_BYPASSED",
					"message": f"Cache read failed: {e}",
					"stage": "cache_intercept",
					"severity": "warning",
				})

		# ── SERVICE CALL (full pipeline) ─────────────────────────
		service_start = time.time()
		result = await self.service.process_request(request, trace_id)
		service_time = time.time() - service_start
		
		# Did it use semantic cache?
		cache_tier = None
		cache_hit = False
		if request.metadata and request.metadata.get("session_cache_payload"):
			cache_tier = "semantic"
			cache_hit = True

		# ── DEDUP WRITE (fire-and-forget, never blocks response) ──
		if self._should_cache(result) and not cache_hit:
			policy_raw = (request.metadata or {}).get("execution_policy")
			cache_write_allowed = True
			if isinstance(policy_raw, dict):
				cache_write_allowed = policy_raw.get("cache_write", True)

			if not cache_write_allowed:
				logger.info(f"[{trace_id}] Cache write skipped via execution policy")
			else:
				raw_tool_results = result.tool_messages
				ai_response = result.public.response
				response_mode = result.public.response_mode

				async def _write_cache():
					try:
						scored_tool_results = self._score_tool_results(raw_tool_results, ai_response)
						await self.cache.set(
							request=request,
							scope=scope,
							response=ai_response,
							response_mode=response_mode,
							tool_results=scored_tool_results,
							context_strategy=result.public.context_strategy,
							grounding_guard_result=(
								result.grounding_guard_result
								or self._grounding_guard_result_from_strategy(result.public.context_strategy)
							),
							metadata={
								"business_id": request.business_id,
								"session_id": request.session_id,
								"trace_id": trace_id,
								"service_time": service_time,
							},
						)
					except Exception as e:
						logger.warning(f"[{trace_id}] Cache write failed: {e}")

				asyncio.create_task(_write_cache())

		# Add cache metadata to result
		result.public.cache = CacheMetadata(
			hit=cache_hit,
			tier=cache_tier,
			check_time_ms=cache_check_time * 1000,
			service_time_ms=service_time * 1000,
		)
		self._merge_cache_strategy(result.public, cache_hit=cache_hit, cache_tier=cache_tier)

		# Merge interceptor warnings into service warnings
		if interceptor_warnings:
			existing = list(result.public.execution_warnings or [])
			result.public.execution_warnings = interceptor_warnings + existing

		return result

	@staticmethod
	def _cache_context_strategy(*, cache_tier: str, cache_hit: bool,
								base: Optional[Dict[str, Any]] = None,
								request: Optional[Request] = None,
								cached: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
		trace=ContextStrategyTrace(**base) if isinstance(base, dict) else ContextStrategyTrace()
		trace.mark_actual(cache_hit=cache_hit, cache_tier=cache_tier, tools_skipped=True)
		grounding_result=CacheInterceptor._cached_grounding_guard_result(cached or {}, request=request)
		if grounding_result:
			trace.mark_actual(
				grounding_mode=grounding_result.grounding_mode.value,
				grounding_passed=grounding_result.grounding_passed,
				grounding_action=grounding_result.grounding_action.value,
				grounding_reason=grounding_result.grounding_reason,
				guard_schema_version=grounding_result.guard_schema_version,
			)
		return trace.to_response_dict()

	@staticmethod
	def _merge_cache_strategy(result: CEResponseData, *, cache_hit: bool, cache_tier: Optional[str]) -> None:
		"""Attach cache facts to an existing response-safe context strategy."""
		raw=result.context_strategy
		if isinstance(raw, dict):
			trace=ContextStrategyTrace(**raw)
		else:
			trace=ContextStrategyTrace()
		trace.mark_actual(cache_hit=cache_hit, cache_tier=cache_tier)
		if cache_hit:
			trace.mark_actual(tools_skipped=True)
		result.context_strategy=trace.to_response_dict()

	def _schedule_cache_hit_hooks(self, *, request: Request, trace_id: str, tier: str,
								  cached: Dict[str, Any], response: CEResponseData) -> None:
		"""Dispatch lightweight hook events for cache hits that bypass the service."""
		if not self.post_turn_hooks:
			return
		payload=self._build_cache_hit_hook_payload(
			request=request,
			trace_id=trace_id,
			tier=tier,
			cached=cached,
			response=response,
		)
		asyncio.create_task(
			self._run_cache_hit_hooks(payload=payload),
			name=f"cache-hit-hooks:{request.request_id}",
		)

	def _build_cache_hit_hook_payload(self, *, request: Request, trace_id: str, tier: str,
									  cached: Dict[str, Any], response: CEResponseData) -> Dict[str, Any]:
		tool_results=list(cached.get("tool_results", []) or [])
		return {
			"event_name": "cache_hit_served",
			"request_id": request.request_id,
			"trace_id": trace_id,
			"business_id": request.business_id,
			"session_id": request.session_id,
			"conversation_id": request.conversation_id,
			"user_id": request.user_id,
			"query": request.query,
			"response_text": response.response,
			"response_mode": response.response_mode,
			"cache_tier": tier,
			"filters": dict(request.filters or {}),
			"active_tools": list(request.active_tools or []),
			"context_strategy": dict(response.context_strategy or {}),
			"grounding_guard_result": self._cached_grounding_guard_result(
				cached,
				request=request,
			).model_dump(mode="json"),
			"tool_results": tool_results,
			"tool_result_count": len(tool_results),
		}

	@staticmethod
	def _cached_grounding_guard_result(cached: Dict[str, Any], *, request: Optional[Request]) -> GroundingGuardResult:
		explicit=cached.get("grounding_guard_result")
		if isinstance(explicit, GroundingGuardResult):
			return explicit
		if isinstance(explicit, dict):
			try:
				return GroundingGuardResult(**explicit)
			except Exception:
				pass
		from_strategy=CacheInterceptor._grounding_guard_result_from_strategy(cached.get("context_strategy"))
		if from_strategy:
			try:
				return GroundingGuardResult(**from_strategy)
			except Exception:
				pass
		return GroundingGuardResult(
			grounding_mode=CacheInterceptor._grounding_mode_for_request(request),
			grounding_passed=False,
			grounding_action=GroundingAction.WOULD_REVALIDATE_CACHE,
			grounding_reason="cache_entry_missing_guard_metadata",
		)

	@staticmethod
	def _grounding_guard_result_from_strategy(context_strategy: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
		if not isinstance(context_strategy, dict):
			return None
		actual=context_strategy.get("actual") or {}
		required=("grounding_mode", "grounding_passed", "grounding_action", "grounding_reason", "guard_schema_version")
		if not isinstance(actual, dict) or not all(actual.get(key) is not None for key in required):
			return None
		return {
			"grounding_mode": actual.get("grounding_mode"),
			"grounding_passed": actual.get("grounding_passed"),
			"grounding_action": actual.get("grounding_action"),
			"grounding_reason": actual.get("grounding_reason"),
			"guard_schema_version": actual.get("guard_schema_version"),
		}

	@staticmethod
	def _grounding_mode_for_request(request: Optional[Request]) -> GroundingMode:
		filters=dict(getattr(request, "filters", None) or {}) if request else {}
		if any(filters.get(key) for key in ("document_id", "document_ids", "project_id")):
			return GroundingMode.DOCUMENT_GROUNDED
		return GroundingMode.GENERAL_REASONING

	async def _run_cache_hit_hooks(self, *, payload: Dict[str, Any]) -> None:
		results=await asyncio.gather(
			*[self._run_cache_hit_hook(hook=hook, payload=payload) for hook in self.post_turn_hooks],
			return_exceptions=True,
		)
		succeeded=sum(1 for ok in results if ok is True)
		logger.info(
			"Cache-hit hook dispatch complete",
			event="cache_hit_hooks_complete",
			request_id=payload.get("request_id"),
			business_id=payload.get("business_id"),
			session_id=payload.get("session_id"),
			succeeded=succeeded,
			failed=len(results) - succeeded,
		)

	async def _run_cache_hit_hook(self, *, hook: PostTurnHookProtocol, payload: Dict[str, Any]) -> bool:
		hook_name=hook.__class__.__name__
		try:
			await asyncio.wait_for(
				hook.handle(event_name="cache_hit_served", payload=dict(payload)),
				timeout=self.post_turn_hook_timeout_seconds,
			)
			return True
		except Exception as e:
			logger.warning(
				f"Cache-hit hook failed: {hook_name}: {e}",
				event="cache_hit_hook_failed",
				hook=hook_name,
				request_id=payload.get("request_id"),
				business_id=payload.get("business_id"),
				session_id=payload.get("session_id"),
				error_type=type(e).__name__,
			)
			return False

	async def _inject_recent_messages(self, request: Request) -> None:
		"""
		Inject recent user messages into request.metadata for context-aware session cache.

		Reads the last 2 user messages from Redis session memory (~1ms).
		If Redis is unavailable or session is empty, silently skips — the session
		cache falls back to query-only matching (less accurate but still functional).
		"""
		if not self._session_store or not request.session_id:
			return
		try:
			import asyncio
			context = await asyncio.to_thread(
				self._session_store.load_context,
				business_id=request.business_id,
				session_id=request.session_id,
				user_id=request.user_id,
			)
			if context and hasattr(context, "history"):
				user_msgs = [
					msg.content
					for msg in (context.history or [])
					if getattr(msg, "role", "") == "user"
				]
				if user_msgs:
					if not request.metadata:
						request.metadata = {}
					request.metadata["recent_user_messages"] = user_msgs[-2:]
		except Exception as e:
			# Non-critical — session cache falls back to query-only matching
			logger.debug(f"Could not inject recent messages for session cache: {e}")

	@staticmethod
	def _should_cache(result: InternalResponseBundle) -> bool:
		"""
		Determine if a response should be cached in the dedup guard.

		Skips caching for:
		- Missing or empty responses
		- Tool execution failures
		- Fallback responses that ask user to upload/provide documents
		"""
		if not result or not getattr(result, "public", None):
			return False
		public=result.public
		if getattr(public, "tool_error", False):
			return False

		response_lower = (public.response or "").lower()
		for phrase in _FALLBACK_PHRASES:
			if phrase in response_lower:
				logger.debug(f"Cache interceptor: skip caching — fallback phrase: {phrase}")
				return False

		return True

	@staticmethod
	def _score_tool_results(tool_results: list, response_text: str) -> list:
		"""
		Score chunks by citation overlap with the LLM response.
		Converts ToolMessage objects (or dicts) into pure dicts with citation metadata.
		"""
		if not tool_results:
			return []

		import re
		resp_words = set(re.findall(r'\b[a-z]{4,}\b', (response_text or "").lower()))

		scored_results = []
		for m in tool_results:
			# Extract content from various object types
			content_str = ""
			d = {}

			# LangChain ToolMessage — the primary type from the pipeline
			if hasattr(m, "content") and hasattr(m, "tool_call_id"):
				content_str = getattr(m, "content", "") or ""
				d = {
					"content": content_str,
					"tool_name": getattr(m, "name", ""),
					"tool_call_id": getattr(m, "tool_call_id", ""),
				}
			elif isinstance(m, dict):
				content_str = str(m.get("content", m.get("data", "")))
				d = dict(m)
			else:
				content_str = str(m)
				d = {"content": content_str}

			# Overlap calculation
			chunk_words = set(re.findall(r'\b[a-z]{4,}\b', content_str.lower()))
			overlap = len(resp_words & chunk_words)

			# Heuristic: >= 4 substantive overlapping words = cited chunk
			d["cited"] = overlap >= 4
			d["citation_score"] = 1 if overlap >= 4 else 0

			scored_results.append(d)

		return scored_results

	async def invalidate_session(self, session_id: str) -> bool:
		"""Invalidate cache entries for a session."""
		if not self.enabled or not self.cache:
			return False
		result = await self.cache.invalidate_business(session_id)
		return bool(result)

	async def invalidate_business(self, business_id: str) -> bool:
		"""Invalidate all cache entries for a business across both tiers."""
		if not self.enabled or not self.cache:
			return False
		logger.info(f"Invalidating cache for business {business_id}")
		result = await self.cache.invalidate_business(business_id)
		return bool(result)

	async def get_cache_stats(self) -> Dict:
		"""Get cache statistics."""
		if not self.enabled or not self.cache:
			return {"enabled": False}
		return await self.cache.get_stats()
