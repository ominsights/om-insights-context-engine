# context_engine/cache/cache_scope.py
"""
Cache Scope — deterministic scope key for multi-tenant cache isolation.

Layer 2 response-cache scope: business_id + user_id + session_id + response signature.
This is intentionally minimal. The exact response-cache tier catches page
refreshes, double-submits, and browser back/forward — it is not an intelligence
layer. The intelligence lives in retrieval/tool execution and prompt assembly.

Previous design included tool_signature and doc_signature in the scope,
but those are almost always empty at cache-check time (user rarely selects
tools/documents explicitly). The over-scoped key produced near-zero hit rates.

Multi-tenant safety: business_id ensures no cross-business data leakage.
User scoping: prevents cross-user cache hits when two users share a business.
Session scoping: prevents stale responses from a different conversation context.
"""

from dataclasses import dataclass, field

from context_engine.cache.core.request_execution_signature import RequestExecutionSignature
from context_engine.models.request import Request


@dataclass(frozen=True)
class CacheScope:
	"""
	Immutable scope key for dedup cache isolation.

	Two requests produce the same scope only when they share
	business, user, session, and response-affecting context. This is correct for dedup
	because the same user in the same session asking the same
	question should get the same response (page refresh scenario).
	"""

	business_id: str
	user_id: str
	session_id: str
	response_signature: RequestExecutionSignature=field(default_factory=lambda:
		RequestExecutionSignature.from_components({"response_mode": "auto"}))

	@classmethod
	def from_request(cls, request: Request) -> "CacheScope":
		"""
		Build scope from a Context Engine request.

		Args:
			request: Incoming Context Engine request

		Returns:
			Frozen CacheScope instance
		"""
		business_id = str(request.business_id or "").strip()
		user_id = str(request.user_id or "").strip()
		session_id = str(request.session_id or "").strip()
		if not business_id:
			raise ValueError("CacheScope requires a concrete business_id")
		if not user_id:
			raise ValueError("CacheScope requires a concrete user_id")
		if not session_id:
			raise ValueError("CacheScope requires a concrete session_id")
		return cls(
			business_id=business_id,
			user_id=user_id,
			session_id=session_id,
			response_signature=RequestExecutionSignature.for_response_cache(request),
		)

	@property
	def scope_key(self) -> str:
		"""Deterministic string for cache key construction."""
		return f"{self.business_id}:{self.user_id}:{self.session_id}:{self.response_signature.key_suffix}"

	@property
	def tag_safe_scope_key(self) -> str:
		"""
		Scope key safe for Redis Search TAG fields.

		Uses double-underscore delimiter to avoid collision with single
		underscores in business IDs (e.g., kumar_law_firm).
		"""
		return f"{self.business_id}__{self.user_id}__{self.session_id}__{self.response_signature.key_suffix}"
