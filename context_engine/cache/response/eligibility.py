# context_engine/cache/response/eligibility.py
"""
Cache Eligibility Rules for Session Semantic Cache.
Determines if a query should bypass the semantic cache.
"""

import re
from context_engine.models.request import Request
from context_engine.observability.safe_payloads import query_log_meta, text_log_meta
from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("session-cache.eligibility")


def is_cacheable(request: Request, session_has_history: bool) -> bool:
	"""
	Check if a query is eligible for semantic caching.
	
	Args:
		request: The incoming request containing the query
		session_has_history: Whether the session has prior messages
		
	Returns:
		bool: True if eligible, False if cache should be bypassed
	"""
	query_lower = request.query.lower()

	# 1. First query in a session — nothing to match against
	if not session_has_history:
		logger.debug("Eligibility: rejected — no session history (cold session)",
						 session_id=getattr(request, 'session_id', 'unknown'),
						 **query_log_meta(request.query))
		return False
		
	# 2. Execution policy explicit bypass
	policy = request.metadata.get("execution_policy", {}) if getattr(request, "metadata", None) else {}
	if getattr(request, "metadata", None) and request.metadata.get("skip_cache"):
		logger.debug("Eligibility: rejected — skip_cache flag set in metadata",
					 session_id=getattr(request, 'session_id', 'unknown'))
		return False
	if isinstance(policy, dict) and policy.get("skip_cache"):
		logger.debug("Eligibility: rejected — skip_cache in execution_policy",
					 session_id=getattr(request, 'session_id', 'unknown'))
		return False

	# 3. Mutation queries — never cache state modifications
	# Only match when these words appear as VERBS at the start of the query
	# (imperative form), not when they appear as nouns/adjectives in analytical queries.
	# "Delete this document" → uncacheable. "What changes were made?" → cacheable.
	mutation_starters = ["delete ", "remove ", "update ", "create ", "insert ", "modify "]
	for starter in mutation_starters:
		if query_lower.startswith(starter):
			logger.debug("Eligibility: rejected — mutation verb detected",
						 session_id=getattr(request, 'session_id', 'unknown'),
						 **query_log_meta(request.query), trigger=starter.strip())
			return False
		
	# 4. Explicit freshness requirements — never cache
	freshness_keywords = ["latest", "newest", "current", "today", "now"]
	for kw in freshness_keywords:
		if kw in query_lower:
			logger.debug("Eligibility: rejected — freshness keyword detected",
						 session_id=getattr(request, 'session_id', 'unknown'),
						 **query_log_meta(request.query), trigger=kw)
			return False
		
	logger.debug("Eligibility: approved — query is cacheable",
				 session_id=getattr(request, 'session_id', 'unknown'),
				 **query_log_meta(request.query))
	return True


def extract_hard_constraints(text: str) -> set:
	"""
	Extract structural constraints from text that vector embeddings often ignore:
	1. Numbers and decimals (e.g., "4", "4.2", "2024")
	2. Acronyms (e.g., "MSA", "NDA")
	3. Alphanumeric IDs (e.g., "Q1", "v2", "ISO9001")
	"""
	if not text:
		return set()
		
	constraints = set()
	
	# 1. Numbers (integers and decimals) e.g., 4, 4.2
	constraints.update(re.findall(r'\b\d+(?:\.\d+)?\b', text))
	
	# 2. Acronyms (2 or more uppercase letters) e.g., MSA
	constraints.update(re.findall(r'\b[A-Z]{2,}\b', text))
	
	# 3. Alphanumeric identifiers (letters+numbers mixed) e.g., Q1, V2
	constraints.update(re.findall(r'\b(?:[A-Za-z]+\d+[A-Za-z0-9]*|\d+[A-Za-z]+[A-Za-z0-9]*)\b', text))
	
	return {c.upper() for c in constraints}

def is_safe_semantic_match(new_query: str, cached_query: str) -> bool:
	"""
	Prevent "Entity Swapping" false positives in semantic search.
	
	If the new query introduces a highly specific constraint (number/acronym/ID) 
	that was NOT present in the cached query, it is unsafe to reuse the 
	cached context, even if the underlying embeddings are >0.90 similar.
	
	No exceptions for general queries — specific queries must NEVER piggy-back
	off generic searches. "What about clause 4.2?" must not reuse chunks from
	"Tell me about the contract" because clause 4.2 may not be in those chunks.
	"""
	new_constraints = extract_hard_constraints(new_query)
	
	# If no strict entities in the new query, safe to match
	if not new_constraints:
		logger.debug("Guardrail: safe — no hard constraints in new query",
					 **text_log_meta("new_query", new_query))
		return True
		
	cached_constraints = extract_hard_constraints(cached_query)
	unsupported_constraints = new_constraints - cached_constraints
	
	# If the user asks for a new specific entity/number absent from the cached turn, reject.
	if unsupported_constraints:
		logger.debug("Guardrail: rejected — new hard entities not in cached query",
					 **text_log_meta("new_query", new_query),
					 **text_log_meta("cached_query", cached_query),
					 new_constraints=sorted(new_constraints),
					 unsupported=sorted(unsupported_constraints))
		return False
		
	logger.debug("Guardrail: safe — all hard constraints covered by cached query",
				 **text_log_meta("new_query", new_query), new_constraints=sorted(new_constraints))
	return True


def is_safe_semantic_match_against_constraints(new_query: str, cached_constraints: set) -> bool:
	"""Same lexical guard as is_safe_semantic_match, using stored constraints instead of raw cached text."""
	new_constraints = extract_hard_constraints(new_query)
	if not new_constraints:
		logger.debug("Guardrail: safe — no hard constraints in new query",
					 **text_log_meta("new_query", new_query))
		return True

	normalized_cached = {str(c).upper() for c in (cached_constraints or set())}
	unsupported_constraints = new_constraints - normalized_cached
	if unsupported_constraints:
		logger.debug("Guardrail: rejected — new hard entities not in cached constraints",
					 **text_log_meta("new_query", new_query),
					 cached_constraint_count=len(normalized_cached),
					 new_constraints=sorted(new_constraints),
					 unsupported=sorted(unsupported_constraints))
		return False

	logger.debug("Guardrail: safe — all hard constraints covered by cached constraints",
				 **text_log_meta("new_query", new_query), new_constraints=sorted(new_constraints))
	return True
