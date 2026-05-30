"""
Configuration validation for the Context Engine.

Extends BaseConfigValidator with CE-specific required keys,
defaults, numeric ranges, and MCP server validation.
"""

from typing import Any, Dict

from context_engine.exceptions.configuration import ConfigurationError
from shared_layer.config import BaseConfigValidator
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("config-validator")


class ConfigValidator(BaseConfigValidator):
	"""
	Context Engine configuration validator.

	Inherits dot-notation access, required key checks, defaults,
	and numeric range validation from BaseConfigValidator.
	Adds MCP server structure validation.
	"""

	REQUIRED_KEYS=[
		"mongo.uri",
		"mongo.db_name",
		"mongo.session_checkpoint_collection_name",
		"mcp.servers",
		"llm.model",
	]

	# YAML shape required by DI providers. These paths must exist even when a
	# local value is intentionally empty (for example API keys injected by env).
	STRUCTURAL_REQUIRED_KEYS=[
		"llm.model", "llm.temperature", "llm.timeout_seconds", "llm.api_key",
		"llm.tier_timeouts.fast", "llm.tier_timeouts.standard", "llm.tier_timeouts.strong",
		"llm.provider", "llm.bedrock_model_id", "llm.bedrock_region",
		"llm.roles.fast.provider", "llm.roles.fast.model", "llm.roles.fast.temperature",
		"llm.roles.strong.provider", "llm.roles.strong.model", "llm.roles.strong.temperature",
		"llm.roles.refinement.provider", "llm.roles.refinement.model", "llm.roles.refinement.temperature",
		"llm.roles.summarization.provider", "llm.roles.summarization.model",
		"llm.roles.summarization.temperature",
		"session_memory.use_inmemory_store", "session_memory.ttl_seconds", "session_memory.max_messages",
		"record_context_memory.enabled", "record_context_memory.use_inmemory_store",
		"record_context_memory.ttl_seconds", "record_context_memory.max_payload_chars",
		"redis.host", "redis.port", "redis.use_tls", "redis.socket_connect_timeout",
		"redis.socket_timeout", "redis.decode_responses",
		"elasticache.endpoint", "elasticache.port", "elasticache.use_tls",
		"memory.max_token_limit", "memory.rollup_every_n_turns", "memory.keep_last_messages",
		"memory.compression_enabled", "memory.compression_threshold", "memory.compression_target",
		"memory.compression_keep_recent", "memory.max_summary_tokens",
		"memory.adaptive_summary.enabled", "memory.adaptive_summary.turn_tiers",
		"memory.adaptive_summary.hard_cap_tokens",
		"memory.summary_update_every_n_turns", "memory.mongo_persist_every_n_turns",
		"memory.mongo_keep_messages", "memory.track_kb_in_summary",
		"post_llm.dispatch_mode", "post_llm.timeout_seconds", "post_llm.max_inflight_tasks",
		"post_llm.kb_usage_timeout_seconds", "post_llm.post_turn_hook_timeout_seconds",
		"post_llm.persistence.max_workers", "post_llm.persistence.session_timeout_seconds",
		"post_llm.persistence.session_checkpoint_timeout_seconds",
		"post_llm.persistence.mongo_retry_attempts",
		"post_llm.persistence.mongo_retry_backoff_seconds",
		"grounding_guard.enabled", "grounding_guard.mode", "grounding_guard.fail_open",
		"grounding_guard.max_evidence_chars", "grounding_guard.max_response_chars_for_checks",
		"semantic_grounding.enabled", "semantic_grounding.mode", "semantic_grounding.require_policy_opt_in",
		"semantic_grounding.timeout_seconds", "semantic_grounding.max_evidence_chars",
		"semantic_grounding.max_answer_chars", "semantic_grounding.max_unsupported_claims",
		"post_turn_learning.enabled", "post_turn_learning.mode",
		"post_turn_learning.timeout_seconds", "post_turn_learning.max_input_chars",
		"post_turn_learning.max_candidates",
		"business_service.url", "business_service.internal_service_api_key",
		"kb.enabled", "kb.resolve_timeout",
		"scope_validation.enabled", "scope_validation.timeout_seconds",
		"kb.default_token_budget", "kb.max_entries_per_request", "kb.auto_apply_token_budget",
		"kb.auto_apply_max_entries",
		"kb_refinement.timeout_seconds", "kb_refinement.min_response_chars",
		"kb_refinement.template_max_tokens", "kb_refinement.evidence_max_tokens",
		"kb_refinement.max_templates", "kb_refinement.max_exemplars", "kb_refinement.max_checklists",
		"prompt.domain_overlays.enabled",
		"context_needs.cross_session.enabled", "context_needs.kb_candidate_detection.enabled",
		"context_plan_refinement.min_confidence", "context_plan_refinement.max_history_messages",
		"context_plan_refinement.timeout_seconds", "context_plan_refinement.max_effective_query_chars",
		"context_loading.cross_session.enabled", "context_loading.cross_session.max_checkpoints",
		"context_strategy.apply_budgets",
		"mongo.uri", "mongo.db_name", "mongo.session_checkpoint_collection_name",
		"mcp.timeout", "mcp.request_deadline_seconds", "mcp.servers",
		"mcp.servers.default.url", "mcp.servers.default.transport",
		"mcp.servers.default.timeout_seconds", "mcp.servers.default.read_timeout_seconds",
		"mcp.tool_discovery.timeout_seconds", "mcp.tool_discovery.cache_ttl_seconds",
		"mcp.tool_discovery.cache_max_entries",
		"mcp.tool_selection.timeout_seconds", "mcp.tool_selection.max_history_messages",
		"mcp.tool_selection.include_summary",
		"mcp.tool_execution.timeout_seconds",
		"mcp.evidence_planning.enabled", "mcp.evidence_planning.optional_llm_enabled",
		"mcp.evidence_planning.timeout_seconds",
		"mcp.evidence_planning.max_provider_calls", "mcp.evidence_planning.default_max_items",
		"mcp.evidence_planning.default_max_tokens", "mcp.evidence_planning.default_timeout_ms",
		"mcp.retrieval_recovery.generation_timeout_seconds",
		"mcp.retrieval_recovery.min_budget_seconds", "mcp.retrieval_recovery.tool_categories",
		"mcp.retrieval_recovery.fallback_tools",
		"mcp.postprocessing.aoss_threshold",
		"mcp.auto_materialization.enabled", "mcp.auto_materialization.max_insertions",
		"mcp.auto_materialization.allowed_side_effects",
		"caching.semantic_cache.enabled", "caching.semantic_cache.tier2_enabled",
		"caching.semantic_cache.similarity_threshold", "caching.semantic_cache.ttl_seconds",
		"caching.semantic_cache.max_entries", "caching.semantic_cache.max_entries_per_scope",
		"caching.semantic_cache.embedding_model", "caching.semantic_cache.hnsw.m",
		"caching.semantic_cache.hnsw.ef_construction", "caching.semantic_cache.hnsw.ef_runtime",
		"caching.session_cache.enabled", "caching.session_cache.require_policy_opt_in",
		"caching.session_cache.similarity_threshold",
		"caching.session_cache.max_entries_per_scope", "caching.session_cache.ttl_seconds",
		"caching.session_cache.context_window",
		"caching.tool_cache.enabled", "caching.tool_cache.semantic_enabled", "caching.tool_cache.default_ttl",
		"caching.tool_cache.similarity_threshold", "caching.tool_cache.max_entries_per_scope",
		"caching.tool_cache.search_tools", "caching.tool_cache.tool_specific_ttl",
		"caching.memory_compression.enabled", "caching.memory_compression.token_threshold",
		"caching.memory_compression.compression_target", "caching.memory_compression.keep_recent_messages",
		"caching.parallel_loading.enabled", "caching.parallel_loading.timeout_seconds",
		"admission_control.enabled", "admission_control.max_concurrent_requests",
		"admission_control.retry_after_seconds", "admission_control.protected_path_prefixes",
		"performance.max_context_tokens", "performance.persistence_timeout_seconds",
		"performance.metrics_retention_hours",
		"observability.min_log_level",
	]

	OPTIONAL_DEFAULTS={"session_memory.use_inmemory_store": True, "session_memory.ttl_seconds": 86400,
					   "session_memory.max_messages": 50, "record_context_memory.enabled": True,
					   "record_context_memory.use_inmemory_store": True,
					   "record_context_memory.ttl_seconds": 86400,
					   "record_context_memory.max_payload_chars": 60000,
					   "mcp.timeout": 24, "llm.temperature": 0.0,
					   "mcp.postprocessing.aoss_threshold": 80.0, }

	# (key_path, min, max, must_be_int)
	NUMERIC_RANGES=[("mcp.timeout", 0, None, False), ("llm.temperature", 0, 2, False),
					("mcp.postprocessing.aoss_threshold", 0, 100, False), ("session_memory.ttl_seconds", 1, None, True),
					("session_memory.max_messages", 1, None, True),
					("record_context_memory.ttl_seconds", 1, None, True),
					("record_context_memory.max_payload_chars", 1000, None, True),
					("memory.adaptive_summary.hard_cap_tokens", 1, None, True),
					("post_turn_learning.timeout_seconds", 0, None, False),
					("post_turn_learning.max_input_chars", 1000, None, True),
					("post_turn_learning.max_candidates", 1, 20, True), ]

	@classmethod
	def _has_nested_key(cls, config: Dict[str, Any], key_path: str) -> bool:
		current: Any=config
		for part in key_path.split("."):
			if not isinstance(current, dict) or part not in current:
				return False
			current=current[part]
		return True

	@classmethod
	def validate_required_paths(cls, config: Dict[str, Any], key_paths: list[str] | None = None) -> None:
		"""Fail fast when YAML shape drifts from DI-referenced config paths."""
		missing=[key for key in (key_paths or cls.STRUCTURAL_REQUIRED_KEYS) if not cls._has_nested_key(config, key)]
		if missing:
			raise ConfigurationError(
				f"Missing required configuration keys: {', '.join(missing)}",
				details={"missing_keys": missing},
			)

	@classmethod
	def validate_mcp_servers(cls, config: Dict[str, Any]) -> None:
		"""Validate MCP server configuration structure."""
		mcp_servers=cls._get_nested_value(config, "mcp.servers")

		if not mcp_servers:
			raise ConfigurationError("MCP servers configuration is missing or empty", config_key="mcp.servers",
									 details={"mcp_servers": mcp_servers}, )

		if not isinstance(mcp_servers, dict):
			raise ConfigurationError("MCP servers configuration must be a dictionary", config_key="mcp.servers",
									 details={"type": type(mcp_servers).__name__}, )

		for server_name, server_config in mcp_servers.items():
			if not isinstance(server_config, dict):
				raise ConfigurationError(f"MCP server '{server_name}' configuration must be a dictionary",
										 config_key=f"mcp.servers.{server_name}",
										 details={"server_name": server_name, "type": type(server_config).__name__}, )

			if "url" not in server_config:
				raise ConfigurationError(f"MCP server '{server_name}' is missing required 'url' field",
										 config_key=f"mcp.servers.{server_name}.url",
										 details={"server_name": server_name}, )

			transport=str(server_config.get("transport") or "http").strip().lower().replace("-", "_")
			if transport not in {"http", "streamable_http"}:
				raise ConfigurationError(f"MCP server '{server_name}' has unsupported transport '{transport}'",
										 config_key=f"mcp.servers.{server_name}.transport",
										 details={"server_name": server_name,
												  "supported": ["http", "streamable_http", "streamable-http"]}, )

	@classmethod
	def validate_all(cls, config: Dict[str, Any]) -> Dict[str, Any]:
		"""Run base validation + MCP server validation.

		Wraps ValueError from base into ConfigurationError for CE.
		"""
		try:
			config=super().validate_all(config, logger)
		except ValueError as e:
			raise ConfigurationError(str(e)) from e
		cls.validate_required_paths(config)

		llm_provider=((cls._get_nested_value(config, "llm.provider") or "openai")).lower()
		llm_api_key=cls._get_nested_value(config, "llm.api_key")
		if llm_provider=="openai" and (llm_api_key is None or (isinstance(llm_api_key, str) and not llm_api_key.strip())):
			raise ConfigurationError("Missing required configuration key: llm.api_key", config_key="llm.api_key")

		# CE-specific: validate MCP server structure
		cls.validate_mcp_servers(config)

		return config
