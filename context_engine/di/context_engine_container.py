# context_engine/di/context_engine_container.py
"""
Context Engine Feature Container.

Extends CoreInfraContainer with Context Engine specific components:
- Phases (PreLLM, LLM, PostLLM)
- MCP client
- Caching (semantic, tool)
- Context Engine service

Architecture:
┌─────────────────────────────────────────────────────────────────────┐
│  CoreInfraContainer (inherited)                                     │
│  ├── config, core, mongo_adapter, session_memory_store              │
│  ├── summary_store, llm                                             │
│  └── async_redis_client, performance_metrics, telemetry             │
├─────────────────────────────────────────────────────────────────────┤
│  ContextEngineContainer (this file)                                 │
│  ├── MCP (tool_cache, mcp_client)                                   │
│  ├── Caching (tiered_cache: exact + semantic)                       │
│  ├── Context Components (context_loader, persistence, prompt)       │
│  ├── Phases (pre_llm, llm, post_llm)                                │
│  └── Service (context_engine_service, cache_interceptor)            │
└─────────────────────────────────────────────────────────────────────┘

To extend further:
    class CustomContainer(ContextEngineContainer):
        # Add custom providers
        custom_service = providers.Singleton(CustomService, ...)
"""

from dependency_injector import containers, providers

from context_engine.cache.dedup.cache_interceptor import CacheInterceptor
# Caching (V2 tiered)
from context_engine.cache.dedup.cache_stats import CacheStats
from context_engine.cache.core.embedding_service import LocalEmbeddingService
from context_engine.cache.dedup.exact_match_cache import ExactMatchCache
from context_engine.cache.tool.mcp_tool_cache import MCPToolCache
from context_engine.cache.session.session_semantic_cache import SessionSemanticCache
from context_engine.cache.core.similarity_evaluator import SimilarityEvaluator
from context_engine.cache.dedup.tiered_cache import TieredCache
from context_engine.config.validator import ConfigValidator
from context_engine.di.core_infra_container import (CoreInfraContainer, validate_core_configuration, )
# MCP
from context_engine.di.mcp_client_container import MCPClientContainer
from context_engine.exceptions.configuration import ConfigurationError
from context_engine.evaluation.event_store import MongoEvalEventStore
from context_engine.evaluation.event_writer import EvalEventWriter
# Fusion (context assembly)
from context_engine.fusion.mcp_context_assembler import DefaultMCPContextAssembler
from context_engine.fusion.message_builder import DefaultMessageBuilder
from context_engine.fusion.context_needs_detector import DeterministicContextNeedsDetector
from context_engine.fusion.context_plan_refiner import ContextPlanRefiner
from context_engine.fusion.active_focus_resolver import ActiveFocusResolver
from context_engine.fusion.prompt_builder import PromptBuilder
from context_engine.fusion.prompt_composer import PromptComposer
from context_engine.fusion.smart_context_manager import SmartContextManager
from context_engine.grounding.default_guard import DefaultAnswerGroundingGuard
from context_engine.grounding.evidence_extractor import GroundingEvidenceExtractor
from context_engine.grounding.mode_deriver import GroundingModeDeriver
# Context components
from context_engine.memory.context_loading.context_loader import ContextLoader
from context_engine.memory.kb_context_loader import KBContextLoader
from context_engine.memory.context_loading.parallel_context_loader import ParallelContextLoader
from context_engine.memory.persistence.persistence_coordinator import PersistenceCoordinator
from context_engine.phases.kb_refinement import KBRefinementPhase
from context_engine.phases.kb_refinement.style_extractor import StyleExtractor
from context_engine.phases.llm import DefaultLLMPhase
from context_engine.phases.llm.model_selector import DefaultModelSelector
from context_engine.phases.post_llm import DefaultPostLLMPhase
# Phases
from context_engine.phases.pre_llm import DefaultPreLLMPhase
# Service
from context_engine.service.context_engine_service import ContextEngineService
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine")


def _get_config_value(config, path: str, default=None):
	"""Resolve nested config values from either DI Configuration or plain dicts."""
	if isinstance(config, dict):
		value = config
		for part in path.split("."):
			if not isinstance(value, dict):
				return default
			value = value.get(part)
			if value is None:
				return default
		return value

	accessor = config
	for part in path.split("."):
		try:
			accessor = getattr(accessor, part)
		except Exception:
			return default

	try:
		value = accessor()
		return value if value is not None else default
	except Exception:
		return default


def provide_context_plan_refiner(config, fast_llm):
	"""Create the optional LLM context-plan refiner using the fast decision-model role."""
	min_confidence = float(_get_config_value(config, "context_plan_refinement.min_confidence", 0.6) or 0.6)
	max_history_messages = int(_get_config_value(config, "context_plan_refinement.max_history_messages", 4) or 4)
	timeout_seconds = float(_get_config_value(config, "context_plan_refinement.timeout_seconds", 2) or 2)
	max_effective_query_chars = int(_get_config_value(config,
		"context_plan_refinement.max_effective_query_chars", 600) or 600)

	return ContextPlanRefiner(
		language_model=fast_llm,
		min_confidence=min_confidence,
		max_history_messages=max_history_messages,
		timeout_seconds=timeout_seconds,
		max_effective_query_chars=max_effective_query_chars,
	)


def _as_bool(value, default: bool = True) -> bool:
	if value is None:
		return default
	if isinstance(value, bool):
		return value
	if isinstance(value, str):
		return value.strip().lower() in {"1", "true", "yes", "on"}
	return bool(value)


def provide_context_needs_detector(config):
	"""Create the deterministic pre-load context needs detector."""
	cross_session_enabled=_as_bool(_get_config_value(config, "context_needs.cross_session.enabled", True), True)
	kb_candidate_detection_enabled=_as_bool(
		_get_config_value(config, "context_needs.kb_candidate_detection.enabled", True), True)

	return DeterministicContextNeedsDetector(
		cross_session_enabled=cross_session_enabled,
		kb_candidate_detection_enabled=kb_candidate_detection_enabled,
	)


def provide_model_selector(config, default_model, fast_model, strong_model):
	"""Create request policy based synthesis model selector."""
	default_timeout=float(_get_config_value(config, "llm.timeout_seconds", 45) or 45)
	tier_timeouts={
		"fast": float(_get_config_value(config, "llm.tier_timeouts.fast", default_timeout) or default_timeout),
		"standard": float(_get_config_value(config, "llm.tier_timeouts.standard", default_timeout) or default_timeout),
		"strong": float(_get_config_value(config, "llm.tier_timeouts.strong", default_timeout) or default_timeout),
	}
	model_labels={
		"fast": str(_get_config_value(config, "llm.roles.fast.model", "fast") or "fast"),
		"standard": str(_get_config_value(config, "llm.model", "standard") or "standard"),
		"strong": str(_get_config_value(config, "llm.roles.strong.model",
			_get_config_value(config, "llm.model", "strong")) or "strong"),
	}
	return DefaultModelSelector(
		default_model=default_model,
		fast_model=fast_model,
		strong_model=strong_model,
		default_timeout_seconds=default_timeout,
		tier_timeouts=tier_timeouts,
		model_labels=model_labels,
	)


def provide_grounding_guard(config):
	"""Create the optional answer grounding guard from YAML-backed config."""
	enabled=_as_bool(_get_config_value(config, "grounding_guard.enabled", True), True)
	if not enabled:
		return None
	return DefaultAnswerGroundingGuard(
		mode=str(_get_config_value(config, "grounding_guard.mode", "observation") or "observation"),
		fail_open=_as_bool(_get_config_value(config, "grounding_guard.fail_open", True), True),
		max_response_chars=int(_get_config_value(
			config,
			"grounding_guard.max_response_chars_for_checks",
			12000,
		) or 12000),
	)


def validate_container_configuration(container: containers.DeclarativeContainer) -> None:
	"""Validate full Context Engine configuration (core + MCP)."""
	# First validate core infrastructure
	validate_core_configuration(container)
	
	# Then validate MCP-specific config
	try:
		ConfigValidator.validate_required_paths(container.config())
		mcp_servers=container.config.mcp.servers()
		if not mcp_servers:
			raise ConfigurationError("MCP servers configuration is required", details={"key": "mcp.servers"})
	except ConfigurationError:
		raise
	except Exception as e:
		raise ConfigurationError(f"Failed to validate MCP configuration: {str(e)}", details={"error": str(e)})
	
	logger.info("Context Engine configuration validated successfully")


class ContextEngineContainer(CoreInfraContainer):
	"""
	Context Engine Feature Container.
	
	Extends CoreInfraContainer with Context Engine specific components.
	Inherits all core infrastructure (config, stores, LLM, telemetry).
	
	Components added:
	- MCP client and tool cache
	- Semantic cache
	- Context loader and persistence coordinator
	- Prompt builder
	- Phases (pre_llm, llm, post_llm)
	- Context Engine service
	- Cache interceptor
	
	Usage:
		container = ContextEngineContainer()
		validate_container_configuration(container)
		service = container.context_engine_service()
	"""
	
	wiring_config=containers.WiringConfiguration(modules=["context_engine.handler"])
	
	# ═══════════════════════════════════════════════════════════════════════════
	# MCP COMPONENTS
	# ═══════════════════════════════════════════════════════════════════════════

	# mcp is defined lower down because it depends on mcp_tool_cache

	# ═══════════════════════════════════════════════════════════════════════════
	# CACHING
	# ═══════════════════════════════════════════════════════════════════════════

	# V2 Tiered Cache Components
	embedding_service=providers.Singleton(LocalEmbeddingService,
										  model_name=CoreInfraContainer.config.caching.semantic_cache.embedding_model, )

	# Reusable similarity evaluator — shared across Layer 1 (tool cache) and future Tier 2 (session cache)
	similarity_evaluator=providers.Singleton(SimilarityEvaluator,
											 embedding_service=embedding_service,
											 default_threshold=0.85, )

	# Layer 1: Tool result cache with semantic matching for search tools
	mcp_tool_cache=providers.Singleton(MCPToolCache, redis_client=CoreInfraContainer.async_redis_client,
									   default_ttl=CoreInfraContainer.config.caching.tool_cache.default_ttl,
									   tool_ttl_config=CoreInfraContainer.config.caching.tool_cache.tool_specific_ttl,
									   similarity_evaluator=similarity_evaluator,
									   similarity_threshold=0.85,
									   max_entries_per_scope=10,
									   semantic_enabled=CoreInfraContainer.config.caching.tool_cache.semantic_enabled, )
									   
	mcp=providers.Container(MCPClientContainer, config=CoreInfraContainer.config.mcp, tool_cache=mcp_tool_cache,
							shared_llm=CoreInfraContainer.fast_llm, )
	
	
	exact_match_cache=providers.Singleton(ExactMatchCache, redis_client=CoreInfraContainer.async_redis_client,
										  default_ttl=CoreInfraContainer.config.caching.semantic_cache.ttl_seconds, )  # 180s dedup TTL
	
	session_semantic_cache=providers.Singleton(SessionSemanticCache, redis_client=CoreInfraContainer.async_redis_client,
										  similarity_evaluator=similarity_evaluator,
										  similarity_threshold=CoreInfraContainer.config.caching.session_cache.similarity_threshold,
										  ttl_seconds=CoreInfraContainer.config.caching.session_cache.ttl_seconds,
										  max_entries_per_scope=CoreInfraContainer.config.caching.session_cache.max_entries_per_scope, )
	
	cache_stats=providers.Singleton(CacheStats, redis_client=CoreInfraContainer.async_redis_client, )
	
	tiered_cache=providers.Singleton(TieredCache, exact_cache=exact_match_cache, semantic_cache=session_semantic_cache,
									 stats=cache_stats,
									 enabled=CoreInfraContainer.config.caching.semantic_cache.enabled,
									 tier2_enabled=CoreInfraContainer.config.caching.session_cache.enabled, )
	
	# ═══════════════════════════════════════════════════════════════════════════
	# CONTEXT COMPONENTS
	# ═══════════════════════════════════════════════════════════════════════════
	
	prompt_composer=providers.Singleton(PromptComposer.from_yaml)
	
	message_builder=providers.Singleton(
		DefaultMessageBuilder,
		prompt_composer=prompt_composer,
		use_domain_overlays=providers.Callable(
			lambda value: _as_bool(value, False),
			CoreInfraContainer.config.prompt.domain_overlays.enabled,
		),
	)
	
	smart_context_manager=providers.Singleton(SmartContextManager, reranker=None,
											  # Can inject a reranker implementation later
											  token_counter=None,  # Uses tiktoken by default
											  max_tokens=CoreInfraContainer.config.performance.max_context_tokens,
											  apply_strategy_budgets=CoreInfraContainer.config.context_strategy.apply_budgets, )
	
	prompt_builder=providers.Singleton(PromptBuilder, message_builder=message_builder,
									   context_manager=smart_context_manager, )
	
	context_plan_refiner=providers.Singleton(provide_context_plan_refiner, config=CoreInfraContainer.config,
											 fast_llm=CoreInfraContainer.fast_llm, )

	context_needs_detector=providers.Singleton(provide_context_needs_detector, config=CoreInfraContainer.config, )

	active_focus_resolver=providers.Singleton(ActiveFocusResolver)
	
	kb_context_loader=providers.Singleton(KBContextLoader,
										  business_service_url=CoreInfraContainer.config.kb.business_service_url,
										  internal_service_api_key=CoreInfraContainer.config.kb.internal_service_api_key,
										  timeout=CoreInfraContainer.config.kb.resolve_timeout,
										  default_token_budget=CoreInfraContainer.config.kb.default_token_budget,
										  auto_apply_token_budget=CoreInfraContainer.config.kb.auto_apply_token_budget,
										  auto_apply_max_entries=CoreInfraContainer.config.kb.auto_apply_max_entries,
										  kb_usage_timeout=CoreInfraContainer.config.post_llm.kb_usage_timeout_seconds, )
	
	parallel_context_loader=providers.Singleton(ParallelContextLoader, summary_store=CoreInfraContainer.summary_store,
												kb_loader=kb_context_loader, timeout=2.0,
												cross_session_enabled=CoreInfraContainer.config.context_loading.cross_session.enabled,
												max_cross_session_summaries=CoreInfraContainer.config.context_loading.cross_session.max_summaries,
												kb_enabled=CoreInfraContainer.config.kb.enabled, )
	
	context_loader=providers.Singleton(ContextLoader, store=CoreInfraContainer.session_memory_store,
									   language_model=CoreInfraContainer.llm,
									   max_token_limit=CoreInfraContainer.config.memory.max_token_limit,
									   summary_store=CoreInfraContainer.summary_store, )
	
	persistence_coordinator=providers.Singleton(PersistenceCoordinator,
												session_memory_store=CoreInfraContainer.session_memory_store,
												summary_store=CoreInfraContainer.summary_store,
												language_model=CoreInfraContainer.summarization_llm,
												max_token_limit=CoreInfraContainer.config.memory.max_token_limit,
												rollup_every_n_turns=CoreInfraContainer.config.memory.rollup_every_n_turns,
												keep_last_messages=CoreInfraContainer.config.memory.keep_last_messages,
												compression_enabled=CoreInfraContainer.config.memory.compression_enabled,
												compression_threshold=CoreInfraContainer.config.memory.compression_threshold,
												compression_target=CoreInfraContainer.config.memory.compression_target,
												compression_keep_recent=CoreInfraContainer.config.memory.compression_keep_recent,
												max_summary_tokens=CoreInfraContainer.config.memory.max_summary_tokens,
												summary_update_every_n_turns=CoreInfraContainer.config.memory.summary_update_every_n_turns,
												mongo_persist_every_n_turns=CoreInfraContainer.config.memory.mongo_persist_every_n_turns,
												mongo_keep_messages=CoreInfraContainer.config.memory.mongo_keep_messages,
												track_kb_in_summary=CoreInfraContainer.config.memory.track_kb_in_summary,
												session_timeout_seconds=CoreInfraContainer.config.post_llm.persistence.session_timeout_seconds,
												business_summary_timeout_seconds=CoreInfraContainer.config.post_llm.persistence.business_summary_timeout_seconds,
												mongo_retry_attempts=CoreInfraContainer.config.post_llm.persistence.mongo_retry_attempts,
												mongo_retry_backoff_seconds=CoreInfraContainer.config.post_llm.persistence.mongo_retry_backoff_seconds,
												max_workers=CoreInfraContainer.config.post_llm.persistence.max_workers, )
	
	# ═══════════════════════════════════════════════════════════════════════════
	# PHASES
	# ═══════════════════════════════════════════════════════════════════════════
	
	mcp_context_assembler=providers.Singleton(DefaultMCPContextAssembler)
	
	pre_llm_phase=providers.Singleton(DefaultPreLLMPhase, context_loader=context_loader,
									  parallel_loader=parallel_context_loader, mcp_assembler=mcp_context_assembler,
									  tool_executor=mcp.mcp_client, prompt_builder=prompt_builder,
									  context_plan_refiner=context_plan_refiner,
									  context_needs_detector=context_needs_detector,
									  active_focus_resolver=active_focus_resolver, )
	model_selector=providers.Singleton(provide_model_selector, config=CoreInfraContainer.config,
									   default_model=CoreInfraContainer.llm,
									   fast_model=CoreInfraContainer.fast_llm,
									   strong_model=CoreInfraContainer.strong_llm, )
	llm_phase=providers.Singleton(DefaultLLMPhase, llm_model=CoreInfraContainer.llm,
								  timeout_seconds=CoreInfraContainer.config.llm.timeout_seconds,
								  model_selector=model_selector, )
	
	kb_refinement_phase=providers.Singleton(
		KBRefinementPhase,
		llm_model=CoreInfraContainer.refinement_llm,
		timeout_seconds=CoreInfraContainer.config.kb_refinement.timeout_seconds,
		min_response_chars=CoreInfraContainer.config.kb_refinement.min_response_chars,
		template_max_tokens=CoreInfraContainer.config.kb_refinement.template_max_tokens,
		evidence_max_tokens=CoreInfraContainer.config.kb_refinement.evidence_max_tokens,
		max_templates=CoreInfraContainer.config.kb_refinement.max_templates,
		max_exemplars=CoreInfraContainer.config.kb_refinement.max_exemplars,
		max_checklists=CoreInfraContainer.config.kb_refinement.max_checklists,
	)
	
	style_extractor=providers.Singleton(StyleExtractor, llm_model=CoreInfraContainer.llm, )
	eval_event_store=providers.Singleton(
		MongoEvalEventStore,
		mongo_adapter=CoreInfraContainer.mongo_adapter,
		collection_name="eval_events",
	)
	eval_event_writer=providers.Singleton(
		EvalEventWriter,
		event_store=eval_event_store,
		enabled=CoreInfraContainer.config.grounding_guard.enabled,
	)
	post_turn_hooks=providers.List(eval_event_writer)

	grounding_mode_deriver=providers.Singleton(GroundingModeDeriver)
	grounding_evidence_extractor=providers.Singleton(
		GroundingEvidenceExtractor,
		max_evidence_chars=CoreInfraContainer.config.grounding_guard.max_evidence_chars,
	)
	grounding_guard=providers.Singleton(provide_grounding_guard, config=CoreInfraContainer.config)
	
	post_llm_phase=providers.Singleton(DefaultPostLLMPhase, persistence_coordinator=persistence_coordinator,
									   timeout_seconds=CoreInfraContainer.config.post_llm.timeout_seconds,
									   kb_usage_tracker=kb_context_loader,
									   max_inflight_tasks=CoreInfraContainer.config.post_llm.max_inflight_tasks,
									   kb_usage_timeout_seconds=CoreInfraContainer.config.post_llm.kb_usage_timeout_seconds,
									   dispatch_mode=CoreInfraContainer.config.post_llm.dispatch_mode,
									   post_turn_hooks=post_turn_hooks,
									   post_turn_hook_timeout_seconds=CoreInfraContainer.config.post_llm.post_turn_hook_timeout_seconds, )
	
	# ═══════════════════════════════════════════════════════════════════════════
	# SERVICE
	# ═══════════════════════════════════════════════════════════════════════════
	
	context_engine_service=providers.Singleton(ContextEngineService, pre_llm_phase=pre_llm_phase, llm_phase=llm_phase,
											   post_llm_phase=post_llm_phase,
											   telemetry=CoreInfraContainer.telemetry_coordinator,
											   kb_refinement_phase=kb_refinement_phase,
											   session_memory_store=CoreInfraContainer.session_memory_store,
											   summarization_language_model=CoreInfraContainer.summarization_llm,
											   grounding_guard=grounding_guard,
											   grounding_mode_deriver=grounding_mode_deriver,
											   grounding_evidence_extractor=grounding_evidence_extractor, )
	
	cache_interceptor=providers.Singleton(CacheInterceptor, service=context_engine_service, tiered_cache=tiered_cache,
										  enabled=CoreInfraContainer.config.caching.semantic_cache.enabled,
										  session_memory_store=CoreInfraContainer.session_memory_store,
										  post_turn_hooks=post_turn_hooks,
										  post_turn_hook_timeout_seconds=CoreInfraContainer.config.post_llm.post_turn_hook_timeout_seconds, )
