# context_engine/di/mcp_server_adapter_container.py
"""
MCP Server adapter DI container.

Simplified container - server handles tool filtering via get_available_tools.
"""
from dependency_injector import containers, providers

from context_engine.adapters.mcp_server.adapter import MCPServerToolStageAdapter
from context_engine.adapters.mcp_server.observability.tracer_adapter import StructuredLogTracer
from context_engine.adapters.mcp_server.postprocessing.result_processor import ToolResultProcessor
from context_engine.adapters.mcp_server.postprocessing.envelope_normalizer import EnvelopeNormalizer
from context_engine.adapters.mcp_server.execution.invoker import ToolInvoker
from context_engine.adapters.mcp_server.discovery.loader import MCPToolLoader
from context_engine.adapters.mcp_server.selection.selector import LLMToolSelector
from context_engine.adapters.mcp_server.transport.multi_server import MultiServerTransport
from context_engine.evidence.planner import ContractBoundEvidencePlanner


class MCPServerAdapterContainer(containers.DeclarativeContainer):
	"""
	MCP Server adapter DI container.
	
	Simple setup - MCP server handles tool filtering.
	The adapter loads tools, selects via LLM, and executes through MCP.
	"""
	
	wiring_config=containers.WiringConfiguration()
	
	# Sub-config for MCP Server adapter
	config=providers.Configuration()
	
	# --- Transport (MCP servers) ---
	transport=providers.Singleton(MultiServerTransport, servers=config.servers, )
	
	# --- LLM (provided by parent container) ---
	shared_llm=providers.Dependency()
	
	# --- Tool cache (provided by parent container) ---
	tool_cache=providers.Dependency()
	
	# --- Tool loader ---
	tool_loader=providers.Singleton(MCPToolLoader, transport=transport,
									discovery_cache_ttl_seconds=config.tool_discovery.cache_ttl_seconds.as_float(),
									discovery_cache_max_entries=config.tool_discovery.cache_max_entries.as_int())
	
	# --- Tool selector (LLM-based) ---
	tool_selector=providers.Singleton(LLMToolSelector, language_model=shared_llm,
									  max_history_messages=config.tool_selection.get('max_history_messages', 6),
									  include_summary=config.tool_selection.get('include_summary', True))

	# --- Evidence planner (contract-bound LLM planner for optional evidence) ---
	evidence_planner=providers.Singleton(
		ContractBoundEvidencePlanner,
		language_model_client=shared_llm,
		enabled=config.evidence_planning.enabled,
		optional_llm_enabled=config.evidence_planning.optional_llm_enabled,
		timeout_seconds=config.evidence_planning.timeout_seconds.as_float(),
		max_provider_calls=config.evidence_planning.max_provider_calls.as_int(),
		default_max_items=config.evidence_planning.default_max_items.as_int(),
		default_max_tokens=config.evidence_planning.default_max_tokens.as_int(),
		default_timeout_ms=config.evidence_planning.default_timeout_ms.as_int(),
	)
	
	# --- Tool invoker ---
	tool_invoker=providers.Singleton(ToolInvoker, tool_cache=tool_cache,
									 timeout=config.tool_execution.timeout_seconds.as_float())
	
	# --- Post-processors ---
	postprocessors=providers.List(
		providers.Singleton(ToolResultProcessor, min_relevance_score=config.postprocessing.aoss_threshold.as_float()),
		providers.Singleton(EnvelopeNormalizer))
	
	# --- Tracing ---
	tracer=providers.Singleton(StructuredLogTracer)
	
	# --- MCP Server adapter ---
	tool_stage_adapter=providers.Singleton(MCPServerToolStageAdapter, transport=transport, language_model_client=shared_llm,
								   tool_loader=tool_loader, tool_selector=tool_selector, tool_executor=tool_invoker,
								   evidence_planner=evidence_planner, postprocessors=postprocessors, tracer=tracer, timeout=config.timeout.as_int(),
								   request_deadline_seconds=config.request_deadline_seconds.as_float(),
								   tool_discovery_timeout_seconds=config.tool_discovery.timeout_seconds.as_float(),
								   tool_selection_timeout_seconds=config.tool_selection.timeout_seconds.as_float(),
								   tool_execution_timeout_seconds=config.tool_execution.timeout_seconds.as_float(),
								   recovery_generation_timeout_seconds=config.retrieval_recovery.generation_timeout_seconds.as_float(),
								   min_recovery_budget_seconds=config.retrieval_recovery.min_budget_seconds.as_float(),
								   retrieval_tool_categories=config.retrieval_recovery.tool_categories,
								   retrieval_tool_fallbacks=config.retrieval_recovery.fallback_tools,
								   auto_materialization_enabled=config.auto_materialization.enabled,
								   auto_materialization_max_insertions=config.auto_materialization.max_insertions,
								   auto_materialization_allowed_side_effects=config.auto_materialization.allowed_side_effects, )
