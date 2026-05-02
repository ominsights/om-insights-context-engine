# context_engine/client/mcp/mcp_client_container.py
"""
MCP Client DI Container.

Simplified container - server handles tool filtering via get_available_tools.
"""
from dependency_injector import containers, providers

from context_engine.client.mcp.client import MCPClient
from context_engine.client.mcp.observability.tracer_adapter import StructuredLogTracer
from context_engine.client.mcp.postprocessors import ToolResultProcessor, EnvelopeNormalizer
from context_engine.client.mcp.tool_executor import ToolInvoker
from context_engine.client.mcp.tool_loader import MCPToolLoader
from context_engine.client.mcp.tool_selector import LLMToolSelector
from context_engine.client.mcp.transport import MultiServerTransport


class MCPClientContainer(containers.DeclarativeContainer):
	"""
	MCP Client DI container.
	
	Simple setup - MCP server handles tool filtering.
	Client just loads tools, selects via LLM, and executes.
	"""
	
	wiring_config=containers.WiringConfiguration()
	
	# Sub-config for MCP client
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
	
	# --- Tool invoker ---
	tool_invoker=providers.Singleton(ToolInvoker, tool_cache=tool_cache,
									 timeout=config.tool_execution.timeout_seconds.as_float())
	
	# --- Post-processors ---
	postprocessors=providers.List(
		providers.Singleton(ToolResultProcessor, min_relevance_score=config.postprocessing.aoss_threshold.as_float()),
		providers.Singleton(EnvelopeNormalizer))
	
	# --- Tracing ---
	tracer=providers.Singleton(StructuredLogTracer)
	
	# --- MCP Client ---
	mcp_client=providers.Singleton(MCPClient, transport=transport, language_model_client=shared_llm,
								   tool_loader=tool_loader, tool_selector=tool_selector, tool_executor=tool_invoker,
								   postprocessors=postprocessors, tracer=tracer, timeout=config.timeout.as_int(),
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
