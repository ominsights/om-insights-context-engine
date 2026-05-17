"""Regression coverage for co-located CE protocol modules."""

import importlib
import importlib.util


DOMAIN_PROTOCOLS = {
	"context_engine.cache.protocols": [
		"ResponseCacheProtocol",
		"SimilarityEvaluatorProtocol",
	],
	"context_engine.client.mcp.protocols": [
		"ToolExecutorProtocol",
	],
	"context_engine.evaluation.protocols": [
		"EvalEventStoreProtocol",
	],
	"context_engine.fusion.protocols": [
		"ActiveFocusResolverProtocol",
		"ContextNeedsDetectorProtocol",
		"ContextPlanRefinerProtocol",
		"MCPContextAssemblerProtocol",
		"MessageBuilderProtocol",
		"PromptBuilderProtocol",
	],
	"context_engine.grounding.protocols": [
		"AnswerGroundingGuardProtocol",
		"GroundingEvidenceExtractorProtocol",
		"GroundingModeDeriverProtocol",
	],
	"context_engine.memory.compression.protocols": [
		"MemoryCompressionProtocol",
	],
	"context_engine.memory.context_loading.protocols": [
		"ContextLoaderProtocol",
		"ParallelLoaderProtocol",
	],
	"context_engine.memory.persistence.protocols": [
		"PersistenceCoordinatorProtocol",
	],
	"context_engine.memory.protocols": [
		"SessionMemoryStoreProtocol",
	],
	"context_engine.observability.protocols": [
		"TelemetryProtocol",
	],
	"context_engine.phases.llm.protocols": [
		"ModelSelectorProtocol",
	],
	"context_engine.phases.post_llm.protocols": [
		"KBUsageTrackerProtocol",
		"PostTurnHookProtocol",
	],
	"context_engine.phases.protocols": [
		"KBRefinementPhaseProtocol",
		"LLMPhaseProtocol",
		"PostLLMPhaseProtocol",
		"PreLLMPhaseProtocol",
	],
	"context_engine.service.protocols": [
		"ContextEngineRequestProcessorProtocol",
	],
}


def test_domain_protocol_modules_import_cleanly():
	for module_name in DOMAIN_PROTOCOLS:
		module = importlib.import_module(module_name)
		assert module.__doc__


def test_domain_protocol_modules_export_expected_contracts():
	for module_name, protocol_names in DOMAIN_PROTOCOLS.items():
		module = importlib.import_module(module_name)
		for protocol_name in protocol_names:
			assert hasattr(module, protocol_name)


def test_central_core_protocol_registry_is_removed():
	assert importlib.util.find_spec("context_engine.core") is None
