"""Regression coverage for domain-owned CE model modules."""

import importlib
import importlib.util


DOMAIN_MODELS = {
	"context_engine.cache.tool.models": ["ToolCacheEntry"],
	"context_engine.client.mcp.models": [
		"BusinessContext",
		"ExecuteResult",
		"ToolResultEnvelope",
		"ToolStageResult",
	],
	"context_engine.evaluation.models": ["EvalEvent"],
	"context_engine.fusion.models": ["ContextNeeds"],
	"context_engine.grounding.models": [
		"GroundingAction",
		"GroundingEvaluationInput",
		"GroundingEvidenceSnapshot",
		"GroundingGuardResult",
		"GroundingMode",
	],
	"context_engine.memory.context_loading.models": ["ParallelLoadResult"],
	"context_engine.phases.llm.models": ["ModelSelectionResult"],
}


REMOVED_CENTRAL_MODEL_MODULES = [
	"context_engine.models.business_context",
	"context_engine.models.cache_models",
	"context_engine.models.context_loading",
	"context_engine.models.context_needs",
	"context_engine.models.grounding",
	"context_engine.models.model_selection",
	"context_engine.models.tool_result_envelope",
]


def test_domain_model_modules_import_cleanly():
	for module_name in DOMAIN_MODELS:
		module = importlib.import_module(module_name)
		assert module.__doc__


def test_domain_model_modules_export_expected_names():
	for module_name, model_names in DOMAIN_MODELS.items():
		module = importlib.import_module(module_name)
		assert sorted(module.__all__) == sorted(model_names)
		for model_name in model_names:
			assert hasattr(module, model_name)


def test_removed_central_model_modules_do_not_return():
	for module_name in REMOVED_CENTRAL_MODEL_MODULES:
		assert importlib.util.find_spec(module_name) is None


def test_central_models_package_has_no_domain_reexports():
	module = importlib.import_module("context_engine.models")
	assert module.__all__ == []
