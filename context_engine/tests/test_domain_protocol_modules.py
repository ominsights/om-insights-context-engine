"""Regression coverage for co-located CE protocol modules."""

import importlib
import importlib.util
import sys


DOMAIN_PROTOCOLS = {
    "context_engine.cache.protocols": [
        "ResponseCacheProtocol",
        "SimilarityEvaluatorProtocol",
    ],
    "context_engine.adapters.mcp_server.protocols": [
        "EvidencePlannerProtocol",
        "LLMClient",
        "MCPTransport",
        "PostProcessor",
        "ToolExecutor",
        "ToolExecutorProtocol",
        "ToolLoader",
        "ToolSelector",
        "Tracer",
    ],
    "context_engine.grounding.evaluation.protocols": [
        "EvalEventStoreProtocol",
    ],
    "context_engine.fusion.protocols": [
        "ContextNeedsDetectorProtocol",
        "ContextPlanRefinerProtocol",
        "MCPContextAssemblerProtocol",
        "MessageBuilderProtocol",
        "PromptBuilderProtocol",
        "ScopeContinuityResolverProtocol",
    ],
    "context_engine.grounding.protocols": [
        "AnswerGroundingGuardProtocol",
        "GroundingEvidenceExtractorProtocol",
        "GroundingModeDeriverProtocol",
    ],
    "context_engine.adapters.business_service.protocols": [
        "DocumentScopeValidationClientProtocol",
        "KnowledgeBaseClientProtocol",
        "KnowledgeBaseContextClientProtocol",
        "KnowledgeBaseUsageTrackerProtocol",
        "LearningObservationClientProtocol",
    ],
    "context_engine.evidence.protocols": [
        "EvidencePlannerProtocol",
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
    "context_engine.memory.session_memory.protocols": [
        "SessionMemoryStoreProtocol",
    ],
    "context_engine.observability.protocols": [
        "TelemetryProtocol",
    ],
    "context_engine.pipeline.executors.llm.protocols": [
        "ModelSelectorProtocol",
    ],
    "context_engine.pipeline.executors.post_llm.protocols": [
        "PostTurnHookProtocol",
    ],
    "context_engine.pipeline.executors.protocols": [
        "KBRefinementExecutorProtocol",
        "LLMExecutorProtocol",
        "PostLLMExecutorProtocol",
    ],
    "context_engine.pipeline.protocols": [
        "ContextEngineRequestProcessorProtocol",
        "FailurePolicy",
        "PipelineContractError",
        "PipelineRecipeProtocol",
        "PipelineStepProtocol",
        "StepContract",
    ],
}


def test_domain_protocol_modules_import_cleanly():
    for module_name in DOMAIN_PROTOCOLS:
        module = importlib.import_module(module_name)
        assert module.__doc__


def test_domain_protocol_modules_export_expected_contracts():
    for module_name, protocol_names in DOMAIN_PROTOCOLS.items():
        module = importlib.import_module(module_name)
        assert sorted(module.__all__) == sorted(protocol_names)
        for protocol_name in protocol_names:
            assert hasattr(module, protocol_name)


def test_central_core_protocol_registry_is_removed():
    assert importlib.util.find_spec("context_engine.core") is None
    assert importlib.util.find_spec("context_engine.service") is None
    assert importlib.util.find_spec("context_engine.integrations") is None
    assert importlib.util.find_spec("context_engine.phases") is None
    assert importlib.util.find_spec("context_engine.pipeline.orchestrator") is None
    assert importlib.util.find_spec("context_engine.evaluation") is None
    assert importlib.util.find_spec("context_engine.memory.protocols") is None
    assert (
        importlib.util.find_spec(
            "context_engine.memory.session_memory.session_memory_store"
        )
        is None
    )
    assert importlib.util.find_spec("context_engine.config.cache_config") is None


def test_protocol_imports_do_not_pull_heavy_implementations():
    heavy_modules = {
        "context_engine.cache.interceptor",
        "context_engine.fusion.prompt.prompt_builder",
        "context_engine.memory.persistence.persistence_coordinator",
        "context_engine.evidence.planner",
        "context_engine.pipeline.executors.post_llm.default_post_llm_executor",
        "context_engine.pipeline.processor",
    }
    for module_name in heavy_modules:
        sys.modules.pop(module_name, None)

    for module_name in DOMAIN_PROTOCOLS:
        importlib.import_module(module_name)

    for module_name in heavy_modules:
        assert module_name not in sys.modules


def test_response_cache_implementation_declares_protocol_parent():
    from context_engine.cache.protocols import ResponseCacheProtocol
    from context_engine.cache.response.tiered_cache import TieredResponseCache

    assert ResponseCacheProtocol in TieredResponseCache.__mro__


def test_business_service_kb_client_declares_protocol_parent():
    from context_engine.adapters.business_service.knowledge_base_client import (
        BusinessServiceKnowledgeBaseClient,
    )
    from context_engine.adapters.business_service.protocols import (
        KnowledgeBaseClientProtocol,
    )

    assert KnowledgeBaseClientProtocol in BusinessServiceKnowledgeBaseClient.__mro__


def test_session_memory_stores_declare_protocol_parent():
    from context_engine.memory.session_memory.base_store import BaseSessionMemoryStore
    from context_engine.memory.session_memory.inmemory_session_memory_store import (
        InMemorySessionMemoryStore,
    )
    from context_engine.memory.session_memory.protocols import (
        SessionMemoryStoreProtocol,
    )
    from context_engine.memory.session_memory.redis_session_memory_store import (
        RedisSessionMemoryStore,
    )

    assert SessionMemoryStoreProtocol in BaseSessionMemoryStore.__mro__
    assert SessionMemoryStoreProtocol in InMemorySessionMemoryStore.__mro__
    assert SessionMemoryStoreProtocol in RedisSessionMemoryStore.__mro__
