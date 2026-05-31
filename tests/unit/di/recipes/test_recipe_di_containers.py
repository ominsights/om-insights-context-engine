"""Regression coverage for recipe-owned DI composition."""

from types import SimpleNamespace

from dependency_injector import providers

from context_engine.di.context_engine_container import ContextEngineContainer
from context_engine.di.recipes import (
    ConversationalQueryContainer,
    ConversationalSemanticCacheContinuationContainer,
    StructuredExtractionContainer,
)


def _object_provider():
    return providers.Object(object())


def test_structured_extraction_container_declares_only_tool_path_dependencies():
    assert set(StructuredExtractionContainer.providers) == {
        "config",
        "telemetry",
        "mcp_context_assembler",
        "tool_executor",
        "scope_validator",
        "context_needs_detector",
        "pre_llm_runner",
        "recipe",
        "processor",
    }

    assert {
        "context_loader",
        "parallel_context_loader",
        "prompt_builder",
        "llm_executor",
        "post_llm_executor",
        "session_memory_store",
    }.isdisjoint(StructuredExtractionContainer.providers)


def test_structured_extraction_container_resolves_without_full_query_stack():
    container = StructuredExtractionContainer(
        config={"scope_validation": {"enabled": False}},
        telemetry=_object_provider(),
        mcp_context_assembler=_object_provider(),
        tool_executor=_object_provider(),
        scope_validator=providers.Object(None),
        context_needs_detector=providers.Object(None),
    )

    processor = container.processor()

    assert processor.recipe.name == "structured_extraction"
    assert [step.name for step in processor.recipe._runner.steps] == [
        "structured_extraction_pre_llm",
        "structured_response",
    ]


def test_conversational_query_container_declares_full_query_dependencies():
    assert set(ConversationalQueryContainer.providers) == {
        "config",
        "llm_settings",
        "post_llm_settings",
        "telemetry",
        "context_loader",
        "parallel_context_loader",
        "mcp_context_assembler",
        "tool_executor",
        "prompt_builder",
        "scope_validator",
        "context_plan_refiner",
        "context_needs_detector",
        "scope_continuity_resolver",
        "record_context_memory_store",
        "default_llm",
        "refinement_llm",
        "model_selector",
        "persistence_coordinator",
        "knowledge_base_usage_tracker",
        "post_turn_hooks",
        "grounding_guard",
        "grounding_mode_deriver",
        "grounding_evidence_extractor",
        "pre_llm_runner",
        "llm_executor",
        "kb_refinement_executor",
        "grounding_guard_executor",
        "post_llm_executor",
        "recipe",
        "processor",
    }


def test_conversational_query_container_resolves_with_mocked_shared_capabilities():
    container = ConversationalQueryContainer(
        config={
            "scope_validation": {"enabled": False},
            "record_context_memory": {
                "enabled": False,
                "max_payload_chars": 60000,
            },
            "kb_refinement": {
                "timeout_seconds": 45,
                "min_response_chars": 20,
                "template_max_tokens": 2000,
                "evidence_max_tokens": 1500,
                "max_templates": 3,
                "max_exemplars": 3,
                "max_checklists": 3,
            }
        },
        llm_settings=providers.Object(SimpleNamespace(timeout_seconds=60)),
        post_llm_settings=providers.Object(
            SimpleNamespace(
                timeout_seconds=30,
                max_inflight_tasks=4,
                kb_usage_timeout_seconds=2.0,
                dispatch_mode="inprocess",
                post_turn_hook_timeout_seconds=2.0,
            )
        ),
        telemetry=_object_provider(),
        context_loader=_object_provider(),
        parallel_context_loader=_object_provider(),
        mcp_context_assembler=_object_provider(),
        tool_executor=_object_provider(),
        prompt_builder=_object_provider(),
        scope_validator=providers.Object(None),
        context_plan_refiner=providers.Object(None),
        context_needs_detector=providers.Object(None),
        scope_continuity_resolver=providers.Object(None),
        record_context_memory_store=_object_provider(),
        default_llm=_object_provider(),
        refinement_llm=_object_provider(),
        model_selector=providers.Object(None),
        persistence_coordinator=_object_provider(),
        knowledge_base_usage_tracker=_object_provider(),
        post_turn_hooks=providers.Object([]),
        grounding_guard=providers.Object(None),
        grounding_mode_deriver=providers.Object(None),
        grounding_evidence_extractor=providers.Object(None),
    )

    processor = container.processor()

    assert processor.recipe.name == "conversational_query"
    assert [step.name for step in processor.recipe._runner.steps] == [
        "conversational_query_pre_llm",
        "llm_synthesis",
        "kb_refinement",
        "answer_grounding",
        "post_llm",
        "public_response",
    ]


def test_semantic_cache_continuation_container_declares_cache_hit_dependencies():
    assert set(ConversationalSemanticCacheContinuationContainer.providers) == {
        "llm_settings",
        "post_llm_settings",
        "telemetry",
        "default_llm",
        "model_selector",
        "persistence_coordinator",
        "knowledge_base_usage_tracker",
        "session_memory_store",
        "summarization_llm",
        "post_turn_hooks",
        "grounding_guard",
        "grounding_mode_deriver",
        "grounding_evidence_extractor",
        "pre_llm_runner",
        "llm_executor",
        "grounding_guard_executor",
        "post_llm_executor",
        "recipe",
        "processor",
    }

    assert {
        "config",
        "context_loader",
        "parallel_context_loader",
        "mcp_context_assembler",
        "tool_executor",
        "prompt_builder",
        "context_plan_refiner",
        "context_needs_detector",
        "scope_continuity_resolver",
        "kb_refinement_executor",
    }.isdisjoint(ConversationalSemanticCacheContinuationContainer.providers)


def test_semantic_cache_continuation_container_resolves_with_cache_only_stack():
    container = ConversationalSemanticCacheContinuationContainer(
        llm_settings=providers.Object(SimpleNamespace(timeout_seconds=60)),
        post_llm_settings=providers.Object(
            SimpleNamespace(
                timeout_seconds=30,
                max_inflight_tasks=4,
                kb_usage_timeout_seconds=2.0,
                dispatch_mode="inprocess",
                post_turn_hook_timeout_seconds=2.0,
            )
        ),
        telemetry=_object_provider(),
        default_llm=_object_provider(),
        model_selector=providers.Object(None),
        persistence_coordinator=_object_provider(),
        knowledge_base_usage_tracker=_object_provider(),
        session_memory_store=_object_provider(),
        summarization_llm=_object_provider(),
        post_turn_hooks=providers.Object([]),
        grounding_guard=providers.Object(None),
        grounding_mode_deriver=providers.Object(None),
        grounding_evidence_extractor=providers.Object(None),
    )

    processor = container.processor()

    assert processor.recipe.name == "conversational_semantic_cache_continuation"
    assert [step.name for step in processor.recipe._runner.steps] == [
        "conversational_semantic_cache_pre_llm",
        "llm_synthesis",
        "answer_grounding",
        "post_llm",
        "public_response",
    ]


def test_parent_container_does_not_expose_recipe_level_aliases():
    forbidden_aliases = {
        "conversational_query_pre_llm_runner",
        "structured_extraction_pre_llm_runner",
        "llm_executor",
        "kb_refinement_executor",
        "grounding_guard_executor",
        "post_llm_executor",
        "conversational_query_recipe",
        "structured_extraction_recipe",
        "context_engine_service",
        "structured_extraction_processor",
    }

    assert forbidden_aliases.isdisjoint(ContextEngineContainer.providers)
    assert "conversational_query" in ContextEngineContainer.providers
    assert (
        "conversational_semantic_cache_continuation"
        in ContextEngineContainer.providers
    )
    assert "structured_extraction" in ContextEngineContainer.providers
    assert "learning" in ContextEngineContainer.providers
    assert "post_turn_learning_hook" in ContextEngineContainer.providers
    assert "cache_interceptor" in ContextEngineContainer.providers
