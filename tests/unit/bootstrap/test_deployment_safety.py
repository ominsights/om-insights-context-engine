import importlib
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from context_engine.config.validator import ConfigValidator
from context_engine.di.context_engine_container import ContextEngineContainer, validate_container_configuration
from context_engine.di.infra.config_overrides import load_runtime_overrides
from context_engine.di.infra.deployment_guards import _validate_context_engine_mongo_database
from context_engine.di.infra.llm_factory import _create_llm_from_config
from context_engine.exceptions.configuration import ConfigurationError
from context_engine.exceptions.error_codes import register_context_engine_error_codes
from context_engine.llm.local_deterministic import LocalDeterministicChatModel
from context_engine.security.startup_guards import enforce_startup_security
from shared_layer.exceptions import ErrorCodeRegistry


CONFIG_PATH=Path(__file__).resolve().parents[3] / "context_engine" / "config" / "context_engine_config.yaml"

RUNTIME_OVERRIDE_ENV_VARS=(
	"OPENAI_API_KEY",
	"CONTEXT_ENGINE_MODEL",
	"FAST_LLM_MODEL",
	"STRONG_LLM_MODEL",
	"REFINEMENT_LLM_MODEL",
	"SUMMARIZATION_LLM_MODEL",
	"LLM_PROVIDER",
	"FAST_LLM_PROVIDER",
	"STRONG_LLM_PROVIDER",
	"REFINEMENT_LLM_PROVIDER",
	"SUMMARIZATION_LLM_PROVIDER",
	"BEDROCK_MODEL_ID",
	"FAST_BEDROCK_MODEL_ID",
	"STRONG_BEDROCK_MODEL_ID",
	"REFINEMENT_BEDROCK_MODEL_ID",
	"SUMMARIZATION_BEDROCK_MODEL_ID",
	"BEDROCK_REGION",
	"FAST_BEDROCK_REGION",
	"STRONG_BEDROCK_REGION",
	"REFINEMENT_BEDROCK_REGION",
	"SUMMARIZATION_BEDROCK_REGION",
	"MONGODB_URI",
	"MONGODB_DATABASE",
	"BUSINESS_SERVICE_URL",
	"INTERNAL_SERVICE_API_KEY",
	"MCP_SERVER_URL",
	"MCP_TRANSPORT",
	"CE_ADMISSION_CONTROL_ENABLED",
	"CE_MAX_CONCURRENT_REQUESTS",
	"CE_ADMISSION_RETRY_AFTER_SECONDS",
	"CE_SESSION_SEMANTIC_CACHE_ENABLED",
	"CE_SESSION_SEMANTIC_CACHE_REQUIRE_POLICY_OPT_IN",
	"CE_OPTIONAL_EVIDENCE_LLM_ENABLED",
	"CE_SEMANTIC_GROUNDING_ENABLED",
	"CE_SEMANTIC_GROUNDING_MODE",
	"CE_SEMANTIC_GROUNDING_REQUIRE_POLICY_OPT_IN",
	"CE_SEMANTIC_GROUNDING_TIMEOUT_SECONDS",
	"CE_SEMANTIC_GROUNDING_MAX_EVIDENCE_CHARS",
	"CE_SEMANTIC_GROUNDING_MAX_ANSWER_CHARS",
	"CE_SEMANTIC_GROUNDING_MAX_UNSUPPORTED_CLAIMS",
	"CE_POST_TURN_LEARNING_ENABLED",
	"CE_POST_TURN_LEARNING_MODE",
	"CE_POST_TURN_LEARNING_TIMEOUT_SECONDS",
	"CE_POST_TURN_LEARNING_MAX_INPUT_CHARS",
	"CE_POST_TURN_LEARNING_MAX_CANDIDATES",
)


def _load_yaml_config():
	with CONFIG_PATH.open("r", encoding="utf-8") as handle:
		return yaml.safe_load(handle)


def _reload_cors_config(monkeypatch, *, environment: str, origins: str | None = None):
	monkeypatch.setenv("ENVIRONMENT", environment)
	if origins is None:
		monkeypatch.delenv("CORS_ALLOWED_ORIGINS", raising=False)
	else:
		monkeypatch.setenv("CORS_ALLOWED_ORIGINS", origins)

	from context_engine.config import cors as cors_config

	return importlib.reload(cors_config)


def test_startup_security_allows_local_without_ce_api_key():
	enforce_startup_security(environment="local", ce_api_key="")


def test_startup_security_rejects_deployed_environment_without_ce_api_key():
	with pytest.raises(RuntimeError):
		enforce_startup_security(environment="production", ce_api_key="")


def test_startup_security_allows_deployed_environment_with_ce_api_key():
	enforce_startup_security(environment="staging", ce_api_key="secret")


def test_create_app_registers_routes_and_exception_handler():
	from context_engine.bootstrap.app_factory import create_app

	app=create_app()
	paths={getattr(route, "path", "") for route in app.routes}

	assert "/v1/context-engine" in paths
	assert "/v1/context-engine/extract" in paths
	assert Exception in app.exception_handlers


def test_ce_error_code_registration_maps_ce_exceptions():
	register_context_engine_error_codes()

	exc=ConfigurationError("missing config", config_key="llm.api_key")

	assert ErrorCodeRegistry.get_code(exc) == "CE-CFG-001"
	assert ErrorCodeRegistry.get_http_status(exc) == 500


def test_ce_cors_defaults_to_wildcard_only_in_local(monkeypatch):
	cors_config = _reload_cors_config(monkeypatch, environment="local")

	assert cors_config.ALLOWED_ORIGINS == ["*"]
	assert cors_config.build_preflight_headers("http://localhost:4200")["Access-Control-Allow-Origin"] == "*"


def test_ce_cors_defaults_to_no_browser_origin_in_production(monkeypatch):
	cors_config = _reload_cors_config(monkeypatch, environment="prod")

	assert cors_config.ALLOWED_ORIGINS == []
	assert "Access-Control-Allow-Origin" not in cors_config.build_preflight_headers("https://ominsights.in")


def test_ce_local_llm_provider_allowed_only_in_local_env(monkeypatch):
	monkeypatch.setenv("ENVIRONMENT", "local")
	monkeypatch.setenv("LLM_PROVIDER", "local")
	monkeypatch.delenv("ALLOW_LOCAL_LLM_PROVIDER_FOR_TESTS", raising=False)

	model=_create_llm_from_config({"llm": {"provider": "openai"}}, role="synthesis")

	assert isinstance(model, LocalDeterministicChatModel)


def test_ce_local_llm_provider_rejected_in_deployed_env(monkeypatch):
	monkeypatch.setenv("ENVIRONMENT", "production")
	monkeypatch.setenv("LLM_PROVIDER", "local")
	monkeypatch.delenv("ALLOW_LOCAL_LLM_PROVIDER_FOR_TESTS", raising=False)

	with pytest.raises(ConfigurationError):
		_create_llm_from_config({"llm": {"provider": "openai"}}, role="synthesis")


def test_ce_local_llm_provider_allows_explicit_test_override_in_deployed_env(monkeypatch):
	monkeypatch.setenv("ENVIRONMENT", "production")
	monkeypatch.setenv("LLM_PROVIDER", "local")
	monkeypatch.setenv("ALLOW_LOCAL_LLM_PROVIDER_FOR_TESTS", "true")

	model=_create_llm_from_config({"llm": {"provider": "openai"}}, role="synthesis")

	assert isinstance(model, LocalDeterministicChatModel)


def test_ce_rejects_business_service_mongo_database(monkeypatch):
	monkeypatch.setenv("BUSINESS_DATABASE", "business-service")
	monkeypatch.delenv("ALLOW_CROSS_SERVICE_MONGO_DATABASE_FOR_TESTS", raising=False)

	with pytest.raises(ConfigurationError):
		_validate_context_engine_mongo_database("business-service")


def test_ce_allows_context_engine_mongo_database(monkeypatch):
	monkeypatch.setenv("BUSINESS_DATABASE", "business-service")
	monkeypatch.delenv("ALLOW_CROSS_SERVICE_MONGO_DATABASE_FOR_TESTS", raising=False)

	assert _validate_context_engine_mongo_database("context-engine") == "context-engine"


def test_ce_mongo_database_guard_allows_explicit_test_override(monkeypatch):
	monkeypatch.setenv("BUSINESS_DATABASE", "business-service")
	monkeypatch.setenv("ALLOW_CROSS_SERVICE_MONGO_DATABASE_FOR_TESTS", "true")

	assert _validate_context_engine_mongo_database("business-service") == "business-service"


def test_ce_runtime_overrides_preserve_deployment_env_contract(monkeypatch):
	for env_name in RUNTIME_OVERRIDE_ENV_VARS:
		monkeypatch.delenv(env_name, raising=False)
	monkeypatch.setenv("BUSINESS_DATABASE", "business-service")
	monkeypatch.delenv("ALLOW_CROSS_SERVICE_MONGO_DATABASE_FOR_TESTS", raising=False)

	monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
	monkeypatch.setenv("FAST_LLM_MODEL", "gpt-fast")
	monkeypatch.setenv("STRONG_BEDROCK_MODEL_ID", "bedrock-strong")
	monkeypatch.setenv("MONGODB_URI", "mongodb://localhost:27017")
	monkeypatch.setenv("MONGODB_DATABASE", "context-engine")
	monkeypatch.setenv("BUSINESS_SERVICE_URL", "http://business-service")
	monkeypatch.setenv("INTERNAL_SERVICE_API_KEY", "service-secret")
	monkeypatch.setenv("MCP_SERVER_URL", "http://mcp-server")
	monkeypatch.setenv("MCP_TRANSPORT", "sse")
	monkeypatch.setenv("CE_ADMISSION_CONTROL_ENABLED", "false")
	monkeypatch.setenv("CE_MAX_CONCURRENT_REQUESTS", "25")
	monkeypatch.setenv("CE_ADMISSION_RETRY_AFTER_SECONDS", "3")
	monkeypatch.setenv("CE_SESSION_SEMANTIC_CACHE_ENABLED", "true")
	monkeypatch.setenv("CE_SESSION_SEMANTIC_CACHE_REQUIRE_POLICY_OPT_IN", "true")
	monkeypatch.setenv("CE_OPTIONAL_EVIDENCE_LLM_ENABLED", "false")
	monkeypatch.setenv("CE_SEMANTIC_GROUNDING_ENABLED", "true")
	monkeypatch.setenv("CE_SEMANTIC_GROUNDING_MODE", "observe")
	monkeypatch.setenv("CE_SEMANTIC_GROUNDING_REQUIRE_POLICY_OPT_IN", "true")
	monkeypatch.setenv("CE_SEMANTIC_GROUNDING_TIMEOUT_SECONDS", "2.5")
	monkeypatch.setenv("CE_SEMANTIC_GROUNDING_MAX_EVIDENCE_CHARS", "9000")
	monkeypatch.setenv("CE_SEMANTIC_GROUNDING_MAX_ANSWER_CHARS", "7000")
	monkeypatch.setenv("CE_SEMANTIC_GROUNDING_MAX_UNSUPPORTED_CLAIMS", "5")
	monkeypatch.setenv("CE_POST_TURN_LEARNING_ENABLED", "true")
	monkeypatch.setenv("CE_POST_TURN_LEARNING_MODE", "observe")
	monkeypatch.setenv("CE_POST_TURN_LEARNING_TIMEOUT_SECONDS", "1.5")
	monkeypatch.setenv("CE_POST_TURN_LEARNING_MAX_INPUT_CHARS", "4000")
	monkeypatch.setenv("CE_POST_TURN_LEARNING_MAX_CANDIDATES", "4")

	overrides=load_runtime_overrides()

	assert overrides["llm"]["api_key"] == "test-openai-key"
	assert overrides["llm"]["roles"]["fast"]["model"] == "gpt-fast"
	assert overrides["llm"]["roles"]["strong"]["bedrock_model_id"] == "bedrock-strong"
	assert overrides["mongo"]["uri"] == "mongodb://localhost:27017"
	assert overrides["mongo"]["db_name"] == "context-engine"
	assert overrides["business_service"]["url"] == "http://business-service"
	assert overrides["business_service"]["internal_service_api_key"] == "service-secret"
	assert overrides["mcp"]["servers"]["default"]["url"] == "http://mcp-server"
	assert overrides["mcp"]["servers"]["default"]["transport"] == "sse"
	assert overrides["admission_control"]["enabled"] is False
	assert overrides["admission_control"]["max_concurrent_requests"] == 25
	assert overrides["admission_control"]["retry_after_seconds"] == 3
	assert overrides["caching"]["session_cache"]["enabled"] is True
	assert overrides["caching"]["session_cache"]["require_policy_opt_in"] is True
	assert overrides["mcp"]["evidence_planning"]["optional_llm_enabled"] is False
	assert overrides["semantic_grounding"]["enabled"] is True
	assert overrides["semantic_grounding"]["mode"] == "observe"
	assert overrides["semantic_grounding"]["require_policy_opt_in"] is True
	assert overrides["semantic_grounding"]["timeout_seconds"] == 2.5
	assert overrides["semantic_grounding"]["max_evidence_chars"] == 9000
	assert overrides["semantic_grounding"]["max_answer_chars"] == 7000
	assert overrides["semantic_grounding"]["max_unsupported_claims"] == 5
	assert overrides["post_turn_learning"]["enabled"] is True
	assert overrides["post_turn_learning"]["mode"] == "observe"
	assert overrides["post_turn_learning"]["timeout_seconds"] == 1.5
	assert overrides["post_turn_learning"]["max_input_chars"] == 4000
	assert overrides["post_turn_learning"]["max_candidates"] == 4


def test_ce_yaml_contains_all_di_referenced_config_paths():
	config=_load_yaml_config()

	ConfigValidator.validate_required_paths(config)


def test_ce_yaml_validation_rejects_missing_di_referenced_config_path():
	config=deepcopy(_load_yaml_config())
	del config["grounding_guard"]["max_evidence_chars"]

	with pytest.raises(ConfigurationError) as exc_info:
		ConfigValidator.validate_required_paths(config)

	assert "grounding_guard.max_evidence_chars" in str(exc_info.value)


def test_ce_container_startup_validation_checks_full_config_shape(monkeypatch):
	monkeypatch.setenv("BUSINESS_DATABASE", "business-service")
	monkeypatch.delenv("ALLOW_CROSS_SERVICE_MONGO_DATABASE_FOR_TESTS", raising=False)
	container=ContextEngineContainer()
	container.config.llm.api_key.from_value("test-openai-key")
	container.config.mongo.uri.from_value("mongodb://localhost:27017/test")

	validate_container_configuration(container)
