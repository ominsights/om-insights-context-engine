import importlib

import pytest

from context_engine.app import _enforce_startup_security
from context_engine.di.core_infra_container import (
	_create_llm_from_config,
	_validate_context_engine_mongo_database,
)
from context_engine.exceptions.configuration import ConfigurationError
from context_engine.memory.compression.local_llm import LocalDeterministicChatModel


def _reload_cors_config(monkeypatch, *, environment: str, origins: str | None = None):
	monkeypatch.setenv("ENVIRONMENT", environment)
	if origins is None:
		monkeypatch.delenv("CORS_ALLOWED_ORIGINS", raising=False)
	else:
		monkeypatch.setenv("CORS_ALLOWED_ORIGINS", origins)

	from context_engine.config import cors as cors_config

	return importlib.reload(cors_config)


def test_startup_security_allows_local_without_ce_api_key():
	_enforce_startup_security(environment="local", ce_api_key="")


def test_startup_security_rejects_deployed_environment_without_ce_api_key():
	with pytest.raises(RuntimeError):
		_enforce_startup_security(environment="production", ce_api_key="")


def test_startup_security_allows_deployed_environment_with_ce_api_key():
	_enforce_startup_security(environment="staging", ce_api_key="secret")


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
