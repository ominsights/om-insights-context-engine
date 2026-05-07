import pytest

from context_engine.app import _enforce_startup_security
from context_engine.di.core_infra_container import _create_llm_from_config
from context_engine.exceptions.configuration import ConfigurationError
from context_engine.memory.local_llm import LocalDeterministicChatModel


def test_startup_security_allows_local_without_ce_api_key():
	_enforce_startup_security(environment="local", ce_api_key="")


def test_startup_security_rejects_deployed_environment_without_ce_api_key():
	with pytest.raises(RuntimeError):
		_enforce_startup_security(environment="production", ce_api_key="")


def test_startup_security_allows_deployed_environment_with_ce_api_key():
	_enforce_startup_security(environment="staging", ce_api_key="secret")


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
