"""Regression coverage for typed YAML-backed CE settings."""

from copy import deepcopy

import pytest
import yaml

from context_engine.config.settings import (
	LLMSettings,
	PostLLMSettings,
	build_llm_settings,
	build_post_llm_settings,
)
from context_engine.config.validator import ConfigValidator
from context_engine.di.context_engine_container import ContextEngineContainer, validate_container_configuration
from context_engine.di.core_infra_container import apply_runtime_overrides
from context_engine.di.containers.model_routing import provide_model_selector
from context_engine.exceptions.configuration import ConfigurationError


def _load_yaml_config() -> dict:
	with open("context_engine/config/context_engine_config.yaml", "r", encoding="utf-8") as handle:
		return yaml.safe_load(handle)


def test_llm_settings_are_typed_view_over_yaml():
	settings=build_llm_settings(_load_yaml_config())

	assert isinstance(settings, LLMSettings)
	assert settings.model == "gpt-4.1"
	assert settings.timeout_seconds == 45
	assert settings.tier_timeout_map() == {"fast": 25.0, "standard": 45.0, "strong": 60.0}
	assert settings.role_value("refinement", "model") == "gpt-4o-mini"
	assert settings.role_value("synthesis", "model") == "gpt-4.1"


def test_post_llm_settings_are_typed_view_over_yaml():
	settings=build_post_llm_settings(_load_yaml_config())

	assert isinstance(settings, PostLLMSettings)
	assert settings.dispatch_mode == "inprocess"
	assert settings.max_inflight_tasks == 24
	assert settings.persistence.max_workers == 8
	assert settings.persistence.session_timeout_seconds == 40


def test_typed_settings_reject_invalid_runtime_values():
	config=deepcopy(_load_yaml_config())
	config["post_llm"]["max_inflight_tasks"]=0

	with pytest.raises(ConfigurationError) as exc_info:
		build_post_llm_settings(config)

	assert exc_info.value.details["config_key"] == "post_llm"
	assert "max_inflight_tasks" in str(exc_info.value.details)


def test_model_selector_uses_typed_llm_settings():
	settings=build_llm_settings(_load_yaml_config())
	selector=provide_model_selector(
		settings,
		default_model=object(),
		fast_model=object(),
		strong_model=object(),
	)

	standard=selector.select(None)
	fast=selector.select(type("Policy", (), {"llm_tier": "fast"})())

	assert standard.timeout_seconds == 45
	assert standard.label == "gpt-4.1"
	assert fast.timeout_seconds == 25
	assert fast.label == "gpt-4o"


def test_container_startup_validation_builds_typed_settings(monkeypatch):
	monkeypatch.setenv("BUSINESS_DATABASE", "business-service")
	monkeypatch.delenv("ALLOW_CROSS_SERVICE_MONGO_DATABASE_FOR_TESTS", raising=False)
	container=ContextEngineContainer()
	container.config.llm.api_key.from_value("test-openai-key")
	container.config.mongo.uri.from_value("mongodb://localhost:27017/test")
	container.config.post_llm.persistence.max_workers.from_value(0)

	with pytest.raises(ConfigurationError) as exc_info:
		validate_container_configuration(container)

	assert exc_info.value.details["config_key"] == "post_llm"


def test_runtime_overrides_reset_typed_settings_singletons(monkeypatch):
	container=ContextEngineContainer()
	assert container.llm_settings().model == "gpt-4.1"

	monkeypatch.setenv("CONTEXT_ENGINE_MODEL", "gpt-overridden")
	apply_runtime_overrides(container)

	assert container.llm_settings().model == "gpt-overridden"


def test_typed_config_paths_remain_structurally_required():
	config=deepcopy(_load_yaml_config())
	del config["llm"]["tier_timeouts"]["fast"]

	with pytest.raises(ConfigurationError) as exc_info:
		ConfigValidator.validate_required_paths(config)

	assert "llm.tier_timeouts.fast" in str(exc_info.value)
