"""Typed Post-LLM settings for async persistence and hooks."""

from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from context_engine.config.settings.loader import section_from_config, typed_settings_error


class PostLLMPersistenceSettings(BaseModel):
	"""Persistence-worker settings under ``post_llm.persistence``."""

	max_workers: int = Field(ge=1)
	session_timeout_seconds: float = Field(gt=0)
	session_checkpoint_timeout_seconds: float = Field(gt=0)
	mongo_retry_attempts: int = Field(ge=0)
	mongo_retry_backoff_seconds: float = Field(ge=0)


class PostLLMSettings(BaseModel):
	"""Typed view of the ``post_llm`` YAML section."""

	dispatch_mode: str
	timeout_seconds: float = Field(gt=0)
	max_inflight_tasks: int = Field(ge=1)
	kb_usage_timeout_seconds: float = Field(gt=0)
	post_turn_hook_timeout_seconds: float = Field(gt=0)
	persistence: PostLLMPersistenceSettings

	@field_validator("dispatch_mode", mode="before")
	@classmethod
	def _dispatch_mode(cls, value: Any) -> str:
		text=str(value or "").strip().lower()
		if not text:
			raise ValueError("must be a non-empty string")
		return text


def build_post_llm_settings(config: Any) -> PostLLMSettings:
	"""Build validated Post-LLM settings from the YAML-backed config object."""
	try:
		return PostLLMSettings.model_validate(section_from_config(config, "post_llm"))
	except ValidationError as error:
		raise typed_settings_error("post_llm", error) from error
