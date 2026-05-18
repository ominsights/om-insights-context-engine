"""Typed LLM settings consumed by model factories and routing providers."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from context_engine.config.settings.loader import section_from_config, typed_settings_error


class LLMTierTimeoutSettings(BaseModel):
	"""Per-request model tier timeout settings."""

	fast: float = Field(gt=0)
	standard: float = Field(gt=0)
	strong: float = Field(gt=0)


class LLMRoleSettings(BaseModel):
	"""Provider/model settings for one model role."""

	model_config = ConfigDict(extra="allow")

	provider: str
	model: str
	temperature: float = Field(ge=0, le=2)
	bedrock_model_id: str | None = None
	bedrock_region: str | None = None

	@field_validator("provider", "model", mode="before")
	@classmethod
	def _non_empty_string(cls, value: Any) -> str:
		text=str(value or "").strip()
		if not text:
			raise ValueError("must be a non-empty string")
		return text


class LLMRolesSettings(BaseModel):
	"""Named model roles used by Context Engine."""

	fast: LLMRoleSettings
	strong: LLMRoleSettings
	refinement: LLMRoleSettings
	summarization: LLMRoleSettings


class LLMSettings(BaseModel):
	"""Typed view of the ``llm`` YAML section."""

	model_config = ConfigDict(extra="allow")

	model: str
	temperature: float = Field(ge=0, le=2)
	timeout_seconds: float = Field(gt=0)
	tier_timeouts: LLMTierTimeoutSettings
	api_key: str = ""
	provider: str
	bedrock_model_id: str
	bedrock_region: str
	roles: LLMRolesSettings

	@field_validator("provider", "model", "bedrock_model_id", "bedrock_region", mode="before")
	@classmethod
	def _non_empty_string(cls, value: Any) -> str:
		text=str(value or "").strip()
		if not text:
			raise ValueError("must be a non-empty string")
		return text

	def role_value(self, role: str, key: str, default: Any = None) -> Any:
		"""Resolve role-specific value with fallback to the top-level LLM section."""
		role_settings=getattr(self.roles, role, None) if role else None
		if role_settings is not None:
			value=getattr(role_settings, key, None)
			if value is not None and not (isinstance(value, str) and not value.strip()):
				return value
		value=getattr(self, key, default)
		return value if value is not None else default

	def tier_timeout_map(self) -> dict[str, float]:
		"""Return model-tier timeouts in the shape expected by DefaultModelSelector."""
		return self.tier_timeouts.model_dump()

	def model_label_map(self) -> dict[str, str]:
		"""Return user/debug-facing labels for model routing traces."""
		return {
			"fast": self.roles.fast.model,
			"standard": self.model,
			"strong": self.roles.strong.model or self.model,
		}


def build_llm_settings(config: Any) -> LLMSettings:
	"""Build validated LLM settings from the YAML-backed config object."""
	try:
		return LLMSettings.model_validate(section_from_config(config, "llm"))
	except ValidationError as error:
		raise typed_settings_error("llm", error) from error
