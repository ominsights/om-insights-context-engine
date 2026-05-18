"""Helpers for building typed settings from DI/YAML config objects."""

from typing import Any

from pydantic import ValidationError

from context_engine.exceptions.configuration import ConfigurationError


def section_from_config(config: Any, section: str) -> dict[str, Any]:
	"""Return one YAML section from a DI Configuration, container, or plain dict."""
	source=getattr(config, "config", config)
	if isinstance(source, dict):
		value=source.get(section)
	else:
		try:
			accessor=getattr(source, section)
			value=accessor()
		except Exception:
			value=None
	if isinstance(value, dict):
		return value
	raise ConfigurationError(
		f"Configuration section '{section}' must be a dictionary",
		config_key=section,
		details={"section": section, "type": type(value).__name__},
	)


def typed_settings_error(section: str, error: ValidationError) -> ConfigurationError:
	"""Convert Pydantic validation details into CE's configuration error type."""
	return ConfigurationError(
		f"Invalid configuration for '{section}'",
		config_key=section,
		details={"validation_errors": error.errors(include_url=False, include_input=False)},
	)
