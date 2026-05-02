"""
Configuration validation for the Context Engine.

Extends BaseConfigValidator with CE-specific required keys,
defaults, numeric ranges, and MCP server validation.
"""

from typing import Any, Dict

from context_engine.exceptions.configuration import ConfigurationError
from shared_layer.config import BaseConfigValidator
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("config-validator")


class ConfigValidator(BaseConfigValidator):
	"""
	Context Engine configuration validator.

	Inherits dot-notation access, required key checks, defaults,
	and numeric range validation from BaseConfigValidator.
	Adds MCP server structure validation.
	"""

	REQUIRED_KEYS=["mongo.uri", "mongo.db_name", "mongo.collection_name", "mcp.servers", "llm.model"]

	OPTIONAL_DEFAULTS={"session_memory.use_inmemory_store": True, "session_memory.ttl_seconds": 86400,
					   "session_memory.max_messages": 50, "mcp.timeout": 24, "llm.temperature": 0.0,
					   "mcp.postprocessing.aoss_threshold": 80.0, }

	# (key_path, min, max, must_be_int)
	NUMERIC_RANGES=[("mcp.timeout", 0, None, False), ("llm.temperature", 0, 2, False),
					("mcp.postprocessing.aoss_threshold", 0, 100, False), ("session_memory.ttl_seconds", 1, None, True),
					("session_memory.max_messages", 1, None, True), ]

	@classmethod
	def validate_mcp_servers(cls, config: Dict[str, Any]) -> None:
		"""Validate MCP server configuration structure."""
		mcp_servers=cls._get_nested_value(config, "mcp.servers")

		if not mcp_servers:
			raise ConfigurationError("MCP servers configuration is missing or empty", config_key="mcp.servers",
									 details={"mcp_servers": mcp_servers}, )

		if not isinstance(mcp_servers, dict):
			raise ConfigurationError("MCP servers configuration must be a dictionary", config_key="mcp.servers",
									 details={"type": type(mcp_servers).__name__}, )

		for server_name, server_config in mcp_servers.items():
			if not isinstance(server_config, dict):
				raise ConfigurationError(f"MCP server '{server_name}' configuration must be a dictionary",
										 config_key=f"mcp.servers.{server_name}",
										 details={"server_name": server_name, "type": type(server_config).__name__}, )

			if "url" not in server_config:
				raise ConfigurationError(f"MCP server '{server_name}' is missing required 'url' field",
										 config_key=f"mcp.servers.{server_name}.url",
										 details={"server_name": server_name}, )

			transport=str(server_config.get("transport") or "http").strip().lower().replace("-", "_")
			if transport not in {"http", "streamable_http"}:
				raise ConfigurationError(f"MCP server '{server_name}' has unsupported transport '{transport}'",
										 config_key=f"mcp.servers.{server_name}.transport",
										 details={"server_name": server_name,
												  "supported": ["http", "streamable_http", "streamable-http"]}, )

	@classmethod
	def validate_all(cls, config: Dict[str, Any]) -> Dict[str, Any]:
		"""Run base validation + MCP server validation.

		Wraps ValueError from base into ConfigurationError for CE.
		"""
		try:
			config=super().validate_all(config, logger)
		except ValueError as e:
			raise ConfigurationError(str(e)) from e

		llm_provider=((cls._get_nested_value(config, "llm.provider") or "openai")).lower()
		llm_api_key=cls._get_nested_value(config, "llm.api_key")
		if llm_provider=="openai" and (llm_api_key is None or (isinstance(llm_api_key, str) and not llm_api_key.strip())):
			raise ConfigurationError("Missing required configuration key: llm.api_key", config_key="llm.api_key")

		# CE-specific: validate MCP server structure
		cls.validate_mcp_servers(config)

		return config
