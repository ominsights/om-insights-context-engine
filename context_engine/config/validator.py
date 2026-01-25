"""
Configuration validation for the Context Engine.

This module provides validation utilities to ensure that all required
configuration is present and valid at application startup.
"""

from typing import Any, Dict, List, Optional

from shared_layer.logging import StructuredLogger

from context_engine.exceptions.configuration import ConfigurationError

logger = StructuredLogger.get_logger("config-validator")


class ConfigValidator:
    """
    Validates configuration settings for the Context Engine.
    
    This class provides methods to validate required configuration keys,
    check value types, and ensure configuration consistency.
    """
    
    # Required configuration keys that must be present
    REQUIRED_KEYS = [
        "mongo.uri",
        "mongo.db_name",
        "mongo.collection_name",
        "mcp.servers",
        "llm.model",  # Changed from mcp.llm.model
        "llm.api_key",  # Changed from mcp.llm.api_key
    ]
    
    # Optional configuration keys with default values
    OPTIONAL_DEFAULTS = {
        "session_memory.use_inmemory_store": True,
        "session_memory.ttl_seconds": 86400,
        "session_memory.max_messages": 50,
        "mcp.timeout": 600,
        "llm.temperature": 0.0,  # Changed from mcp.llm.temperature
        "mcp.postprocessing.aoss_threshold": 80.0,
    }
    
    @staticmethod
    def _get_nested_value(config: Dict[str, Any], key_path: str) -> Optional[Any]:
        """
        Get a value from nested configuration using dot notation.
        
        Args:
            config: Configuration dictionary
            key_path: Dot-separated path to the configuration key (e.g., "mongo.uri")
            
        Returns:
            The configuration value if found, None otherwise
        """
        keys = key_path.split(".")
        value = config
        
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return None
        
        return value
    
    @staticmethod
    def _set_nested_value(config: Dict[str, Any], key_path: str, value: Any) -> None:
        """
        Set a value in nested configuration using dot notation.
        
        Args:
            config: Configuration dictionary
            key_path: Dot-separated path to the configuration key
            value: Value to set
        """
        keys = key_path.split(".")
        current = config
        
        for key in keys[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
        
        current[keys[-1]] = value
    
    @classmethod
    def validate_required_keys(cls, config: Dict[str, Any]) -> None:
        """
        Validate that all required configuration keys are present.
        
        Args:
            config: Configuration dictionary to validate
            
        Raises:
            ConfigurationError: If any required key is missing
        """
        missing_keys = []
        
        for key_path in cls.REQUIRED_KEYS:
            value = cls._get_nested_value(config, key_path)
            if value is None or (isinstance(value, str) and not value.strip()):
                missing_keys.append(key_path)
        
        if missing_keys:
            raise ConfigurationError(
                f"Missing required configuration keys: {', '.join(missing_keys)}",
                details={
                    "missing_keys": missing_keys,
                    "required_keys": cls.REQUIRED_KEYS,
                }
            )
    
    @classmethod
    def apply_defaults(cls, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply default values for optional configuration keys.
        
        Args:
            config: Configuration dictionary
            
        Returns:
            Configuration dictionary with defaults applied
        """
        for key_path, default_value in cls.OPTIONAL_DEFAULTS.items():
            current_value = cls._get_nested_value(config, key_path)
            if current_value is None:
                cls._set_nested_value(config, key_path, default_value)
                logger.info(f"Applied default value for {key_path}: {default_value}")
        
        return config
    
    @classmethod
    def validate_mcp_servers(cls, config: Dict[str, Any]) -> None:
        """
        Validate MCP server configuration.
        
        Args:
            config: Configuration dictionary
            
        Raises:
            ConfigurationError: If MCP server configuration is invalid
        """
        mcp_servers = cls._get_nested_value(config, "mcp.servers")
        
        if not mcp_servers:
            raise ConfigurationError(
                "MCP servers configuration is missing or empty",
                config_key="mcp.servers",
                details={"mcp_servers": mcp_servers}
            )
        
        if not isinstance(mcp_servers, dict):
            raise ConfigurationError(
                "MCP servers configuration must be a dictionary",
                config_key="mcp.servers",
                details={"type": type(mcp_servers).__name__}
            )
        
        # Validate each server configuration
        for server_name, server_config in mcp_servers.items():
            if not isinstance(server_config, dict):
                raise ConfigurationError(
                    f"MCP server '{server_name}' configuration must be a dictionary",
                    config_key=f"mcp.servers.{server_name}",
                    details={"server_name": server_name, "type": type(server_config).__name__}
                )
            
            # Check for required server fields
            if "url" not in server_config:
                raise ConfigurationError(
                    f"MCP server '{server_name}' is missing required 'url' field",
                    config_key=f"mcp.servers.{server_name}.url",
                    details={"server_name": server_name}
                )
    
    @classmethod
    def validate_numeric_ranges(cls, config: Dict[str, Any]) -> None:
        """
        Validate that numeric configuration values are within acceptable ranges.
        
        Args:
            config: Configuration dictionary
            
        Raises:
            ConfigurationError: If numeric values are out of range
        """
        # Validate timeout
        timeout = cls._get_nested_value(config, "mcp.timeout")
        if timeout is not None and (not isinstance(timeout, (int, float)) or timeout <= 0):
            raise ConfigurationError(
                "MCP timeout must be a positive number",
                config_key="mcp.timeout",
                details={"value": timeout}
            )
        
        # Validate temperature
        temperature = cls._get_nested_value(config, "llm.temperature")
        if temperature is not None and (not isinstance(temperature, (int, float)) or temperature < 0 or temperature > 2):
            raise ConfigurationError(
                "LLM temperature must be between 0 and 2",
                config_key="llm.temperature",
                details={"value": temperature}
            )
        
        # Validate AOSS threshold
        aoss_threshold = cls._get_nested_value(config, "mcp.postprocessing.aoss_threshold")
        if aoss_threshold is not None and (not isinstance(aoss_threshold, (int, float)) or aoss_threshold < 0 or aoss_threshold > 100):
            raise ConfigurationError(
                "AOSS threshold must be between 0 and 100",
                config_key="mcp.postprocessing.aoss_threshold",
                details={"value": aoss_threshold}
            )
        
        # Validate session memory settings
        ttl = cls._get_nested_value(config, "session_memory.ttl_seconds")
        if ttl is not None and (not isinstance(ttl, int) or ttl <= 0):
            raise ConfigurationError(
                "Session memory TTL must be a positive integer",
                config_key="session_memory.ttl_seconds",
                details={"value": ttl}
            )
        
        max_messages = cls._get_nested_value(config, "session_memory.max_messages")
        if max_messages is not None and (not isinstance(max_messages, int) or max_messages <= 0):
            raise ConfigurationError(
                "Session memory max_messages must be a positive integer",
                config_key="session_memory.max_messages",
                details={"value": max_messages}
            )
    
    @classmethod
    def validate_all(cls, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform all validation checks on the configuration.
        
        This method applies defaults, validates required keys, and performs
        all validation checks. It should be called during container initialization.
        
        Args:
            config: Configuration dictionary to validate
            
        Returns:
            Validated configuration dictionary with defaults applied
            
        Raises:
            ConfigurationError: If any validation check fails
        """
        logger.info("Starting configuration validation...")
        
        # Apply defaults first
        config = cls.apply_defaults(config)
        
        # Validate required keys
        cls.validate_required_keys(config)
        
        # Validate MCP servers
        cls.validate_mcp_servers(config)
        
        # Validate numeric ranges
        cls.validate_numeric_ranges(config)
        
        logger.info("Configuration validation completed successfully")
        
        return config
