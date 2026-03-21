# shared_layer/config/base_validator.py
"""
Base configuration validator for OmInsights services.

Provides reusable config validation logic:
- Dot-notation nested config access
- Required key validation
- Default value application
- Numeric range validation
- Composable validate_all() pipeline

Services subclass and set REQUIRED_KEYS + OPTIONAL_DEFAULTS.

Usage:
    from shared_layer.config import BaseConfigValidator

    class ContextEngineValidator(BaseConfigValidator):
        REQUIRED_KEYS = ["mongo.uri", "mongo.db_name", "llm.model"]
        OPTIONAL_DEFAULTS = {"llm.temperature": 0.0, "mcp.timeout": 600}
        
        # Optional: add service-specific validation
        @classmethod
        def validate_all(cls, config, logger=None):
            config = super().validate_all(config, logger)
            cls._validate_mcp_servers(config)
            return config
"""

from typing import Any, Dict, List, Optional, Tuple


class BaseConfigValidator:
    """
    Base configuration validator.
    
    Subclass and override:
    - REQUIRED_KEYS: list of dot-notation keys that must be present
    - OPTIONAL_DEFAULTS: dict of dot-notation key -> default value
    - NUMERIC_RANGES: list of (key, min, max, must_be_int) tuples
    """

    REQUIRED_KEYS: List[str] = []
    OPTIONAL_DEFAULTS: Dict[str, Any] = {}
    NUMERIC_RANGES: List[Tuple[str, Optional[float], Optional[float], bool]] = []

    @staticmethod
    def _get_nested_value(config: Dict[str, Any], key_path: str) -> Optional[Any]:
        """Get a value from nested config using dot notation.
        
        Args:
            config: Configuration dictionary
            key_path: Dot-separated path (e.g., "mongo.uri")
            
        Returns:
            Value if found, None otherwise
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
        """Set a value in nested config using dot notation.
        
        Args:
            config: Configuration dictionary
            key_path: Dot-separated path (e.g., "mongo.uri")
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
    def validate_required_keys(cls, config: Dict[str, Any]) -> List[str]:
        """Validate that all required keys are present.
        
        Args:
            config: Configuration dictionary
            
        Returns:
            List of missing key paths (empty if all present)
        """
        missing = []

        for key_path in cls.REQUIRED_KEYS:
            value = cls._get_nested_value(config, key_path)
            if value is None or (isinstance(value, str) and not value.strip()):
                missing.append(key_path)

        return missing

    @classmethod
    def apply_defaults(cls, config: Dict[str, Any], logger=None) -> Dict[str, Any]:
        """Apply default values for optional keys.
        
        Args:
            config: Configuration dictionary
            logger: Optional logger for debug output
            
        Returns:
            Config with defaults applied
        """
        for key_path, default_value in cls.OPTIONAL_DEFAULTS.items():
            current_value = cls._get_nested_value(config, key_path)
            if current_value is None:
                cls._set_nested_value(config, key_path, default_value)
                if logger:
                    logger.debug(f"Applied default: {key_path}={default_value}")

        return config

    @classmethod
    def validate_numeric_ranges(cls, config: Dict[str, Any]) -> List[str]:
        """Validate numeric values are within acceptable ranges.
        
        Uses NUMERIC_RANGES: list of (key_path, min_val, max_val, must_be_int)
        - min_val/max_val can be None for unbounded
        - must_be_int: if True, value must be int (not float)
        
        Args:
            config: Configuration dictionary
            
        Returns:
            List of error messages (empty if all valid)
        """
        errors = []

        for key_path, min_val, max_val, must_be_int in cls.NUMERIC_RANGES:
            value = cls._get_nested_value(config, key_path)
            if value is None:
                continue

            if must_be_int and not isinstance(value, int):
                errors.append(f"{key_path} must be an integer, got {type(value).__name__}")
                continue

            if not isinstance(value, (int, float)):
                errors.append(f"{key_path} must be numeric, got {type(value).__name__}")
                continue

            if min_val is not None and value < min_val:
                errors.append(f"{key_path} must be >= {min_val}, got {value}")

            if max_val is not None and value > max_val:
                errors.append(f"{key_path} must be <= {max_val}, got {value}")

        return errors

    @classmethod
    def validate_all(cls, config: Dict[str, Any], logger=None) -> Dict[str, Any]:
        """Run full validation pipeline.
        
        1. Apply defaults
        2. Check required keys
        3. Validate numeric ranges
        
        Args:
            config: Configuration dictionary
            logger: Optional logger
            
        Returns:
            Validated config with defaults applied
            
        Raises:
            ValueError: If validation fails (services can catch and wrap
                       in their own ConfigurationError)
        """
        if logger:
            logger.info("Starting configuration validation...")

        # 1. Apply defaults
        config = cls.apply_defaults(config, logger)

        # 2. Required keys
        missing = cls.validate_required_keys(config)
        if missing:
            raise ValueError(
                f"Missing required configuration keys: {', '.join(missing)}"
            )

        # 3. Numeric ranges
        range_errors = cls.validate_numeric_ranges(config)
        if range_errors:
            raise ValueError(
                f"Configuration validation errors: {'; '.join(range_errors)}"
            )

        if logger:
            logger.info("Configuration validation completed successfully")

        return config
