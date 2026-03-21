# shared_layer/config/__init__.py
"""
Configuration utilities for OmInsights services.

Provides a base config validator that services subclass with their
own REQUIRED_KEYS and OPTIONAL_DEFAULTS.

Usage:
    from shared_layer.config import BaseConfigValidator

    class MyServiceValidator(BaseConfigValidator):
        REQUIRED_KEYS = ["mongo.uri", "mongo.db_name"]
        OPTIONAL_DEFAULTS = {"log_level": "INFO"}
"""

from shared_layer.config.base_validator import BaseConfigValidator

__all__ = ["BaseConfigValidator"]
