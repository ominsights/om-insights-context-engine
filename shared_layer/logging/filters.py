# shared_layer/logging/filters.py
"""Sensitive data filtering for log messages and structured data.

This module provides automatic redaction of sensitive information from logs,
including passwords, secrets, API keys, tokens, and other credentials.

Usage:
    filter = SensitiveDataFilter()
    safe_msg = filter.filter_string("password=secret123")
    safe_dict = filter.filter_dict({"password": "secret", "name": "John"})
"""

import re
from typing import Any, Dict, List, Set, Optional

REDACTED = "[REDACTED]"

# Keys that should have their values redacted (case-insensitive matching)
SENSITIVE_KEYS: Set[str] = {
    "password",
    "secret",
    "key",
    "token",
    "api_key",
    "apikey",
    "credential",
    "auth",
    "bearer",
    "authorization",
    "credit_card",
    "creditcard",
    "ssn",
    "social_security",
    "private_key",
    "privatekey",
    "access_token",
    "refresh_token",
}

# Patterns to redact in string values
SENSITIVE_PATTERNS: List[str] = [
    r"password['\"]?\s*[:=]\s*['\"]?[^'\"\s,}]+",      # password=xxx
    r"secret['\"]?\s*[:=]\s*['\"]?[^'\"\s,}]+",        # secret=xxx
    r"token['\"]?\s*[:=]\s*['\"]?[^'\"\s,}]+",         # token=xxx
    r"api[_-]?key['\"]?\s*[:=]\s*['\"]?[^'\"\s,}]+",   # api_key=xxx
    r"Bearer\s+[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+",  # JWT tokens
    r"credential['\"]?\s*[:=]\s*['\"]?[^'\"\s,}]+",    # credential=xxx
]


class SensitiveDataFilter:
    """Filter sensitive data from log messages and structured data.
    
    This filter automatically redacts sensitive information based on:
    1. Key names (e.g., "password", "api_key", "token")
    2. String patterns (e.g., "password=xxx", JWT tokens)
    
    The filter does NOT modify the original data - it creates filtered copies.
    
    Usage:
        filter = SensitiveDataFilter()
        safe_msg = filter.filter_string("password=secret123")
        safe_dict = filter.filter_dict({"password": "secret", "name": "John"})
        
        # With custom patterns
        filter = SensitiveDataFilter(
            extra_keys={"custom_secret"},
            extra_patterns=[r"my_pattern=\\w+"]
        )
    """
    
    def __init__(
        self,
        extra_keys: Optional[Set[str]] = None,
        extra_patterns: Optional[List[str]] = None
    ):
        """Initialize the filter with optional custom patterns.
        
        Args:
            extra_keys: Additional key names to redact (case-insensitive)
            extra_patterns: Additional regex patterns to redact in strings
        """
        self.sensitive_keys = SENSITIVE_KEYS.copy()
        if extra_keys:
            self.sensitive_keys.update(k.lower() for k in extra_keys)
        
        self.patterns = [re.compile(p, re.IGNORECASE) for p in SENSITIVE_PATTERNS]
        if extra_patterns:
            self.patterns.extend([re.compile(p, re.IGNORECASE) for p in extra_patterns])
    
    def filter_string(self, value: str) -> str:
        """Filter sensitive patterns from a string.
        
        Args:
            value: The string to filter
            
        Returns:
            String with sensitive patterns replaced by [REDACTED]
        """
        if not isinstance(value, str):
            return value
        
        result = value
        for pattern in self.patterns:
            result = pattern.sub(REDACTED, result)
        return result
    
    def filter_dict(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Filter sensitive keys from a dictionary (recursive).
        
        Args:
            data: Dictionary to filter
            
        Returns:
            New dictionary with sensitive values replaced by [REDACTED]
        """
        if not isinstance(data, dict):
            return data
        
        result = {}
        for key, value in data.items():
            key_lower = key.lower()
            # Check if key contains any sensitive keyword
            if any(sensitive in key_lower for sensitive in self.sensitive_keys):
                result[key] = REDACTED
            elif isinstance(value, dict):
                result[key] = self.filter_dict(value)
            elif isinstance(value, list):
                result[key] = [
                    self.filter_dict(item) if isinstance(item, dict)
                    else self.filter_string(item) if isinstance(item, str)
                    else item
                    for item in value
                ]
            elif isinstance(value, str):
                result[key] = self.filter_string(value)
            else:
                result[key] = value
        return result
    
    def filter(self, data: Any) -> Any:
        """Filter any data type.
        
        Args:
            data: Data to filter (dict, str, list, or other)
            
        Returns:
            Filtered copy of the data
        """
        if isinstance(data, dict):
            return self.filter_dict(data)
        elif isinstance(data, str):
            return self.filter_string(data)
        elif isinstance(data, list):
            return [self.filter(item) for item in data]
        return data
