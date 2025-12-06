"""
Tests for configuration validation.

This module tests the configuration validation functionality to ensure
that required configuration is validated at startup and invalid configuration
is properly rejected.
"""

import pytest
import tempfile
import os
import yaml
from context_engine.config.validator import ConfigValidator
from context_engine.exceptions.configuration import ConfigurationError


class TestConfigValidator:
    """Test suite for ConfigValidator."""
    
    def test_validate_required_keys_success(self):
        """Test that validation passes with all required keys present."""
        config = {
            'mongo': {
                'uri': 'mongodb://localhost:27017',
                'db_name': 'test_db',
                'collection_name': 'test_collection'
            },
            'mcp': {
                'servers': {
                    'default': {
                        'url': 'http://localhost:8000'
                    }
                },
                'llm': {
                    'model': 'gpt-4',
                    'api_key': 'test_key'
                }
            }
        }
        
        # Should not raise any exception
        ConfigValidator.validate_required_keys(config)
    
    def test_validate_required_keys_missing_mongo_uri(self):
        """Test that validation fails when MongoDB URI is missing."""
        config = {
            'mongo': {
                'db_name': 'test_db',
                'collection_name': 'test_collection'
            },
            'mcp': {
                'servers': {'default': {'url': 'http://localhost:8000'}},
                'llm': {'model': 'gpt-4', 'api_key': 'test_key'}
            }
        }
        
        with pytest.raises(ConfigurationError) as exc_info:
            ConfigValidator.validate_required_keys(config)
        
        assert 'mongo.uri' in exc_info.value.message
    
    def test_validate_required_keys_empty_string(self):
        """Test that validation fails when required key is empty string."""
        config = {
            'mongo': {
                'uri': '',  # Empty string should fail
                'db_name': 'test_db',
                'collection_name': 'test_collection'
            },
            'mcp': {
                'servers': {'default': {'url': 'http://localhost:8000'}},
                'llm': {'model': 'gpt-4', 'api_key': 'test_key'}
            }
        }
        
        with pytest.raises(ConfigurationError) as exc_info:
            ConfigValidator.validate_required_keys(config)
        
        assert 'mongo.uri' in exc_info.value.message
    
    def test_apply_defaults(self):
        """Test that default values are applied for optional keys."""
        config = {
            'mongo': {
                'uri': 'mongodb://localhost:27017',
                'db_name': 'test_db',
                'collection_name': 'test_collection'
            },
            'mcp': {
                'servers': {'default': {'url': 'http://localhost:8000'}},
                'llm': {'model': 'gpt-4', 'api_key': 'test_key'}
            }
        }
        
        result = ConfigValidator.apply_defaults(config)
        
        # Check that defaults were applied
        assert result['session_memory']['use_inmemory_store'] is True
        assert result['session_memory']['ttl_seconds'] == 86400
        assert result['session_memory']['max_messages'] == 50
        assert result['mcp']['timeout'] == 600
        assert result['mcp']['llm']['temperature'] == 0.0
        assert result['mcp']['postprocessing']['aoss_threshold'] == 80.0
    
    def test_validate_mcp_servers_missing(self):
        """Test that validation fails when MCP servers are missing."""
        config = {
            'mongo': {
                'uri': 'mongodb://localhost:27017',
                'db_name': 'test_db',
                'collection_name': 'test_collection'
            },
            'mcp': {
                'llm': {'model': 'gpt-4', 'api_key': 'test_key'}
            }
        }
        
        with pytest.raises(ConfigurationError) as exc_info:
            ConfigValidator.validate_mcp_servers(config)
        
        assert 'MCP servers' in exc_info.value.message
    
    def test_validate_mcp_servers_missing_url(self):
        """Test that validation fails when MCP server URL is missing."""
        config = {
            'mongo': {
                'uri': 'mongodb://localhost:27017',
                'db_name': 'test_db',
                'collection_name': 'test_collection'
            },
            'mcp': {
                'servers': {
                    'default': {}  # Missing URL
                },
                'llm': {'model': 'gpt-4', 'api_key': 'test_key'}
            }
        }
        
        with pytest.raises(ConfigurationError) as exc_info:
            ConfigValidator.validate_mcp_servers(config)
        
        assert 'url' in exc_info.value.message
    
    def test_validate_numeric_ranges_invalid_timeout(self):
        """Test that validation fails for invalid timeout."""
        config = {
            'mongo': {
                'uri': 'mongodb://localhost:27017',
                'db_name': 'test_db',
                'collection_name': 'test_collection'
            },
            'mcp': {
                'timeout': -100,  # Invalid negative timeout
                'servers': {'default': {'url': 'http://localhost:8000'}},
                'llm': {'model': 'gpt-4', 'api_key': 'test_key'}
            }
        }
        
        with pytest.raises(ConfigurationError) as exc_info:
            ConfigValidator.validate_numeric_ranges(config)
        
        assert 'timeout' in exc_info.value.message
    
    def test_validate_numeric_ranges_invalid_temperature(self):
        """Test that validation fails for invalid temperature."""
        config = {
            'mongo': {
                'uri': 'mongodb://localhost:27017',
                'db_name': 'test_db',
                'collection_name': 'test_collection'
            },
            'mcp': {
                'servers': {'default': {'url': 'http://localhost:8000'}},
                'llm': {
                    'model': 'gpt-4',
                    'api_key': 'test_key',
                    'temperature': 5.0  # Invalid temperature > 2
                }
            }
        }
        
        with pytest.raises(ConfigurationError) as exc_info:
            ConfigValidator.validate_numeric_ranges(config)
        
        assert 'temperature' in exc_info.value.message
    
    def test_validate_numeric_ranges_invalid_aoss_threshold(self):
        """Test that validation fails for invalid AOSS threshold."""
        config = {
            'mongo': {
                'uri': 'mongodb://localhost:27017',
                'db_name': 'test_db',
                'collection_name': 'test_collection'
            },
            'mcp': {
                'servers': {'default': {'url': 'http://localhost:8000'}},
                'llm': {'model': 'gpt-4', 'api_key': 'test_key'},
                'postprocessing': {
                    'aoss_threshold': 150.0  # Invalid threshold > 100
                }
            }
        }
        
        with pytest.raises(ConfigurationError) as exc_info:
            ConfigValidator.validate_numeric_ranges(config)
        
        assert 'AOSS threshold' in exc_info.value.message
    
    def test_validate_all_success(self):
        """Test that full validation passes with valid configuration."""
        config = {
            'mongo': {
                'uri': 'mongodb://localhost:27017',
                'db_name': 'test_db',
                'collection_name': 'test_collection'
            },
            'mcp': {
                'servers': {
                    'default': {
                        'url': 'http://localhost:8000'
                    }
                },
                'llm': {
                    'model': 'gpt-4',
                    'api_key': 'test_key'
                }
            }
        }
        
        # Should not raise any exception and should return config with defaults
        result = ConfigValidator.validate_all(config)
        
        # Verify defaults were applied
        assert 'session_memory' in result
        assert result['session_memory']['use_inmemory_store'] is True
