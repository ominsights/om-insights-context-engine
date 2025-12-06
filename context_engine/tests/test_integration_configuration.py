"""
Integration tests for configuration loading and management.

This module tests configuration loading from YAML, environment variable overrides,
validation, and consistency throughout the request lifecycle.
"""

import pytest
import os
import tempfile
import yaml
from pathlib import Path

from context_engine.di.context_engine_container import ContextEngineContainer
from context_engine.di.container_manager import ContainerManager
from context_engine.exceptions import ConfigurationError


class TestConfigurationIntegration:
    """Test suite for configuration loading and management."""
    
    @pytest.fixture(autouse=True)
    def reset_container(self):
        """Reset container before each test."""
        ContainerManager.reset()
        yield
        ContainerManager.reset()
    
    def test_configuration_loads_from_yaml(self):
        """
        Test that configuration is loaded from YAML file.
        
        Requirements: 10.1
        """
        # Initialize container which loads config from YAML
        container = ContextEngineContainer()
        
        # Verify configuration is loaded
        config = container.config
        assert config is not None
        
        # Verify MCP configuration section exists
        mcp_config = config.mcp
        assert mcp_config is not None
        
        # Verify specific configuration values are loaded
        timeout = mcp_config.timeout()
        assert timeout is not None
        assert isinstance(timeout, int)
        
        llm_model = mcp_config.llm.model()
        assert llm_model is not None
        assert isinstance(llm_model, str)
    
    def test_configuration_values_are_type_safe(self):
        """
        Test that configuration values are type-safe.
        
        Requirements: 10.2
        """
        container = ContextEngineContainer()
        
        # Test integer values
        timeout = container.config.mcp.timeout()
        assert isinstance(timeout, int)
        
        # Test float values
        temperature = container.config.mcp.llm.temperature()
        assert isinstance(temperature, (int, float))
        
        # Test string values
        model = container.config.mcp.llm.model()
        assert isinstance(model, str)
        
        # Test dictionary values
        servers = container.config.mcp.servers()
        assert isinstance(servers, dict)
    
    def test_configuration_consistency_across_containers(self):
        """
        Test that configuration is consistent between main and MCP containers.
        
        Requirements: 10.1, 10.2
        """
        container = ContextEngineContainer()
        
        # Get configuration from main container
        main_timeout = container.config.mcp.timeout()
        main_model = container.config.mcp.llm.model()
        main_temp = container.config.mcp.llm.temperature()
        
        # Get configuration from MCP sub-container
        mcp_timeout = container.mcp.config.timeout()
        mcp_model = container.mcp.config.llm.model()
        mcp_temp = container.mcp.config.llm.temperature()
        
        # Verify consistency
        assert main_timeout == mcp_timeout
        assert main_model == mcp_model
        assert main_temp == mcp_temp
    
    def test_configuration_consistency_throughout_request_lifecycle(self):
        """
        Test that configuration remains consistent throughout request processing.
        
        Requirements: 10.1, 10.2
        """
        container = ContextEngineContainer()
        
        # Get configuration values at start
        initial_timeout = container.config.mcp.timeout()
        initial_model = container.config.mcp.llm.model()
        
        # Access services (simulating request processing)
        mcp_client = container.mcp.mcp_client()
        llm = container.mcp.llm()
        
        # Get configuration values again
        final_timeout = container.config.mcp.timeout()
        final_model = container.config.mcp.llm.model()
        
        # Verify configuration hasn't changed
        assert initial_timeout == final_timeout
        assert initial_model == final_model
        
        # Verify services use the same configuration
        assert mcp_client.timeout == initial_timeout
        assert llm.model_name == initial_model
    
    def test_configuration_singleton_behavior(self):
        """
        Test that configuration is loaded once and reused.
        
        Requirements: 10.1
        """
        container = ContextEngineContainer()
        
        # Access configuration multiple times
        config1 = container.config
        config2 = container.config
        config3 = container.config
        
        # Verify same instance is returned
        assert config1 is config2
        assert config2 is config3
    
    def test_mcp_servers_configuration_structure(self):
        """
        Test that MCP servers configuration has correct structure.
        
        Requirements: 10.1, 10.2
        """
        container = ContextEngineContainer()
        
        servers = container.config.mcp.servers()
        assert isinstance(servers, dict)
        
        # Verify each server has required fields
        for server_name, server_config in servers.items():
            assert isinstance(server_name, str)
            assert isinstance(server_config, dict)
            # Server config should have command and args
            assert "command" in server_config or "url" in server_config
    
    def test_llm_configuration_completeness(self):
        """
        Test that LLM configuration has all required fields.
        
        Requirements: 10.1, 10.2
        """
        container = ContextEngineContainer()
        
        llm_config = container.config.mcp.llm
        
        # Verify required LLM configuration fields
        model = llm_config.model()
        assert model is not None
        assert len(model) > 0
        
        temperature = llm_config.temperature()
        assert temperature is not None
        assert 0.0 <= temperature <= 2.0
        
        # max_tokens may be optional in configuration
        # Just verify we can access it without error
        max_tokens = llm_config.max_tokens()
        if max_tokens is not None:
            assert max_tokens > 0
    
    def test_configuration_propagation_to_services(self):
        """
        Test that configuration is properly propagated to all services.
        
        Requirements: 10.1, 10.2
        """
        container = ContextEngineContainer()
        
        # Get configuration values
        expected_timeout = container.config.mcp.timeout()
        expected_model = container.config.mcp.llm.model()
        expected_temp = container.config.mcp.llm.temperature()
        
        # Get services
        mcp_client = container.mcp.mcp_client()
        llm = container.mcp.llm()
        
        # Verify services use correct configuration
        assert mcp_client.timeout == expected_timeout
        assert llm.model_name == expected_model
        assert llm.temperature == expected_temp
    
    def test_container_manager_configuration_consistency(self):
        """
        Test that ContainerManager maintains configuration consistency.
        
        Requirements: 10.1, 10.2
        """
        # Initialize via ContainerManager
        container1 = ContainerManager.initialize()
        container2 = ContainerManager.get_container()
        
        # Verify same container instance
        assert container1 is container2
        
        # Verify configuration is consistent
        config1_timeout = container1.config.mcp.timeout()
        config2_timeout = container2.config.mcp.timeout()
        assert config1_timeout == config2_timeout
        
        config1_model = container1.config.mcp.llm.model()
        config2_model = container2.config.mcp.llm.model()
        assert config1_model == config2_model
    
    def test_configuration_default_values(self):
        """
        Test that configuration has sensible default values.
        
        Requirements: 10.1
        """
        container = ContextEngineContainer()
        
        # Verify default timeout is reasonable
        timeout = container.config.mcp.timeout()
        assert timeout > 0
        assert timeout <= 1000  # Should be reasonable (under 1000 seconds)
        
        # Verify default temperature is reasonable
        temperature = container.config.mcp.llm.temperature()
        assert 0.0 <= temperature <= 2.0
        
        # Verify default max_tokens is reasonable (if configured)
        max_tokens = container.config.mcp.llm.max_tokens()
        if max_tokens is not None:
            assert max_tokens > 0
            assert max_tokens <= 100000  # Should be within reasonable limits
    
    def test_configuration_validation_on_initialization(self):
        """
        Test that configuration is validated during container initialization.
        
        Requirements: 10.2, 10.3
        """
        # This test verifies that the container initializes successfully
        # with valid configuration
        container = ContextEngineContainer()
        
        # If we get here, configuration validation passed
        assert container is not None
        assert container.config is not None
        
        # Verify we can access all required configuration sections
        assert container.config.mcp is not None
        assert container.config.mcp.llm is not None
        assert container.config.mcp.servers is not None
    
    def test_multiple_container_instances_share_configuration(self):
        """
        Test that multiple container instances share the same configuration.
        
        Requirements: 10.1
        """
        # Create multiple containers (though in practice we use singleton)
        container1 = ContextEngineContainer()
        container2 = ContextEngineContainer()
        
        # Get configuration values from both
        timeout1 = container1.config.mcp.timeout()
        timeout2 = container2.config.mcp.timeout()
        
        model1 = container1.config.mcp.llm.model()
        model2 = container2.config.mcp.llm.model()
        
        # Verify same values (loaded from same source)
        assert timeout1 == timeout2
        assert model1 == model2
    
    def test_configuration_access_methods_are_type_safe(self):
        """
        Test that configuration access methods return correct types.
        
        Requirements: 10.2
        """
        container = ContextEngineContainer()
        
        # Test various configuration access patterns
        mcp_config = container.config.mcp
        
        # Timeout should be int
        timeout = mcp_config.timeout()
        assert isinstance(timeout, int)
        
        # LLM config should have correct types
        llm_config = mcp_config.llm
        assert isinstance(llm_config.model(), str)
        assert isinstance(llm_config.temperature(), (int, float))
        
        # max_tokens may be None if not configured
        max_tokens = llm_config.max_tokens()
        if max_tokens is not None:
            assert isinstance(max_tokens, int)
        
        # Servers should be dict
        servers = mcp_config.servers()
        assert isinstance(servers, dict)
    
    def test_configuration_loaded_before_service_initialization(self):
        """
        Test that configuration is loaded before services are initialized.
        
        Requirements: 10.1, 10.3
        """
        container = ContextEngineContainer()
        
        # Configuration should be accessible immediately
        config = container.config
        assert config is not None
        
        # Services should be able to access configuration
        mcp_client = container.mcp.mcp_client()
        assert mcp_client is not None
        
        # Service should have configuration values
        assert mcp_client.timeout is not None
        assert mcp_client.timeout > 0
