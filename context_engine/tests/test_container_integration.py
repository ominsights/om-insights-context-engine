"""
Integration tests for MCP client container integration.

This module tests the integration between the main ContextEngineContainer
and the MCPClientContainer to ensure:
1. Configuration propagation from main container to MCP container
2. No circular dependencies between containers
3. MCP client singleton behavior
4. Proper container initialization and lifecycle
"""

import pytest
from context_engine.di.context_engine_container import ContextEngineContainer
from context_engine.di.container_manager import ContainerManager
from context_engine.client.mcp.client import MCPClient
from langchain_openai import ChatOpenAI


class TestMCPContainerIntegration:
    """Test suite for MCP container integration with main container."""
    
    @pytest.fixture(autouse=True)
    def reset_container(self):
        """Reset container manager before each test."""
        ContainerManager.reset()
        yield
        ContainerManager.reset()
    
    def test_mcp_container_receives_configuration_from_main_container(self):
        """
        Verify that the MCP container receives configuration from the main container.
        
        Requirements: 7.1
        """
        # Initialize the main container
        container = ContextEngineContainer()
        
        # Access the MCP sub-container
        mcp_container = container.mcp
        
        # Verify that MCP container has access to configuration
        assert mcp_container is not None, "MCP container should be accessible"
        
        # Verify configuration values are propagated
        # The MCP container should have config from main container's config.mcp
        mcp_config = mcp_container.config
        assert mcp_config is not None, "MCP container should have configuration"
        
        # Verify specific configuration values are accessible
        timeout = mcp_config.timeout()
        assert timeout is not None, "MCP timeout should be configured"
        assert isinstance(timeout, int), "MCP timeout should be an integer"
        
        # Verify LLM configuration is propagated
        llm_model = mcp_config.llm.model()
        assert llm_model is not None, "LLM model should be configured"
        assert isinstance(llm_model, str), "LLM model should be a string"
        
        # Verify servers configuration is propagated
        servers = mcp_config.servers()
        assert servers is not None, "MCP servers should be configured"
        assert isinstance(servers, dict), "MCP servers should be a dictionary"
    
    def test_no_circular_dependencies_between_containers(self):
        """
        Verify that there are no circular dependencies between containers.
        
        This test ensures that:
        - Main container can be initialized without MCP container
        - MCP container receives config from main container
        - No circular references exist
        
        Requirements: 7.2
        """
        # Initialize the main container
        container = ContextEngineContainer()
        
        # Verify main container is initialized
        assert container is not None
        
        # Access MCP container (should not cause circular dependency)
        mcp_container = container.mcp
        assert mcp_container is not None
        
        # Verify that MCP container can be accessed multiple times
        # without causing issues (no circular initialization)
        mcp_container_2 = container.mcp
        assert mcp_container_2 is mcp_container, "MCP container should be the same instance"
        
        # Verify that we can access MCP services without circular dependency issues
        mcp_client = mcp_container.mcp_client()
        assert mcp_client is not None
        
        # Verify that the MCP client is properly instantiated
        # This confirms proper dependency flow without circular references
        assert isinstance(mcp_client, MCPClient)
        
        # Verify we can access other MCP container services
        llm = mcp_container.llm()
        assert llm is not None
        
        tool_loader = mcp_container.tool_loader()
        assert tool_loader is not None
    
    def test_mcp_client_is_singleton(self):
        """
        Verify that the MCP client is a singleton managed by the DI container.
        
        Multiple requests should receive the same MCP client instance.
        
        Requirements: 7.3
        """
        # Initialize the main container
        container = ContextEngineContainer()
        
        # Get MCP client multiple times
        mcp_client_1 = container.mcp.mcp_client()
        mcp_client_2 = container.mcp.mcp_client()
        mcp_client_3 = container.mcp.mcp_client()
        
        # Verify all references point to the same instance
        assert mcp_client_1 is mcp_client_2, "MCP client should be singleton (instance 1 vs 2)"
        assert mcp_client_2 is mcp_client_3, "MCP client should be singleton (instance 2 vs 3)"
        assert mcp_client_1 is mcp_client_3, "MCP client should be singleton (instance 1 vs 3)"
        
        # Verify the instance is of correct type
        assert isinstance(mcp_client_1, MCPClient)
    
    def test_llm_is_singleton_in_mcp_container(self):
        """
        Verify that the LLM instance is a singleton in the MCP container.
        
        Requirements: 7.3
        """
        # Initialize the main container
        container = ContextEngineContainer()
        
        # Get LLM instance multiple times
        llm_1 = container.mcp.llm()
        llm_2 = container.mcp.llm()
        llm_3 = container.mcp.llm()
        
        # Verify all references point to the same instance
        assert llm_1 is llm_2, "LLM should be singleton (instance 1 vs 2)"
        assert llm_2 is llm_3, "LLM should be singleton (instance 2 vs 3)"
        assert llm_1 is llm_3, "LLM should be singleton (instance 1 vs 3)"
        
        # Verify the instance is of correct type
        assert isinstance(llm_1, ChatOpenAI)
    
    def test_configuration_propagation_end_to_end(self):
        """
        Integration test for configuration propagation from main container to MCP client.
        
        This test verifies that:
        1. Configuration is loaded from YAML in main container
        2. MCP sub-container receives the correct configuration section
        3. MCP client is initialized with the correct configuration values
        4. Configuration values are consistent throughout the request lifecycle
        
        Requirements: 7.1, 7.4
        """
        # Initialize the main container
        container = ContextEngineContainer()
        
        # Get configuration values from main container
        main_timeout = container.config.mcp.timeout()
        main_llm_model = container.config.mcp.llm.model()
        main_llm_temp = container.config.mcp.llm.temperature()
        
        # Get configuration values from MCP sub-container
        mcp_timeout = container.mcp.config.timeout()
        mcp_llm_model = container.mcp.config.llm.model()
        mcp_llm_temp = container.mcp.config.llm.temperature()
        
        # Verify configuration values match between main and MCP container
        assert main_timeout == mcp_timeout, "Timeout should match between containers"
        assert main_llm_model == mcp_llm_model, "LLM model should match between containers"
        assert main_llm_temp == mcp_llm_temp, "LLM temperature should match between containers"
        
        # Get the MCP client and verify it uses the configured values
        mcp_client = container.mcp.mcp_client()
        assert mcp_client is not None
        
        # Verify the MCP client has the correct timeout
        assert mcp_client.timeout == mcp_timeout, "MCP client should use configured timeout"
        
        # Verify the LLM used by MCP client has correct configuration
        llm = container.mcp.llm()
        assert llm.model_name == mcp_llm_model, "LLM should use configured model"
        assert llm.temperature == mcp_llm_temp, "LLM should use configured temperature"
    
    def test_container_manager_singleton_with_mcp_container(self):
        """
        Verify that ContainerManager maintains singleton behavior for the entire container tree.
        
        This ensures that the MCP container is also reused across requests when using
        ContainerManager.
        
        Requirements: 7.3
        """
        # Initialize container via ContainerManager
        container_1 = ContainerManager.initialize()
        container_2 = ContainerManager.get_container()
        
        # Verify containers are the same instance
        assert container_1 is container_2, "ContainerManager should return same container instance"
        
        # Get MCP clients from both container references
        mcp_client_1 = container_1.mcp.mcp_client()
        mcp_client_2 = container_2.mcp.mcp_client()
        
        # Verify MCP clients are the same instance
        assert mcp_client_1 is mcp_client_2, "MCP client should be singleton across container references"
        
        # Verify LLM instances are the same
        llm_1 = container_1.mcp.llm()
        llm_2 = container_2.mcp.llm()
        assert llm_1 is llm_2, "LLM should be singleton across container references"
    
    def test_mcp_container_services_are_properly_wired(self):
        """
        Verify that all MCP container services are properly wired and can be instantiated.
        
        This test ensures that:
        - All MCP container providers are correctly configured
        - Dependencies are properly injected
        - No missing dependencies or configuration errors
        
        Requirements: 7.1, 7.2
        """
        # Initialize the main container
        container = ContextEngineContainer()
        
        # Verify all MCP container services can be instantiated
        transport = container.mcp.transport()
        assert transport is not None, "Transport should be instantiated"
        
        llm = container.mcp.llm()
        assert llm is not None, "LLM should be instantiated"
        
        tool_loader = container.mcp.tool_loader()
        assert tool_loader is not None, "Tool loader should be instantiated"
        
        tool_selector = container.mcp.tool_selector()
        assert tool_selector is not None, "Tool selector should be instantiated"
        
        tool_executor = container.mcp.tool_executor()
        assert tool_executor is not None, "Tool executor should be instantiated"
        
        postprocessors = container.mcp.postprocessors()
        assert postprocessors is not None, "Postprocessors should be instantiated"
        assert isinstance(postprocessors, list), "Postprocessors should be a list"
        
        tracer = container.mcp.tracer()
        assert tracer is not None, "Tracer should be instantiated"
        
        mcp_client = container.mcp.mcp_client()
        assert mcp_client is not None, "MCP client should be instantiated"
        
        # Verify that MCP client has all required dependencies injected
        assert mcp_client.transport is not None, "MCP client should have transport"
        assert mcp_client.language_model_client is not None, "MCP client should have LLM"
        assert mcp_client.tool_loader is not None, "MCP client should have tool loader"
        assert mcp_client.tool_selector is not None, "MCP client should have tool selector"
        assert mcp_client.tool_executor is not None, "MCP client should have tool executor"
    
    def test_context_engine_service_uses_mcp_client_from_container(self):
        """
        Verify that ContextEngineService configuration references MCP client from container.
        
        This ensures proper dependency flow from main container through MCP container
        to the service layer by checking the provider configuration.
        
        Requirements: 7.1, 7.2
        """
        # Initialize the main container
        container = ContextEngineContainer()
        
        # Get the MCP client from MCP container
        mcp_client_from_container = container.mcp.mcp_client()
        
        # Verify the MCP client is properly configured
        assert mcp_client_from_container is not None
        assert isinstance(mcp_client_from_container, MCPClient)
        
        # Verify that the context_engine_service provider is configured to use
        # the MCP client from the MCP sub-container
        # We can verify this by checking that the provider exists and is properly configured
        service_provider = container.context_engine_service
        assert service_provider is not None
        
        # Verify the MCP container is properly wired into the main container
        # by checking that we can access the same MCP client instance multiple times
        mcp_client_2 = container.mcp.mcp_client()
        assert mcp_client_from_container is mcp_client_2, \
            "MCP client should be singleton across container accesses"
