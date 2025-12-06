"""
Container lifecycle management for the Context Engine.

This module provides singleton management for the DI container to ensure
that the container is initialized once at application startup and reused
across all requests.
"""

from typing import Optional
from context_engine.di.context_engine_container import ContextEngineContainer, validate_container_configuration


class ContainerManager:
    """
    Manages the lifecycle of the DI container as a singleton.
    
    This ensures that the container is initialized once at application startup
    and reused across all requests, preventing unnecessary re-initialization
    and ensuring proper singleton behavior for services.
    """
    
    _instance: Optional[ContextEngineContainer] = None
    _initialized: bool = False
    
    @classmethod
    def initialize(cls) -> ContextEngineContainer:
        """
        Initialize the DI container as a singleton with configuration validation.
        
        This should be called once during application startup.
        Subsequent calls will return the same instance.
        
        The initialization process:
        1. Creates the container instance
        2. Validates all configuration (fail-fast on errors)
        3. Marks container as initialized
        
        Returns:
            The singleton ContextEngineContainer instance
            
        Raises:
            ConfigurationError: If configuration validation fails
        """
        if cls._instance is None:
            cls._instance = ContextEngineContainer()
            
            # Validate configuration immediately after initialization (fail-fast)
            validate_container_configuration(cls._instance)
            
            cls._initialized = True
        return cls._instance
    
    @classmethod
    def get_container(cls) -> ContextEngineContainer:
        """
        Get the singleton container instance.
        
        Returns:
            The singleton ContextEngineContainer instance
            
        Raises:
            RuntimeError: If the container has not been initialized
        """
        if cls._instance is None:
            raise RuntimeError(
                "Container has not been initialized. "
                "Call ContainerManager.initialize() during application startup."
            )
        return cls._instance
    
    @classmethod
    def is_initialized(cls) -> bool:
        """
        Check if the container has been initialized.
        
        Returns:
            True if the container has been initialized, False otherwise
        """
        return cls._initialized
    
    @classmethod
    def reset(cls) -> None:
        """
        Reset the container manager (primarily for testing purposes).
        
        This clears the singleton instance and allows re-initialization.
        Should not be used in production code.
        """
        cls._instance = None
        cls._initialized = False
