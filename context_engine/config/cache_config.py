"""
Configuration models for caching infrastructure.
"""
from typing import Dict, Optional
from pydantic import BaseModel, Field, field_validator


class SemanticCacheConfig(BaseModel):
    """Configuration for semantic cache."""
    enabled: bool = True
    similarity_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    ttl_seconds: int = Field(default=3600, gt=0)
    max_entries: int = Field(default=10000, gt=0)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    @field_validator('similarity_threshold')
    @classmethod
    def validate_threshold(cls, v: float) -> float:
        """Validate similarity threshold is in valid range."""
        if not 0.0 <= v <= 1.0:
            raise ValueError("similarity_threshold must be between 0.0 and 1.0")
        return v


class ToolCacheConfig(BaseModel):
    """Configuration for MCP tool result cache."""
    enabled: bool = True
    default_ttl: int = Field(default=300, gt=0)
    tool_specific_ttl: Dict[str, int] = Field(default_factory=dict)
    
    @field_validator('tool_specific_ttl')
    @classmethod
    def validate_tool_ttls(cls, v: Dict[str, int]) -> Dict[str, int]:
        """Validate all tool-specific TTLs are positive."""
        for tool_name, ttl in v.items():
            if ttl <= 0:
                raise ValueError(f"TTL for tool '{tool_name}' must be positive")
        return v


class MemoryCompressionConfig(BaseModel):
    """Configuration for memory compression."""
    enabled: bool = True
    token_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    compression_target: float = Field(default=0.6, ge=0.0, le=1.0)
    keep_recent_messages: int = Field(default=3, ge=0)
    
    @field_validator('token_threshold', 'compression_target')
    @classmethod
    def validate_ratio(cls, v: float) -> float:
        """Validate ratio is in valid range."""
        if not 0.0 <= v <= 1.0:
            raise ValueError("Ratio must be between 0.0 and 1.0")
        return v


class ParallelLoadingConfig(BaseModel):
    """Configuration for parallel context loading."""
    enabled: bool = True
    timeout_seconds: float = Field(default=2.0, gt=0.0)


class StreamingConfig(BaseModel):
    """Configuration for streaming responses."""
    enabled: bool = True
    chunk_size: int = Field(default=50, gt=0)


class AdaptiveMemoryConfig(BaseModel):
    """Configuration for adaptive memory strategy."""
    enabled: bool = True
    turn_threshold: int = Field(default=5, gt=0)
    migration_enabled: bool = True


class CachingConfig(BaseModel):
    """Main caching configuration."""
    semantic_cache: SemanticCacheConfig = Field(default_factory=SemanticCacheConfig)
    tool_cache: ToolCacheConfig = Field(default_factory=ToolCacheConfig)
    memory_compression: MemoryCompressionConfig = Field(default_factory=MemoryCompressionConfig)
    parallel_loading: ParallelLoadingConfig = Field(default_factory=ParallelLoadingConfig)
    streaming: StreamingConfig = Field(default_factory=StreamingConfig)
    adaptive_memory: AdaptiveMemoryConfig = Field(default_factory=AdaptiveMemoryConfig)


class PerformanceConfig(BaseModel):
    """Performance configuration."""
    max_context_tokens: int = Field(default=4000, gt=0)
    metrics_enabled: bool = True
    metrics_retention_hours: int = Field(default=24, gt=0)


class EnhancedContextEngineConfig(BaseModel):
    """Enhanced configuration including caching settings."""
    caching: CachingConfig = Field(default_factory=CachingConfig)
    performance: PerformanceConfig = Field(default_factory=PerformanceConfig)
