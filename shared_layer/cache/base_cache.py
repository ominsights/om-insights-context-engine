"""
Base cache interfaces and abstract classes for caching infrastructure.
"""
from abc import ABC, abstractmethod
from typing import Any, Optional, Dict
from datetime import datetime
from pydantic import BaseModel


class CacheEntry(BaseModel):
    """Base model for cache entries."""
    value: Any
    timestamp: datetime
    ttl: Optional[int] = None
    metadata: Dict[str, Any] = {}


class BaseCache(ABC):
    """
    Abstract base class for cache implementations.
    Defines the interface that all cache implementations must follow.
    """
    
    @abstractmethod
    async def get(self, key: str) -> Optional[Any]:
        """
        Retrieve a value from cache by key.
        
        Args:
            key: Cache key
            
        Returns:
            Cached value if found and not expired, None otherwise
        """
        pass
    
    @abstractmethod
    async def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Store a value in cache with optional TTL.
        
        Args:
            key: Cache key
            value: Value to cache
            ttl: Time-to-live in seconds (None for no expiration)
            metadata: Optional metadata to store with the entry
            
        Returns:
            True if successful, False otherwise
        """
        pass
    
    @abstractmethod
    async def delete(self, key: str) -> bool:
        """
        Delete a value from cache.
        
        Args:
            key: Cache key
            
        Returns:
            True if key existed and was deleted, False otherwise
        """
        pass
    
    @abstractmethod
    async def exists(self, key: str) -> bool:
        """
        Check if a key exists in cache.
        
        Args:
            key: Cache key
            
        Returns:
            True if key exists and is not expired, False otherwise
        """
        pass
    
    @abstractmethod
    async def clear(self) -> bool:
        """
        Clear all entries from cache.
        
        Returns:
            True if successful, False otherwise
        """
        pass
    
    @abstractmethod
    async def get_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.
        
        Returns:
            Dictionary containing cache statistics (hits, misses, size, etc.)
        """
        pass


class CacheStatistics(BaseModel):
    """Model for cache statistics."""
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    size: int = 0
    max_size: Optional[int] = None
    hit_rate: float = 0.0
    
    def calculate_hit_rate(self) -> float:
        """Calculate cache hit rate."""
        total = self.hits + self.misses
        if total == 0:
            return 0.0
        return self.hits / total
    
    def update_hit_rate(self) -> None:
        """Update the hit_rate field."""
        self.hit_rate = self.calculate_hit_rate()
