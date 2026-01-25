"""
Service layer for the Context Engine.
"""
from context_engine.service.context_engine_service import ContextEngineService
from context_engine.service.query_router import (
    QueryRouter,
    RouteDecision,
    RouterEnabledContextEngine,
    create_router_enabled_engine
)

__all__ = [
    "ContextEngineService",
    # Pivot additions
    "QueryRouter",
    "RouteDecision",
    "RouterEnabledContextEngine",
    "create_router_enabled_engine"
]
