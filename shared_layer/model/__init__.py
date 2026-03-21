# shared_layer/model/__init__.py
"""
Shared models for OmInsights services.

Available:
- Response: Standard API response model
- MongoModel: Base model with MongoDB serialization (to_mongo_dict / from_mongo_dict)
"""

from shared_layer.model.mongo_mixin import MongoModel
from shared_layer.model.response import Response

__all__ = ["MongoModel", "Response"]
