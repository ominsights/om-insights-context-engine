# shared_layer/model/mongo_mixin.py
"""
MongoDB model mixin for OmInsights services.

Provides to_mongo_dict() / from_mongo_dict() so every Pydantic model
that maps to a MongoDB document doesn't have to rewrite the same
boilerplate.

Usage:
    from shared_layer.model import MongoModel

    class User(MongoModel):
        _mongo_id_field = "user_id"  # maps to MongoDB _id
        
        user_id: str
        name: str
        email: str

    # Write to MongoDB
    doc = user.to_mongo_dict()
    # {"_id": "u_123", "user_id": "u_123", "name": "...", "email": "..."}

    # Read from MongoDB
    user = User.from_mongo_dict(doc)

    For models without an _id mapping (e.g., OTPCode):
    class OTPCode(MongoModel):
        _mongo_id_field = None  # no _id mapping
        phone: str
        otp_hash: str
"""

from typing import Any, ClassVar, Dict, Optional

from pydantic import BaseModel


class MongoModel(BaseModel):
    """
    Base model with MongoDB serialization.
    
    Set _mongo_id_field to the Pydantic field name that maps to MongoDB's _id.
    Set to None if the model doesn't use a custom _id.
    """

    _mongo_id_field: ClassVar[Optional[str]] = None

    def to_mongo_dict(self) -> Dict[str, Any]:
        """Convert to MongoDB document format.
        
        If _mongo_id_field is set, copies that field's value to _id.
        
        Returns:
            Dict ready for MongoDB insert/update
        """
        data = self.model_dump()

        if self._mongo_id_field and self._mongo_id_field in data:
            data["_id"] = data[self._mongo_id_field]

        return data

    @classmethod
    def from_mongo_dict(cls, data: Dict[str, Any]) -> "MongoModel":
        """Create model instance from MongoDB document.
        
        If _mongo_id_field is set, maps _id back to that field.
        If _mongo_id_field is None, just removes _id.
        
        Args:
            data: MongoDB document dict
            
        Returns:
            Model instance
        """
        # Make a copy to avoid mutating the original
        data = dict(data)

        if "_id" in data:
            if cls._mongo_id_field:
                data[cls._mongo_id_field] = data.pop("_id")
            else:
                del data["_id"]

        return cls(**data)
