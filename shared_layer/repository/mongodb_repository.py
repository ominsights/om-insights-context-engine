from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Any


# TODO: Move this to shared_layer so it can be reused by file_processor, context_engine, etc.
# Keep the arguments generic so any Mongo adapter can implement it for any collection.


class MongoRepository(ABC):
    """
    Abstract base class defining core MongoDB interactions.
    """

    # ---------------------- Collection Management ---------------------- #
    @abstractmethod
    def ensure_collection_exists(self, collection_name: str, indexes: Optional[List[Dict[str, Any]]] = None) -> None:
        """Check or create the MongoDB collection; create indexes if provided."""
        pass

    # ---------------------- Single Item Operations ---------------------- #
    @abstractmethod
    def insert_one(self, collection_name: str, document: Dict) -> Optional[str]:
        """Insert a single document into MongoDB. Returns the inserted ID if successful."""
        pass

    @abstractmethod
    def find_one(self, collection_name: str, query: Dict, projection: Optional[Dict] = None) -> Optional[Dict]:
        """Find a single document matching the query."""
        pass

    @abstractmethod
    def update_one(self, collection_name: str, query: Dict, update_data: Dict, upsert: bool = True) -> bool:
        """Update a single document matching the query; optionally upsert if not found."""
        pass

    @abstractmethod
    def delete_one(self, collection_name: str, query: Dict) -> bool:
        """Delete a single document matching the query."""
        pass

    # ---------------------- Batch Operations ---------------------- #
    @abstractmethod
    def batch_write(self, collection_name: str, operations: List[Any]) -> Dict[str, Any]:
        """
        Execute bulk operations (InsertOne, UpdateOne, DeleteOne).
        Returns summary of inserted/modified/deleted/upserted counts.
        """
        pass

    # ---------------------- Query Helpers ---------------------- #
    @abstractmethod
    def find_many(
        self, collection_name: str, query: Dict, projection: Optional[Dict] = None, limit: int = 100
    ) -> List[Dict]:
        """Find multiple documents matching the query with an optional projection and limit."""
        pass

    @abstractmethod
    def aggregate(self, collection_name: str, pipeline: List[Dict]) -> List[Dict]:
        """Run an aggregation pipeline on a collection."""
        pass

    # ---------------------- Domain-Specific Helpers ---------------------- #
    @abstractmethod
    def upsert_summary(self, collection_name: str, business_id: str, data_type: str, summaries: Dict[str, str]) -> bool:
        """Upsert long-term AI summaries for a given business_id and data_type."""
        pass

    @abstractmethod
    def get_summary(self, collection_name: str, business_id: str, data_type: str) -> Dict[str, Any]:
        """Retrieve long-term AI summaries for a given business_id and data_type."""
        pass