"""MongoDB adapter for database operations.

This module provides the MongoDBAdapter class for CRUD, batch, and indexing
operations on MongoDB. Uses StructuredLogger for consistent JSON logging
with automatic trace_id correlation.
"""

from typing import Dict, List, Optional, Any
from pymongo import MongoClient, UpdateOne, InsertOne, DeleteOne
from pymongo.errors import PyMongoError, DuplicateKeyError, ConnectionFailure, ServerSelectionTimeoutError
from shared_layer.logging.structured_logger import StructuredLogger
import os
from datetime import datetime
import certifi

from shared_layer.repository.mongodb_repository import MongoRepository

logger = StructuredLogger.get_logger()


class MongoDBAdapter(MongoRepository):
    """
    Concrete adapter implementing MongoDB repository methods.

    Provides CRUD, batch, and indexing operations for future-proof usage.
    Uses StructuredLogger for consistent JSON logging with trace_id correlation.
    """

    def __init__(self, mongo_uri: Optional[str] = None, db_name: str = "context_engine"):
        mongo_uri = mongo_uri
        try:
            self.client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000,tls=True,
                                      tlsCAFile=certifi.where())
            self.db = self.client[db_name]
            # Test connection
            self.client.admin.command("ping")
            logger.info(
                "Connected to MongoDB",
                component="MongoDBAdapter",
                database=db_name,
                operation="connect"
            )
        except (ConnectionFailure, ServerSelectionTimeoutError) as e:
            logger.error(
                f"Failed to connect to MongoDB: connection timeout or refused",
                exc_info=e,
                component="MongoDBAdapter",
                database=db_name,
                operation="connect",
                error_type=type(e).__name__
            )
            raise
        except PyMongoError as e:
            logger.error(
                f"Failed to connect to MongoDB: {e}",
                exc_info=e,
                component="MongoDBAdapter",
                database=db_name,
                operation="connect",
                error_type=type(e).__name__
            )
            raise

    # ---------------------- Collection Management ---------------------- #

    def ensure_collection_exists(self, collection_name: str, indexes: Optional[List[Dict[str, Any]]] = None) -> None:
        """
        Ensures a collection exists; creates indexes if provided.
        """
        if collection_name not in self.db.list_collection_names():
            self.db.create_collection(collection_name)
            logger.info(
                f"Created new collection: {collection_name}",
                component="MongoDBAdapter",
                collection=collection_name,
                operation="create_collection"
            )
        else:
            logger.info(
                f"Collection {collection_name} already exists",
                component="MongoDBAdapter",
                collection=collection_name,
                operation="ensure_collection"
            )

        # Create indexes if specified
        if indexes:
            for idx in indexes:
                self.db[collection_name].create_index(idx["keys"], unique=idx.get("unique", False))
            logger.info(
                f"Indexes created/verified for {collection_name}",
                component="MongoDBAdapter",
                collection=collection_name,
                operation="create_indexes",
                index_count=len(indexes)
            )

    # ---------------------- Single Item Operations ---------------------- #

    def insert_one(self, collection_name: str, document: Dict) -> Optional[str]:
        try:
            result = self.db[collection_name].insert_one(document)
            logger.info(
                f"Inserted document into {collection_name}",
                component="MongoDBAdapter",
                collection=collection_name,
                operation="insert_one",
                document_id=str(result.inserted_id)
            )
            return str(result.inserted_id)
        except DuplicateKeyError:
            logger.warning(
                f"Duplicate key error inserting into {collection_name}",
                component="MongoDBAdapter",
                collection=collection_name,
                operation="insert_one"
            )
            return None
        except PyMongoError as e:
            logger.error(
                f"Insert failed: {e}",
                exc_info=e,
                component="MongoDBAdapter",
                collection=collection_name,
                operation="insert_one",
                error_type=type(e).__name__
            )
            return None

    def find_one(self, collection_name: str, query: Dict, projection: Optional[Dict] = None) -> Optional[Dict]:
        try:
            doc = self.db[collection_name].find_one(query, projection)
            logger.info(
                f"find_one on {collection_name}",
                component="MongoDBAdapter",
                collection=collection_name,
                operation="find_one",
                found=bool(doc)
            )
            return doc
        except PyMongoError as e:
            logger.error(
                f"Find one failed: {e}",
                exc_info=e,
                component="MongoDBAdapter",
                collection=collection_name,
                operation="find_one",
                error_type=type(e).__name__
            )
            return None

    def update_one(self, collection_name: str, query: Dict, update_data: Dict, upsert: bool = True) -> bool:
        try:
            result = self.db[collection_name].update_one(query, {"$set": update_data}, upsert=upsert)
            logger.info(
                f"update_one on {collection_name}",
                component="MongoDBAdapter",
                collection=collection_name,
                operation="update_one",
                matched_count=result.matched_count,
                modified_count=result.modified_count,
                upserted_id=str(result.upserted_id) if result.upserted_id else None
            )
            return True
        except PyMongoError as e:
            logger.error(
                f"Update failed: {e}",
                exc_info=e,
                component="MongoDBAdapter",
                collection=collection_name,
                operation="update_one",
                error_type=type(e).__name__
            )
            return False

    def delete_one(self, collection_name: str, query: Dict) -> bool:
        try:
            result = self.db[collection_name].delete_one(query)
            logger.info(
                f"delete_one on {collection_name}",
                component="MongoDBAdapter",
                collection=collection_name,
                operation="delete_one",
                deleted_count=result.deleted_count
            )
            return result.deleted_count > 0
        except PyMongoError as e:
            logger.error(
                f"Delete failed: {e}",
                exc_info=e,
                component="MongoDBAdapter",
                collection=collection_name,
                operation="delete_one",
                error_type=type(e).__name__
            )
            return False

    # ---------------------- Batch Operations ---------------------- #

    def batch_write(self, collection_name: str, operations: List[Any]) -> Dict[str, Any]:
        """
        Executes batch operations (InsertOne, UpdateOne, DeleteOne).
        Example:
            ops = [
                InsertOne({"_id": 1, "name": "Alice"}),
                UpdateOne({"_id": 2}, {"$set": {"name": "Bob"}}, upsert=True),
                DeleteOne({"_id": 3})
            ]
            adapter.batch_write("my_collection", ops)
        """
        try:
            result = self.db[collection_name].bulk_write(operations, ordered=False)
            logger.info(
                f"batch_write on {collection_name}",
                component="MongoDBAdapter",
                collection=collection_name,
                operation="batch_write",
                inserted_count=result.inserted_count,
                modified_count=result.modified_count,
                deleted_count=result.deleted_count,
                upserted_count=len(result.upserted_ids)
            )
            return {
                "inserted": result.inserted_count,
                "modified": result.modified_count,
                "deleted": result.deleted_count,
                "upserted": len(result.upserted_ids),
            }
        except PyMongoError as e:
            logger.error(
                f"Batch write failed: {e}",
                exc_info=e,
                component="MongoDBAdapter",
                collection=collection_name,
                operation="batch_write",
                error_type=type(e).__name__
            )
            return {}

    # ---------------------- Query Helpers ---------------------- #

    def find_many(
        self, collection_name: str, query: Dict, projection: Optional[Dict] = None, limit: int = 100
    ) -> List[Dict]:
        try:
            cursor = self.db[collection_name].find(query, projection).limit(limit)
            docs = list(cursor)
            logger.info(
                f"find_many on {collection_name}",
                component="MongoDBAdapter",
                collection=collection_name,
                operation="find_many",
                result_count=len(docs)
            )
            return docs
        except PyMongoError as e:
            logger.error(
                f"find_many failed: {e}",
                exc_info=e,
                component="MongoDBAdapter",
                collection=collection_name,
                operation="find_many",
                error_type=type(e).__name__
            )
            return []

    def aggregate(self, collection_name: str, pipeline: List[Dict]) -> List[Dict]:
        try:
            cursor = self.db[collection_name].aggregate(pipeline)
            results = list(cursor)
            logger.info(
                f"aggregate on {collection_name}",
                component="MongoDBAdapter",
                collection=collection_name,
                operation="aggregate",
                pipeline_stages=len(pipeline),
                result_count=len(results)
            )
            return results
        except PyMongoError as e:
            logger.error(
                f"Aggregate failed: {e}",
                exc_info=e,
                component="MongoDBAdapter",
                collection=collection_name,
                operation="aggregate",
                error_type=type(e).__name__
            )
            return []

    # ---------------------- Utility Methods ---------------------- #

    def upsert_summary(self, collection_name: str, business_id: str, data_type: str, summaries: Dict[str, str]) -> bool:
        """
        High-level helper for summaries use-case.
        """
        try:
            update_data = {
                "business_id": business_id,
                "data_type": data_type,
                "summaries": summaries,
                "last_updated": datetime.utcnow(),
            }
            self.update_one(collection_name, {"business_id": business_id, "data_type": data_type}, update_data, upsert=True)
            return True
        except Exception as e:
            logger.error(
                f"Failed to upsert summary: {e}",
                exc_info=e,
                component="MongoDBAdapter",
                collection=collection_name,
                operation="upsert_summary",
                business_id=business_id,
                data_type=data_type,
                error_type=type(e).__name__
            )
            return False

    def get_summary(self, collection_name: str, business_id: str, data_type: str) -> Dict[str, Any]:
        """
        High-level helper for summaries use-case.
        """
        doc = self.find_one(collection_name, {"business_id": business_id, "data_type": data_type})
        return doc.get("summaries", {}) if doc else {}