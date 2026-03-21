"""
AWS Adapters
============

Adapters for AWS services.
"""

from shared_layer.aws.adapters.sqs_adapter import SQSAdapter
from shared_layer.aws.adapters.ssm_adapter import SSMAdapter

# Optional imports (may have additional dependencies)
try:
	from shared_layer.aws.adapters.dynamodb_adapter import DynamoDBAdapter
except ImportError:
	DynamoDBAdapter = None

try:
	from shared_layer.aws.adapters.s3_adapter import S3Adapter
except ImportError:
	S3Adapter = None

try:
	from shared_layer.aws.adapters.s3_vectors_store import S3VectorsStore
except ImportError:
	S3VectorsStore = None

__all__ = ["SSMAdapter", "SQSAdapter", "DynamoDBAdapter", "S3Adapter", "S3VectorsStore"]