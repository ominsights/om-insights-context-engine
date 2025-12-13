import boto3
import redis
from shared_layer.logging.logger import Logger

# Try to import Glide for production use, but fall back to redis-py if not available
try:
    from glide import (
        ClosingError,
        ConnectionError,
        GlideClusterClient,
        GlideClusterClientConfiguration,
        LogLevel,
        NodeAddress,
        RequestError,
        TimeoutError,
    )
    GLIDE_AVAILABLE = True
except ImportError:
    GLIDE_AVAILABLE = False

class AWSClientProvider:
    def __init__(self, config):
        self.config = config
        self._redis_client = None
        self._aws_region = self.config.get("aws_region", "us-east-1")
        self.logger = Logger()

        # ✅ Use profile directly for now (hardcoded)
        self._session = boto3.Session()

        # Clients
        self._s3_client = None
        self._dynamodb_client = None
        self._aoss_client = None
        self._bedrock_client = None

        # Repositories
        self._dynamo_repository = None

    def _build_client(self, service_name):
        return self._session.client(service_name, region_name=self._aws_region)

    @property
    def s3_client(self):
        if not self._s3_client:
            self._s3_client = self._build_client("s3")
        return self._s3_client

    @property
    def dynamodb_client(self):
        if not self._dynamodb_client:
            self._dynamodb_client = self._build_client("dynamodb")
        return self._dynamodb_client

    @property
    def sqs_client(self):
        return self._build_client("sqs")

    @property
    def ssm_client(self):
        return self._build_client("ssm")

    @property
    def batch_client(self):
        return self._build_client("batch")

    @property
    def aoss_client(self):
        if not self._aoss_client:
            self._aoss_client = self._build_client("opensearch")
        return self._aoss_client

    @property
    def bedrock_client(self):
        if not self._bedrock_client:
            self._bedrock_client = boto3.client("bedrock-runtime", region_name=self._aws_region)
        return self._bedrock_client

    @property
    def redis_client(self):
        """
        Get Redis client. Uses redis-py for local/test environments,
        and Glide for production AWS ElastiCache.
        """
        if self._redis_client is None:
            # Check if we should use ElastiCache (production)
            elasticache_config = self.config.get("elasticache", {})
            redis_config = self.config.get("redis", {})
            
            # Use ElastiCache if endpoint is configured and Glide is available
            # For now, we'll skip Glide since it requires async initialization
            # and use redis-py for all environments
            use_elasticache = elasticache_config.get("endpoint") and GLIDE_AVAILABLE
            
            if use_elasticache:
                # Glide requires async initialization which doesn't work well with
                # synchronous DI containers. For production, consider using redis-py
                # with ElastiCache endpoint or refactor to async initialization.
                self.logger.warning("Glide client requires async initialization. Falling back to redis-py.")
            
            # Use redis-py for all environments (works with both local and ElastiCache)
            if elasticache_config.get("endpoint"):
                # Production ElastiCache
                host = elasticache_config.get("endpoint")
                port = elasticache_config.get("port", 6379)
                use_tls = elasticache_config.get("use_tls", True)
                self.logger.info(f"Using redis-py client for ElastiCache: {host}:{port}")
            else:
                # Local/test Redis
                host = redis_config.get("host", "localhost")
                port = redis_config.get("port", 6379)
                use_tls = redis_config.get("use_tls", False)
                self.logger.info(f"Using redis-py client for local Redis: {host}:{port}")
            
            self._redis_client = redis.Redis(
                host=host,
                port=port,
                ssl=use_tls,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5
            )
        
        return self._redis_client

    def close(self):
        """Closes AWS Clients (if needed)."""
        self._s3_client = None
        self._dynamodb_client = None
        self._aoss_client = None
        self._dynamo_repository = None