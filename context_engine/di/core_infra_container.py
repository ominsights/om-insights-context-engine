# context_engine/di/core_infra_container.py
"""
Core Infrastructure Container.

Provides base infrastructure that can be reused across feature containers:
- Configuration loading
- AWS clients (Redis, etc.)
- MongoDB adapter
- Session memory store
- LLM (shared)
- Telemetry
- Business summary store

This container is designed to be extended by feature-specific containers
(ContextEngineContainer, AnalyticsContainer, etc.)

Architecture:
┌─────────────────────────────────────────────────────────────────────┐
│  CoreInfraContainer (Base Infrastructure)                           │
│  ├── config                                                         │
│  ├── core (SharedLayer AWS clients)                                 │
│  ├── mongo_adapter                                                  │
│  ├── session_memory_store                                           │
│  ├── summary_store                                                  │
│  ├── llm                                                            │
│  └── telemetry_coordinator                                          │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              │ extends
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│  ContextEngineContainer (Feature Container)                         │
│  ├── phases (pre_llm, llm, post_llm)                                │
│  ├── MCP client                                                     │
│  ├── caching                                                        │
│  └── context_engine_service                                         │
└─────────────────────────────────────────────────────────────────────┘
"""

import os
from typing import Any, Dict

from dependency_injector import containers, providers
from context_engine.memory.local_llm import LocalDeterministicChatModel
from context_engine.memory.token_aware_llm import TokenAwareChatOpenAI

# Bedrock is imported lazily to avoid hard dep in dev environments

from context_engine.config.validator import ConfigValidator
from context_engine.exceptions.configuration import ConfigurationError
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.session_memory.inmemory_session_memory_store import InMemorySessionMemoryStore
from context_engine.memory.session_memory.redis_session_memory_store import RedisSessionMemoryStore
from context_engine.observability import TelemetryCoordinator
from shared_layer.adapters.mongodb_adapter import MongoDBAdapter
from shared_layer.core_container import CoreContainer
from shared_layer.logging import StructuredLogger

logger=StructuredLogger.get_logger("context-engine")

_LOCAL_ENVIRONMENTS={"", "local", "dev", "development", "test", "testing"}
_CONTEXT_ENGINE_DATABASE_NAME="context-engine"
_DEFAULT_BUSINESS_DATABASE_NAME="business-service"


def _is_local_environment(environment: str) -> bool:
	return str(environment or "local").strip().lower() in _LOCAL_ENVIRONMENTS


def _allow_local_provider_override() -> bool:
	value=os.getenv("ALLOW_LOCAL_LLM_PROVIDER_FOR_TESTS", "")
	return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _allow_cross_service_mongo_database_override() -> bool:
	value=os.getenv("ALLOW_CROSS_SERVICE_MONGO_DATABASE_FOR_TESTS", "")
	return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _validate_context_engine_mongo_database(db_name: Any) -> str:
	"""Reject Business Service as the Context Engine MongoDB target.

	CE-owned collections such as longterm_summaries and eval_events must not
	land in the business-service database. Test harnesses can opt out
	explicitly when they intentionally use shared fake DB names.
	"""
	normalized=str(db_name or "").strip()
	business_db=str(os.getenv("BUSINESS_DATABASE", _DEFAULT_BUSINESS_DATABASE_NAME) or "").strip()
	blocked_names={_DEFAULT_BUSINESS_DATABASE_NAME}
	if business_db:
		blocked_names.add(business_db)

	if normalized in blocked_names and not _allow_cross_service_mongo_database_override():
		raise ConfigurationError(
			"Context Engine MongoDB database must not point at the Business Service database",
			config_key="mongo.db_name",
			details={
				"configured_database": normalized,
				"expected_database": _CONTEXT_ENGINE_DATABASE_NAME,
				"override": "ALLOW_CROSS_SERVICE_MONGO_DATABASE_FOR_TESTS",
			},
		)
	return normalized


# ═══════════════════════════════════════════════════════════════════════════
# PROVIDER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def provide_async_redis_client(core):
	"""Provide async Redis client from core container."""
	aws_clients_instance=core.aws_clients()
	return aws_clients_instance.async_redis_client


def provide_session_memory_store(core, config: dict):
	"""
	Provide session memory store based on configuration.
	
	Uses in-memory store if configured, otherwise uses Redis.
	"""
	session_mem_cfg=config.get("session_memory", {})
	
	if session_mem_cfg.get("use_inmemory_store", False):
		logger.info("Using InMemorySessionMemoryStore")
		return InMemorySessionMemoryStore(ttl_seconds=session_mem_cfg.get("ttl_seconds", 3600),
										  max_messages=session_mem_cfg.get("max_messages", 40), )
	else:
		redis_client=core.aws_clients().redis_client
		logger.info("Using RedisSessionMemoryStore with shared Redis client")
		return RedisSessionMemoryStore(redis_client, ttl_seconds=session_mem_cfg.get("ttl_seconds", 86400),
									   max_messages=session_mem_cfg.get("max_messages", 50), )

def _get_config_value(config, path: str, default=None):
	"""Resolve nested config values from either DI Configuration or plain dicts."""
	if isinstance(config, dict):
		value = config
		for part in path.split("."):
			if not isinstance(value, dict):
				return default
			value = value.get(part)
			if value is None:
				return default
		return value

	accessor = config
	for part in path.split("."):
		try:
			accessor = getattr(accessor, part)
		except Exception:
			return default

	try:
		value = accessor()
		return value if value is not None else default
	except Exception:
		return default


def _get_role_config_value(config, role: str, key: str, default=None):
	"""Resolve `llm.roles.<role>.<key>` with fallback to legacy `llm.<key>`."""
	role_path = f"llm.roles.{role}.{key}" if role else None
	if role_path:
		role_value = _get_config_value(config, role_path, None)
		if role_value is not None and not (isinstance(role_value, str) and not role_value.strip()):
			return role_value
	return _get_config_value(config, f"llm.{key}", default)


def _create_llm_from_config(config, role: str = "synthesis"):
	"""Create an LLM instance for a named role.

	Provider selection (via config.llm.roles.<role>.provider or config.llm.provider):
	  - "openai" (default): TokenAwareChatOpenAI — works with GPT-5, gpt-4o, etc.
	  - "bedrock": ChatBedrock from langchain_aws — uses AWS Bedrock runtime.
	  - "local": deterministic local model for dev/integration validation only.
	"""
	provider = os.getenv("LLM_PROVIDER") or _get_role_config_value(config, role, "provider", "openai") or "openai"
	provider = str(provider).lower().strip()

	if provider == "bedrock":
		try:
			from langchain_aws import ChatBedrock
		except ImportError:
			raise ImportError(
				"langchain_aws is required for Bedrock LLM provider. "
				"Install via: pip install langchain-aws"
			)
		model_id = _get_role_config_value(config, role, "bedrock_model_id", "anthropic.claude-3-sonnet-20240229-v1:0")
		region = _get_role_config_value(config, role, "bedrock_region") or os.getenv("AWS_REGION", "ap-south-1")
		temperature = float(_get_role_config_value(config, role, "temperature", 0.1) or 0.1)
		logger.info("Using ChatBedrock LLM", role=role, model_id=model_id, region=region)
		return ChatBedrock(
			model_id=model_id,
			region_name=region,
			model_kwargs={"temperature": temperature},
		)
	if provider == "local":
		environment=os.getenv("ENVIRONMENT", "local")
		if not _is_local_environment(environment) and not _allow_local_provider_override():
			raise ConfigurationError(
				"LLM_PROVIDER=local is only allowed in local/dev/test environments",
				details={"provider": provider, "environment": environment, "role": role},
			)
		logger.info("Using LocalDeterministicChatModel LLM", role=role)
		return LocalDeterministicChatModel(role=role)
	else:
		# Default: OpenAI via TokenAwareChatOpenAI
		model = os.getenv("CONTEXT_ENGINE_MODEL") or _get_role_config_value(config, role, "model", "gpt-4.1")
		temperature = float(_get_role_config_value(config, role, "temperature", 0.1) or 0.1)
		api_key = _get_config_value(config, "llm.api_key", "") or os.getenv("OPENAI_API_KEY", "")
		logger.info("Using TokenAwareChatOpenAI LLM", role=role, model=model)
		return TokenAwareChatOpenAI(
			model=model,
			temperature=temperature,
			api_key=api_key,
		)


# ═══════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def get_config_value(container: containers.DeclarativeContainer, key_path: str, default: Any = None) -> Any:
	"""Get a configuration value from a container using dot notation."""
	try:
		keys=key_path.split(".")
		value=container.config
		
		for key in keys:
			value=getattr(value, key)
		
		result=value() if callable(value) else value
		return result if result is not None else default
	except (AttributeError, KeyError, Exception):
		return default


def load_runtime_overrides() -> Dict[str, Any]:
	"""Overlay checked-in YAML with runtime environment values."""
	overrides: Dict[str, Any]={}
	if os.getenv("OPENAI_API_KEY"):
		overrides.setdefault("llm", {})["api_key"]=os.getenv("OPENAI_API_KEY")
	if os.getenv("CONTEXT_ENGINE_MODEL"):
		overrides.setdefault("llm", {})["model"]=os.getenv("CONTEXT_ENGINE_MODEL")
	if os.getenv("FAST_LLM_MODEL"):
		overrides.setdefault("llm", {}).setdefault("roles", {}).setdefault("fast", {})["model"]=os.getenv("FAST_LLM_MODEL")
	if os.getenv("STRONG_LLM_MODEL"):
		overrides.setdefault("llm", {}).setdefault("roles", {}).setdefault("strong", {})["model"]=os.getenv("STRONG_LLM_MODEL")
	if os.getenv("REFINEMENT_LLM_MODEL"):
		overrides.setdefault("llm", {}).setdefault("roles", {}).setdefault("refinement", {})["model"]=os.getenv("REFINEMENT_LLM_MODEL")
	if os.getenv("LLM_PROVIDER"):
		overrides.setdefault("llm", {})["provider"]=os.getenv("LLM_PROVIDER")
	if os.getenv("FAST_LLM_PROVIDER"):
		overrides.setdefault("llm", {}).setdefault("roles", {}).setdefault("fast", {})["provider"]=os.getenv("FAST_LLM_PROVIDER")
	if os.getenv("STRONG_LLM_PROVIDER"):
		overrides.setdefault("llm", {}).setdefault("roles", {}).setdefault("strong", {})["provider"]=os.getenv("STRONG_LLM_PROVIDER")
	if os.getenv("REFINEMENT_LLM_PROVIDER"):
		overrides.setdefault("llm", {}).setdefault("roles", {}).setdefault("refinement", {})["provider"]=os.getenv("REFINEMENT_LLM_PROVIDER")
	if os.getenv("SUMMARIZATION_LLM_MODEL"):
		overrides.setdefault("llm", {}).setdefault("roles", {}).setdefault("summarization", {})["model"]=os.getenv("SUMMARIZATION_LLM_MODEL")
	if os.getenv("SUMMARIZATION_LLM_PROVIDER"):
		overrides.setdefault("llm", {}).setdefault("roles", {}).setdefault("summarization", {})["provider"]=os.getenv("SUMMARIZATION_LLM_PROVIDER")
	if os.getenv("BEDROCK_MODEL_ID"):
		overrides.setdefault("llm", {})["bedrock_model_id"]=os.getenv("BEDROCK_MODEL_ID")
	if os.getenv("FAST_BEDROCK_MODEL_ID"):
		overrides.setdefault("llm", {}).setdefault("roles", {}).setdefault("fast", {})["bedrock_model_id"]=os.getenv("FAST_BEDROCK_MODEL_ID")
	if os.getenv("STRONG_BEDROCK_MODEL_ID"):
		overrides.setdefault("llm", {}).setdefault("roles", {}).setdefault("strong", {})["bedrock_model_id"]=os.getenv("STRONG_BEDROCK_MODEL_ID")
	if os.getenv("REFINEMENT_BEDROCK_MODEL_ID"):
		overrides.setdefault("llm", {}).setdefault("roles", {}).setdefault("refinement", {})["bedrock_model_id"]=os.getenv("REFINEMENT_BEDROCK_MODEL_ID")
	if os.getenv("SUMMARIZATION_BEDROCK_MODEL_ID"):
		overrides.setdefault("llm", {}).setdefault("roles", {}).setdefault("summarization", {})["bedrock_model_id"]=os.getenv("SUMMARIZATION_BEDROCK_MODEL_ID")
	if os.getenv("BEDROCK_REGION"):
		overrides.setdefault("llm", {})["bedrock_region"]=os.getenv("BEDROCK_REGION")
	if os.getenv("FAST_BEDROCK_REGION"):
		overrides.setdefault("llm", {}).setdefault("roles", {}).setdefault("fast", {})["bedrock_region"]=os.getenv("FAST_BEDROCK_REGION")
	if os.getenv("STRONG_BEDROCK_REGION"):
		overrides.setdefault("llm", {}).setdefault("roles", {}).setdefault("strong", {})["bedrock_region"]=os.getenv("STRONG_BEDROCK_REGION")
	if os.getenv("REFINEMENT_BEDROCK_REGION"):
		overrides.setdefault("llm", {}).setdefault("roles", {}).setdefault("refinement", {})["bedrock_region"]=os.getenv("REFINEMENT_BEDROCK_REGION")
	if os.getenv("SUMMARIZATION_BEDROCK_REGION"):
		overrides.setdefault("llm", {}).setdefault("roles", {}).setdefault("summarization", {})["bedrock_region"]=os.getenv("SUMMARIZATION_BEDROCK_REGION")
	if os.getenv("MONGODB_URI"):
		overrides.setdefault("mongo", {})["uri"]=os.getenv("MONGODB_URI")
	if os.getenv("MONGODB_DATABASE"):
		overrides.setdefault("mongo", {})["db_name"]=_validate_context_engine_mongo_database(os.getenv("MONGODB_DATABASE"))
	if os.getenv("BUSINESS_SERVICE_URL"):
		overrides.setdefault("kb", {})["business_service_url"]=os.getenv("BUSINESS_SERVICE_URL")
	if os.getenv("INTERNAL_SERVICE_API_KEY"):
		overrides.setdefault("kb", {})["internal_service_api_key"]=os.getenv("INTERNAL_SERVICE_API_KEY")
	if os.getenv("MCP_SERVER_URL"):
		mcp_url=os.getenv("MCP_SERVER_URL")
		overrides.setdefault("mcp", {}).setdefault("servers", {}).setdefault("default", {})["url"]=mcp_url
	if os.getenv("MCP_TRANSPORT"):
		overrides.setdefault("mcp", {}).setdefault("servers", {}).setdefault("default", {})["transport"]=os.getenv("MCP_TRANSPORT")
	return overrides


def validate_core_configuration(container: containers.DeclarativeContainer) -> None:
	"""
	Validate core infrastructure configuration.
	
	Only validates core infrastructure keys (mongo, llm, session_memory).
	MCP-specific validation is done in feature containers.
	"""
	config_dict={}
	
	try:
		llm_config = container.config.llm()
		mongo_db_name=_validate_context_engine_mongo_database(container.config.mongo.db_name())
		config_dict={'mongo': {'uri': container.config.mongo.uri(), 'db_name': mongo_db_name,
							   'collection_name': container.config.mongo.collection_name(), },
					 'llm': llm_config,
					 'session_memory': {'use_inmemory_store': container.config.session_memory.use_inmemory_store(),
										'ttl_seconds': container.config.session_memory.get('ttl_seconds', 86400),
										'max_messages': container.config.session_memory.get('max_messages', 50), }}
	except Exception as e:
		raise ConfigurationError(f"Failed to extract configuration for validation: {str(e)}", details={"error": str(e)})

	# Validate only core required keys (not mcp.servers)
	core_required_keys=["mongo.uri", "mongo.db_name", "mongo.collection_name", "llm.model"]
	llm_provider=(config_dict.get("llm", {}).get("provider") or "openai").lower()
	if llm_provider=="openai":
		core_required_keys.append("llm.api_key")
	fast_provider = (
		config_dict.get("llm", {}).get("roles", {}).get("fast", {}).get("provider")
		or llm_provider
	).lower()
	if fast_provider == "openai" and "llm.api_key" not in core_required_keys:
		core_required_keys.append("llm.api_key")
	
	missing_keys=[]
	for key_path in core_required_keys:
		value=ConfigValidator._get_nested_value(config_dict, key_path)
		if value is None or (isinstance(value, str) and not value.strip()):
			missing_keys.append(key_path)
	
	if missing_keys:
		raise ConfigurationError(f"Missing required core configuration keys: {', '.join(missing_keys)}",
								 details={"missing_keys": missing_keys})
	
	logger.info("Core infrastructure configuration validated successfully")


# ═══════════════════════════════════════════════════════════════════════════
# CORE INFRASTRUCTURE CONTAINER
# ═══════════════════════════════════════════════════════════════════════════

class CoreInfraContainer(containers.DeclarativeContainer):
	"""
	Core Infrastructure Container.
	
	Provides base infrastructure components that are shared across
	all feature containers. This container should be extended by
	feature-specific containers.
	
	Components:
	- config: YAML configuration
	- core: SharedLayer AWS clients (Redis, etc.)
	- mongo_adapter: MongoDB connection
	- session_memory_store: Redis or in-memory session storage
	- summary_store: Business summary storage (MongoDB)
	- llm: Shared language model
	- async_redis_client: Async Redis for caching
	- telemetry_coordinator: Observability
	
	To extend:
		class MyFeatureContainer(CoreInfraContainer):
			# Add feature-specific providers
			my_service = providers.Singleton(MyService, llm=CoreInfraContainer.llm)
	"""
	
	# ───────────────────────────────────────────────────────────────────────
	# CONFIGURATION
	# ───────────────────────────────────────────────────────────────────────
	
	config=providers.Configuration()
	config.from_yaml(os.path.join(os.path.dirname(__file__), '..', 'config', 'context_engine_config.yaml'))
	
	# ───────────────────────────────────────────────────────────────────────
	# SHARED LAYER (AWS Clients)
	# ───────────────────────────────────────────────────────────────────────
	
	core=providers.Container(CoreContainer)
	
	# ───────────────────────────────────────────────────────────────────────
	# DATA STORES
	# ───────────────────────────────────────────────────────────────────────
	
	mongo_adapter=providers.Singleton(MongoDBAdapter, mongo_uri=config.mongo.uri, db_name=config.mongo.db_name, )
	session_memory_store=providers.Singleton(provide_session_memory_store, core=core, config=config, )
	summary_store=providers.Singleton(BusinessSummaryStore, repository=mongo_adapter,
									  collection_name=config.mongo.collection_name, )
	
	# ───────────────────────────────────────────────────────────────────────
	# ASYNC CLIENTS
	# ───────────────────────────────────────────────────────────────────────
	
	async_redis_client=providers.Singleton(provide_async_redis_client, core=core)
	
	# ───────────────────────────────────────────────────────────────────────
	# LANGUAGE MODEL (Shared)
	# ───────────────────────────────────────────────────────────────────────
	
	# Named LLM roles:
	# - `llm`: synthesis/final answer generation
	# - `fast_llm`: tool selection and other quick decision paths
	# - `strong_llm`: optional premium synthesis tier (falls back to llm config)
	# - `refinement_llm`: constrained Pass 2 formatting/refinement
	# - `summarization_llm`: post-LLM memory compression / rolling summaries
	llm=providers.Singleton(_create_llm_from_config, config=config, role="synthesis")
	fast_llm=providers.Singleton(_create_llm_from_config, config=config, role="fast")
	strong_llm=providers.Singleton(_create_llm_from_config, config=config, role="strong")
	refinement_llm=providers.Singleton(_create_llm_from_config, config=config, role="refinement")
	summarization_llm=providers.Singleton(_create_llm_from_config, config=config, role="summarization")
	
	# ───────────────────────────────────────────────────────────────────────
	# OBSERVABILITY
	# ───────────────────────────────────────────────────────────────────────
	
	telemetry_coordinator=providers.Singleton(TelemetryCoordinator, min_log_level=config.observability.min_log_level, )


def apply_runtime_overrides(container: containers.DeclarativeContainer) -> None:
	"""Apply runtime env overrides after the container is instantiated."""
	overrides=load_runtime_overrides()
	if overrides:
		container.config.from_dict(overrides)
