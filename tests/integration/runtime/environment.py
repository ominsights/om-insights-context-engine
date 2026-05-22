"""Live runtime configuration for the CE/MCP integration harness."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

from tests.integration.runtime.harness_config import IntegrationConfig


@dataclass(frozen=True)
class LiveRuntimeConfig:
    workspace_root: Path
    ce_url: str
    mcp_url: str
    fp_url: str
    mongodb_uri: str
    redis_url: str
    local_upload_dir: Path
    logs_dir: Path
    ce_api_key: str
    openai_api_key: str
    business_db: str = "business-service"
    context_engine_db: str = "context-engine"
    mcp_db: str = "mcp-server"
    vector_index_name: str = "vector_index"
    embedding_model: str = "text-embedding-3-small"

    @classmethod
    def from_environment(cls, config: IntegrationConfig) -> "LiveRuntimeConfig":
        env = _merged_environment(config.workspace_root)
        workspace_root = config.workspace_root
        return cls(
            workspace_root=workspace_root,
            ce_url=_strip_url(env.get("CE_URL") or "http://localhost:8000"),
            mcp_url=_strip_url(env.get("MCP_URL") or "http://localhost:8001"),
            fp_url=_strip_url(env.get("FP_URL") or "http://localhost:8002"),
            mongodb_uri=str(env.get("MONGODB_URI") or "mongodb://localhost:27017"),
            redis_url=str(env.get("REDIS_URL") or "redis://localhost:6379/0"),
            local_upload_dir=Path(
                env.get("LOCAL_UPLOAD_DIR")
                or workspace_root / "om-insights-business-service" / "uploads" / "documents"
            ),
            logs_dir=Path(env.get("OM_LOG_DIR") or workspace_root / "logs"),
            ce_api_key=str(env.get("CE_API_KEY") or ""),
            openai_api_key=str(env.get("OPENAI_API_KEY") or ""),
            vector_index_name=str(
                env.get("MCP_VECTOR_INDEX_NAME") or env.get("VECTOR_INDEX_NAME") or "vector_index"
            ),
            embedding_model=str(env.get("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small"),
        )

    @property
    def ce_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.ce_api_key:
            headers["X-API-Key"] = self.ce_api_key
        return headers

    def public_dict(self) -> dict[str, Any]:
        """Return non-secret runtime values for reports."""

        return {
            "ce_url": self.ce_url,
            "mcp_url": self.mcp_url,
            "fp_url": self.fp_url,
            "mongodb_uri_configured": bool(self.mongodb_uri),
            "redis_url_configured": bool(self.redis_url),
            "local_upload_dir": str(self.local_upload_dir),
            "logs_dir": str(self.logs_dir),
            "ce_api_key_configured": bool(self.ce_api_key),
            "openai_api_key_configured": bool(self.openai_api_key),
            "business_db": self.business_db,
            "context_engine_db": self.context_engine_db,
            "mcp_db": self.mcp_db,
            "vector_index_name": self.vector_index_name,
            "embedding_model": self.embedding_model,
        }


def _merged_environment(workspace_root: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    env_file = workspace_root / ".env.local"
    if env_file.exists():
        for key, value in dotenv_values(env_file).items():
            if value is not None:
                values[str(key)] = str(value)
    values.update(os.environ)
    return values


def _strip_url(value: str) -> str:
    return str(value).rstrip("/")
