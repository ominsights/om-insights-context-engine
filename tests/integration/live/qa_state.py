"""Scoped live-state mutation helpers for the CP5 integration gate."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any

import certifi
from pymongo import MongoClient
from pymongo.collection import Collection
from redis import Redis

from tests.integration.contracts.models import FixtureGenerationResult
from tests.integration.runtime.environment import LiveRuntimeConfig


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class LiveMutationResult:
    deleted: dict[str, int] = field(default_factory=dict)
    inserted: dict[str, int] = field(default_factory=dict)
    files_removed: list[str] = field(default_factory=list)
    redis_keys_removed: int = 0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "deleted": dict(self.deleted),
            "inserted": dict(self.inserted),
            "files_removed": list(self.files_removed),
            "redis_keys_removed": self.redis_keys_removed,
            "warnings": list(self.warnings),
        }


def create_mongo_client(runtime: LiveRuntimeConfig) -> MongoClient:
    return MongoClient(runtime.mongodb_uri, tlsCAFile=certifi.where(), serverSelectionTimeoutMS=5000)


def cleanup_live_state(
    *,
    runtime: LiveRuntimeConfig,
    cleanup_plan: dict[str, Any],
    generated_root: Path,
) -> LiveMutationResult:
    result = LiveMutationResult()
    client = create_mongo_client(runtime)
    try:
        client.admin.command("ping")
        _delete_collection_groups(client, runtime, cleanup_plan, result)
    finally:
        client.close()
    _delete_files(runtime=runtime, cleanup_plan=cleanup_plan, generated_root=generated_root, result=result)
    _delete_redis_keys(runtime=runtime, cleanup_plan=cleanup_plan, result=result)
    return result


def seed_fixture_state(
    *,
    runtime: LiveRuntimeConfig,
    corpus: dict[str, Any],
    query_matrix: dict[str, Any],
    fixtures: FixtureGenerationResult,
    run_id: str,
) -> LiveMutationResult:
    result = LiveMutationResult()
    client = create_mongo_client(runtime)
    try:
        client.admin.command("ping")
        business_db = client[runtime.business_db]
        ce_db = client[runtime.context_engine_db]
        _seed_businesses(business_db["businesses"], corpus, run_id, result)
        _seed_projects(business_db["projects"], corpus, run_id, result)
        _seed_documents(business_db["documents"], corpus, query_matrix, fixtures, run_id, result)
        _seed_kb_entries(business_db["knowledge_base_entries"], corpus, run_id, result)
        _seed_session_checkpoints(ce_db["session_memory_checkpoints"], corpus, run_id, result)
        _validate_tools(client[runtime.mcp_db]["tools"], result)
    finally:
        client.close()
    return result


def _delete_collection_groups(
    client: MongoClient,
    runtime: LiveRuntimeConfig,
    cleanup_plan: dict[str, Any],
    result: LiveMutationResult,
) -> None:
    db_by_group = {
        "business_service": client[runtime.business_db],
        "context_engine": client[runtime.context_engine_db],
        "mcp_server": client[runtime.mcp_db],
    }
    for group_name, db in db_by_group.items():
        for collection_name, filter_doc in (cleanup_plan.get(group_name) or {}).items():
            if filter_doc == "do_not_delete":
                continue
            if not _is_scoped_delete_filter(filter_doc, cleanup_plan):
                raise ValueError(f"Refusing broad cleanup filter for {group_name}.{collection_name}: {filter_doc}")
            deleted = db[collection_name].delete_many(filter_doc).deleted_count
            result.deleted[f"{db.name}.{collection_name}"] = int(deleted)


def _is_scoped_delete_filter(filter_doc: Any, cleanup_plan: dict[str, Any]) -> bool:
    if not isinstance(filter_doc, dict) or not filter_doc:
        return False
    business_ids = set(cleanup_plan.get("business_ids") or [])
    document_ids = set(cleanup_plan.get("document_ids") or [])
    run_id = str(cleanup_plan.get("run_id") or "")
    serialized = json.dumps(filter_doc, sort_keys=True, default=str)
    return (
        any(business_id and business_id in serialized for business_id in business_ids)
        or any(document_id and document_id in serialized for document_id in document_ids)
        or bool(run_id and run_id in serialized)
    )


def _delete_files(
    *,
    runtime: LiveRuntimeConfig,
    cleanup_plan: dict[str, Any],
    generated_root: Path,
    result: LiveMutationResult,
) -> None:
    files = cleanup_plan.get("files") or {}
    generated_dir = Path(files.get("generated_dir") or "")
    if generated_dir and _is_relative_to(generated_dir.resolve(), generated_root.resolve()) and generated_dir.exists():
        shutil.rmtree(generated_dir)
        result.files_removed.append(str(generated_dir))

    for key in files.get("raw_storage_keys") or []:
        raw_path = (runtime.local_upload_dir / str(key)).resolve()
        if _is_relative_to(raw_path, runtime.local_upload_dir.resolve()) and raw_path.exists():
            raw_path.unlink()
            result.files_removed.append(str(raw_path))

    for business_id in cleanup_plan.get("business_ids") or []:
        for document_id in cleanup_plan.get("document_ids") or []:
            processed_path = (runtime.local_upload_dir / "processed" / business_id / document_id).resolve()
            if _is_relative_to(processed_path, runtime.local_upload_dir.resolve()) and processed_path.exists():
                shutil.rmtree(processed_path)
                result.files_removed.append(str(processed_path))


def _delete_redis_keys(
    *,
    runtime: LiveRuntimeConfig,
    cleanup_plan: dict[str, Any],
    result: LiveMutationResult,
) -> None:
    try:
        client = Redis.from_url(runtime.redis_url, socket_connect_timeout=2, socket_timeout=2)
        client.ping()
    except Exception as exc:
        result.warnings.append(f"Redis cleanup skipped: {exc}")
        return

    deleted = 0
    try:
        for pattern in (cleanup_plan.get("redis") or {}).get("key_patterns") or []:
            for key in client.scan_iter(match=pattern, count=200):
                deleted += int(client.delete(key) or 0)
    except Exception as exc:
        result.warnings.append(f"Redis cleanup incomplete: {exc}")
    finally:
        client.close()
    result.redis_keys_removed = deleted


def _seed_businesses(collection: Collection, corpus: dict[str, Any], run_id: str, result: LiveMutationResult) -> None:
    docs = []
    now = utc_now()
    for business in corpus.get("businesses") or []:
        docs.append(
            {
                "_id": business["business_id"],
                "business_id": business["business_id"],
                "name": business["display_name"],
                "display_name": business["display_name"],
                "persona": business.get("persona"),
                "suite_id": corpus.get("suite_id"),
                "run_id": run_id,
                "qa_fixture": True,
                "created_at": now,
                "updated_at": now,
            }
        )
    _upsert_many(collection, docs, "business_id")
    result.inserted[f"{collection.database.name}.{collection.name}"] = len(docs)


def _seed_projects(collection: Collection, corpus: dict[str, Any], run_id: str, result: LiveMutationResult) -> None:
    now = utc_now()
    docs = []
    for project in corpus.get("projects") or []:
        docs.append(
            {
                "_id": project["project_id"],
                "project_id": project["project_id"],
                "business_id": project["business_id"],
                "name": project["name"],
                "vertical": "legal",
                "suite_id": corpus.get("suite_id"),
                "run_id": run_id,
                "qa_fixture": True,
                "created_at": now,
                "updated_at": now,
            }
        )
    _upsert_many(collection, docs, "project_id")
    result.inserted[f"{collection.database.name}.{collection.name}"] = len(docs)


def _seed_documents(
    collection: Collection,
    corpus: dict[str, Any],
    query_matrix: dict[str, Any],
    fixtures: FixtureGenerationResult,
    run_id: str,
    result: LiveMutationResult,
) -> None:
    by_doc = {item.document_id: item for item in fixtures.documents}
    user_ids = ((query_matrix.get("defaults") or {}).get("user_ids_by_business") or {})
    now = utc_now()
    docs = []
    for document in corpus.get("documents") or []:
        generated = by_doc[document["document_id"]]
        storage_key = f"documents/{document['business_id']}/{document['document_id']}.pdf"
        docs.append(
            {
                "_id": document["document_id"],
                "document_id": document["document_id"],
                "business_id": document["business_id"],
                "user_id": user_ids.get(document["business_id"], "qa-user"),
                "project_id": document["project_id"],
                "filename": document["filename"],
                "original_filename": document["filename"],
                "mime_type": "application/pdf",
                "file_size": generated.bytes_written,
                "storage_key": storage_key,
                "s3_key": storage_key,
                "s3_bucket": "local",
                "status": "uploaded",
                "vertical": "legal",
                "qa_fixture": True,
                "metadata": {
                    "suite_id": corpus.get("suite_id"),
                    "run_id": run_id,
                    "document_type": document["document_type"],
                    "project_id": document["project_id"],
                    "jurisdiction": document.get("jurisdiction"),
                    "matter": document.get("matter"),
                    "known_phrases": document.get("known_phrases", []),
                    "ground_truth": document.get("ground_truth", {}),
                    "contamination_trap_for": document.get("contamination_trap_for"),
                },
                "created_at": now,
                "updated_at": now,
            }
        )
    _upsert_many(collection, docs, "document_id")
    result.inserted[f"{collection.database.name}.{collection.name}"] = len(docs)


def _seed_kb_entries(collection: Collection, corpus: dict[str, Any], run_id: str, result: LiveMutationResult) -> None:
    now = utc_now()
    docs = []
    for entry in ((corpus.get("supporting_context_fixtures") or {}).get("knowledge_base_entries") or []):
        content = "\n".join(f"- {line}" for line in entry.get("content") or [])
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        docs.append(
            {
                "_id": entry["kb_entry_id"],
                "entry_id": entry["kb_entry_id"],
                "business_id": entry["business_id"],
                "entry_type": entry.get("entry_type", "checklist"),
                "title": entry["title"],
                "description": "QA fixture checklist for CE/MCP integration readiness.",
                "scope": "business",
                "scope_ref": None,
                "content_inline": content,
                "content_storage_key": None,
                "content_hash": content_hash,
                "content_preview": content[:240],
                "token_count": max(1, len(content.split())),
                "content_format": "markdown",
                "priority": 90,
                "status": "active",
                "is_active": True,
                "auto_apply": False,
                "applicable_tools": [],
                "tags": ["qa", "legal", "readiness"],
                "source_filename": None,
                "source_document_id": None,
                "mime_type": "text/markdown",
                "suite_id": corpus.get("suite_id"),
                "run_id": run_id,
                "qa_fixture": True,
                "created_at": now,
                "updated_at": now,
                "created_by": "qa-user-partner-a",
                "version": 1,
                "usage_count": 0,
                "last_used_at": None,
            }
        )
    _upsert_many(collection, docs, "entry_id")
    result.inserted[f"{collection.database.name}.{collection.name}"] = len(docs)


def _seed_session_checkpoints(
    collection: Collection,
    corpus: dict[str, Any],
    run_id: str,
    result: LiveMutationResult,
) -> None:
    now = utc_now()
    docs = []
    for checkpoint in ((corpus.get("supporting_context_fixtures") or {}).get("session_checkpoints") or []):
        docs.append(
            {
                "_id": checkpoint["checkpoint_id"],
                "checkpoint_id": checkpoint["checkpoint_id"],
                "business_id": checkpoint["business_id"],
                "data_type": "general",
                "user_id": checkpoint["user_id"],
                "session_id": checkpoint["session_id"],
                "session_summary": checkpoint["summary"],
                "turn_count": 4,
                "last_updated": now,
                "suite_id": corpus.get("suite_id"),
                "run_id": run_id,
                "qa_fixture": True,
            }
        )
    _upsert_many(collection, docs, "checkpoint_id")
    result.inserted[f"{collection.database.name}.{collection.name}"] = len(docs)


def _validate_tools(collection: Collection, result: LiveMutationResult) -> None:
    required = {
        "document_analyzer",
        "document_search",
        "legal_order_obligation_extraction",
        "legal_readiness_augmentation",
        "legal_risk_analyzer",
        "precedent_research",
    }
    found = {doc.get("slug") for doc in collection.find({"slug": {"$in": sorted(required)}}, {"slug": 1})}
    missing = sorted(required - found)
    if missing:
        raise RuntimeError(f"MCP tool catalog is missing required tools: {missing}")


def _upsert_many(collection: Collection, docs: list[dict[str, Any]], identity_field: str) -> None:
    for doc in docs:
        collection.replace_one({identity_field: doc[identity_field]}, doc, upsert=True)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False
