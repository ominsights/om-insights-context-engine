"""Non-mutating state helpers for scoped integration runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def build_scoped_cleanup_plan(corpus: dict[str, Any], *, run_id: str, generated_dir: Path) -> dict[str, Any]:
    business_ids = sorted({business["business_id"] for business in corpus.get("businesses", [])})
    document_ids = sorted({document["document_id"] for document in corpus.get("documents", [])})
    project_ids = sorted({project["project_id"] for project in corpus.get("projects", [])})
    storage_keys = sorted({f"documents/{document['business_id']}/{document['document_id']}.pdf" for document in corpus.get("documents", [])})
    support = corpus.get("supporting_context_fixtures") or {}
    kb_ids = sorted({entry["kb_entry_id"] for entry in support.get("knowledge_base_entries", [])})
    checkpoint_ids = sorted({checkpoint["checkpoint_id"] for checkpoint in support.get("session_checkpoints", [])})
    checkpoint_session_ids = sorted({checkpoint["session_id"] for checkpoint in support.get("session_checkpoints", [])})
    checkpoint_user_ids = sorted({checkpoint["user_id"] for checkpoint in support.get("session_checkpoints", [])})

    return {
        "run_id": run_id,
        "business_ids": business_ids,
        "document_ids": document_ids,
        "project_ids": project_ids,
        "storage_keys": storage_keys,
        "supporting_context": {
            "kb_entry_ids": kb_ids,
            "checkpoint_ids": checkpoint_ids,
            "checkpoint_session_ids": checkpoint_session_ids,
            "checkpoint_user_ids": checkpoint_user_ids,
        },
        "business_service": {
            "documents": {
                "$or": [
                    {"business_id": {"$in": business_ids}, "document_id": {"$in": document_ids}},
                    {"business_id": {"$in": business_ids}, "metadata.run_id": run_id},
                    {"business_id": {"$in": business_ids}, "metadata.suite_id": corpus.get("suite_id")},
                ]
            },
            "document_chunks": {
                "$or": [
                    {"business_id": {"$in": business_ids}},
                    {"target_business_id": {"$in": business_ids}},
                    {"metadata.business_id": {"$in": business_ids}},
                    {"business_id": {"$in": business_ids}, "metadata.run_id": run_id},
                    {"business_id": {"$in": business_ids}, "metadata.suite_id": corpus.get("suite_id")},
                    {"document_id": {"$in": document_ids}},
                ]
            },
            "projects": {"business_id": {"$in": business_ids}, "project_id": {"$in": project_ids}},
            "knowledge_base_entries": {
                "$or": [
                    {"business_id": {"$in": business_ids}, "entry_id": {"$in": kb_ids}},
                    {"business_id": {"$in": business_ids}, "_id": {"$in": kb_ids}},
                    {"business_id": {"$in": business_ids}, "run_id": run_id},
                    {"business_id": {"$in": business_ids}, "suite_id": corpus.get("suite_id")},
                ]
            },
        },
        "context_engine": {
            "session_memory_checkpoints": {
                "$or": [
                    {"business_id": {"$in": business_ids}, "session_id": {"$in": checkpoint_session_ids}},
                    {"business_id": {"$in": business_ids}, "user_id": {"$in": checkpoint_user_ids}},
                    {"business_id": {"$in": business_ids}, "checkpoint_id": {"$in": checkpoint_ids}},
                    {"business_id": {"$in": business_ids}, "run_id": run_id},
                    {"business_id": {"$in": business_ids}, "suite_id": corpus.get("suite_id")},
                ]
            },
            "eval_events": {"request_id": {"$regex": f"^{run_id}:"}},
        },
        "mcp_server": {
            "tool_executions": {"request_id": {"$regex": f"^{run_id}:"}},
            "tools": "do_not_delete",
        },
        "redis": {
            "key_patterns": [f"*{run_id}*", "*qa-lawfirm-a*", "*qa-lawfirm-b*", "*qa-main-*", "*qa-cache-*"]
        },
        "files": {
            "generated_dir": str(generated_dir),
            "raw_storage_document_ids": document_ids,
            "raw_storage_keys": storage_keys,
        },
    }
