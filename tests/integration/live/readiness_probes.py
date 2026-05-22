"""Readiness and retrieval probes for the CP5 live gate."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Any

import httpx
from openai import OpenAI

from tests.integration.live.qa_state import create_mongo_client
from tests.integration.runtime.environment import LiveRuntimeConfig


@dataclass(frozen=True)
class ProbeResult:
    name: str
    status: str
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "details": dict(self.details),
            "error": self.error,
        }


def check_service_health(runtime: LiveRuntimeConfig) -> list[ProbeResult]:
    checks = [
        ("context_engine", runtime.ce_url),
        ("mcp_server", runtime.mcp_url),
        ("file_processing", runtime.fp_url),
    ]
    results: list[ProbeResult] = []
    with httpx.Client(timeout=10.0) as client:
        for name, base_url in checks:
            started = time.perf_counter()
            try:
                response = client.get(f"{base_url}/health")
                duration_ms = int((time.perf_counter() - started) * 1000)
                body = _json_or_text(response)
                status = "pass" if response.status_code < 400 else "fail"
                results.append(
                    ProbeResult(
                        name=f"health.{name}",
                        status=status,
                        details={"status_code": response.status_code, "duration_ms": duration_ms, "body": body},
                    )
                )
            except Exception as exc:
                results.append(ProbeResult(name=f"health.{name}", status="fail", error=str(exc)))
    return results


def verify_document_readiness(*, runtime: LiveRuntimeConfig, corpus: dict[str, Any]) -> list[ProbeResult]:
    results: list[ProbeResult] = []
    client = create_mongo_client(runtime)
    try:
        business_db = client[runtime.business_db]
        docs = business_db["documents"]
        chunks = business_db["document_chunks"]
        for document in corpus.get("documents") or []:
            document_id = document["document_id"]
            business_id = document["business_id"]
            doc = docs.find_one({"business_id": business_id, "document_id": document_id})
            chunk_filter = {"business_id": business_id, "document_id": document_id}
            staged_count = chunks.count_documents({"target_business_id": business_id, "document_id": document_id})
            chunk_docs = list(
                chunks.find(
                    chunk_filter,
                    {
                        "embedding": 1,
                        "embedding_dimensions": 1,
                        "embedding_provider": 1,
                        "embedding_model": 1,
                        "content": 1,
                        "page_number": 1,
                        "searchable": 1,
                    },
                )
            )
            chunk_count = len(chunk_docs)
            dimensions = [_embedding_dimension(chunk) for chunk in chunk_docs]
            present_dimensions = [dimension for dimension in dimensions if dimension]
            dimension = present_dimensions[0] if present_dimensions else None
            nonuniform_dimensions = sorted({dimension for dimension in present_dimensions if dimension != present_dimensions[0]})
            missing_embedding_count = sum(1 for dimension_value in dimensions if not dimension_value)
            missing_content_count = sum(1 for chunk in chunk_docs if not str(chunk.get("content") or "").strip())
            searchable_false_count = sum(1 for chunk in chunk_docs if chunk.get("searchable") is False)
            missing_provider_count = sum(1 for chunk in chunk_docs if not chunk.get("embedding_provider"))
            missing_model_count = sum(1 for chunk in chunk_docs if not chunk.get("embedding_model"))
            page_number_present_count = sum(1 for chunk in chunk_docs if chunk.get("page_number") is not None)
            metadata_chunks_count = doc.get("chunks_count") if doc else None
            status = "pass"
            errors = []
            if not doc:
                status = "fail"
                errors.append("document metadata missing")
            elif doc.get("status") != "completed":
                status = "fail"
                errors.append(f"document status is {doc.get('status')!r}")
            elif isinstance(metadata_chunks_count, int) and metadata_chunks_count != chunk_count:
                status = "fail"
                errors.append(f"metadata chunks_count {metadata_chunks_count} != published chunk count {chunk_count}")
            if chunk_count <= 0:
                status = "fail"
                errors.append("no published chunks")
            if staged_count:
                status = "fail"
                errors.append(f"{staged_count} staged chunks remain")
            if not dimension:
                status = "fail"
                errors.append("sample chunk has no embedding dimension")
            if missing_embedding_count:
                status = "fail"
                errors.append(f"{missing_embedding_count} chunks have no embedding dimension")
            if nonuniform_dimensions:
                status = "fail"
                errors.append(f"non-uniform embedding dimensions: {nonuniform_dimensions}")
            if missing_content_count:
                status = "fail"
                errors.append(f"{missing_content_count} chunks have empty content")
            if searchable_false_count:
                status = "fail"
                errors.append(f"{searchable_false_count} published chunks are marked searchable=false")
            if missing_provider_count:
                status = "fail"
                errors.append(f"{missing_provider_count} chunks are missing embedding_provider")
            if missing_model_count:
                status = "fail"
                errors.append(f"{missing_model_count} chunks are missing embedding_model")
            results.append(
                ProbeResult(
                    name=f"document_readiness.{document_id}",
                    status=status,
                    details={
                        "business_id": business_id,
                        "status": doc.get("status") if doc else None,
                        "metadata_chunks_count": metadata_chunks_count,
                        "published_chunk_count": chunk_count,
                        "staged_chunk_count": staged_count,
                        "embedding_dimension": dimension,
                        "embedding_providers": sorted(
                            {str(chunk.get("embedding_provider")) for chunk in chunk_docs if chunk.get("embedding_provider")}
                        ),
                        "embedding_models": sorted(
                            {str(chunk.get("embedding_model")) for chunk in chunk_docs if chunk.get("embedding_model")}
                        ),
                        "missing_embedding_count": missing_embedding_count,
                        "missing_content_count": missing_content_count,
                        "searchable_false_count": searchable_false_count,
                        "page_number_present_count": page_number_present_count,
                    },
                    error="; ".join(errors) if errors else None,
                )
            )
    finally:
        client.close()
    return results


def verify_tenant_chunk_integrity(*, runtime: LiveRuntimeConfig, corpus: dict[str, Any]) -> ProbeResult:
    business_ids = sorted({business["business_id"] for business in corpus.get("businesses") or []})
    documents = corpus.get("documents") or []
    document_ids = sorted({document["document_id"] for document in documents})
    business_by_document = {document["document_id"]: document["business_id"] for document in documents}
    client = create_mongo_client(runtime)
    try:
        chunks = client[runtime.business_db]["document_chunks"]
        orphan_published = list(
            chunks.find(
                {"business_id": {"$in": business_ids}, "document_id": {"$nin": document_ids}},
                {"_id": 0, "business_id": 1, "document_id": 1},
                limit=10,
            )
        )
        orphan_staged = list(
            chunks.find(
                {"target_business_id": {"$in": business_ids}, "document_id": {"$nin": document_ids}},
                {"_id": 0, "target_business_id": 1, "document_id": 1},
                limit=10,
            )
        )
        mismatched_scope = []
        for chunk in chunks.find(
            {"document_id": {"$in": document_ids}},
            {"_id": 0, "business_id": 1, "target_business_id": 1, "document_id": 1},
        ):
            document_id = chunk.get("document_id")
            expected_business_id = business_by_document.get(document_id)
            published_business_id = chunk.get("business_id")
            target_business_id = chunk.get("target_business_id")
            if published_business_id == expected_business_id or target_business_id == expected_business_id:
                continue
            mismatched_scope.append(
                {
                    "document_id": document_id,
                    "business_id": published_business_id,
                    "target_business_id": target_business_id,
                    "expected_business_id": expected_business_id,
                }
            )
            if len(mismatched_scope) >= 10:
                break
        ok = not orphan_published and not orphan_staged and not mismatched_scope
        return ProbeResult(
            name="tenant_chunk_integrity.qa_scope",
            status="pass" if ok else "fail",
            details={
                "business_ids": business_ids,
                "document_count": len(document_ids),
                "orphan_published_examples": orphan_published,
                "orphan_staged_examples": orphan_staged,
                "mismatched_scope_examples": mismatched_scope,
            },
            error=None if ok else "QA chunk corpus has orphan or wrong-tenant chunk records",
        )
    finally:
        client.close()


def verify_known_phrases(*, runtime: LiveRuntimeConfig, corpus: dict[str, Any]) -> list[ProbeResult]:
    results: list[ProbeResult] = []
    client = create_mongo_client(runtime)
    try:
        chunks = client[runtime.business_db]["document_chunks"]
        for document in corpus.get("documents") or []:
            phrases = document.get("known_phrases") or []
            phrase = phrases[0] if phrases else ""
            pattern = re.escape(phrase[:160])
            found = None
            if pattern:
                found = chunks.find_one(
                    {
                        "business_id": document["business_id"],
                        "document_id": document["document_id"],
                        "content": {"$regex": pattern, "$options": "i"},
                    },
                    {"document_id": 1, "chunk_index": 1, "page_number": 1},
                )
            results.append(
                ProbeResult(
                    name=f"known_phrase.{document['document_id']}",
                    status="pass" if found else "fail",
                    details={
                        "business_id": document["business_id"],
                        "phrase": phrase,
                        "matched_chunk": _public_chunk_ref(found),
                    },
                    error=None if found else "known phrase not found in published chunks",
                )
            )
    finally:
        client.close()
    return results


def verify_vector_index(runtime: LiveRuntimeConfig) -> ProbeResult:
    client = create_mongo_client(runtime)
    try:
        collection = client[runtime.business_db]["document_chunks"]
        try:
            indexes = list(collection.list_search_indexes())
        except Exception as exc:
            return ProbeResult(
                name="vector_index.exists",
                status="fail",
                error=f"Could not list Mongo search indexes: {exc}",
            )
        matching = [idx for idx in indexes if idx.get("name") == runtime.vector_index_name]
        if not matching:
            return ProbeResult(
                name="vector_index.exists",
                status="fail",
                details={"available_indexes": [idx.get("name") for idx in indexes]},
                error=f"Missing vector index {runtime.vector_index_name!r}",
            )
        index = matching[0]
        definition = index.get("latestDefinition") or index.get("definition") or {}
        dimensions = _vector_index_dimensions(definition)
        stored_dimension = _stored_embedding_dimension(collection)
        status_value = str(index.get("status") or "").upper()
        queryable = index.get("queryable")
        is_ready = queryable is True or status_value in {"", "READY", "STEADY"}
        dimension_matches = not dimensions or not stored_dimension or dimensions == stored_dimension
        return ProbeResult(
            name="vector_index.exists",
            status="pass" if is_ready and dimension_matches else "fail",
            details={
                "index_name": runtime.vector_index_name,
                "status": index.get("status"),
                "queryable": queryable,
                "dimensions": dimensions,
                "stored_embedding_dimension": stored_dimension,
                "filter_fields": _vector_index_filter_fields(definition),
            },
            error=(
                None
                if is_ready and dimension_matches
                else f"Vector index readiness/dimension check failed: status={index.get('status')!r}, "
                f"index_dimensions={dimensions!r}, stored_embedding_dimension={stored_dimension!r}"
            ),
        )
    finally:
        client.close()


def run_vector_probes(*, runtime: LiveRuntimeConfig, corpus: dict[str, Any]) -> list[ProbeResult]:
    probes = corpus.get("vector_index_probe_queries") or []
    if not runtime.openai_api_key:
        return [
            ProbeResult(
                name=f"vector_probe.{probe.get('probe_id', index)}",
                status="fail",
                error="OPENAI_API_KEY is required for direct vector probes in the current OpenAI-shaped corpus",
            )
            for index, probe in enumerate(probes)
        ]

    client = create_mongo_client(runtime)
    try:
        chunks = client[runtime.business_db]["document_chunks"]
        model = _embedding_model_from_chunks(chunks) or runtime.embedding_model
        provider = _embedding_provider_from_chunks(chunks) or "openai"
        if provider != "openai":
            return [
                ProbeResult(
                    name=f"vector_probe.{probe.get('probe_id', index)}",
                    status="fail",
                    details={"embedding_provider": provider, "embedding_model": model},
                    error="Direct CP5 vector probes currently support OpenAI query embeddings only",
                )
                for index, probe in enumerate(probes)
            ]
        openai_client = OpenAI(api_key=runtime.openai_api_key)
        results: list[ProbeResult] = []
        for index, probe in enumerate(probes):
            probe_id = probe.get("probe_id") or str(index)
            started = time.perf_counter()
            try:
                query_vector = _embed_query(openai_client, model=model, query=probe["query"])
                hits = _run_vector_search(
                    chunks,
                    runtime=runtime,
                    query_vector=query_vector,
                    business_id=probe["business_id"],
                    limit=max(5, int(probe.get("minimum_vector_hit_count") or 1)),
                )
                duration_ms = int((time.perf_counter() - started) * 1000)
                top = hits[0] if hits else {}
                top_score = float(top.get("score") or 0)
                expected_document_id = probe.get("expected_top_document_id")
                minimum_score = float(probe.get("minimum_similarity_score") or 0)
                ok = (
                    len(hits) >= int(probe.get("minimum_vector_hit_count") or 1)
                    and top.get("document_id") == expected_document_id
                    and top_score >= minimum_score
                    and all(hit.get("business_id") == probe["business_id"] for hit in hits)
                )
                results.append(
                    ProbeResult(
                        name=f"vector_probe.{probe_id}",
                        status="pass" if ok else "fail",
                        details={
                            "query": probe["query"],
                            "business_id": probe["business_id"],
                            "embedding_model": model,
                            "duration_ms": duration_ms,
                            "hit_count": len(hits),
                            "top_document_id": top.get("document_id"),
                            "top_score": top_score,
                            "expected_top_document_id": expected_document_id,
                            "hits": [_public_vector_hit(hit) for hit in hits[:5]],
                        },
                        error=None if ok else "Vector probe failed expected top-doc, score, hit-count, or tenant checks",
                    )
                )
            except Exception as exc:
                results.append(ProbeResult(name=f"vector_probe.{probe_id}", status="fail", error=str(exc)))
        return results
    finally:
        client.close()


def _json_or_text(response: httpx.Response) -> Any:
    try:
        return response.json()
    except Exception:
        return response.text[:500]


def _embedding_dimension(sample: dict[str, Any] | None) -> int | None:
    if not sample:
        return None
    if isinstance(sample.get("embedding_dimensions"), int):
        return int(sample["embedding_dimensions"])
    embedding = sample.get("embedding")
    if isinstance(embedding, list):
        return len(embedding)
    return None


def _public_chunk_ref(chunk: dict[str, Any] | None) -> dict[str, Any] | None:
    if not chunk:
        return None
    return {
        "document_id": chunk.get("document_id"),
        "chunk_index": chunk.get("chunk_index"),
        "page_number": chunk.get("page_number"),
    }


def _vector_index_dimensions(definition: dict[str, Any]) -> int | None:
    for field_def in definition.get("fields") or []:
        if field_def.get("type") == "vector" and field_def.get("path") == "embedding":
            value = field_def.get("numDimensions")
            return int(value) if isinstance(value, int) else None
    return None


def _vector_index_filter_fields(definition: dict[str, Any]) -> list[str]:
    fields = []
    for field_def in definition.get("fields") or []:
        if field_def.get("type") == "filter" and field_def.get("path"):
            fields.append(str(field_def["path"]))
    return fields


def _embedding_model_from_chunks(collection: Any) -> str | None:
    sample = collection.find_one({"embedding_model": {"$exists": True}}, {"embedding_model": 1})
    return str(sample.get("embedding_model")) if sample and sample.get("embedding_model") else None


def _embedding_provider_from_chunks(collection: Any) -> str | None:
    sample = collection.find_one({"embedding_provider": {"$exists": True}}, {"embedding_provider": 1})
    return str(sample.get("embedding_provider")) if sample and sample.get("embedding_provider") else None


def _stored_embedding_dimension(collection: Any) -> int | None:
    sample = collection.find_one({"embedding": {"$exists": True}}, {"embedding": 1, "embedding_dimensions": 1})
    return _embedding_dimension(sample)


def _embed_query(client: OpenAI, *, model: str, query: str) -> list[float]:
    response = client.embeddings.create(model=model, input=query)
    return list(response.data[0].embedding)


def _run_vector_search(
    collection: Any,
    *,
    runtime: LiveRuntimeConfig,
    query_vector: list[float],
    business_id: str,
    limit: int,
) -> list[dict[str, Any]]:
    pipeline = [
        {
            "$vectorSearch": {
                "index": runtime.vector_index_name,
                "path": "embedding",
                "queryVector": query_vector,
                "numCandidates": max(limit * 10, 50),
                "limit": limit,
                "filter": {"business_id": business_id},
            }
        },
        {
            "$project": {
                "_id": 0,
                "business_id": 1,
                "content": 1,
                "document_filename": 1,
                "document_id": 1,
                "chunk_index": 1,
                "page_number": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    return list(collection.aggregate(pipeline))


def _public_vector_hit(hit: dict[str, Any]) -> dict[str, Any]:
    return {
        "business_id": hit.get("business_id"),
        "document_id": hit.get("document_id"),
        "document_filename": hit.get("document_filename"),
        "chunk_index": hit.get("chunk_index"),
        "page_number": hit.get("page_number"),
        "score": hit.get("score"),
    }
