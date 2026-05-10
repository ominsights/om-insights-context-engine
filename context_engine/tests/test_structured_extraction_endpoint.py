from types import SimpleNamespace

import pytest

pytest.importorskip("langchain_classic")

from context_engine.api.routers import structured_extraction
from context_engine.api.routers.structured_extraction import StructuredExtractionRequest


class _TokenUsage:
	def model_dump(self):
		return {"total": 42}


@pytest.mark.asyncio
async def test_structured_extraction_forwards_scope_filters_and_returns_generic_payload(monkeypatch):
	seen = {}

	async def fake_process_request(request, trace_id):
		seen["request"] = request
		seen["trace_id"] = trace_id
		return SimpleNamespace(
			public=SimpleNamespace(
				response='{"candidates":[]}',
				structured_data={"candidates": []},
				token_usage=_TokenUsage(),
				context_strategy={"actual": {"model": "test-model"}},
			)
		)

	monkeypatch.setattr(structured_extraction, "process_request", fake_process_request)

	body = StructuredExtractionRequest(
		business_id="business-1",
		user_id="user-1",
		domain="legal",
		document_ids=["doc-1"],
		project_id="project-1",
		query="Extract JSON only",
		active_tools=["legal_order_obligation_extraction"],
		request_id="run-1",
	)
	fastapi_request = SimpleNamespace(state=SimpleNamespace(trace_id="trace-1"))

	response = await structured_extraction.extract_structured(body, fastapi_request)

	assert response.success is True
	assert response.data["status"] == "completed"
	assert response.data["structured_data"] == {"candidates": []}
	assert response.data["token_usage"] == {"total": 42}
	assert response.data["model_name"] == "test-model"
	assert seen["trace_id"] == "trace-1"
	assert seen["request"].business_id == "business-1"
	assert seen["request"].filters == {"project_id": "project-1", "document_ids": ["doc-1"]}
	assert seen["request"].active_tools == ["legal_order_obligation_extraction"]
