from context_engine.cache.core.request_execution_signature import RequestExecutionSignature
from context_engine.models.request import Request


def test_response_cache_signature_includes_record_context():
	request_without_context=Request(
		request_id="req-123",
		business_id="biz-123",
		query="Who is respondent 2?",
		metadata={"scope_mode": "empty_record"},
		filters={"document_ids": []},
	)
	request_with_context=Request(
		request_id="req-123",
		business_id="biz-123",
		query="Who is respondent 2?",
		metadata={"scope_mode": "empty_record"},
		filters={"document_ids": []},
		record_context={
			"source_blocks": [{
				"source_type": "record_details",
				"label": "Matter details",
				"content": "Respondents:\n1. Alpha\n2. Beta",
				"count": 1,
			}]
		},
	)

	without_context=RequestExecutionSignature.for_response_cache(request_without_context)
	with_context=RequestExecutionSignature.for_response_cache(request_with_context)

	assert without_context.signature_hash != with_context.signature_hash
	assert "record_context" in with_context.component_names


def test_response_cache_signature_prefers_record_context_hash_over_full_packet():
	first=Request(
		request_id="req-123",
		business_id="biz-123",
		query="Who is respondent 2?",
		metadata={
			"scope_mode": "record",
			"record_context_hash": "hash-123",
			"record_context_version": "ask_ai_record_context_v1",
			"record_scope": {"domain": "legal", "kind": "matter", "id": "matter-1"},
		},
		record_context={
			"source_blocks": [{
				"source_type": "record_details",
				"label": "Matter details",
				"content": "First prompt packet.",
				"count": 1,
			}]
		},
	)
	second=Request(
		request_id="req-456",
		business_id="biz-123",
		query="Who is respondent 2?",
		metadata={
			"scope_mode": "record",
			"record_context_hash": "hash-123",
			"record_context_version": "ask_ai_record_context_v1",
			"record_scope": {"domain": "legal", "kind": "matter", "id": "matter-1"},
		},
		record_context={
			"source_blocks": [{
				"source_type": "record_details",
				"label": "Matter details",
				"content": "Different packet content should be ignored when the trusted hash matches.",
				"count": 1,
			}]
		},
	)

	assert RequestExecutionSignature.for_response_cache(first).signature_hash == (
		RequestExecutionSignature.for_response_cache(second).signature_hash
	)
