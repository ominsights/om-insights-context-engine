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
