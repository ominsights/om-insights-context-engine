from context_engine.cache.write_eligibility import is_response_cacheable
from context_engine.models.mcp_response import CEResponseData, InternalResponseBundle


def _bundle_with_strategy(actual):
	return InternalResponseBundle(
		public=CEResponseData(
			response="Here is the selected-record answer.",
			context_strategy={
				"schema_version": "context_strategy.v1",
				"actual": actual,
			},
		)
	)


def test_response_cache_skips_record_answer_when_hot_record_memory_missed():
	assert is_response_cacheable(
		_bundle_with_strategy(
			{
				"scope_mode": "record",
				"record_context_hash": "hash-123",
				"record_context_memory_status": "miss",
			}
		)
    ) is False


def test_response_cache_skips_record_answer_when_record_memory_is_disabled():
	assert is_response_cacheable(
		_bundle_with_strategy(
			{
				"scope_mode": "record",
				"record_context_hash": "hash-123",
				"record_context_memory_status": "disabled",
			}
		)
	) is False


def test_response_cache_allows_record_answer_when_hot_record_memory_hydrated():
	assert is_response_cacheable(
		_bundle_with_strategy(
			{
				"scope_mode": "record",
				"record_context_hash": "hash-123",
				"record_context_memory_status": "hydrated",
			}
		)
	) is True
