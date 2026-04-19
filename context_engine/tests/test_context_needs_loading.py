import asyncio

from context_engine.fusion.context_needs_detector import DeterministicContextNeedsDetector
from context_engine.memory.business_memory.business_memory_store import BusinessSummaryStore
from context_engine.memory.parallel_context_loader import ParallelContextLoader
from context_engine.models.context_needs import ContextNeeds
from context_engine.models.request import Request


def _request(query: str, *, filters=None, metadata=None) -> Request:
	return Request(
		request_id="req-123",
		business_id="biz-123",
		user_id="user-123",
		session_id="session-current",
		data_type="general",
		query=query,
		filters=filters or {},
		metadata=metadata or {},
	)


def test_context_needs_detector_marks_explicit_cross_session_reference():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Compare this with the previous contract we reviewed."))

	assert needs.needs_cross_session is True
	assert needs.is_document_scoped is False
	assert "explicit_cross_session_reference" in needs.reasons


def test_context_needs_detector_supports_prior_work_language():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Is this similar to the prior agreement?"))

	assert needs.needs_cross_session is True
	assert "explicit_cross_session_reference" in needs.reasons


def test_context_needs_detector_marks_long_specific_follow_up():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Tell me more about the liability cap in clause 4.2 of the MSA agreement."))

	assert needs.query_type == "follow_up"
	assert needs.layout_hint == "standard"
	assert needs.needs_cross_session is False
	assert "query_type:follow_up" in needs.reasons


def test_context_needs_detector_supports_indian_english_follow_up_phrases():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Please continue on the same and give more details about the second point."))

	assert needs.query_type == "follow_up"
	assert needs.needs_cross_session is False
	assert "query_type:follow_up" in needs.reasons


def test_context_needs_detector_supports_indian_english_prior_reference():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("As per previous one, is this similar?"))

	assert needs.needs_cross_session is True
	assert needs.query_type == "comparative"
	assert "explicit_cross_session_reference" in needs.reasons


def test_context_needs_detector_supports_indian_english_kb_style_signal():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Please use same format only for this summary."))

	assert needs.candidate_kb_needed is True
	assert "kb_candidate_reference" in needs.reasons


def test_context_needs_detector_does_not_treat_this_only_as_follow_up():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Analyze this only and identify the key risks."))

	assert needs.query_type == "analytical"
	assert needs.needs_cross_session is False


def test_context_needs_detector_marks_document_scope_without_cross_session_load():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("What does clause 4.2 say?", filters={"document_id": "doc-1"}))

	assert needs.needs_cross_session is False
	assert needs.is_document_scoped is True
	assert "document_scoped" in needs.reasons


def test_explicit_cross_session_reference_can_override_document_scope():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request(
		"Compare this with the prior agreement.",
		filters={"document_id": "doc-1"},
	))

	assert needs.needs_cross_session is True
	assert needs.is_document_scoped is True
	assert "document_scoped" in needs.reasons
	assert "explicit_cross_session_reference" in needs.reasons


def test_context_needs_detector_keeps_kb_signal_as_candidate_only():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Draft this using our standard format and checklist."))

	assert needs.candidate_kb_needed is True
	assert needs.needs_cross_session is False
	assert "kb_candidate_reference" in needs.reasons


class _FakeSummaryStore:
	def __init__(self, summaries=None):
		self.summaries=summaries or []
		self.calls=[]

	def get_recent_session_summaries(self, business_id, data_type, *, current_session_id=None, limit=3):
		self.calls.append({
			"business_id": business_id,
			"data_type": data_type,
			"current_session_id": current_session_id,
			"limit": limit,
		})
		return self.summaries


def test_parallel_loader_skips_cross_session_when_not_needed():
	store=_FakeSummaryStore()
	loader=ParallelContextLoader(summary_store=store, kb_loader=None)

	result=asyncio.run(loader.load_all(
		request=_request("What does this clause mean?"),
		context_needs=ContextNeeds(needs_cross_session=False),
	))

	assert store.calls == []
	assert result.business_summary == {}
	assert result.kb_entries == []
	assert result.errors == []


def test_parallel_loader_loads_bounded_cross_session_context_when_needed():
	store=_FakeSummaryStore(summaries=[
		{"session_id": "session-old", "session_summary": "Prior review found a 500K liability cap.", "turn_count": 6},
	])
	loader=ParallelContextLoader(summary_store=store, kb_loader=None, max_cross_session_summaries=2)

	result=asyncio.run(loader.load_all(
		request=_request("Is this similar to the previous contract?"),
		context_needs=ContextNeeds(needs_cross_session=True),
	))

	assert store.calls == [{
		"business_id": "biz-123",
		"data_type": "general",
		"current_session_id": "session-current",
		"limit": 2,
	}]
	assert result.business_summary["session_count"] == 1
	assert "Prior review found a 500K liability cap." in result.business_summary["cross_session_context"]


class _AggregateRepository:
	def __init__(self):
		self.calls=[]

	def aggregate(self, collection_name, pipeline):
		self.calls.append((collection_name, pipeline))
		return [{"session_id": "session-old", "session_summary": "Summary", "turn_count": 3}]


def test_business_summary_store_uses_mongo_projection_sort_limit():
	repository=_AggregateRepository()
	store=BusinessSummaryStore(repository=repository, collection_name="longterm_summaries")

	result=store.get_recent_session_summaries(
		"biz-123",
		"general",
		current_session_id="session-current",
		limit=3,
	)

	assert result == [{"session_id": "session-old", "session_summary": "Summary", "turn_count": 3}]
	collection_name, pipeline=repository.calls[0]
	assert collection_name == "longterm_summaries"
	assert pipeline == [
		{"$match": {
			"business_id": "biz-123",
			"data_type": "general",
			"session_id": {"$exists": True, "$ne": "session-current"},
		}},
		{"$project": {"_id": 0, "session_id": 1, "session_summary": 1, "turn_count": 1, "last_updated": 1}},
		{"$sort": {"last_updated": -1}},
		{"$limit": 3},
	]
