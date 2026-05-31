import asyncio

from langchain_core.messages import AIMessage, HumanMessage

from context_engine.fusion.planning.context_needs_detector import DeterministicContextNeedsDetector
from context_engine.fusion.planning.context_plan_refiner import ContextPlanRefiner
from context_engine.memory.session_checkpoints.session_checkpoint_store import SessionCheckpointStore
from context_engine.adapters.business_service.knowledge_base_client import BusinessServiceKnowledgeBaseClient
from context_engine.memory.context_loading.parallel_context_loader import ParallelContextLoader
from context_engine.models.context_strategy import ActiveFocus, ContextPlan
from context_engine.models.request import Request
from context_engine.scope import ScopeContinuityResolver, record_context_should_stay_primary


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


def test_context_needs_detector_marks_short_greeting_instruction_conversational():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Say hello in one short sentence."))

	assert needs.query_type == "conversational"
	assert needs.layout_hint == "minimal"
	assert needs.should_refine_with_llm is False


def test_context_needs_detector_marks_short_chat_greeting_conversational():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("yo"))

	assert needs.query_type == "conversational"
	assert needs.layout_hint == "minimal"
	assert needs.should_refine_with_llm is False


def test_context_needs_detector_marks_long_specific_follow_up():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Tell me more about the liability cap in clause 4.2 of the MSA agreement."))

	assert needs.query_type == "follow_up"
	assert needs.layout_hint == "standard"
	assert needs.needs_cross_session is False
	assert needs.should_refine_with_llm is True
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
	assert needs.should_refine_with_llm is True
	assert "explicit_cross_session_reference" in needs.reasons


def test_context_needs_detector_supports_indian_english_kb_style_signal():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Please use same format only for this summary."))

	assert needs.candidate_kb_needed is True
	assert needs.query_type == "generative"
	assert needs.should_refine_with_llm is True
	assert "kb_candidate_reference" in needs.reasons


def test_context_needs_detector_supports_regional_follow_up_phrases():
	detector=DeterministicContextNeedsDetector()

	queries=[
		"Kindly explain in detail about the same.",
		"Please continue from where we stopped.",
		"Give more clarity on the same point.",
		"Please check and confirm the same.",
		"Do the needful on this.",
	]

	for query in queries:
		needs=detector.detect(_request(query))
		assert needs.query_type == "follow_up", query
		assert needs.needs_cross_session is False, query
		assert needs.should_refine_with_llm is True, query


def test_context_needs_detector_marks_context_dependent_party_claims_as_follow_up():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Who are the parties involved and what are their claims?"))

	assert needs.query_type == "follow_up"
	assert needs.needs_cross_session is False
	assert needs.should_refine_with_llm is True
	assert "query_type:follow_up" in needs.reasons


def test_context_needs_detector_marks_based_on_what_we_discussed_as_follow_up():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Based on what we discussed, what legal notice should I draft?"))

	assert needs.query_type == "follow_up"
	assert needs.needs_cross_session is False
	assert needs.should_refine_with_llm is True
	assert "query_type:follow_up" in needs.reasons


def test_context_needs_detector_supports_regional_prior_work_references():
	detector=DeterministicContextNeedsDetector()

	queries=[
		"Same with previous one, please compare.",
		"Refer to the earlier discussion and check this.",
		"Based on our last discussion, is this matching?",
		"As discussed yesterday, please compare this one.",
	]

	for query in queries:
		needs=detector.detect(_request(query))
		assert needs.needs_cross_session is True, query
		assert needs.query_type == "comparative", query
		assert needs.should_refine_with_llm is True, query


def test_context_needs_detector_supports_regional_kb_and_action_phrases():
	detector=DeterministicContextNeedsDetector()

	kb_queries=[
		"Kindly make this in our standard format.",
		"Please follow same template only for this summary.",
		"Use SOP format for this response.",
		"Draft a short hearing note for this matter using our chamber style.",
	]
	for query in kb_queries:
		needs=detector.detect(_request(query))
		assert needs.candidate_kb_needed is True, query
		assert needs.query_type == "generative", query
		assert needs.should_refine_with_llm is True, query

	analytical_queries=[
		"Please help to check whether this is correct.",
		"Kindly check and revert on this.",
		"Please confirm if this is correct.",
	]
	for query in analytical_queries:
		needs=detector.detect(_request(query))
		assert needs.query_type == "analytical", query
		assert needs.needs_cross_session is False, query
		assert needs.should_refine_with_llm is False, query


def test_context_needs_detector_marks_precedent_research_as_kb_candidate():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Research precedents for property partition disputes under Hindu Succession Act"))

	assert needs.candidate_kb_needed is True
	assert needs.query_type == "factual"
	assert needs.should_refine_with_llm is True
	assert "kb_candidate_reference" in needs.reasons


def test_context_needs_detector_does_not_treat_this_only_as_follow_up():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Analyze this only and identify the key risks."))

	assert needs.query_type == "analytical"
	assert needs.needs_cross_session is False
	assert needs.should_refine_with_llm is False


def test_context_needs_detector_marks_document_scope_without_cross_session_load():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("What does clause 4.2 say?", filters={"document_id": "doc-1"}))

	assert needs.needs_cross_session is False
	assert needs.is_document_scoped is True
	assert "document_scoped" in needs.reasons


def test_context_needs_detector_marks_document_list_scope_without_cross_session_load():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("What did the scoped record say?", filters={"document_ids": ["doc-1", "doc-2"]}))

	assert needs.needs_cross_session is False
	assert needs.is_document_scoped is True
	assert "document_scoped" in needs.reasons


def test_context_needs_detector_does_not_mark_empty_document_list_as_document_scope():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Draft a note for this selected record.", filters={"document_ids": []}))

	assert needs.needs_cross_session is False
	assert needs.is_document_scoped is False
	assert "document_scoped" not in needs.reasons


def test_context_needs_detector_marks_project_scope_without_cross_session_load():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Summarize this project record.", filters={"project_id": "project-1"}))

	assert needs.needs_cross_session is False
	assert needs.is_document_scoped is True
	assert "document_scoped" in needs.reasons


def test_context_needs_detector_marks_explicit_filename_query_as_document_scoped_follow_up():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Explain me the order of events in this case 05_HR_Policy_and_Incident_Review_Packet.docx"))

	assert needs.is_document_scoped is True
	assert needs.query_type == "follow_up"
	assert needs.should_refine_with_llm is True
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
	assert needs.should_refine_with_llm is True
	assert "kb_candidate_reference" in needs.reasons


def test_context_needs_detector_marks_referential_case_query_as_follow_up():
	detector=DeterministicContextNeedsDetector()

	needs=detector.detect(_request("Explain me the order of events in this case."))

	assert needs.query_type == "follow_up"
	assert needs.needs_cross_session is False
	assert needs.should_refine_with_llm is True
	assert "query_type:follow_up" in needs.reasons


class _FakeLLMResponse:
	def __init__(self, content):
		self.content=content


class _FakeRefinerLLM:
	def __init__(self, content):
		self.content=content
		self.calls=[]

	async def ainvoke(self, messages):
		self.calls.append(messages)
		return _FakeLLMResponse(self.content)


def test_context_plan_refiner_applies_safe_effective_query():
	detector=DeterministicContextNeedsDetector()
	plan=detector.detect(_request("Please use same format only for this summary."))
	llm=_FakeRefinerLLM(
		'{"effective_query":"Draft this summary using the same format from the prior discussion.",'
		'"confidence":0.91,"intent":"generative","candidate_kb_needed":true,'
		'"layout_hint":"brief_plus_evidence","reason":"User referenced a prior output format."}'
	)
	refiner=ContextPlanRefiner(language_model=llm)

	refined=asyncio.run(refiner.refine(
		request=_request("Please use same format only for this summary."),
		plan=plan,
		recent_messages=[
			HumanMessage(content="Use this concise findings format."),
			AIMessage(content="I used the concise findings format in the prior response."),
		],
	))

	assert refined.refinement_applied is True
	assert refined.effective_query == "Draft this summary using the same format from the prior discussion."
	assert refined.query_type == "generative"
	assert refined.candidate_kb_needed is True
	assert "llm_refinement_applied" in refined.reasons


def test_record_context_with_non_document_sources_stays_primary_over_linked_document_scope():
	request=_request(
		"Who are the parties in this selected record?",
		filters={"document_ids": ["doc-1", "doc-2"]},
		metadata={"scope_mode": "record"},
	)
	request=request.model_copy(update={
		"record_context": {
			"source_blocks": [{
				"source_type": "record_details",
				"label": "Record details",
				"content": "Parties:\n1. Alpha\n2. Beta",
				"count": 1,
			}]
		}
	})

	assert record_context_should_stay_primary(request) is True


def test_empty_record_context_with_non_document_sources_stays_primary():
	request=_request(
		"Draft a short note for this selected record.",
		filters={"document_ids": []},
		metadata={"scope_mode": "empty_record"},
	)
	request=request.model_copy(update={
		"record_context": {
			"source_blocks": [{
				"source_type": "record_details",
				"label": "Record details",
				"content": "Parties:\n1. Alpha\n2. Beta",
				"count": 1,
			}]
		}
	})

	assert record_context_should_stay_primary(request) is True


def test_scope_continuity_recovers_single_document_from_recent_turn_meta():
	resolver=ScopeContinuityResolver()

	decision=resolver.resolve(
		request=_request("Explain me the order of events in this case."),
		recent_messages=[
			HumanMessage(content="05_HR_Policy_and_Incident_Review_Packet.docx lets discuss about this"),
			AIMessage(
				content="I reviewed 05_HR_Policy_and_Incident_Review_Packet.docx.",
				additional_kwargs={
					"ce_meta": {
						"document_id": "doc-hr-1",
						"documents_referenced": ["05_HR_Policy_and_Incident_Review_Packet.docx"],
					}
				},
			),
		],
	)
	focus=decision.active_focus

	assert focus is not None
	assert focus.focus_type == "document"
	assert focus.document_id == "doc-hr-1"


def test_scope_continuity_does_not_bleed_history_document_into_fresh_question():
	resolver=ScopeContinuityResolver()

	decision=resolver.resolve(
		request=_request("What is the general rule for delay condonation?"),
		recent_messages=[
			AIMessage(
				content="I reviewed Prior Packet.pdf.",
				additional_kwargs={
					"ce_meta": {
						"document_id": "doc-prior",
						"documents_referenced": ["Prior Packet.pdf"],
					}
				},
			),
		],
	)

	assert decision.active_focus is None


def test_context_plan_refiner_includes_active_focus_for_grounded_follow_up_rewrite():
	detector=DeterministicContextNeedsDetector()
	plan=detector.detect(_request("Explain me the order of events in this case."))
	llm=_FakeRefinerLLM(
		'{"effective_query":"Explain the chronological order of events in 05_HR_Policy_and_Incident_Review_Packet.docx.",'
		'"confidence":0.94,"intent":"follow_up","candidate_kb_needed":false,'
		'"layout_hint":"standard","reason":"The prior turn established the focal document."}'
	)
	refiner=ContextPlanRefiner(language_model=llm)
	active_focus=ActiveFocus(
		focus_type="document",
		document_id="doc-hr-1",
		document_filename="05_HR_Policy_and_Incident_Review_Packet.docx",
		document_filenames=["05_HR_Policy_and_Incident_Review_Packet.docx"],
		entity_markers=["05_HR_Policy_and_Incident_Review_Packet.docx"],
		source="history_meta",
		confidence=0.87,
		last_confirmed_turn=1,
	)

	refined=asyncio.run(refiner.refine(
		request=_request("Explain me the order of events in this case."),
		plan=plan,
		recent_messages=[AIMessage(content="I reviewed the HR incident packet.")],
		active_focus=active_focus,
	))

	assert refined.refinement_applied is True
	assert refined.effective_query == "Explain the chronological order of events in 05_HR_Policy_and_Incident_Review_Packet.docx."
	assert "ACTIVE FOCUS" in llm.calls[0][1].content
	assert "document_filename=05_HR_Policy_and_Incident_Review_Packet.docx" in llm.calls[0][1].content


def test_context_plan_refiner_rejects_entity_drift():
	detector=DeterministicContextNeedsDetector()
	plan=detector.detect(_request("Tell me more about that."))
	llm=_FakeRefinerLLM(
		'{"effective_query":"Tell me more about ACME Corp and the Q4 Report.",'
		'"confidence":0.95,"intent":"follow_up","candidate_kb_needed":false,'
		'"layout_hint":"standard","reason":"The query was a follow-up."}'
	)
	refiner=ContextPlanRefiner(language_model=llm)

	refined=asyncio.run(refiner.refine(
		request=_request("Tell me more about that."),
		plan=plan,
		recent_messages=[HumanMessage(content="We discussed the second item.")],
	))

	assert refined.refinement_applied is False
	assert refined.effective_query == "Tell me more about that."
	assert refined.refinement_rejected_reason == "entity_drift"


def test_context_plan_refiner_rejects_unsafe_intent_transition():
	detector=DeterministicContextNeedsDetector()
	plan=detector.detect(_request("Please use same format only for this summary."))
	llm=_FakeRefinerLLM(
		'{"effective_query":"What is the status of this summary?",'
		'"confidence":0.92,"intent":"factual","candidate_kb_needed":false,'
		'"layout_hint":"evidence_first","reason":"The query asks for a status."}'
	)
	refiner=ContextPlanRefiner(language_model=llm)

	refined=asyncio.run(refiner.refine(
		request=_request("Please use same format only for this summary."),
		plan=plan,
		recent_messages=[HumanMessage(content="We used a concise summary format earlier.")],
	))

	assert refined.refinement_applied is False
	assert refined.effective_query == "Please use same format only for this summary."
	assert refined.refinement_rejected_reason == "intent_mismatch"


class _FakeSessionCheckpointStore:
	def __init__(self, checkpoints=None):
		self.checkpoints=checkpoints or []
		self.calls=[]

	def get_recent_cross_session_checkpoints(
		self,
		business_id,
		data_type,
		*,
		current_session_id=None,
		user_id=None,
		limit=3,
	):
		self.calls.append({
			"business_id": business_id,
			"data_type": data_type,
			"current_session_id": current_session_id,
			"user_id": user_id,
			"limit": limit,
		})
		return self.checkpoints


class _FakeKBLoader:
	def __init__(self):
		self.explicit_calls=[]
		self.auto_apply_calls=[]

	async def load_kb_entries(self, **kwargs):
		self.explicit_calls.append(kwargs)
		return [{"entry_id": "kb-explicit", "entry_type": "template_schema"}]

	async def load_auto_apply_ambient_entries(self, **kwargs):
		self.auto_apply_calls.append(kwargs)
		return [{"entry_id": "kb-auto", "entry_type": "policy", "auto_apply": True}]


def test_parallel_loader_skips_cross_session_when_not_needed():
	store=_FakeSessionCheckpointStore()
	loader=ParallelContextLoader(session_checkpoint_store=store, knowledge_base_client=None)

	result=asyncio.run(loader.load_all(
		request=_request("What does this clause mean?"),
		context_needs=ContextPlan(needs_cross_session=False),
	))

	assert store.calls == []
	assert result.cross_session_memory == {}
	assert result.kb_entries == []
	assert result.errors == []


def test_parallel_loader_loads_bounded_cross_session_context_when_needed():
	store=_FakeSessionCheckpointStore(checkpoints=[
		{"session_id": "session-old", "session_summary": "Prior review found a 500K liability cap.", "turn_count": 6},
	])
	loader=ParallelContextLoader(
		session_checkpoint_store=store,
		knowledge_base_client=None,
		max_cross_session_checkpoints=2,
	)

	result=asyncio.run(loader.load_all(
		request=_request("Is this similar to the previous contract?"),
		context_needs=ContextPlan(needs_cross_session=True),
	))

	assert store.calls == [{
		"business_id": "biz-123",
		"data_type": "general",
		"current_session_id": "session-current",
		"user_id": "user-123",
		"limit": 2,
	}]
	assert result.cross_session_memory["session_count"] == 1
	assert "Prior review found a 500K liability cap." in result.cross_session_memory["cross_session_context"]


def test_parallel_loader_loads_explicit_kb_entries_from_ui_selection():
	store=_FakeSessionCheckpointStore()
	knowledge_base_client=_FakeKBLoader()
	loader=ParallelContextLoader(session_checkpoint_store=store, knowledge_base_client=knowledge_base_client)

	result=asyncio.run(loader.load_all(
		request=_request("Use the selected template.", metadata={"kb_entry_ids": ["kb-1", "kb-2"]}),
		context_needs=ContextPlan(candidate_kb_needed=True),
	))

	assert result.kb_entries == [{"entry_id": "kb-explicit", "entry_type": "template_schema"}]
	assert knowledge_base_client.explicit_calls[0]["entry_ids"] == ["kb-1", "kb-2"]
	assert knowledge_base_client.auto_apply_calls == []


def test_parallel_loader_auto_loads_only_ambient_kb_when_detector_signals():
	store=_FakeSessionCheckpointStore()
	knowledge_base_client=_FakeKBLoader()
	loader=ParallelContextLoader(session_checkpoint_store=store, knowledge_base_client=knowledge_base_client)

	result=asyncio.run(loader.load_all(
		request=_request("Please use same format only for this summary."),
		context_needs=ContextPlan(candidate_kb_needed=True),
	))

	assert result.kb_entries == [{"entry_id": "kb-auto", "entry_type": "policy", "auto_apply": True}]
	assert knowledge_base_client.explicit_calls == []
	assert knowledge_base_client.auto_apply_calls[0]["business_id"] == "biz-123"


def test_parallel_loader_auto_loads_ambient_kb_for_record_scope():
	store=_FakeSessionCheckpointStore()
	knowledge_base_client=_FakeKBLoader()
	loader=ParallelContextLoader(session_checkpoint_store=store, knowledge_base_client=knowledge_base_client)

	result=asyncio.run(loader.load_all(
		request=_request(
			"What happened at the last hearing?",
			metadata={"record_scope": {"domain": "legal", "kind": "matter", "id": "matter-1"}},
		),
		context_needs=ContextPlan(candidate_kb_needed=False),
	))

	assert result.kb_entries == [{"entry_id": "kb-auto", "entry_type": "policy", "auto_apply": True}]
	assert knowledge_base_client.explicit_calls == []
	assert knowledge_base_client.auto_apply_calls[0]["business_id"] == "biz-123"


def test_parallel_loader_skips_kb_without_selection_or_detector_signal():
	store=_FakeSessionCheckpointStore()
	knowledge_base_client=_FakeKBLoader()
	loader=ParallelContextLoader(session_checkpoint_store=store, knowledge_base_client=knowledge_base_client)

	result=asyncio.run(loader.load_all(
		request=_request("What does this section mean?"),
		context_needs=ContextPlan(candidate_kb_needed=False),
	))

	assert result.kb_entries == []
	assert knowledge_base_client.explicit_calls == []
	assert knowledge_base_client.auto_apply_calls == []


def test_parallel_loader_respects_kb_master_switch():
	store=_FakeSessionCheckpointStore()
	knowledge_base_client=_FakeKBLoader()
	loader=ParallelContextLoader(
		session_checkpoint_store=store,
		knowledge_base_client=knowledge_base_client,
		kb_enabled=False,
	)

	result=asyncio.run(loader.load_all(
		request=_request("Use the selected template.", metadata={"kb_entry_ids": ["kb-1"]}),
		context_needs=ContextPlan(candidate_kb_needed=True),
	))

	assert result.kb_entries == []
	assert knowledge_base_client.explicit_calls == []
	assert knowledge_base_client.auto_apply_calls == []


def test_knowledge_base_client_defensively_filters_unselected_entries():
	entries=[
		{"entry_id": "kb-1", "entry_type": "template_schema"},
		{"entry_id": "kb-2", "entry_type": "policy"},
	]

	filtered=BusinessServiceKnowledgeBaseClient._filter_resolved_entries(
		entries=entries,
		entry_ids=["kb-2"],
		auto_apply_only=False,
		entry_types=[],
	)

	assert filtered == [{"entry_id": "kb-2", "entry_type": "policy"}]


def test_knowledge_base_client_defensively_filters_auto_apply_ambient_entries():
	entries=[
		{"entry_id": "kb-policy", "entry_type": "policy", "auto_apply": True},
		{"entry_id": "kb-template", "entry_type": "template_schema", "auto_apply": True},
		{"entry_id": "kb-style-manual", "entry_type": "style_guide", "auto_apply": False},
	]

	filtered=BusinessServiceKnowledgeBaseClient._filter_resolved_entries(
		entries=entries,
		entry_ids=[],
		auto_apply_only=True,
		entry_types=["policy", "style_guide", "terminology", "template_schema"],
	)

	assert filtered == [
		{"entry_id": "kb-policy", "entry_type": "policy", "auto_apply": True},
		{"entry_id": "kb-template", "entry_type": "template_schema", "auto_apply": True},
	]


class _AggregateRepository:
	def __init__(self):
		self.calls=[]

	def aggregate(self, collection_name, pipeline):
		self.calls.append((collection_name, pipeline))
		return [{"session_id": "session-old", "session_summary": "Summary", "turn_count": 3}]


class _UpsertRepository:
	def __init__(self):
		self.calls=[]

	def upsert_summary(self, collection_name, business_id, data_type, document):
		self.calls.append((collection_name, business_id, data_type, document))
		return True


class _CheckpointContext:
	def __init__(self, *, session_id):
		self.session_id=session_id
		self.request=type("Request", (), {
			"business_id": "biz-123",
			"data_type": "general",
			"user_id": "user-123",
		})()
		self.response={"session_summary": "Summary", "turn_count": 3}


def test_session_checkpoint_store_uses_mongo_projection_sort_limit():
	repository=_AggregateRepository()
	store=SessionCheckpointStore(repository=repository, collection_name="session_memory_checkpoints")

	result=store.get_recent_cross_session_checkpoints(
		"biz-123",
		"general",
		current_session_id="session-current",
		limit=3,
	)

	assert result == [{"session_id": "session-old", "session_summary": "Summary", "turn_count": 3}]
	collection_name, pipeline=repository.calls[0]
	assert collection_name == "session_memory_checkpoints"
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


def test_session_checkpoint_store_scopes_recent_checkpoints_by_user_when_available():
	repository=_AggregateRepository()
	store=SessionCheckpointStore(repository=repository, collection_name="session_memory_checkpoints")

	store.get_recent_cross_session_checkpoints(
		"biz-123",
		"general",
		current_session_id="session-current",
		user_id="user-123",
		limit=3,
	)

	_, pipeline=repository.calls[0]
	assert pipeline[0]["$match"]["user_id"] == "user-123"


def test_session_checkpoint_store_never_writes_without_session_id():
	repository=_UpsertRepository()
	store=SessionCheckpointStore(repository=repository, collection_name="session_memory_checkpoints")

	written=store.upsert_checkpoint(_CheckpointContext(session_id=None))

	assert written is False
	assert repository.calls == []


def test_session_checkpoint_store_writes_session_scoped_document():
	repository=_UpsertRepository()
	store=SessionCheckpointStore(repository=repository, collection_name="session_memory_checkpoints")

	written=store.upsert_checkpoint(_CheckpointContext(session_id="session-123"))

	assert written is True
	assert repository.calls == [
		(
			"session_memory_checkpoints",
			"biz-123",
			"general",
			{
				"business_id": "biz-123",
				"data_type": "general",
				"user_id": "user-123",
				"session_id": "session-123",
				"session_summary": "Summary",
				"turn_count": 3,
			},
		)
	]
