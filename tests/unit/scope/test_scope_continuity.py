import asyncio
from types import SimpleNamespace

from langchain_core.messages import AIMessage

from context_engine.memory.persistence.session_checkpoint_writer import SessionCheckpointWriter
from context_engine.memory.persistence.turn_metadata import extract_turn_metadata
from context_engine.models.execution_warning import WARN_SCOPE_CONTINUITY_FAILED
from context_engine.models.request import Request
from context_engine.pipeline.context import PipelineContext
from context_engine.pipeline.steps.pre_llm.scope_continuity import ScopeContinuityStep
from context_engine.scope import ScopeContinuityResolver, ScopeFrame, ScopeLedger


def _request(query: str, *, filters=None, document_filenames=None) -> Request:
	return Request(
		request_id="req-scope",
		business_id="biz-123",
		user_id="user-123",
		session_id="sess-123",
		query=query,
		filters=filters or {},
		document_filenames=document_filenames or [],
	)


def _ledger_meta(*frames: ScopeFrame, total_turns: int = 3) -> dict:
	return {
		"total_turns": str(total_turns),
		"scope_ledger": ScopeLedger(frames=list(frames)).to_meta(),
	}


def test_explicit_document_scope_wins_and_updates_ledger():
	resolver = ScopeContinuityResolver()

	decision = resolver.resolve(
		request=_request(
			"Analyze this agreement",
			filters={"document_id": "doc-a"},
			document_filenames=["Rental Agreement.pdf"],
		),
		session_meta={"total_turns": "0"},
	)

	assert decision.decision == "explicit"
	assert decision.active_focus.document_id == "doc-a"
	assert decision.active_focus.document_filename == "Rental Agreement.pdf"
	assert decision.ledger.frames[0].canonical_key == "document:doc-a"


def test_recent_referential_follow_up_continues_document_scope():
	resolver = ScopeContinuityResolver()
	frame = ScopeFrame(
		scope_type="document",
		document_id="doc-a",
		document_filename="Rental Agreement.pdf",
		document_filenames=["Rental Agreement.pdf"],
		last_used_turn=2,
	)

	decision = resolver.resolve(
		request=_request("What about the notice period?"),
		session_meta=_ledger_meta(frame, total_turns=2),
	)

	assert decision.decision == "continued"
	assert decision.active_focus.document_id == "doc-a"
	assert decision.scope_age_turns == 1


def test_recent_referential_follow_up_continues_project_scope():
	resolver = ScopeContinuityResolver()
	frame = ScopeFrame(
		scope_type="project",
		project_id="proj-a",
		labels=["Matter Alpha"],
		last_used_turn=4,
	)

	decision = resolver.resolve(
		request=_request("What about the deadlines?"),
		session_meta=_ledger_meta(frame, total_turns=4),
	)

	assert decision.decision == "continued"
	assert decision.active_focus.focus_type == "project"
	assert decision.active_focus.project_id == "proj-a"


def test_last_date_query_does_not_continue_prior_document_scope():
	resolver = ScopeContinuityResolver()
	frame = ScopeFrame(
		scope_type="document",
		document_id="doc-a",
		document_filename="Promissory Note.pdf",
		last_used_turn=4,
	)

	decision = resolver.resolve(
		request=_request("What is the last date to file written statement?"),
		session_meta=_ledger_meta(frame, total_turns=4),
	)

	assert decision.decision == "none"
	assert decision.active_focus is None
	assert decision.reason == "fresh_unscoped_query"


def test_last_document_reference_can_continue_prior_document_scope():
	resolver = ScopeContinuityResolver()
	frame = ScopeFrame(
		scope_type="document",
		document_id="doc-a",
		document_filename="Promissory Note.pdf",
		last_used_turn=4,
	)

	decision = resolver.resolve(
		request=_request("What about the last document?"),
		session_meta=_ledger_meta(frame, total_turns=4),
	)

	assert decision.decision == "continued"
	assert decision.active_focus.document_id == "doc-a"


def test_latest_document_reference_can_continue_prior_document_scope():
	resolver = ScopeContinuityResolver()
	frame = ScopeFrame(
		scope_type="document",
		document_id="doc-a",
		document_filename="Promissory Note.pdf",
		last_used_turn=4,
	)

	decision = resolver.resolve(
		request=_request("Can you review the latest document again?"),
		session_meta=_ledger_meta(frame, total_turns=4),
	)

	assert decision.decision == "continued"
	assert decision.active_focus.document_id == "doc-a"


def test_latest_general_legal_query_does_not_continue_prior_document_scope():
	resolver = ScopeContinuityResolver()
	frame = ScopeFrame(
		scope_type="document",
		document_id="doc-a",
		document_filename="Promissory Note.pdf",
		last_used_turn=4,
	)

	decision = resolver.resolve(
		request=_request("What is the latest position on written statement timelines?"),
		session_meta=_ledger_meta(frame, total_turns=4),
	)

	assert decision.decision == "none"
	assert decision.active_focus is None


def test_switch_back_to_first_scope_selects_oldest_retrievable_frame():
	resolver = ScopeContinuityResolver()
	first = ScopeFrame(scope_type="document", document_id="doc-a", labels=["First Agreement"], last_used_turn=1)
	second = ScopeFrame(scope_type="document", document_id="doc-b", labels=["Second Agreement"], last_used_turn=3)

	decision = resolver.resolve(
		request=_request("Go back to the first agreement"),
		session_meta=_ledger_meta(second, first, total_turns=5),
	)

	assert decision.decision == "switch_back"
	assert decision.active_focus.document_id == "doc-a"
	assert decision.reason == "ordinal_first_scope"


def test_first_as_sequence_word_does_not_select_old_scope():
	resolver = ScopeContinuityResolver()
	first = ScopeFrame(scope_type="document", document_id="doc-a", labels=["Rental Agreement"], last_used_turn=1)
	second = ScopeFrame(scope_type="document", document_id="doc-b", labels=["Vendor Agreement"], last_used_turn=5)

	decision = resolver.resolve(
		request=_request("First, what about the notice period?"),
		session_meta=_ledger_meta(second, first, total_turns=5),
	)

	assert decision.decision == "continued"
	assert decision.active_focus.document_id == "doc-b"


def test_first_as_plain_sequence_word_does_not_continue_scope():
	resolver = ScopeContinuityResolver()
	frame = ScopeFrame(scope_type="document", document_id="doc-a", labels=["Rental Agreement"], last_used_turn=5)

	decision = resolver.resolve(
		request=_request("First list the main obligations."),
		session_meta=_ledger_meta(frame, total_turns=5),
	)

	assert decision.decision == "none"
	assert decision.active_focus is None


def test_go_back_to_first_one_selects_oldest_retrievable_frame():
	resolver = ScopeContinuityResolver()
	first = ScopeFrame(scope_type="document", document_id="doc-a", labels=["Rental Agreement"], last_used_turn=1)
	second = ScopeFrame(scope_type="document", document_id="doc-b", labels=["Vendor Agreement"], last_used_turn=3)

	decision = resolver.resolve(
		request=_request("Go back to the first one"),
		session_meta=_ledger_meta(second, first, total_turns=5),
	)

	assert decision.decision == "switch_back"
	assert decision.active_focus.document_id == "doc-a"


def test_ambiguous_switch_back_does_not_choose_a_scope():
	resolver = ScopeContinuityResolver()
	first = ScopeFrame(scope_type="document", document_id="doc-a", labels=["Rental Agreement"], last_used_turn=1)
	second = ScopeFrame(scope_type="document", document_id="doc-b", labels=["Vendor Agreement"], last_used_turn=3)

	decision = resolver.resolve(
		request=_request("Go back to the agreement"),
		session_meta=_ledger_meta(second, first, total_turns=5),
	)

	assert decision.decision == "ambiguous"
	assert decision.active_focus is None
	assert len(decision.candidates) == 2


def test_generic_query_marker_does_not_trigger_old_scope_switchback():
	resolver = ScopeContinuityResolver()
	old = ScopeFrame(scope_type="document", document_id="doc-a", entity_markers=["What"], last_used_turn=1)
	latest = ScopeFrame(scope_type="document", document_id="doc-b", labels=["Vendor Agreement"], last_used_turn=5)

	decision = resolver.resolve(
		request=_request("What about the notice period?"),
		session_meta=_ledger_meta(latest, old, total_turns=5),
	)

	assert decision.decision == "continued"
	assert decision.active_focus.document_id == "doc-b"


def test_filename_only_history_label_is_not_executable_scope():
	resolver = ScopeContinuityResolver()

	decision = resolver.resolve(
		request=_request("What about the notice period?"),
		recent_messages=[
			AIMessage(
				content="I reviewed Label Only.pdf.",
				additional_kwargs={"ce_meta": {"documents_referenced": ["Label Only.pdf"]}},
			)
		],
		session_meta={"total_turns": "1"},
	)

	assert decision.active_focus is None
	assert decision.ledger.frames == []


def test_turn_metadata_persists_active_project_scope():
	request = _request("What about deadlines?")
	active_focus = {
		"focus_type": "project",
		"project_id": "proj-a",
		"source": "scope_ledger",
		"confidence": 0.87,
	}
	mcp_context = SimpleNamespace(
		request=request,
		memory={"active_focus": active_focus},
		kb_context=None,
	)

	meta = extract_turn_metadata(mcp_context)

	assert meta["project_id"] == "proj-a"
	assert meta["scope"]["scope_type"] == "project"
	assert meta["scope"]["project_id"] == "proj-a"


def test_session_checkpoint_preserves_message_meta_and_scope_ledger():
	class _Store:
		def __init__(self):
			self.payload = None

		def upsert_checkpoint(self, context):
			self.payload = context.response
			return True

	store = _Store()
	writer = SessionCheckpointWriter(
		store,
		mongo_persist_every_n_turns=1,
		mongo_keep_messages=2,
		mongo_retry_attempts=1,
		mongo_retry_backoff_seconds=0,
	)
	scope = {
		"scope_type": "document",
		"document_id": "doc-a",
		"canonical_key": "document:doc-a",
	}
	mcp_context = SimpleNamespace(request=_request("hello"), session_id="sess-123")

	writer.persist(
		mcp_context,
		total_turns=1,
		conversation_history=[
			AIMessage(content="I reviewed it.", additional_kwargs={"ce_meta": {"scope": scope}})
		],
		rolling_summary="summary",
		scope_ledger=[scope],
	)

	assert store.payload["scope_ledger"] == [scope]
	assert store.payload["recent_messages"][0]["meta"]["scope"] == scope


def test_scope_continuity_step_surfaces_warning_when_resolver_fails():
	class _FailingResolver:
		def resolve(self, **kwargs):
			raise RuntimeError("boom")

	class _Tracker:
		def __init__(self):
			self.warnings = []
			self.ended = []

		def start_stage(self, name):
			pass

		def end_stage(self, name, metadata=None):
			self.ended.append((name, metadata or {}))

		def add_warning(self, code, message, stage, severity="warning"):
			self.warnings.append((code, message, stage, severity))

	tracker = _Tracker()
	context = PipelineContext(
		request=_request("What about the notice period?"),
		tracker=tracker,
		langchain_memory=SimpleNamespace(chat_memory=SimpleNamespace(messages=[])),
		session_context=SimpleNamespace(meta={}),
	)

	asyncio.run(ScopeContinuityStep(_FailingResolver()).execute(context))

	assert context.active_focus is None
	assert tracker.ended[-1][0] == "scope_continuity"
	assert tracker.warnings[0][0] == WARN_SCOPE_CONTINUITY_FAILED
