from types import SimpleNamespace

import pytest

from context_engine.cache.request_enrichment import inject_recent_messages
from context_engine.models.request import Request
from context_engine.models.session import ChatMessage, SessionContext


class _SessionStore:
	def __init__(self, context):
		self.context = context
		self.calls = []

	def load_context(self, *, business_id, session_id, user_id):
		self.calls.append((business_id, session_id, user_id))
		return self.context


@pytest.mark.asyncio
async def test_inject_recent_messages_accepts_human_role_from_redis_history():
	context = SessionContext(
		business_id="biz-123",
		user_id="user-123",
		session_id="sess-123",
		history=[
			ChatMessage(role="human", content="What is the termination notice period?"),
			ChatMessage(role="ai", content="It is 90 days."),
			ChatMessage(role="human", content="Which lease was that?"),
		],
	)
	request = Request(
		request_id="req-cache-1",
		business_id="biz-123",
		user_id="user-123",
		session_id="sess-123",
		query="For that lease, how much notice is needed?",
	)

	await inject_recent_messages(request=request, session_store=_SessionStore(context))

	assert request.metadata["recent_user_messages"] == [
		"What is the termination notice period?",
		"Which lease was that?",
	]


@pytest.mark.asyncio
async def test_inject_recent_messages_accepts_user_role_from_ce_history():
	context = SimpleNamespace(
		history=[
			SimpleNamespace(role="assistant", content="Prior answer"),
			SimpleNamespace(role="user", content="Who is authorized in this resolution?"),
		]
	)
	request = Request(
		request_id="req-cache-2",
		business_id="biz-123",
		user_id="user-123",
		session_id="sess-123",
		query="Who can operate that account?",
	)

	await inject_recent_messages(request=request, session_store=_SessionStore(context))

	assert request.metadata["recent_user_messages"] == ["Who is authorized in this resolution?"]
