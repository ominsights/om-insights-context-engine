from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from context_engine.api.routers import query


class _SessionCheckpointStore:
	def __init__(self):
		self.calls=[]

	def get_checkpoint(self, business_id, data_type, session_id=None, user_id=None):
		self.calls.append((business_id, data_type, session_id, user_id))
		if data_type is None:
			return {
				"session_id": session_id,
				"session_summary": "legacy summary",
				"turn_count": 4,
				"last_updated": "2026-05-01T00:00:00Z",
			}
		return None


@pytest.mark.asyncio
async def test_session_summary_endpoint_reads_legacy_null_data_type(monkeypatch):
	store=_SessionCheckpointStore()
	container=SimpleNamespace(session_checkpoint_store=lambda: store)
	monkeypatch.setattr(query.ContainerManager, "get_container", lambda: container)

	response=await query.get_session_summary(
		"session-1",
		business_id="business-1",
		user_id="user-1",
	)

	assert response.success is True
	assert response.data["has_summary"] is True
	assert response.data["summary"] == "legacy summary"
	assert response.data["turn_count"] == 4
	assert store.calls == [("business-1", None, "session-1", "user-1")]


@pytest.mark.asyncio
async def test_session_summary_endpoint_falls_back_to_general_data_type(monkeypatch):
	class GeneralSessionCheckpointStore(_SessionCheckpointStore):
		def get_checkpoint(self, business_id, data_type, session_id=None, user_id=None):
			self.calls.append((business_id, data_type, session_id, user_id))
			if data_type == "general":
				return {
					"session_id": session_id,
					"session_summary": "general summary",
					"turn_count": 5,
				}
			return None

	store=GeneralSessionCheckpointStore()
	container=SimpleNamespace(session_checkpoint_store=lambda: store)
	monkeypatch.setattr(query.ContainerManager, "get_container", lambda: container)

	response=await query.get_session_summary(
		"session-2",
		business_id="business-1",
		user_id="user-1",
	)

	assert response.success is True
	assert response.data["summary"] == "general summary"
	assert store.calls == [
		("business-1", None, "session-2", "user-1"),
		("business-1", "general", "session-2", "user-1"),
	]


@pytest.mark.asyncio
async def test_session_summary_endpoint_rejects_missing_user_identity(monkeypatch):
	store=_SessionCheckpointStore()
	container=SimpleNamespace(session_checkpoint_store=lambda: store)
	monkeypatch.setattr(query.ContainerManager, "get_container", lambda: container)

	with pytest.raises(HTTPException) as exc_info:
		await query.get_session_summary("session-3", business_id="business-1")

	assert exc_info.value.status_code == 400
	assert exc_info.value.detail["code"] == "CE_IDENTITY_REQUIRED"
	assert store.calls == []
