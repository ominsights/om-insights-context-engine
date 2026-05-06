import pytest
from pydantic import ValidationError

from context_engine.models.request import Request


def _request_payload(**overrides):
	payload = {
		"request_id": "req_123",
		"business_id": "biz_123",
		"query": "hello",
	}
	payload.update(overrides)
	return payload


def test_request_accepts_short_conversational_query():
	request = Request(**_request_payload(query="yo"))

	assert request.query == "yo"


def test_request_rejects_blank_query():
	with pytest.raises(ValidationError):
		Request(**_request_payload(query="  "))
