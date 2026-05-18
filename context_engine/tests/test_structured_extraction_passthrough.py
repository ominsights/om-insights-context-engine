"""Structured extraction passthrough tests."""

# Keep importorskip before LangChain imports so optional deps skip cleanly.
# ruff: noqa: E402

import json

import pytest

pytest.importorskip("langchain_classic")

from langchain_core.messages import ToolMessage

from context_engine.pipeline.recipes.structured_extraction.result_extractor import StructuredToolResultExtractor


def test_structured_passthrough_uses_tool_structured_data_without_rewrite():
	payload = {
		"success": True,
		"data": {
			"structured_data": {
				"status": "completed",
				"degradation_level": "none",
				"candidates": [{"description": "File reply", "source_document_ids": ["doc-1"]}],
			},
			"model": "test-model",
			"tokens_used": 123,
		},
		"tokens_used": 123,
	}
	message = ToolMessage(
		content=json.dumps(payload),
		tool_call_id="call-1",
		name="legal_order_obligation_extraction",
	)

	structured, model_name, tokens = StructuredToolResultExtractor.from_tool_message(message)

	assert structured["candidates"][0]["description"] == "File reply"
	assert model_name == "test-model"
	assert tokens == 123


def test_structured_passthrough_fails_closed_on_invalid_tool_json():
	message = ToolMessage(
		content="Here is the JSON: {\"candidates\": []}",
		tool_call_id="call-1",
		name="legal_order_obligation_extraction",
	)

	structured, _model_name, _tokens = StructuredToolResultExtractor.from_tool_message(message)

	assert structured["status"] == "failed"
	assert structured["degradation_level"] == "full"
	assert structured["candidates"] == []


def test_structured_passthrough_unwraps_tool_result_envelope():
	payload = {
		"tool_name": "legal_order_obligation_extraction",
		"status": "success",
		"summary": "Extracted candidates",
		"data": {
			"success": True,
			"data": {
				"structured_data": {
					"status": "completed",
					"degradation_level": "none",
					"candidates": [{"description": "Pay costs", "source_document_ids": ["doc-1"]}],
				},
				"model": "gpt-4.1",
				"tokens_used": 321,
			},
			"tokens_used": 321,
		},
	}
	message = ToolMessage(
		content=json.dumps(payload),
		tool_call_id="call-1",
		name="legal_order_obligation_extraction",
	)

	structured, model_name, tokens = StructuredToolResultExtractor.from_tool_message(message)

	assert structured["status"] == "completed"
	assert structured["candidates"][0]["description"] == "Pay costs"
	assert model_name == "gpt-4.1"
	assert tokens == 321
