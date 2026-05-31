import json

from langchain_core.messages import ToolMessage

from context_engine.adapters.mcp_server.postprocessing.envelope_normalizer import (
    EnvelopeNormalizer,
)
from context_engine.adapters.mcp_server.postprocessing.result_processor import (
    ToolResultProcessor,
)


def _tool_message(content, *, name="document_search"):
    return ToolMessage(name=name, tool_call_id="call-1", content=content)


def _json_content(message):
    return json.loads(message.content)


def test_tool_result_processor_filters_chunks_and_keeps_sources_aligned():
    message = _tool_message(
        json.dumps(
            {
                "raw_chunks": [
                    {"content": "Weak match", "score": 12},
                    {"content": "Strong match", "score": 91},
                    {"content": "Malformed chunks should not crash"},
                ],
                "sources": ["weak.pdf", "strong.pdf", "malformed.pdf"],
                "calculation": {"total": 100},
            }
        )
    )

    [processed] = ToolResultProcessor(min_relevance_score=80).process_tool_messages(
        [message]
    )

    payload = _json_content(processed)
    assert payload["raw_chunks"] == [{"content": "Strong match", "score": 91}]
    assert payload["sources"] == ["strong.pdf"]
    assert payload["calculation"] == {"total": 100}


def test_tool_result_processor_passes_non_search_and_plain_text_results_through():
    structured = _tool_message(
        json.dumps({"answer": "structured result", "confidence": 0.91}),
        name="structured_tool",
    )
    plain = _tool_message("plain text result", name="plain_tool")

    processed = ToolResultProcessor().process_tool_messages([structured, plain])

    assert _json_content(processed[0]) == {
        "answer": "structured result",
        "confidence": 0.91,
    }
    assert processed[1].content == "plain text result"


def test_envelope_normalizer_preserves_existing_envelope_json():
    existing = {
        "tool_name": "document_search",
        "status": "success",
        "summary": "Already normalized",
    }
    message = _tool_message(json.dumps(existing))

    [normalized] = EnvelopeNormalizer().process_tool_messages([message])

    assert _json_content(normalized) == existing


def test_envelope_normalizer_wraps_plain_error_timeout_empty_and_text_results():
    messages = [
        _tool_message("Tool 'document_search' failed: provider unavailable"),
        _tool_message("document_search timed out after 30s"),
        _tool_message("   "),
        _tool_message("A short plain answer"),
    ]

    normalized = EnvelopeNormalizer().process_tool_messages(messages)
    payloads = [_json_content(message) for message in normalized]

    assert payloads[0]["status"] == "error"
    assert payloads[1]["status"] == "timeout"
    assert payloads[2]["status"] == "empty"
    assert payloads[2]["summary"] == "No results returned."
    assert payloads[3]["status"] == "success"
    assert payloads[3]["data"] == "A short plain answer"


def test_envelope_normalizer_wraps_structured_payload_with_citations_and_metadata():
    message = _tool_message(
        json.dumps(
            {
                "response": "The selected record requires a compliance affidavit.",
                "sources": ["order.pdf", "affidavit.pdf"],
                "raw_chunks": [
                    {"source": "order.pdf", "score": 0.9},
                    {"filename": "affidavit.pdf", "score": 0.8},
                ],
                "retrieval_mode": "hybrid",
                "confidence": 0.82,
            }
        )
    )

    [normalized] = EnvelopeNormalizer().process_tool_messages([message])

    payload = _json_content(normalized)
    assert payload["tool_name"] == "document_search"
    assert payload["status"] == "success"
    assert payload["summary"] == "The selected record requires a compliance affidavit."
    assert payload["citations"] == ["order.pdf", "affidavit.pdf"]
    assert payload["retrieval_mode"] == "hybrid"
    assert payload["chunk_count"] == 2
    assert payload["confidence"] == 0.82


def test_envelope_normalizer_uses_raw_chunks_when_sources_are_absent():
    message = _tool_message(
        json.dumps(
            {
                "raw_chunks": [
                    {"document_id": "doc-1"},
                    {"filename": "notes.pdf"},
                    {"source": "hearing.pdf"},
                    {"source": "hearing.pdf"},
                    "malformed",
                ]
            }
        )
    )

    [normalized] = EnvelopeNormalizer().process_tool_messages([message])

    payload = _json_content(normalized)
    assert payload["summary"] == "Found 5 relevant document chunks."
    assert payload["citations"] == ["doc-1", "notes.pdf", "hearing.pdf"]


def test_envelope_normalizer_marks_failed_structured_payloads_as_error():
    message = _tool_message(
        json.dumps({"success": False, "error": "scope required"}),
        name="analysis_tool",
    )

    [normalized] = EnvelopeNormalizer().process_tool_messages([message])

    payload = _json_content(normalized)
    assert payload["tool_name"] == "analysis_tool"
    assert payload["status"] == "error"
    assert payload["summary"] == "scope required"


def test_envelope_normalizer_wraps_json_arrays_as_success_data():
    message = _tool_message(json.dumps(["one", "two"]), name="array_tool")

    [normalized] = EnvelopeNormalizer().process_tool_messages([message])

    payload = _json_content(normalized)
    assert payload["tool_name"] == "array_tool"
    assert payload["status"] == "success"
    assert payload["summary"] == "['one', 'two']"
    assert payload["data"] == ["one", "two"]
