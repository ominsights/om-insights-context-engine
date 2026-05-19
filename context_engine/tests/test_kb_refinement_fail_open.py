"""Fail-open regression coverage for KB refinement pass 2."""

import time
from types import SimpleNamespace

import pytest

from context_engine.pipeline.executors.kb_refinement.default_kb_refinement_executor import (
    DefaultKBRefinementExecutor,
)
from shared_layer.model.kb_contracts import ResolvedKBContext


class _RecordingTracker:
    def __init__(self):
        self._stages = []
        self.warnings = []

    def start_stage(self, name):
        self._stages.append({"name": name, "metadata": {}})

    def end_stage(self, name, metadata=None):
        self._stages.append({"name": name, "metadata": metadata or {}})

    def add_warning(self, code, message, stage, severity="warning"):
        self.warnings.append(
            {"code": code, "message": message, "stage": stage, "severity": severity}
        )


class _StaticLLM:
    def __init__(self, content):
        self.content = content

    def invoke(self, _messages):
        return SimpleNamespace(
            content=self.content,
            usage_metadata={"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
        )


class _SlowLLM:
    def invoke(self, _messages):
        time.sleep(0.1)
        return SimpleNamespace(content='{"refined_text":"too late"}')


def _kb_context():
    return ResolvedKBContext(
        templates=[
            {
                "title": "Brief Template",
                "content": "Use headings: Facts, Analysis, Next Steps.",
            }
        ]
    )


@pytest.mark.asyncio
async def test_kb_refinement_invalid_json_fails_open_to_pass1():
    phase = DefaultKBRefinementExecutor(
        llm_model=_StaticLLM("not json"), timeout_seconds=1
    )
    tracker = _RecordingTracker()
    original = "Pass 1 answer with supported facts. " * 20

    result = await phase.execute(
        original_response=original,
        kb_context=_kb_context(),
        tracker=tracker,
        prior_token_usage={"input": 3, "output": 4, "total": 7},
    )

    assert result.response_text == original
    assert result.token_usage == {"input": 14, "output": 11, "total": 25}
    assert [warning["code"] for warning in tracker.warnings] == [
        "KB_REFINEMENT_PARSE_FAILED"
    ]
    assert tracker._stages[-1]["metadata"]["error"] == "parse_failed"


@pytest.mark.asyncio
async def test_kb_refinement_validation_failure_fails_open_to_pass1():
    phase = DefaultKBRefinementExecutor(
        llm_model=_StaticLLM(
            '{"refined_text":"Acme Corporation must respond under Clause 4.2.","missing_template_fields":[],"used_sources":["draft"]}'
        ),
        timeout_seconds=1,
    )
    tracker = _RecordingTracker()
    original = (
        "Acme Corporation owes INR 250,000 by 2026-06-15 under Clause 4.2. "
        "The amount and deadline are material to the answer. "
    ) * 4

    result = await phase.execute(
        original_response=original,
        kb_context=_kb_context(),
        tracker=tracker,
        prior_token_usage={"input": 10, "output": 20, "total": 30},
    )

    assert result.response_text == original
    assert result.token_usage == {"input": 21, "output": 27, "total": 48}
    assert [warning["code"] for warning in tracker.warnings] == [
        "KB_REFINEMENT_VALIDATION_FAILED"
    ]
    metadata = tracker._stages[-1]["metadata"]
    assert metadata["error"] == "validation_failed"
    assert metadata["validation"]["has_critical_missing"] is True


@pytest.mark.asyncio
async def test_kb_refinement_timeout_fails_open_without_pass2_usage():
    phase = DefaultKBRefinementExecutor(llm_model=_SlowLLM(), timeout_seconds=0.01)
    tracker = _RecordingTracker()
    original = "Pass 1 answer with supported facts. " * 20

    result = await phase.execute(
        original_response=original,
        kb_context=_kb_context(),
        tracker=tracker,
        prior_token_usage={"input": 5, "output": 6, "total": 11},
    )

    assert result.response_text == original
    assert result.token_usage == {"input": 5, "output": 6, "total": 11}
    assert [warning["code"] for warning in tracker.warnings] == [
        "KB_REFINEMENT_TIMEOUT"
    ]
    assert tracker._stages[-1]["metadata"]["error"] == "timeout"
