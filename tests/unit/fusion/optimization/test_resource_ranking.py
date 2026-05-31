"""Tests for prompt resource ranking behavior."""

from context_engine.fusion.optimization.resources import rank_resources


class RecordingReranker:
    def __init__(self, scores):
        self.scores = scores
        self.calls = []

    def rerank(self, query, resource_texts):
        self.calls.append((query, resource_texts))
        return self.scores


class FailingReranker:
    def rerank(self, query, resource_texts):
        raise RuntimeError("provider unavailable")


def test_empty_resources_skip_reranker():
    reranker = RecordingReranker([0.1])

    assert rank_resources("query", [], reranker) == []
    assert reranker.calls == []


def test_reranker_receives_bounded_resource_text_and_sorts_descending():
    resources = [
        {"name": "low", "content": "x" * 250},
        {"name": "high", "content": "contract summary"},
        {"name": "middle", "content": 12345},
    ]
    reranker = RecordingReranker([0.1, 0.9, 0.5])

    ranked = rank_resources("clause risk", resources, reranker)

    assert [resource["name"] for resource, _score in ranked] == [
        "high",
        "middle",
        "low",
    ]
    assert [score for _resource, score in ranked] == [0.9, 0.5, 0.1]
    assert reranker.calls == [
        (
            "clause risk",
            [
                f"low: {'x' * 200}",
                "high: contract summary",
                "middle: 12345",
            ],
        )
    ]


def test_reranker_failure_falls_back_to_original_order_scores():
    resources = [
        {"name": "first", "content": "one"},
        {"name": "second", "content": "two"},
        {"name": "third", "content": "three"},
    ]

    ranked = rank_resources("query", resources, FailingReranker())

    assert [resource["name"] for resource, _score in ranked] == [
        "first",
        "second",
        "third",
    ]
    assert [score for _resource, score in ranked] == [
        0.5,
        0.43333333333333335,
        0.3666666666666667,
    ]


def test_missing_name_and_content_are_safe_without_reranker():
    resources = [{}, {"content": None}]

    ranked = rank_resources("query", resources)

    assert [resource for resource, _score in ranked] == resources
    assert [score for _resource, score in ranked] == [0.5, 0.4]
