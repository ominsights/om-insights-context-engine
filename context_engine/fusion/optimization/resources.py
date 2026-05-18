"""Resource ranking helpers for context optimization."""

from typing import Any, Dict, List, Tuple

from shared_layer.logging import StructuredLogger

logger = StructuredLogger.get_logger("context-manager")


def rank_resources(query: str, resources: List[Dict[str, Any]], reranker: Any = None) -> List[Tuple[Dict[str, Any], float]]:
	"""Rank resources by relevance to the current query."""
	if not resources:
		return []

	if reranker:
		try:
			resource_texts = []
			for resource in resources:
				name = resource.get("name", "")
				content = str(resource.get("content", ""))
				resource_texts.append(f"{name}: {content[:200]}")
			scores = reranker.rerank(query, resource_texts)
			ranked = list(zip(resources, scores))
			ranked.sort(key=lambda x: x[1], reverse=True)
			return ranked
		except Exception as e:
			logger.warning(f"Resource reranker failed, using original order: {e}")

	ranked = []
	for index, resource in enumerate(resources):
		score = 0.5 - (0.2 * (index / max(len(resources), 1)))
		ranked.append((resource, score))
	return ranked
