"""Models for context-window optimization."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from langchain_core.messages import BaseMessage


@dataclass
class OptimizedContext:
	"""Result of context optimization containing selected elements within token budget."""

	selected_messages: List[BaseMessage]
	selected_summaries: Optional[str]
	selected_tool_results: List[BaseMessage]
	selected_resources: List[Dict[str, Any]]
	total_tokens: int
	ranking_scores: Dict[str, float]
	budget_utilization: float = 0.0
	dropped_elements: Dict[str, int] = None
	optimization_warnings: List[Dict[str, str]] = None
	token_breakdown: Dict[str, int] = None

	def __post_init__(self):
		if self.dropped_elements is None:
			self.dropped_elements = {}
		if self.optimization_warnings is None:
			self.optimization_warnings = []
		if self.token_breakdown is None:
			self.token_breakdown = {}

	def get_metrics(self) -> Dict[str, Any]:
		"""Get optimization metrics for monitoring and debugging."""
		return {
			"total_tokens": self.total_tokens,
			"budget_utilization": self.budget_utilization,
			"budget_utilization_pct": f"{self.budget_utilization * 100:.1f}%",
			"dropped_messages": self.dropped_elements.get("messages", 0),
			"dropped_tool_results": self.dropped_elements.get("tool_results", 0),
			"dropped_resources": self.dropped_elements.get("resources", 0),
			"summary_truncated": self.dropped_elements.get("summary_truncated", False),
			"selected_message_count": len(self.selected_messages),
			"selected_tool_result_count": len(self.selected_tool_results),
			"selected_resource_count": len(self.selected_resources),
			"token_breakdown": self.token_breakdown,
		}
