"""Typed model-selection result for synthesis LLM routing."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelSelectionResult:
	"""Resolved LLM model, tier, timeout, and response-safe label."""

	model: Any
	tier: str
	timeout_seconds: float
	label: str

