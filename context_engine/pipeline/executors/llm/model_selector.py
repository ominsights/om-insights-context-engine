"""Default model selector for synthesis LLM tier routing."""

from typing import Any, Dict, Optional

from context_engine.pipeline.executors.llm.protocols import ModelSelectorProtocol
from context_engine.pipeline.executors.llm.models import ModelSelectionResult


class DefaultModelSelector(ModelSelectorProtocol):
    """Selects synthesis model role from ExecutionPolicy.llm_tier."""

    def __init__(
        self,
        *,
        default_model: Any,
        fast_model: Any,
        strong_model: Any,
        default_timeout_seconds: float,
        tier_timeouts: Optional[Dict[str, float]] = None,
        model_labels: Optional[Dict[str, str]] = None,
    ):
        self._models = {
            "fast": fast_model,
            "standard": default_model,
            "strong": strong_model or default_model,
        }
        self._default_timeout = float(default_timeout_seconds or 60)
        self._tier_timeouts = {
            "fast": self._default_timeout,
            "standard": self._default_timeout,
            "strong": self._default_timeout,
            **(tier_timeouts or {}),
        }
        self._labels = {
            "fast": "fast",
            "standard": "standard",
            "strong": "strong",
            **(model_labels or {}),
        }

    def select(self, policy: Optional[Any] = None) -> ModelSelectionResult:
        tier = str(getattr(policy, "llm_tier", None) or "standard").strip().lower()
        if tier not in self._models:
            tier = "standard"
        return ModelSelectionResult(
            model=self._models[tier],
            tier=tier,
            timeout_seconds=float(
                self._tier_timeouts.get(tier, self._default_timeout)
                or self._default_timeout
            ),
            label=str(self._labels.get(tier, tier)),
        )
