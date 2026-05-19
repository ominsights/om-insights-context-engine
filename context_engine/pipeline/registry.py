"""In-process pipeline step registry for future config-driven recipes."""

from collections.abc import Callable

from context_engine.pipeline.protocols import PipelineStepProtocol


class StepRegistry:
    """Resolve stable step names to step factories without module-level state."""

    def __init__(self):
        self._factories: dict[str, Callable[[], PipelineStepProtocol]] = {}

    def register(self, name: str, factory: Callable[[], PipelineStepProtocol]) -> None:
        """Register a step factory under a stable recipe/config name."""
        normalized = self._normalize_name(name)
        if normalized in self._factories:
            raise ValueError(f"Pipeline step already registered: {normalized}")
        self._factories[normalized] = factory

    def resolve(self, name: str) -> PipelineStepProtocol:
        """Create the step registered for `name`."""
        normalized = self._normalize_name(name)
        try:
            factory = self._factories[normalized]
        except KeyError as exc:
            available = ", ".join(self.available()) or "<none>"
            raise KeyError(
                f"Unknown pipeline step: {normalized}. Available steps: {available}"
            ) from exc
        return factory()

    def available(self) -> list[str]:
        """Return registered step names in stable order."""
        return sorted(self._factories)

    @staticmethod
    def _normalize_name(name: str) -> str:
        normalized = str(name or "").strip()
        if not normalized:
            raise ValueError("Pipeline step name is required")
        return normalized
