"""Context Engine configuration assets.

Runtime configuration is YAML-backed through ``context_engine_config.yaml`` and
validated by ``ConfigValidator`` before traffic. Environment overlays belong in
``context_engine.di.infra.config_overrides``. Typed settings under
``context_engine.config.settings`` are validated views over YAML, not a second
source of truth.
"""

__all__: list[str] = []
