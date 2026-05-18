"""Context Engine configuration assets.

Runtime configuration is YAML-backed through ``context_engine_config.yaml`` and
validated by ``ConfigValidator`` before traffic. Environment overlays belong in
``context_engine.di.infra.config_overlay``; do not add parallel Python config
models here unless they are wired through the DI/config validation path.
"""

__all__: list[str] = []
