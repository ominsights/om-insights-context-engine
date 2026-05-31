import pytest

from context_engine.bootstrap import runtime_warmup


class _Callable:
    def __init__(self, value=None, *, error=None):
        self.value = value
        self.error = error
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.error:
            raise self.error
        return self.value


class _CachingConfig:
    def __init__(self, *, semantic=False, session=False, tool=False):
        self.semantic_cache = type("Semantic", (), {"enabled": _Callable(semantic)})()
        self.session_cache = type(
            "Session",
            (),
            {
                "enabled": _Callable(session),
                "require_policy_opt_in": _Callable(True),
            },
        )()
        self.tool_cache = type("Tool", (), {"semantic_enabled": _Callable(tool)})()


class _Config:
    def __init__(self, *, caching=None, admission=None):
        self.caching = caching or _CachingConfig()
        self._admission = admission or {
            "enabled": True,
            "max_concurrent_requests": "7",
            "retry_after_seconds": "3",
            "protected_path_prefixes": ["/v1/context-engine"],
        }

    def admission_control(self):
        if isinstance(self._admission, Exception):
            raise self._admission
        return self._admission


class _Container:
    def __init__(self):
        self.calls = []
        self.config = _Config()

    def mongo_adapter(self):
        self.calls.append("mongo_adapter")

    def session_memory_store(self):
        self.calls.append("session_memory_store")

    def session_checkpoint_store(self):
        self.calls.append("session_checkpoint_store")

    def async_redis_client(self):
        self.calls.append("async_redis_client")

    def llm(self):
        self.calls.append("llm")


def test_configure_admission_control_applies_config(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        runtime_warmup.admission_controller,
        "configure",
        lambda **kwargs: captured.update(kwargs),
    )

    runtime_warmup._configure_admission_control(_Container())

    assert captured == {
        "enabled": True,
        "max_concurrent_requests": 7,
        "retry_after_seconds": 3,
        "protected_path_prefixes": ["/v1/context-engine"],
    }


def test_configure_admission_control_fails_closed_on_bad_config():
    container = _Container()
    container.config = _Config(admission=ValueError("bad admission config"))

    with pytest.raises(ValueError, match="bad admission config"):
        runtime_warmup._configure_admission_control(container)


def test_enforce_security_guards_preserves_startup_security_failure(monkeypatch):
    def _fail_security_guard(*, environment, ce_api_key):
        assert environment == "production"
        assert ce_api_key == ""
        raise RuntimeError("missing CE_API_KEY")

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("CE_API_KEY", "")
    monkeypatch.setattr(runtime_warmup, "enforce_startup_security", _fail_security_guard)

    with pytest.raises(RuntimeError, match="missing CE_API_KEY"):
        runtime_warmup._enforce_security_guards()


def test_warm_infrastructure_connections_is_non_fatal_after_dependency_failure():
    container = _Container()
    container.mongo_adapter = _Callable(error=RuntimeError("mongo cold"))

    runtime_warmup._warm_infrastructure_connections(container)

    assert container.mongo_adapter.calls == 1


def test_warm_cache_components_skips_all_cache_setup_when_disabled():
    container = _Container()
    container.config = _Config(caching=_CachingConfig(semantic=False, session=False, tool=False))
    container.session_semantic_cache = _Callable()
    container.similarity_evaluator = _Callable(value=True)
    container.embedding_service = _Callable()

    runtime_warmup._warm_cache_components(container)

    assert container.session_semantic_cache.calls == 0
    assert container.embedding_service.calls == 0


def test_warm_cache_components_preloads_embeddings_when_semantic_cache_is_enabled():
    class _EmbeddingService:
        def __init__(self):
            self.preload_calls = 0

        def preload(self):
            self.preload_calls += 1

    embedding_service = _EmbeddingService()
    container = _Container()
    container.config = _Config(caching=_CachingConfig(semantic=True, session=True, tool=True))
    container.session_semantic_cache = _Callable()
    container.similarity_evaluator = _Callable(value=True)
    container.embedding_service = _Callable(value=embedding_service)

    runtime_warmup._warm_cache_components(container)

    assert container.session_semantic_cache.calls == 1
    assert container.embedding_service.calls == 1
    assert embedding_service.preload_calls == 1


@pytest.mark.asyncio
async def test_connect_mcp_transport_failure_is_non_fatal():
    class _Transport:
        async def connect(self):
            raise RuntimeError("mcp down")

    container = type(
        "Container",
        (),
        {"mcp": type("MCP", (), {"transport": _Callable(value=_Transport())})()},
    )()

    await runtime_warmup._connect_mcp_transport(container)
