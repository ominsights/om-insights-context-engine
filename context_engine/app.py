"""FastAPI application entrypoint for Context Engine."""

from context_engine.bootstrap.app_factory import create_app

app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("context_engine.app:app", host="0.0.0.0", port=8000, reload=True)
