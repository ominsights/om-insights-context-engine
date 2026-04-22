# OmInsights Context Engine

Use this file as the repo entrypoint for Claude Code.

## Local Skills

These skills exist on disk and should be used when the task matches.

- `skill-creator`
  - Use when the user wants to create or update a skill that extends the agent with specialized knowledge, workflows, or tool integrations.
  - Path: `/Users/yaswanthmuppala/.codex/skills/.system/skill-creator/SKILL.md`
- `skill-installer`
  - Use when the user wants to list installable skills, install a curated skill, or install a skill from another repo.
  - Path: `/Users/yaswanthmuppala/.codex/skills/.system/skill-installer/SKILL.md`

When using a skill:

- Open the `SKILL.md` first and read only enough to follow the workflow.
- Resolve relative paths from the skill directory first.
- Load only the specific referenced files you need.
- Prefer provided scripts, templates, and assets over rewriting them manually.

## Project Overview

This repository is a FastAPI-based context orchestration service for OmInsights.

- Main app: `context_engine/app.py`
- Query API: `context_engine/api/routers/query.py`
- Core orchestration: `context_engine/service/context_engine_service.py`
- Pipeline phases: `context_engine/phases/`
- MCP client and transport: `context_engine/client/mcp/`
- Memory and caching: `context_engine/memory/`, `context_engine/cache/`
- Runtime config: `context_engine/config/context_engine_config.yaml`

The request flow is:

1. Pre-LLM phase loads context, business resources, and MCP tool results.
2. LLM phase generates the user-facing answer.
3. Post-LLM phase persists history and summaries in the background.

Do not move post-LLM work onto the synchronous response path unless explicitly required.

## Working Conventions

- Prefer `rg` and `rg --files` for search.
- Expect a dirty worktree. Do not revert unrelated user changes.
- Keep edits targeted and consistent with the existing architecture.
- Prefer config-driven changes over hardcoding values in Python.
- Preserve graceful degradation for Redis, MongoDB, MCP, and cache startup failures.

## Local Runbook

Environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
source set_env.sh
```

Run the service:

```bash
uvicorn context_engine.app:app --host 0.0.0.0 --port 8000 --reload
```

Operational assumptions:

- The upstream MCP server is expected at `http://localhost:8001/mcp` over Streamable HTTP.
- The main API endpoint is `POST /v1/context-engine`.
- Cache endpoints live under `/v1/context-engine/cache/...`.

Tests:

```bash
pytest
```

Skip integration-marked tests if needed:

```bash
pytest -m "not integration"
```

## Editing Notes

- Startup opens a persistent MCP transport connection and optionally preloads cache infrastructure.
- The app depends on `shared_layer`, which is not defined in this repository.
- Current config and helper scripts contain local secrets. Do not duplicate them or commit new credentials.
