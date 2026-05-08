# Contributing to om-insights-context-engine

The Context Engine is the AI orchestration service. It owns prompt assembly, memory, KB application, model routing, cache behavior, grounding metadata, and HTTP/SSE calls to MCP for tool execution.

## Prerequisites

Baseline OmInsights tools: Python 3.11, Node.js 20+ for current UI/CDK tooling, AWS CLI, and Docker. Install only the tools needed by this repo.

- Python 3.11
- AWS CLI authenticated to account `119623945317`
- Docker, for deployment image checks only
- MongoDB and Redis/Valkey access for local integration work

## Configure Pip

```bash
make setup-codeartifact
```

Equivalent raw command:

```bash
aws codeartifact login --tool pip --domain ominsights --domain-owner 119623945317 --repository ominsights-python --region ap-south-1
```

## Install

```bash
make install
```

## Configure Environment

```bash
cp .env.example .env
```

Fill local values only. Never commit real secrets.

## Run Locally

```bash
make run
```

Runs FastAPI at `http://localhost:8000`.

## Test

```bash
make test
```

## Verify

```bash
make verify
```

## Shared Layer

Normal installs use `ominsights-shared==0.6.2` from CodeArtifact. Do not clone another service repo to run CE.

When editing shared locally:

```bash
make install-local-shared
```

Shared repo: https://github.com/ominsights/ominsights-shared

Platform onboarding: https://github.com/ominsights/ominsights-docs/blob/main/ONBOARDING.md
