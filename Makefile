.DEFAULT_GOAL := help

SERVICE_NAME := context-engine
PORT ?= 8000
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
PIP ?= $(PYTHON) -m pip
PYTEST ?= $(PYTHON) -m pytest
UVICORN ?= $(if $(wildcard .venv/bin/uvicorn),.venv/bin/uvicorn,$(PYTHON) -m uvicorn)
AWS_REGION ?= ap-south-1
CODEARTIFACT_DOMAIN ?= ominsights
CODEARTIFACT_REPOSITORY ?= ominsights-python
CODEARTIFACT_DOMAIN_OWNER ?= 119623945317
LOAD_ENV := if [ -f ../.env.local ]; then set -a; source ../.env.local; set +a; elif [ -f .env ]; then set -a; source .env; set +a; fi

BLUE := \033[96m
GREEN := \033[92m
RESET := \033[0m

help: ## Show available commands
	@printf '$(GREEN)$(SERVICE_NAME) available commands:$(RESET)\n'
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  $(BLUE)%-22s$(RESET) %s\n", $$1, $$2}'

setup-codeartifact: ## Configure pip to install private packages from CodeArtifact
	@aws codeartifact login --tool pip --domain $(CODEARTIFACT_DOMAIN) --domain-owner $(CODEARTIFACT_DOMAIN_OWNER) --repository $(CODEARTIFACT_REPOSITORY) --region $(AWS_REGION)

install: ## Install dependencies from pinned requirements
	@$(PIP) install -r requirements.txt

install-local-shared: ## Override packaged shared layer with sibling editable checkout
	@$(PIP) install -e ../ominsights-shared

run: ## Run FastAPI locally on port $(PORT)
	@bash -lc '$(LOAD_ENV); $(UVICORN) context_engine.app:app --host 0.0.0.0 --port $(PORT) --reload'

test: ## Run the Context Engine test suite
	@$(PYTEST) -q

verify: ## Verify the FastAPI app imports without starting the server
	@bash -lc '$(LOAD_ENV); $(PYTHON) -c "from context_engine.app import app; print('\''context-engine app loaded with %s routes'\'' % len(app.routes))"'

clean: ## Remove local caches and build artifacts
	@rm -rf build dist .pytest_cache .ruff_cache .hypothesis
	@find . -type d -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete 2>/dev/null || true

.PHONY: help setup-codeartifact install install-local-shared run test verify clean
