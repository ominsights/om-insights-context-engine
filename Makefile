.DEFAULT_GOAL := help

SERVICE_NAME := context-engine
PORT ?= 8000
UV ?= uv
VENV_DIR ?= .venv
PYTHON ?= $(VENV_DIR)/bin/python
PIP ?= $(PYTHON) -m pip
PYTEST ?= $(PYTHON) -m pytest
UVICORN ?= $(VENV_DIR)/bin/uvicorn
AWS_REGION ?= ap-south-1
# CE unit-only floors. Coverage is secondary to product-boundary correctness,
# but this gate keeps runtime-depth progress from slipping backward.
CE_UNIT_COVERAGE_MIN_LINE ?= 75
CE_UNIT_COVERAGE_MIN_BRANCH ?= 60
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

install: ## Install dependencies from pyproject using packaged shared dependencies
	@python3 -m venv $(VENV_DIR)
	@$(PIP) install --upgrade pip
	@$(PIP) install -e .
	@$(PIP) install hypothesis==6.152.2 pytest==9.0.3 pytest-asyncio==1.3.0

install-runtime: ## Install runtime dependencies only
	@python3 -m venv $(VENV_DIR)
	@$(PIP) install --upgrade pip
	@$(PIP) install .

install-local-shared: ## Override packaged shared layer with sibling editable checkout
	@$(PIP) install -e ../ominsights-shared

run: ## Run FastAPI locally on port $(PORT)
	@bash -lc '$(LOAD_ENV); $(UVICORN) context_engine.app:app --host 0.0.0.0 --port $(PORT) --reload'

test: test-unit ## Run the safe Context Engine unit suite

test-unit: ## Run isolated unit tests only
	@$(PYTEST) tests/unit -q -m "unit"

test-coverage: ## Run unit tests with line and branch coverage gates
	@$(PYTEST) tests/unit -q -m "unit" --cov=context_engine --cov-branch --cov-report=term-missing --cov-report=json:/tmp/ominsights-ce-coverage.json
	@$(PYTHON) scripts/check_coverage_thresholds.py /tmp/ominsights-ce-coverage.json --min-line $(CE_UNIT_COVERAGE_MIN_LINE) --min-branch $(CE_UNIT_COVERAGE_MIN_BRANCH)

verify: ## Verify the FastAPI app imports without starting the server
	@bash -lc '$(LOAD_ENV); $(PYTHON) -c "from context_engine.app import app; print('\''context-engine app loaded with %s routes'\'' % len(app.routes))"'

docker-build: ## Build the Context Engine container image
	@./scripts/build_image.sh

release-check: test verify docker-build ## Run the local pre-deploy release gate
	@echo '$(GREEN)[✓] Release gate passed$(RESET)'

clean: ## Remove local caches and build artifacts
	@rm -rf build dist infra/cdk.out .pytest_cache .ruff_cache .hypothesis
	@find . -type d -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete 2>/dev/null || true

.PHONY: help setup-codeartifact install install-runtime install-local-shared run test test-unit test-coverage verify docker-build release-check clean
