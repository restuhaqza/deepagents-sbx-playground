SHELL := /bin/bash
.DEFAULT_GOAL := help

.PHONY: help sync check chat cloud lint fmt test typecheck verify clean

help: ## Show this help
	@awk 'BEGIN {FS = ":.*##"} /^[a-zA-Z_-]+:.*##/ {printf "  \033[36m%-11s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

sync: ## Install runtime + dev dependencies
	uv sync

check: ## Validate chat config + cloud auth (creates nothing)
	uv run chat_playground.py --check

chat: ## Start the interactive chat playground
	uv run chat_playground.py

cloud: ## Run the cloud checker in offline/dry-run mode
	uv run cloud_playground.py --dry-run

lint: ## Check formatting and lint (no changes)
	uv run ruff format --check .
	uv run ruff check .

fmt: ## Auto-format and auto-fix
	uv run ruff format .
	uv run ruff check --fix .

typecheck: ## Run mypy
	uv run mypy chat_playground.py chat_tui.py cloud_playground.py tests

test: ## Run the offline test suite
	uv run pytest

verify: lint typecheck test ## Run everything CI runs

clean: ## Remove caches
	rm -rf .pytest_cache .mypy_cache .ruff_cache __pycache__ tests/__pycache__
