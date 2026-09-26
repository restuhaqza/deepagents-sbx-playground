SHELL := /bin/bash
.DEFAULT_GOAL := help

.PHONY: help sync check chat cloud lint fmt test typecheck verify clean ts-sync ts-check ts-chat ts-lint ts-fmt ts-typecheck ts-test ts-verify verify-all clean

help: ## Show this help
	@awk 'BEGIN {FS = ":.*##"} /^[a-zA-Z_-]+:.*##/ {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

sync: ## Install Python runtime + dev dependencies
	uv sync

check: ## Validate chat config + cloud auth (creates nothing)
	uv run chat_playground.py --check

chat: ## Start the interactive chat playground
	uv run chat_playground.py

cloud: ## Run the cloud checker in offline/dry-run mode
	uv run cloud_playground.py --dry-run

lint: ## Check Python formatting and lint (no changes)
	uv run ruff format --check .
	uv run ruff check .

fmt: ## Auto-format and auto-fix Python
	uv run ruff format .
	uv run ruff check --fix .

typecheck: ## Run mypy
	uv run mypy chat_playground.py chat_tui.py cloud_playground.py tests

test: ## Run the offline Python test suite
	uv run pytest

verify: lint typecheck test ## Run everything CI runs for Python

ts-sync: ## Install TypeScript dependencies (Bun)
	cd ts && bun install

ts-check: ## Validate the TS playground config + cloud auth (creates nothing)
	cd ts && bun run check

ts-chat: ## Start the TypeScript chat playground (Bun)
	cd ts && bun run start

ts-lint: ## Check TS formatting and lint (no changes)
	cd ts && bunx biome check .

ts-fmt: ## Auto-format and auto-fix TypeScript
	cd ts && bunx biome check --write .

ts-typecheck: ## Type-check the TypeScript playground
	cd ts && bunx tsc --noEmit

ts-test: ## Run the offline TypeScript test suite
	cd ts && bun test

ts-verify: ts-lint ts-typecheck ts-test ## Run everything CI runs for TypeScript

verify-all: verify ts-verify ## Run the full Python + TypeScript verification

clean: ## Remove caches
	rm -rf .pytest_cache .mypy_cache .ruff_cache __pycache__ tests/__pycache__
	rm -rf ts/node_modules ts/coverage
