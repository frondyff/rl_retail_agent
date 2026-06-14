SHELL := /bin/bash
.DEFAULT_GOAL := help
UV_CACHE_DIR ?= /tmp/uv-cache
MPLCONFIGDIR ?= /tmp/matplotlib-cache
export UV_CACHE_DIR
export MPLCONFIGDIR

.PHONY: help sync run smoke train eval concepts memo plots verify test ruff ty check

help:
	@echo "Retail Inventory RL Assignment"
	@echo "  make sync       Install dependencies"
	@echo "  make smoke      Fast end-to-end run"
	@echo "  make run        Full reproducible artifact run"
	@echo "  make verify     Verify required artifacts"
	@echo "  make check      Lint + type-check + tests"

sync:
	uv sync --extra dev

run:
	uv run python scripts/run_all.py

smoke:
	uv run python scripts/run_all.py --quick

train:
	uv run python scripts/run_training.py

eval:
	uv run python scripts/run_evaluation.py

concepts:
	uv run python scripts/write_mdp_spec.py

memo:
	uv run python scripts/write_business_memo.py

plots:
	uv run python scripts/run_evaluation.py

verify:
	uv run python scripts/verify_artifacts.py

test:
	uv run pytest

ruff:
	uv run ruff check src tests scripts

ty:
	uv run mypy src tests scripts

check: ruff ty test
