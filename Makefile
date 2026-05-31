# PRISM Analysis - Convenience entry points.
# Use `make help` to list targets.

.PHONY: help install snapshot pipeline test smoke lint format clean report nb-clean

PYTHON ?= python
PIP    ?= pip
JOBS   ?= -1

help:
	@echo "PRISM Analysis - available targets:"
	@echo "  install     install package in editable mode with dev extras"
	@echo "  snapshot    convert raw CSVs to parquet (one-time, idempotent)"
	@echo "  pipeline    run the full headless analysis pipeline"
	@echo "  test        run unit tests"
	@echo "  smoke       run end-to-end smoke test on synthetic data"
	@echo "  lint        ruff check"
	@echo "  format      black + ruff --fix"
	@echo "  report      execute notebooks and render outputs/reports/prism_report.html"
	@echo "  nb-clean    strip notebook outputs"
	@echo "  clean       remove interim, processed, and output artifacts"

install:
	$(PIP) install -e ".[dev]"

snapshot:
	$(PYTHON) scripts/snapshot_data.py

pipeline:
	$(PYTHON) scripts/run_pipeline.py

test:
	pytest -m "not smoke" --maxfail=1

smoke:
	pytest -m smoke -v

lint:
	ruff check prism tests scripts

format:
	black prism tests scripts
	ruff check --fix prism tests scripts

report:
	$(PYTHON) scripts/render_report.py

nb-clean:
	jupyter nbconvert --clear-output --inplace notebooks/*.ipynb

clean:
	rm -rf data/interim/* data/processed/* outputs/figures/* outputs/tables/* outputs/reports/*
	rm -f data/.manifest.json
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
