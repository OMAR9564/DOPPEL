.PHONY: install dev lint format typecheck test check run cohort calibrate eval clean

install:
	pip install -r requirements.txt

dev:
	pip install -e ".[dev]"

lint:
	ruff check doppel/ tests/ scripts/

format:
	ruff format doppel/ tests/ scripts/
	ruff check --fix doppel/ tests/ scripts/

typecheck:
	mypy doppel/ --ignore-missing-imports

test:
	pytest --cov=doppel --cov-report=term --cov-report=html -v

check: lint typecheck test

run:
	uvicorn doppel.main:app --host 0.0.0.0 --port 8000 --reload

cohort:
	python scripts/build_cohort.py

calibrate:
	python scripts/calibrate.py

eval:
	python scripts/evaluate.py

clean:
	rm -rf __pycache__ .pytest_cache .mypy_cache .ruff_cache htmlcov
	rm -rf doppel/__pycache__ tests/__pycache__ scripts/__pycache__
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
