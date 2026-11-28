.PHONY: setup data lint type test smoke run-all clean

PYTHON ?= python
PIP ?= pip

setup:
	$(PIP) install -e .
	$(PIP) install -r requirements.txt
	pre-commit install

data:
	$(PYTHON) scripts/download_data.py
	$(PYTHON) -m meta_recommender.cli download-data --config configs/experiment.yaml

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts
	$(PYTHON) scripts/check_no_leading_underscore.py

type:
	mypy src

test:
	pytest

smoke:
	$(PYTHON) scripts/download_data.py
	$(PYTHON) -m meta_recommender.cli run-all --config configs/smoke.yaml

run-all:
	$(PYTHON) -m meta_recommender.cli run-all --config configs/experiment.yaml

clean:
	rm -rf .mypy_cache .ruff_cache .pytest_cache .hypothesis
