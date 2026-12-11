.PHONY: test integration_tests lint format spell_check help

help:
	@echo 'test               - run offline unit tests'
	@echo 'integration_tests  - run tests that call a real model (needs API keys)'
	@echo 'lint               - ruff, ruff format check and mypy --strict'
	@echo 'format             - apply ruff formatting and import sorting'
	@echo 'spell_check        - codespell over README, src and tests'

test:
	python -m pytest tests/unit_tests

integration_tests:
	python -m pytest tests/integration_tests

lint:
	python -m ruff check .
	python -m ruff format --check .
	python -m mypy --strict src

format:
	python -m ruff format .
	python -m ruff check --select I --fix .

spell_check:
	codespell -I .codespellignore README.md src/ tests/
