.PHONY: sync lint test check

sync:
	uv sync --locked --group train

lint:
	uv run --locked ruff check .
	uv run --locked ruff format --check .

test:
	uv run --locked --group train pytest

check: lint test
