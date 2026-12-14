.PHONY: run debug clean lint

install:
	@uv sync

run:
	@uv run python -m src index

debug:
	@uv run python -m pdb -m src index

clean:
	@rm -rf __pycache__
	@rm -rf src/__pycache__
	@rm -rf .mypy_cache
	@rm -rf .pytest_cache
	@find . -type d -name "__pycache__" -exec rm -r  {} + 
	@echo "all clean."

lint:
	@uv run flake8 src
	@uv run mypy src --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

index: install
	echo "hello"