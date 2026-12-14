install:
	@uv sync

ifeq ($(firstword $(MAKECMDGOALS)),run)
RUN_ARGS := $(wordlist 2,$(words $(MAKECMDGOALS)),$(MAKECMDGOALS))
.PHONY: $(RUN_ARGS)
$(RUN_ARGS):
	@:
endif

run:
	@uv run python -m src $(RUN_ARGS) $(ARGS)

debug:
	@uv run python -m pdb -m src

clean:
	@rm -rf __pycache__ .mypy_cache .pytest_cache

lint:
	@uv run flake8 src
	@uv run mypy src --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

.PHONY: install run debug clean lint