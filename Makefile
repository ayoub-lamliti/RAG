.PHONY: run debug clean lint

install:
	@uv sync

run:
	@uv run -m src index

debug:
	@uv run -m pdb -m src index

clean:
	@rm -rf __pycache__
	@rm -rf src/__pycache__
	@rm -rf .mypy_cache
	@rm -rf .pytest_cache
	@echo "done!."

lint:
	@uv run flake8 src
	@uv run mypy src --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

index: install
	echo "hello"

test:
	@clear
	@uv run -m src index
	@printf '\033[1m%s\033[0m\n' "Running public test suite..."
	@printf '\033[1m%s\033[0m\n' "[1/4] Search test"
	@uv run -m src search "What activation formats does the fused batched MoE layer return in vLLM?" -k 10
	@printf '\033[1m%s\033[0m\n' "[2/4] Answer test"
	@uv run -m src answer "What activation formats does the fused batched MoE layer return in vLLM?" -k 10
	@printf '\033[1m%s\033[0m\n' "[3/4] Dataset search test"
	@uv run -m src search_dataset data/datasets_public/public/UnansweredQuestions/dataset_docs_public.json 10 data/output/search_results/UnansweredQuestions
	@uv run -m src search_dataset data/datasets_public/public/UnansweredQuestions/dataset_code_public.json 10 data/output/search_results/UnansweredQuestions
	@printf '\033[1m%s\033[0m\n' "[4/4] Local evaluation"
	@uv run -m src evaluate data/output/search_results/UnansweredQuestions/dataset_docs_public.json data/datasets_public/public/AnsweredQuestions/dataset_docs_public.json
	@uv run -m src evaluate data/output/search_results/UnansweredQuestions/dataset_code_public.json data/datasets_public/public/AnsweredQuestions/dataset_code_public.json
	@printf '\033[1m%s\033[0m\n' "All public tests completed successfully."