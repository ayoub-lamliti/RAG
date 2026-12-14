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
	@echo "done!."

lint:
	@uv run flake8 src
	@uv run mypy src --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

index: install
	echo "hello"


test: run
	@printf '\033[1m%s\033[0m\n' "running tests..."
	@printf '\033[1m%s\033[0m\n' "running search test..."
	@uv run src search "What activation formats does the fused batched MoE layer return in vLLM?" -k 10
	@printf '\033[1m%s\033[0m\n' "running answer test..."
	@uv run src answer "What activation formats does the fused batched MoE layer return in vLLM?" -k 10
	@printf '\033[1m%s\033[0m\n' "running search_dataset test..."
	@uv run src search_dataset data/datasets_public/public/UnansweredQuestions/dataset_docs_public.json 10 data/output/search_results/UnansweredQuestions
	@uv run src search_dataset data/datasets_public/public/UnansweredQuestions/dataset_code_public.json 10 data/output/search_results/UnansweredQuestions
	@printf '\033[1m%s\033[0m\n' "running evaluation moulinette test..."
	@./moulinette-ubuntu evaluate_student_search_results data/output/search_results/UnansweredQuestions/dataset_docs_public.json data/datasets_public/public/AnsweredQuestions/dataset_docs_public.json 
	@./moulinette-ubuntu evaluate_student_search_results data/output/search_results/UnansweredQuestions/dataset_code_public.json data/datasets_public/public/AnsweredQuestions/dataset_code_public.json
	@printf '\033[1m%s\033[0m\n' "running evaluation test..."
	@uv run -m src evaluate data/output/search_results/UnansweredQuestions/dataset_docs_public.json data/datasets_public/public/AnsweredQuestions/dataset_docs_public.json
	@uv run -m src evaluate data/output/search_results/UnansweredQuestions/dataset_code_public.json data/datasets_public/public/AnsweredQuestions/dataset_code_public.json
	@printf '\033[1m%s\033[0m\n' "done!."