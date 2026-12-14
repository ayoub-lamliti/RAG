*This project has been created as part of the 42 curriculum by alamliti.*

# RAG

## Description

A command-line retrieval-augmented generation (RAG) tool for searching and answering questions about source code and documentation.

## Instructions

Install dependencies with `uv sync` or `make install`.

```bash
uv run python -m src index --max_chunk_size 2000
uv run python -m src search "your question" --k 10
uv run python -m src answer "your question" --k 10
uv run python -m src search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json --k 10 --save_directory data/output/search_results/UnansweredQuestions
uv run python -m src evaluate --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json
uv run python -m src answer_dataset --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

Run `uv run python -m src` to see the available commands. The Makefile also provides `run`, `debug`, `clean`, and `lint` targets.

## Architecture

The scanner finds source files in `data/raw/`. The chunker splits them, and the indexer builds a lexical index saved with the chunks in `data/processed/`. The retriever ranks relevant chunks for a question. The answer command sends retrieved context to the language model to generate a response.

## Chunking strategy

Python files are split around classes and functions where possible. Markdown and text files are split around paragraphs and lines. Both strategies use smaller separators when needed, with a default maximum chunk size of 2,000 characters and overlapping chunks.

## Retrieval method

The project uses BM25 to rank chunks by query-term frequency and how informative each term is across the indexed chunks. The `search` command returns the highest-ranked sources.

## Resources

- [Python documentation](https://docs.python.org/3/)
- [uv documentation](https://docs.astral.sh/uv/)
- [BM25 overview](https://en.wikipedia.org/wiki/Okapi_BM25)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)

AI assistance was used to add the Makefile and draft this README.
