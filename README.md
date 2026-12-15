*This project has been created as part of the 42 curriculum by alamliti.*

# RAG

## Description

This project implements a command-line retrieval-augmented generation (RAG)
system for a local vLLM documentation and source-code corpus.

Its goal is to accept a natural-language question, retrieve the most relevant
source chunks, and use those chunks as context for a language model to generate
a grounded answer. The project includes corpus scanning, character-based
chunking, a persistent inverted index, BM25 ranking, Recall@k evaluation,
dataset search, and answer generation with `Qwen/Qwen3-0.6B`.

## Instructions

### Installation

Python 3.14 or newer is required.

```bash
uv sync
# or
make install
```

### Compilation

The project is written in Python and does not require a separate compilation
step. The package is run directly through `python -m src`.

### Execution

1. Build the lexical index:

```bash
uv run python -m src index --max_chunk_size 2000
```

2. Search the corpus:

```bash
uv run python -m src search "your question" --k 10
```

3. Generate an answer from retrieved context:

```bash
uv run python -m src answer "your question" --k 10
```

Run `uv run python -m src` to display all available commands. The Makefile
also provides `make install`, `make run`, `make lint`, `make test`, `make clean`,
and `make debug` targets.

## 1. System architecture

The pipeline has five main stages:

```text
vLLM files in data/raw/
        |
        v
Scanner (.py, .md, .txt)
        |
        v
Chunker --> Chunk metadata + text
        |
        v
Indexer --> Word-to-chunk inverted index
        |
        v
Question tokenization --> BM25 ranking --> Top-k source ranges
        |
        v
Retrieved context --> Qwen/Qwen3-0.6B --> Generated answer
```

- **Scanner:** discovers supported files under `data/raw/vllm-0.10.1/`.
- **Chunker:** converts files into chunks and records the file path and character range.
- **Indexer:** creates an inverted index where each term maps to chunk IDs and term frequencies.
- **Retriever:** tokenizes the question and returns the highest-scoring chunks with BM25.
- **Answer generator:** sends the top chunks and question to `Qwen/Qwen3-0.6B`.

The persistent artifacts are stored in `data/processed/chunks.jsonl` and
`data/processed/index.jsonl`. Dataset search results are written to
`data/output/`.

## 2. Chunking strategy

The system uses a maximum chunk size of 2,000 characters by default. Every chunk
stores its source file, start offset, end offset, text, and file kind.

| File kind | Strategy | Size and overlap |
|---|---|---|
| Python (`.py`) | Fixed-size character windows | 2,000 characters by default, with a 400-character overlap |
| Markdown/text (`.md`, `.txt`) | Split at structural separators, such as classes, definitions, blank lines, and lines | 2,000 characters by default, with overlap between combined pieces |

Chunk size can be changed during indexing:

```bash
uv run python -m src index --max_chunk_size 3000
```

In custom-size runs, the overlap remains fixed at 400 characters.

Fixed-size Python chunks guarantee complete character coverage. Markdown and text
chunks attempt to preserve paragraphs and section structure before falling back
to smaller separators.

## 3. Retrieval method

Retrieval is lexical and uses BM25 with these defaults:

- Term frequency weight: `k1 = 1.5`
- Length normalization: `b = 0.75`
- Query processing: lowercase and alphanumeric tokenization
- Ranking: sum the BM25 score for each query term
- Output: the top `k` chunks, ordered by descending score

For a term `q`, BM25 uses:

```text
tf(q, d) = frequency(q, d) * (k1 + 1)
           / (frequency(q, d) + k1 * (1 - b + b * length(d) / average_length))

idf(q) = log(1 + (N - df(q) + 0.5) / (df(q) + 0.5))

score(query, d) = sum(tf(q, d) * idf(q) for q in query)
```

Only chunks containing at least one query term receive a score. The retriever
sorts all scored chunks and returns at most `k` sources. Retrieved locations are
returned as file paths plus character offsets, not as generated document text.

## 4. Performance analysis

Evaluation uses Recall@k. A retrieved source is considered a hit when it has the
same file path as a ground-truth source and its character-range intersection over
union is at least 0.05.

```text
Recall@k = matching relevant sources retrieved in the top k
            / total relevant sources
```

The latest retrieval evaluation produced:

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Result |
|---|---:|---:|---:|---:|---|
| Documentation | 61.0% | 75.0% | 82.0% | 87.0% | Pass (`>= 80%`) |
| Code | 29.0% | 48.0% | 51.0% | 60.0% | Pass (`>= 50%`) |

The evaluation used 100 questions per public dataset. Indexing completed in about
2 seconds and processed roughly 13.5 thousand chunks and 1,970 corpus files.
Warm throughput for 200 questions completed within the 90-second limit.

Edge-case checks also pass for an empty query, a gibberish query, `k = 0`, and a
nonexistent dataset path.

## 5. Design decisions and trade-offs

- **BM25 instead of embeddings:** fast, explainable, and suitable for exact
  identifiers, API names, and technical terms. It is weaker at semantic
  paraphrases and conceptually related wording.
- **Character-based chunking:** simple and supports exact source offsets for
  evaluation. It may split a Python or Markdown unit between chunks.
- **Fixed-size Python chunks:** reliable coverage for arbitrary source files,
  but less structurally aware than splitting around functions and classes.
- **Persistent JSONL artifacts:** easy to inspect and portable, while requiring
  enough disk space and supporting only a local, inverted-lexical index.
- **Overlap:** improves context continuity but creates duplicate retrieval
  candidates and increases index size.
- **Local Qwen model:** keeps answer generation available after model download,
  but model loading and generation require substantial memory and are slower
  than retrieval alone.
- **Top-k character windows:** grounding answers in exact source ranges is
  auditable, but the same range is not always enough context for a complete
  answer.

## 6. Example usage

### 1. Install dependencies

Python 3.14 or newer is required.

```bash
uv sync
# or
make install
```

### 2. Build the index

```bash
uv run python -m src index --max_chunk_size 2000
```

### 3. Search the corpus

```bash
uv run python -m src search "What activation formats does the fused batched MoE layer return?" --k 10
```

Example output contains a file path and character range:

```text
data/raw/vllm-0.10.1/path/to/file.py [1200:3200]
...
```

### 4. Generate an answer

```bash
uv run python -m src answer "What activation formats does the fused batched MoE layer return?" --k 10
```

The model is loaded from `Qwen/Qwen3-0.6B`. Internet access may be needed the
first time it is downloaded.

### 5. Search a dataset

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets_public/public/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

### 6. Evaluate retrieval

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets_public/public/AnsweredQuestions/dataset_docs_public.json
```

### 7. Generate answers for a dataset

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

Run `uv run python -m src` to display the command summary. Useful Makefile
targets include `make install`, `make run`, `make lint`, `make test`, `make clean`,
and `make debug`.

## Project structure

```text
src/rag/
  scanner.py   # File discovery
  chunker.py   # Chunk creation
  indexer.py   # Inverted-index creation
  bm25.py      # BM25 scoring
  retriever.py # Top-k source selection
  evaluator.py # Recall@k evaluation
  llm.py       # Answer generation
  cli.py       # Command implementation
```

## Resources

- [Python documentation](https://docs.python.org/3/) - Python language and standard library reference.
- [uv documentation](https://docs.astral.sh/uv/) - Dependency and virtual environment management.
- [BM25 overview](https://en.wikipedia.org/wiki/Okapi_BM25) - Lexical ranking algorithm used by the retriever.
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/) - Documentation for loading and running the local Qwen model.
- [Qwen3-0.6B model](https://huggingface.co/Qwen/Qwen3-0.6B) - Causal language model used for answer generation.
- [Pydantic documentation](https://docs.pydantic.dev/) - Validation and serialization of datasets and search results.

### AI assistance

AI assistance was used to draft and organize documentation, improve the README,
and explain the implemented architecture and trade-offs. It was also used to
inspect the project and verify commands and evaluation results against the
source code and logs.

AI was not used to retrieve source data or generate ground-truth answers.
Implementation decisions, BM25 ranking, chunking, indexing, evaluation, and
answer-generation code were developed in the project repository.
