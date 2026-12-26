*This project has been created as part of the 42 curriculum by alamliti.*

# RAG against the machine

## Description

This project is a command-line Retrieval-Augmented Generation (RAG) system built
to answer questions about the local vLLM documentation and source-code corpus.

It scans and chunks the corpus, stores a persistent inverted index on disk,
retrieves the most relevant character ranges with BM25, and generates grounded
answers with `Qwen/Qwen3-0.6B`.

## Instructions

### Installation

Python 3.14 or newer and `uv` are required.

```bash
uv sync
# or
make install
```

### Compilation

No compilation step is required. The project runs directly as a Python module
using `python -m src`.

### Execution

1. Build the index:

```bash
uv run python -m src index --max_chunk_size 2000
```

2. Search for relevant sources:

```bash
uv run python -m src search "your question" --k 10
```

3. Generate an answer:

```bash
uv run python -m src answer "your question" --k 10
```

Run `uv run python -m src` to see all available commands. The `Makefile` also
provides `install`, `run`, `debug`, `clean`, `lint`, and `test`.

## System architecture

The pipeline has five main stages:

```text
vLLM files in data/raw/
        |
        v
Scanner (.py, .md, .txt)
        |
        v
Chunker --> chunks with file paths and character offsets
        |
        v
Indexer --> inverted index (term -> chunk_id: count)
        |
        v
Query tokenization --> BM25 ranking --> top-k source ranges
        |
        v
Retrieved context --> Qwen/Qwen3-0.6B --> generated answer
```

- **Scanner (`src/scanner.py`):** discovers `.py`, `.md`, and `.txt` files.
- **Chunker (`src/chunker.py`):** splits files into chunks with exact character
  boundaries (`first_character_index`, `last_character_index`).
- **Indexer (`src/indexer.py`):** builds and saves the inverted term-frequency
  index to `data/processed/index.jsonl` and chunks to `data/processed/chunks.jsonl`.
- **Retriever (`src/bm25.py`, `src/retriever.py`):** tokenizes the question and
  returns the top-`k` matching chunks ranked by BM25.
- **Generator (`src/llm.py`):** loads retrieved text ranges within the model
  token budget and generates an answer using `Qwen/Qwen3-0.6B`.
- **CLI & Models (`src/cli.py`, `src/model.py`):** exposes all commands via
  Python Fire and validates inputs/outputs with Pydantic.
- **Evaluator (`src/evaluator.py`):** computes local Recall@k against a
  ground-truth dataset.

## Chunking strategy

The default maximum chunk size is `2000` characters (configurable via
`--max_chunk_size`; values above `2000` trigger a warning because the evaluator
rejects any retrieved source longer than `2000` characters).

The overlap scales dynamically as `chunk_size // 5` (20%, i.e., `400`
characters at the default size).

| File type | Strategy | Notes |
|---|---|---|
| Python (`.py`) | Fixed-size character windows with overlap | Guarantees full file coverage and exact character offsets |
| Markdown / text (`.md`, `.txt`) | Recursive separator splitting (`"\n\n"`, `"\n"`, `" "`, `""`) with overlap | Preserves paragraphs and lines before falling back to smaller splits |

Every chunk stores its relative `file_path`, inclusive `start`/`end` character
offsets, `text`, and `kind`.

## Retrieval method

Retrieval uses lexical **BM25** over the inverted index with:

- Term frequency saturation: `k1 = 1.5`
- Length normalization: `b = 0.75`
- Tokenization: lowercase alphanumeric regex (`[a-z0-9]+`)

For each query term `q` present in the index, the retriever iterates only over
its posting list (`index[q]`) and accumulates:

```text
tf(q, d) = frequency(q, d) * (k1 + 1)
           / (frequency(q, d) + k1 * (1 - b + b * length(d) / average_length))

idf(q) = log(1 + (N - df(q) + 0.5) / (df(q) + 0.5))

score(query, d) = sum(tf(q, d) * idf(q) for q in query)
```

Only chunks containing at least one query term receive a score. Chunks are
sorted by descending score and returned as `MinimalSource` objects containing
only `file_path`, `first_character_index`, and `last_character_index`.

## Performance analysis

Retrieval quality is measured with **Recall@k**. A retrieved source counts as a
hit when it matches the ground-truth `file_path` verbatim and overlaps its
character range with an IoU of at least `0.05`.

| Dataset | Questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Threshold (`R@5`) |
|---|---:|---:|---:|---:|---:|---|
| Documentation | 100 | 59.0% | 80.0% | 83.0% | 88.0% | Pass (`>= 80%`) |
| Code | 99 | 55.6% | 79.8% | 84.8% | 86.9% | Pass (`>= 50%`) |

- **Indexing time:** ~2 seconds for the vLLM corpus (~1,970 files, ~13.5k chunks),
  well under the 5-minute limit.
- **Retrieval throughput:** completes within the 90-second limit for 200 queries.
- **Edge cases:** handles empty queries, gibberish queries, `k = 0`, missing
  files, and malformed JSON without unhandled tracebacks.

## Design decisions

- **BM25 over embeddings:** fast on CPU, simple, explainable, and effective for
  exact code identifiers and technical terms, at the cost of weaker matching on
  pure paraphrases.
- **Dynamic 20% overlap:** preserves context across chunk boundaries and adapts
  properly when `--max_chunk_size` is reduced.
- **Inverted index in JSONL:** human-readable, portable, and easy to load line
  by line with atomic writes (`temp.replace(path)`).
- **Separate `Chunk` and `ValidatedChunk` models:** converts exclusive Python
  slice ends to inclusive bounds once at creation time, then validates inclusive
  bounds when loading from disk.
- **Local `Qwen/Qwen3-0.6B` generation:** runs locally on CPU with a tracked
  per-question token budget to avoid overflowing the context window.

## Challenges faced

- **Token budget leaking across batch generation:** `LLM.max_context` was
  mutated on each question in `answer_dataset` and did not subtract the tokens
  of previously added chunks. Fixed by copying the budget into a local variable
  per call and decrementing it after each chunk is added.
- **BM25 scanning all chunks and returning zero-score results:** scoring looped
  over the entire chunk list instead of the posting list, inserting `0.0` scores
  for non-matching chunks. Fixed by iterating strictly over `index[q].items()`
  and computing `idf(q)` once per token.
- **Fixed overlap breaking small `--max_chunk_size` values:** changing
  `chunk_size` to `<= 400` caused `step_size <= 0` in fixed-size chunking.
  Fixed by recomputing `self.overlap = chunk_size // 5` on every `chunk()` call.
- **Line-ending mismatch in source slicing:** reading files without
  `newline=""` during generation could shift character offsets on CRLF files.
  Fixed by reusing `read_file()` in `LLM.get_content()`.
- **Degenerate CLI inputs:** empty queries, `k = 0`, empty datasets, and
  nonexistent files needed graceful handling without loading the index or model
  unnecessarily. Fixed by validating inputs before heavy work and returning
  empty results for `k = 0` in search commands.

## Example usage

### 1. Build the index

```bash
uv run python -m src index --max_chunk_size 2000
```

### 2. Search a single query

```bash
uv run python -m src search "How to configure the OpenAI server?" --k 5
```

Example output:

```text
data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md [9867:10100]
data/raw/vllm-0.10.1/vllm/entrypoints/openai/api_server.py [267:400]
```

### 3. Search a dataset

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

### 4. Evaluate locally

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

### 5. Generate an answer for a single query

```bash
uv run python -m src answer "How to configure the OpenAI server?" --k 5
```

### 6. Generate answers for a dataset

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

## Project structure

```text
src/
  __init__.py
  __main__.py   # Python Fire CLI entry point
  bm25.py       # BM25 scoring
  chunker.py    # Python and Markdown/text chunking
  cli.py        # CLI commands
  constants.py  # Shared defaults and paths
  evaluator.py  # Local Recall@k evaluation
  indexer.py    # Inverted-index build, save, and load
  llm.py        # Qwen/Qwen3-0.6B answer generation
  model.py      # Pydantic data models
  retriever.py  # Top-k source selection
  scanner.py    # Corpus file discovery
  utils.py      # File reading, JSON loading, tokenization, error handling
```

## Resources

- [Okapi BM25 (Wikipedia)](https://en.wikipedia.org/wiki/Okapi_BM25) — lexical ranking algorithm used for retrieval.
- [Pydantic Documentation](https://docs.pydantic.dev/) — data model validation and JSON serialization.
- [Python Fire Documentation](https://github.com/google/python-fire) — CLI generation.
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/) — loading and running local models.
- [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) — local causal language model used for answer generation.
- [uv Documentation](https://docs.astral.sh/uv/) — dependency and environment management.

### AI usage

AI assistance was used for code review, identifying edge-case and logic bugs
(such as BM25 posting-list iteration, LLM token-budget tracking, and chunk
overlap scaling), and drafting/organizing this `README.md`.