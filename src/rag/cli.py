"""Command-line interface of the RAG system."""

import functools
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError
from tqdm import tqdm

from .bm25 import BM25Index
from .chunker import TextChunker
from .constants import DEFAULT_INDEX_DIR, DEFAULT_MAX_CHUNK_SIZE
from .evaluator import Evaluator
from .indexer import Indexer
from .model import (
    AnsweredQuestion,
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
)
from .retriever import Retriever
from .scanner import CorpusScanner
from .tokenizer import CodeTokenizer

DEFAULT_CORPUS_DIR = "data/raw"
DEFAULT_SEARCH_DIR = "data/output/search_results"
ModelT = TypeVar("ModelT", bound=BaseModel)


def _clean_errors(command: Callable[..., None]) -> Callable[..., None]:
    """Turn expected errors into a message on stderr and exit code 1."""

    @functools.wraps(command)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        try:
            command(*args, **kwargs)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)

    return wrapper


def _check_int(name: str, value: Any, minimum: int) -> int:
    """Return value if it is an integer >= minimum."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _load_model(path: str, model: type[ModelT]) -> ModelT:
    """Load and validate a JSON file."""
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    try:
        return model.model_validate_json(file.read_text(encoding="utf-8"))
    except ValidationError as exc:
        message = exc.errors()[0]["msg"]
        raise ValueError(
            f"{path} is not a valid {model.__name__} file: {message}"
        ) from exc


class RagCLI:
    """Commands of the RAG system, run as ``python -m src <command>``."""

    @_clean_errors
    def index(
        self,
        max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
        corpus_dir: str = DEFAULT_CORPUS_DIR,
        index_dir: str = str(DEFAULT_INDEX_DIR),
    ) -> None:
        """Index the corpus and save the index."""
        size = _check_int("max_chunk_size", max_chunk_size, 1)
        indexer = Indexer(
            CorpusScanner(Path(corpus_dir)),
            TextChunker(size),
            CodeTokenizer(),
            BM25Index(),
            Path(index_dir),
        )
        count = indexer.build()
        print(
            f"Ingestion complete! Indexed {count} chunks under "
            f"{Path(index_dir).as_posix()}/"
        )
    @_clean_errors
    def search(
        self, query: str, k: int = 10, index_dir: str = str(DEFAULT_INDEX_DIR)
    ) -> None:
        """Print the top-k sources for one query."""
        k = _check_int("k", k, 0)
        retriever = Retriever(Path(index_dir), CodeTokenizer())
        sources = retriever.search(str(query), k)
        if not sources:
            print("No result.", file=sys.stderr)
        for source in sources:
            print(
                f"{source.file_path} "
                f"[{source.first_character_index}:"
                f"{source.last_character_index}]"
            )

    @_clean_errors
    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        save_directory: str = DEFAULT_SEARCH_DIR,
        index_dir: str = str(DEFAULT_INDEX_DIR),
    ) -> None:
        """Search every question of a dataset and save the results."""
        k = _check_int("k", k, 0)
        dataset = _load_model(dataset_path, RagDataset)
        retriever = Retriever(Path(index_dir), CodeTokenizer())
        results = [
            MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=retriever.search(question.question, k),
            )
            for question in tqdm(
                dataset.rag_questions, desc="Searching", unit="question"
            )
        ]
        output = Path(save_directory) / Path(dataset_path).name
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            StudentSearchResults(search_results=results, k=k).model_dump_json(indent=2),
            encoding="utf-8",
        )
        print(f"Saved student_search_results to {output.as_posix()}")

    @_clean_errors
    def evaluate(self, student_search_results_path: str, dataset_path: str) -> None:
        """Print recall@k of saved search results."""
        results = _load_model(student_search_results_path, StudentSearchResults)
        truth = _load_model(dataset_path, RagDataset)
        if results.k < 1:
            raise ValueError("The results were saved with k < 1")
        answered = {
            q.question_id
            for q in truth.rag_questions
            if isinstance(q, AnsweredQuestion) and q.sources
        }
        found = {r.question_id for r in results.search_results}
        ks = sorted({k for k in (1, 3, 5, 10) if k <= results.k} | {results.k})
        recall = Evaluator().recall_at_k(results, truth, ks)
        print(f"Questions evaluated: {len(answered)}")
        if answered - found:
            print(
                f"Warning: {len(answered - found)} questions are missing "
                "from the results (counted as 0)"
            )
        print("Evaluation Results")
        print("=" * 40)
        for k, value in recall.items():
            print(f"Recall@{k}: {value:.3f} ({value:.1%})")
