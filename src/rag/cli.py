import sys
from collections.abc import Callable
from typing import Any
from pydantic import BaseModel, ValidationError
from pathlib import Path
from .scanner import CorpusScanner
from .chunker import TextChunker
from .bm25 import BM25Index
from .tokenizer import CodeTokenizer
from .indexer import Indexer
from .retriever import Retriever
from .model import RagDataset, StudentSearchResults, MinimalSearchResults, AnsweredQuestion
from .constants import (
    DEFAULT_MAX_CHUNK_SIZE,
    DEFAULT_CORPUS_DIR,
    DEFAULT_INDEX_DIR,
    DEFAULT_SEARCH_DIR,
    GREEN,
    RESET,
)
from functools import wraps
from .evaluator import Evaluator
import fire


def _check_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")

    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _load_model[T: BaseModel](path: str, model: type[T]) -> T:
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    try:
        return model.model_validate_json(file.read_text(encoding="utf-8"))
    except ValidationError as e:
        message = e.errors()[0]["msg"]
        raise ValueError(
            f"{path} is not a valid {model.__name__} file: {message}"
        ) from e


def _clean_errors(command: Callable[..., None]) -> Callable[..., None]:
    @wraps(command)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        try:
            command(*args, **kwargs)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)

    return wrapper


class Cli:
    @_clean_errors
    def index(
        self,
        max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
        corpus_dir: str = DEFAULT_CORPUS_DIR,
        index_dir: str = DEFAULT_INDEX_DIR,
    ) -> None:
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
            f"Ingestion complete! Indexed {count} chunks under {index_dir}/"
        )

    @_clean_errors
    def search(
        self, query: str, k: int = 10, index_dir: str = DEFAULT_INDEX_DIR
    ) -> None:
        k = _check_int("k", k, 0)
        retriever = Retriever(Path(index_dir), CodeTokenizer())
        sources = retriever.search(str(query), k)
        if not sources:
            print("No results.", file=sys.stderr)
        for source in sources:
            print(
                f"{source.file_path} [{source.first_character_index}:{source.last_character_index}]"
            )

    @_clean_errors
    def search_dataset(
            self,
            dataset_path: str,
            k: int = 10,
            save_directory: str = DEFAULT_SEARCH_DIR,
            index_dir: str = DEFAULT_INDEX_DIR) -> None:
        k = _check_int("k", k, 0)
        dataset = _load_model(dataset_path, RagDataset)
        retriever = Retriever(Path(index_dir), CodeTokenizer())
        items = [
            MinimalSearchResults(
                question_id=q.question_id,
                question=q.question,
                retrieved_sources=retriever.search(q.question, k),
            ) for q in dataset.rag_questions
        ]
        results = StudentSearchResults(search_results=items, k=k)
        output_dir = Path(save_directory)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / Path(dataset_path).name
        output_path.write_text(
            results.model_dump_json(indent=2), encoding="utf-8")
        print(f"Wrote search results to {output_path.as_posix()}")

    @_clean_errors
    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        results = _load_model(student_search_results_path,
                              StudentSearchResults)
        truth = _load_model(dataset_path, RagDataset)
        if results.k < 1:
            raise ValueError("The results were saved with k < 1")
        ks = [k for k in (1, 3, 5, 10) if k <= results.k] or [results.k]
        scores = Evaluator().recall_at_k(results, truth, ks)
        answered = {
            q.question_id
            for q in truth.rag_questions
            if isinstance(q, AnsweredQuestion) and q.sources
        }
        found = {q.question_id for q in results.search_results}
        print(f"Total number of questions: {len(truth.rag_questions)}")
        if answered - found:
            print(
                f"Warning: {len(answered - found)} questions are missing "
                "from the results (counted as 0)"
            )
        else:
            print("Total number of questions with student sources: ", len(found))
        print("\nEvaluation Results:\n")
        print(f"Questions evaluated: {len(truth.rag_questions)}")
        for k, score in scores.items():
            print(f"{GREEN} => Recall@{k}:{RESET} {score:.3f} ({score:.1%})")


def main() -> None:
    fire.Fire(Cli)


if __name__ == "__main__":
    main()
