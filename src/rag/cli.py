import sys
from typing import Any, Callable, TypeVar
from pydantic import BaseModel, ValidationError
from pathlib import Path
from .scanner import CorpusScanner
from .chunker import TextChunker
from .bm25 import BM25Index
from .tokenizer import CodeTokenizer
from .indexer import Indexer
from .retriever import Retriever
from .model import RagDataset, StudentSearchResults
from .constants import (
    DEFAULT_MAX_CHUNK_SIZE,
    DEFAULT_CORPUS_DIR,
    DEFAULT_INDEX_DIR,
)
from functools import wraps


def _check_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")

    if value > minimum:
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
    def __init__(self):
        pass

    @_clean_errors
    def index(
        self,
        max_chunk_size: int = DEFAULT_MAX_CHUNK_SIZE,
        corpus_dir: str = DEFAULT_CORPUS_DIR,
        index_dir: str = str(DEFAULT_INDEX_DIR),
    ) -> None:
        size = _check_int("max_chunk_size", max_chunk_size, 2000)
        indexer = Indexer(
            CorpusScanner(Path(corpus_dir)),
            TextChunker(size),
            CodeTokenizer(),
            BM25Index(),
            Path(index_dir),
        )
        count = indexer.build()
        print(
            f"Ingestion complete! Indexed {count} chunks under {Path(index_dir).as_posix()}/"
        )

    @_clean_errors
    def search(
        self, query: str, k: int = 10, index_dir: str = str(DEFAULT_INDEX_DIR)
    ) -> None:
        k = _check_int("k", k, 0)
        retriever = Retriever(Path(index_dir), CodeTokenizer())
        sources = retriever.search(str(query), k)
        if not sources:
            print("No results", file=sys.stderr)
        for source in sources:
            print(
                f"{source.file_path} [{source.first_character_index}:{source.last_character_index}]"
            )
