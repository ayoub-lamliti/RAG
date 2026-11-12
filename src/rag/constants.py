"""Constants shared by several modules of the RAG pipeline."""

from typing import Final
from pathlib import Path

CORPUS_PREFIX: Final[str] = "data/raw/vllm-0.10.1/"
DEFAULT_CORPUS_DIR = "data/raw"
DEFAULT_SEARCH_DIR = "data/output/search_results"
DEFAULT_MAX_CHUNK_SIZE: Final[int] = 2000
MAX_CONTEXT_LENGTH: Final[int] = 2000
DEFAULT_INDEX_DIR: Final[Path] = Path("data/processed/")
CHUNKS_FILENAME: Final[str] = "chunks.jsonl"
BM25_DIRNAME: Final[str] = "bm25"