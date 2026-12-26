"""Constants shared by several modules of the RAG pipeline."""

from typing import Final

CORPUS_PREFIX: Final[str] = "data/raw/vllm-0.10.1/"
DEFAULT_MAX_CHUNK_SIZE: Final[int] = 2000
MAX_CONTEXT_LENGTH: Final[int] = 2000
DEFAULT_INDEX_DIR: Final[str] = "data/processed/"
CHUNKS_FILENAME: Final[str] = "chunks.jsonl"
INDEX_FILENAME: Final[str] = "index.jsonl"
BM25_DIRNAME: Final[str] = "bm25"
DEFAULT_CORPUS_DIR: Final[str] = "data/raw"
DEFAULT_SEARCH_DIR: Final[str] = "data/output/search_results"
GREEN = "\033[32m"
RESET = "\033[0m"
RED = "\033[31m"
BOLD = "\033[1m"
YELLOW = "\033[33m"


STOP_WORDS = {
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "if",
    "in",
    "into",
    "is",
    "it",
    "no",
    "not",
    "of",
    "on",
    "or",
    "such",
    "that",
    "the",
    "their",
    "then",
    "there",
    "these",
    "they",
    "this",
    "to",
    "was",
    "will",
    "with",
    "what",
    "how",
}
