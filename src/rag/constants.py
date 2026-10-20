"""Constants shared by several modules of the RAG pipeline."""

from typing import Final

CORPUS_PREFIX: Final[str] = "data/raw/vllm-0.10.1/"
DEFAULT_MAX_CHUNK_SIZE: Final[int] = 2000
MAX_CONTEXT_LENGTH: Final[int] = 2000