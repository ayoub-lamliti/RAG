"""Pydantic data models used throughout the RAG pipeline."""

import uuid
from enum import Enum
from pydantic import BaseModel, Field, model_validator, ConfigDict
from .constants import CORPUS_PREFIX


class MinimalSource(BaseModel):
    """Identify a character range within a source file."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Represent a dataset question that has not yet been answered."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Represent a dataset question together with sources and an answer."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Hold the complete collection of RAG dataset questions."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Store search results for one dataset question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Store a generated answer with its associated search results."""

    answer: str


class StudentSearchResults(BaseModel):
    """Hold retrieval results produced for a dataset."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Hold retrieval results together with generated answers."""

    search_results: list[MinimalAnswer]
    k: int


class FileKind(str, Enum):
    """Classify supported source-file types."""

    PYTHON = "python"
    MARKDOWN = "markdown"


class Chunk(BaseModel):
    """Represent an immutable text segment extracted from a source file."""

    model_config = ConfigDict(frozen=True)

    file_path: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int
    text: str = Field(min_length=1)
    kind: FileKind

    @model_validator(mode="after")
    def check_invariants(self) -> Chunk:
        """Validate chunk boundaries and corpus-path conventions."""
        if self.end - self.start != len(self.text):
            raise ValueError("end - start must equal len(text)")
        if not self.file_path.startswith(CORPUS_PREFIX):
            raise ValueError(f"file_path must start with {CORPUS_PREFIX}")
        return self
