import uuid
from enum import Enum
from pydantic import BaseModel, Field, model_validator, ConfigDict
from .constants import CORPUS_PREFIX


class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    answer: str


class StudentSearchResults(BaseModel):
    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    search_results: list[MinimalAnswer]
    k: int


class FileKind(str, Enum):
    PYTHON = "python"
    MARKDOWN = "markdown"


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    file_path: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int
    text: str = Field(min_length=1)
    kind: FileKind

    @model_validator(mode="after")
    def check_invariants(self) -> "Chunk":
        if self.end - self.start != len(self.text):
            raise ValueError("end - start must equal len(text)")
        if not self.file_path.startswith(CORPUS_PREFIX):
            raise ValueError(f"file_path must start with {CORPUS_PREFIX}")
        return self
