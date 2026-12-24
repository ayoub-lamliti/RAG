"""Evaluation helpers for measuring source-retrieval recall."""

from .model import (
    MinimalSource,
    StudentSearchResults,
    RagDataset,
    AnsweredQuestion,
)
from .utils import error_handler
from typing import Sequence


class Evaluator:
    """Measure retrieval hit rates and recall at configured ranks."""

    def __init__(self) -> None:
        """Initialize the overlap threshold used to determine source hits."""
        self.threshold: float = 0.05

    @staticmethod
    @error_handler
    def iou(first: MinimalSource, second: MinimalSource) -> float:
        """Calculate character-overlap intersection over
        union for two sources."""
        intersection: int = min(
            first.last_character_index, second.last_character_index
        ) - max(first.first_character_index, second.first_character_index)
        if intersection <= 0:
            return 0.0
        union: int = (
            max(first.last_character_index, second.last_character_index)
            - min(first.first_character_index,
                  second.first_character_index))

        return intersection / union

    @error_handler
    def is_hit(
        self,
        found: MinimalSource,
        correct: MinimalSource,
    ) -> bool:
        """Return whether a found source matches a
        correct source sufficiently."""
        result: bool = (
            found.file_path == correct.file_path
            and self.iou(found, correct) >= self.threshold
        )
        return result

    @error_handler
    def question_recall(
        self, result: list[MinimalSource], correct: list[MinimalSource], k: int
    ) -> float:
        """Calculate recall over the correct sources included in the top k."""
        if not correct or k <= 0:
            return 0.0
        return sum(
            1 for c in correct if any(self.is_hit(r, c) for r in result[:k])
        ) / len(correct)

    @error_handler
    def recall_at_k(
        self,
        result: StudentSearchResults,
        correct: RagDataset,
        ks: Sequence[int]
    ) -> dict[int, float]:
        """Calculate average recall for each requested result rank."""
        res = {q.question_id: q.retrieved_sources
               for q in result.search_results}
        answered = {
            q.question_id: q.sources
            for q in correct.rag_questions
            if isinstance(q, AnsweredQuestion)
        }
        if not answered:
            raise ValueError("No answered questions found in dataset")
        _ks = {k: 0.0 for k in ks}
        for k in _ks:
            for qid, sources in answered.items():
                retrieved = res.get(qid, [])
                _ks[k] += self.question_recall(retrieved, sources, k)

        return {k: s / len(answered) for k, s in _ks.items()}
