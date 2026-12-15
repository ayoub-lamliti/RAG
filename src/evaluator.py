from model import (
    MinimalSource,
    StudentSearchResults,
    RagDataset,
    AnsweredQuestion,
)
from utils import error_handler
from typing import Sequence


class Evaluator:
    def __init__(self) -> None:
        self.threshold: float = 0.05

    @staticmethod
    @error_handler
    def iou(first: MinimalSource, second: MinimalSource) -> float:
        intresection: int = min(
            first.last_character_index, second.last_character_index
        ) - max(first.first_character_index, second.first_character_index)
        if intresection <= 0:
            return 0.0
        union: int = (
            max(first.last_character_index, second.last_character_index)
            - min(first.first_character_index,
                  second.first_character_index))

        return intresection / union

    @error_handler
    def is_hit(
        self,
        found: MinimalSource,
        correct: MinimalSource,
    ) -> bool:
        result: bool = (
            found.file_path == correct.file_path
            and self.iou(found, correct) >= self.threshold
        )
        return result

    @error_handler
    def question_recall(
        self, result: list[MinimalSource], correct: list[MinimalSource], k: int
    ) -> float:
        return sum(
            1 for c in correct if any(self.is_hit(c, r) for r in result[:k])
        ) / len(correct)

    def recall_at_k(
        self,
        result: StudentSearchResults,
        correct: RagDataset,
        ks: Sequence[int]
    ) -> dict[int, float]:
        res = {q.question_id: q.retrieved_sources
               for q in result.search_results}
        answered = {
            q.question_id: q.sources
            for q in correct.rag_questions
            if isinstance(q, AnsweredQuestion)
        }
        _ks = {k: 0.0 for k in ks}
        for k in _ks:
            for id, sources in answered.items():
                retrieved = res.get(id, [])
                _ks[k] += self.question_recall(retrieved, sources, k)

        return {k: s / len(answered) for k, s in _ks.items()}
