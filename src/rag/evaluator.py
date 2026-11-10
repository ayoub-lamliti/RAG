from collections.abc import Sequence

from .model import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def overlap_ratio(first: MinimalSource, second: MinimalSource) -> float:
    """Intersection over union of two character ranges (end exclusive)."""
    intersection = min(first.last_character_index, second.last_character_index) - max(
        first.first_character_index, second.first_character_index
    )
    if intersection <= 0:
        return 0.0
    union = (
        (first.last_character_index - first.first_character_index)
        + (second.last_character_index - second.first_character_index)
        - intersection
    )

    return intersection / union if union > 0 else 0.0


class Evaluator:
    def __init__(self, iou_threshold: float = 0.05):
        self._iou: float = iou_threshold

    def is_hit(self, found: MinimalSource, correct: MinimalSource) -> bool:
        return (
            found.file_path == correct.file_path
            and overlap_ratio(found, correct) >= self._iou
        )

    def question_recall(
        self,
        retrieved: list[MinimalSource],
        correct: list[MinimalSource],
        k: int,
    ) -> float:
        top = retrieved[:k]
        found = sum(1 for c in correct if any(self.is_hit(r, c) for r in top))
        return found / len(correct)

    def recall_at_k(
        self, results: StudentSearchResults, truth: RagDataset, ks: Sequence[int]
    ) -> dict[int, float]:
        ids = {r.question_id: r.retrieved_sources for r in results.search_results}
        questions = [
            q
            for q in truth.rag_questions
            if isinstance(q, AnsweredQuestion) and q.sources
        ]
        if not questions:
            raise ValueError("The dataset has no question with sources")
        totals = {k: 0.0 for k in ks}
        for question in questions:
            retrieved = ids.get(question.question_id, [])
            for k in ks:
                totals[k] += self.question_recall(retrieved, question.sources, k)

        return {k: r / len(questions) for k, r in totals.items()}
