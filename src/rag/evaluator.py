from collections.abc import Sequence

from .model import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def overlap_ratio(first: MinimalSource, second: MinimalSource) -> float:
    """Intersection over union of two character ranges (end exclusive)."""
    inter = min(first.last_character_index, second.last_character_index) - max(
        first.first_character_index, second.first_character_index
    )
    if inter <= 0:
        return 0.0
    union = (
        (first.last_character_index - first.first_character_index)
        + (second.last_character_index - second.first_character_index)
        - inter
    )
    return inter / union if union > 0 else 0.0


class Evaluator:
    """Measure how many correct sources a search finds."""

    def __init__(self, iou_threshold: float = 0.05) -> None:
        """Store the minimal overlap for a source to count as found."""
        self._threshold = iou_threshold

    def is_hit(self, found: MinimalSource, correct: MinimalSource) -> bool:
        """Same file and enough overlap."""
        return (
            found.file_path == correct.file_path
            and overlap_ratio(found, correct) >= self._threshold
        )

    def question_recall(
        self,
        retrieved: list[MinimalSource],
        correct: list[MinimalSource],
        k: int,
    ) -> float:
        """Share of the correct sources found in the first k results."""
        top = retrieved[:k]
        found = sum(1 for source in correct if any(self.is_hit(r, source) for r in top))
        return found / len(correct)

    def recall_at_k(
        self,
        results: StudentSearchResults,
        truth: RagDataset,
        ks: Sequence[int],
    ) -> dict[int, float]:
        """Mean recall over the answered questions of the ground truth.

        A question missing from the results counts as recall 0.

        Raises:
            ValueError: If the ground truth has no answered question.
        """
        by_id = {r.question_id: r.retrieved_sources for r in results.search_results}
        questions = [
            q
            for q in truth.rag_questions
            if isinstance(q, AnsweredQuestion) and q.sources
        ]
        if not questions:
            raise ValueError("The dataset has no question with sources")
        totals = {k: 0.0 for k in ks}
        for question in questions:
            retrieved = by_id.get(question.question_id, [])
            for k in ks:
                totals[k] += self.question_recall(retrieved, question.sources, k)
        return {k: total / len(questions) for k, total in totals.items()}
