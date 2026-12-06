from rag.bm25 import Bm25
from rag.model import (
    Chunk,
    MinimalSource,
    StudentSearchResults,
    RagDataset,
    AnsweredQuestion,
)
from rag.utils import error_handler
from typing import Sequence

from rag.utils import error_handler


class Evaluator:
    def __init__(self, bm25: Bm25 | None = None) -> None:
        self._bm25: Bm25 | None = bm25
        self.threshold: float = 0.05

    @staticmethod
    @error_handler
    def iou(first: MinimalSource, second: MinimalSource):
        intresection = min(
            first.last_character_index, second.last_character_index
        ) - max(first.first_character_index, second.first_character_index)
        if intresection <= 0:
            return 0.0
        union = max(first.last_character_index, second.last_character_index) - min(
            first.first_character_index, second.first_character_index
        )

        return intresection / union

    @error_handler
    def is_hit(
        self,
        found: MinimalSource,
        correct: MinimalSource,
    ):
        return (
            found.file_path == correct.file_path
            and self.iou(found, correct) >= self.threshold
        )

    @error_handler
    def question_recall(
        self, result: list[MinimalSource], correct: list[MinimalSource], k: int
    ) -> float:
        return sum(
            1 for c in correct if any(self.is_hit(c, r) for r in result[:k])
        ) / len(correct)

    @error_handler
    def retrieve(
        self,
        query_tokens: list[str],
        chunks: list[Chunk],
        k: int = 10,
    ) -> list[MinimalSource]:
        if self._bm25 is None:
            raise ValueError("BM25 index is not initialized")
        buffer = self._bm25.bm25(query_tokens)
        k = min(len(buffer), k)
        result = sorted(buffer.items(), key=lambda item: -item[1])[:k]
        return [
            MinimalSource(
                file_path=chunks[id].file_path,
                first_character_index=chunks[id].start,
                last_character_index=chunks[id].end,
            )
            for id, _ in result
        ]

    def recall_at_k(
        self, result: StudentSearchResults, correct: RagDataset, ks: Sequence[int]
    ) -> dict[int, float]:
        res = {q.question_id: q.retrieved_sources for q in result.search_results}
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
