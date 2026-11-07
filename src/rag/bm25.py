from pathlib import Path

import bm25s
from bm25s.tokenization import Tokenized


class BM25Index:
    """BM25 index over documents tokenized by bm25s."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        """Store the BM25 parameters (k1 >= 0, 0 <= b <= 1)."""
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be >= 0 and b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self._retriever: bm25s.BM25 | None = None
        self._num_docs = 0

    def build(self, tokenized_docs: Tokenized) -> None:
        """Build the index; doc ids are the positions in tokenized_docs."""
        if not tokenized_docs.ids:
            raise ValueError("Cannot build an index from zero documents")
        retriever = bm25s.BM25(k1=self.k1, b=self.b)
        retriever.index(tokenized_docs, show_progress=False)
        self._retriever = retriever
        self._num_docs = len(tokenized_docs.ids)

    def search(self, query_tokens: Tokenized, k: int) -> list[tuple[int, float]]:
        """Return up to k (doc_id, score) pairs, best first, score > 0."""
        if self._retriever is None:
            raise RuntimeError("Index not built: call build() or load()")
        if k <= 0 or not query_tokens.ids or not query_tokens.ids[0]:
            return []
        k = min(k, self._num_docs)
        doc_ids, scores = self._retriever.retrieve(
            query_tokens, k=k, show_progress=False
        )
        result = [
            (int(doc_id), float(score))
            for doc_id, score in zip(doc_ids[0], scores[0])
            if score > 0
        ]
        return sorted(result, key=lambda r: (-r[1], r[0]))

    def save(self, directory: Path) -> None:
        """Save the index in directory, created if missing."""
        if self._retriever is None:
            raise RuntimeError("Index not built: nothing to save")
        directory.mkdir(parents=True, exist_ok=True)
        self._retriever.save(str(directory), show_progress=False)

    @classmethod
    def load(cls, directory: Path) -> "BM25Index":
        """Load an index saved by save(); FileNotFoundError if absent."""
        if not (directory / "params.index.json").is_file():
            raise FileNotFoundError(
                f"No index in {directory}: run the index command first"
            )
        retriever = bm25s.BM25.load(str(directory), show_progress=False)
        index = cls(retriever.k1, retriever.b)
        index._retriever = retriever
        index._num_docs = int(retriever.scores["num_docs"])
        return index

    @property
    def num_docs(self) -> int:
        """Number of indexed documents."""
        return self._num_docs
