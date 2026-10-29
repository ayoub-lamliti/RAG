"""BM25 index: a thin wrapper around the bm25s library."""

from pathlib import Path

import bm25s


class BM25Index:
    """Build, query, save and load a BM25 index over tokenized documents.

    A document id is the position of the document in the list given to
    ``build``. The index stores no text, only the scoring data.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        """Store the BM25 parameters.

        Args:
            k1: Term frequency saturation, must be >= 0.
            b: Document length penalty, must be in [0, 1].

        Raises:
            ValueError: If k1 or b is out of range.
        """
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("k1 must be non-negative and b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self._retriever: bm25s.BM25 | None = None
        self._num_docs = 0

    def build(self, tokenized_docs: list[list[str]]) -> None:
        """Build the index.

        Args:
            tokenized_docs: One list of tokens per document.

        Raises:
            ValueError: If there is no document.
        """
        if not tokenized_docs:
            raise ValueError("Cannot build an index from zero documents")
        retriever = bm25s.BM25(k1=self.k1, b=self.b)
        retriever.index(tokenized_docs, show_progress=False)
        self._retriever = retriever
        self._num_docs = len(tokenized_docs)

    def search(self, query_tokens: list[str], k: int) -> list[tuple[int, float]]:
        """Return the best documents for a query.

        Args:
            query_tokens: Tokens of the query, from the same tokenizer
                as the indexed documents.
            k: Maximum number of results.

        Returns:
            Up to k pairs (doc_id, score), best first. Documents with a
            zero score are dropped. Empty if k <= 0 or the query is empty.

        Raises:
            RuntimeError: If the index is not built or loaded.
        """
        if self._retriever is None:
            raise RuntimeError("Index not built: call build() or load()")
        if k <= 0 or not query_tokens:
            return []
        k = min(k, self._num_docs)
        doc_ids, scores = self._retriever.retrieve(
            [query_tokens], k=k, show_progress=False
        )
        results = [
            (int(doc_id), float(score))
            for doc_id, score in zip(doc_ids[0], scores[0])
            if score > 0
        ]
        return sorted(results, key=lambda r: (-r[1], r[0]))

    def save(self, directory: Path) -> None:
        """Save the index in a directory.

        Args:
            directory: Target directory, created if missing.

        Raises:
            RuntimeError: If the index is not built.
        """
        if self._retriever is None:
            raise RuntimeError("Index not built: nothing to save")
        directory.mkdir(parents=True, exist_ok=True)
        self._retriever.save(str(directory), show_progress=False)

    @classmethod
    def load(cls, directory: Path) -> "BM25Index":
        """Load an index saved by ``save``.

        Args:
            directory: Directory given to ``save``.

        Returns:
            A ready to use index.

        Raises:
            FileNotFoundError: If the directory holds no saved index.
        """
        if not (directory / "params.index.json").is_file():
            raise FileNotFoundError(
                f"No index in {directory}: run the index command first"
            )
        retriever = bm25s.BM25.load(str(directory), show_progress=False)
        index = cls(k1=retriever.k1, b=retriever.b)
        index._retriever = retriever
        index._num_docs = int(retriever.scores["num_docs"])
        return index
