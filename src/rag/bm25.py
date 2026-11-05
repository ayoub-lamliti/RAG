import bm25s
from pathlib import Path
from .constants import DEFAULT_INDEX_DIR
from bm25s.tokenization import Tokenized

class BM25Index:
    def __init__(self, k1=1.5, b=0.75):
        if k1 < 0 or not (0 <= b <= 1):
            raise ValueError(
                "Invalid parameters: k1 must be non-negative and b must be in the range [0, 1]."
            )
        self.k1 = k1
        self.b = b
        self._retriever: bm25s.BM25 | None = None
        self._num_docs = 0

    def build(self, tokenized_docs: Tokenized) -> None:
        if not tokenized_docs:
            raise ValueError("Cannot build an index from zero documents")

        tokenizer = bm25s.BM25(k1=self.k1, b=self.b)
        tokenizer.index(tokenized_docs)
        self._retriever = tokenizer
        self._num_docs = len(tokenized_docs.ids)

    def search(self, query_tokens: list[str], k: int) -> list[tuple[int, float]]:
        if self._retriever is None:
            raise RuntimeError(
                "The index has not been built yet. Call build() before searching."
            )
        if k <= 0 or not query_tokens.ids or not query_tokens.ids[0]:
            return []
        k = min(k, self._num_docs)
        doc_ids, scores = self._retriever.retrieve(query_tokens, k=k)
        result = [(int(doc_id), float(score))
                  for doc_id, score in zip(doc_ids[0], scores[0]) if score > 0]
        return sorted(result, key=lambda r: (-r[1], r[0]))

    def save(self, directory: Path = DEFAULT_INDEX_DIR) -> None:
        if self._retriever is None:
            raise RuntimeError("Index not built: nothing to save")
        directory.mkdir(parents=True, exist_ok=True)
        self._retriever.save(str(directory))

    @classmethod
    def load(cls, directory: Path = DEFAULT_INDEX_DIR) -> BM25Index:
        if not (directory / "params.index.json").is_file():
            raise FileNotFoundError(
                f"No index in {directory}: run the index command first"
            )
        retriever = bm25s.BM25.load(str(directory))
        index = cls(retriever.k1, retriever.b)
        index._retriever = retriever
        index._num_docs = int(retriever.scores["num_docs"])
        return index
