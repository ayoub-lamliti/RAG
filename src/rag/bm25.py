import bm25s
from pathlib import Path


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

    def build(self, tokenized_docs: list[list[str]]) -> None:
        if not tokenized_docs:
            raise ValueError("Cannot build an index from zero documents")

        tokenizer = bm25s.BM25(k1=self.k1, b=self.b)
        tokenizer.index(tokenized_docs)
        self._retriever = tokenizer
        self._num_docs = len(tokenized_docs)

    def search(self, query_tokens: list[str], k: int) -> list[tuple[int, float]]:
        if self._retriever is None:
            raise RuntimeError(
                "The index has not been built yet. Call build() before searching."
            )
        if k <= 0 or not query_tokens:
            return []
        k = min(k, self._num_docs)
        print(query_tokens)
        results = self._retriever.retrieve(query_tokens, k=k)
        return results

    def save(self, directory: Path) -> None:
        if self._retriever is None:
            raise RuntimeError("Index not built: nothing to save")
        directory.mkdir(parents=True, exist_ok=True)
        self._retriever.save(str(directory))

    @classmethod
    def load(cls, directory: Path) -> None:
        if not (directory / "params.index.json").is_file():
            raise FileNotFoundError(
                f"No index in {directory}: run the index command first"
            )
        retriever = bm25s.BM25.load(str(directory))
        index = cls(retriever.k1, retriever.b)
        index._retriever = retriever
        index._num_docs = int(retriever.scores["num_docs"])
        return index
