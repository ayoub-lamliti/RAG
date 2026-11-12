"""Find the chunks of the corpus that best match a query."""

from pathlib import Path

from .bm25 import BM25Index
from .constants import BM25_DIRNAME
from .indexer import Indexer
from .model import Chunk, MinimalSource, MinimalSearchResults, RagDataset
from .tokenizer import CodeTokenizer


class Retriever:
    """Search a saved index."""

    def __init__(self, index_dir: Path, tokenizer: CodeTokenizer) -> None:
        """Load the saved index once.

        Raises:
            FileNotFoundError: If there is no index in index_dir.
            RuntimeError: If the chunks and the BM25 index do not match.
        """
        self._tokenizer = tokenizer
        self._chunks = Indexer.load_chunks(index_dir)
        self._bm25 = BM25Index.load(index_dir / BM25_DIRNAME)
        if len(self._chunks) != self._bm25.num_docs:
            raise RuntimeError(
                f"Index corrupted: {len(self._chunks)} chunks but "
                f"{self._bm25.num_docs} indexed documents. "
                "Run the index command again."
            )

    def retrieve(self, query: str, k: int) -> list[Chunk]:
        """Return the k best chunks for a query, best first."""
        tokens = self._tokenizer.tokenize(query)
        hits = self._bm25.search(tokens, k)
        return [self._chunks[doc_id] for doc_id, _ in hits]

    def search(self, query: str, k: int) -> list[MinimalSource]:
        """Return the k best source locations for a query."""
        return [
            MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.start,
                last_character_index=chunk.end,
            )
            for chunk in self.retrieve(query, k)
        ]