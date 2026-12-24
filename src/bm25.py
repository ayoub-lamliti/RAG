"""BM25 scoring implementation for ranking indexed text chunks."""

from math import log
from tqdm import tqdm
from .model import ValidatedChunk
from .utils import error_handler, tokenize


class Bm25:
    """
    BM25 implementation for ranking text chunks based on query relevance.
    """

    def __init__(
        self,
        chunks: list[ValidatedChunk],
        index: dict[str, dict[int, int]],
    ) -> None:
        """Initialize BM25 statistics and the in-memory chunk index."""
        self.b = 0.75
        self.k1 = 1.5
        if not chunks:
            raise ValueError("Chunks list must not be empty")
        self.chunks_length: list[int] = [
            len(tokenize(c.text)) for c in chunks
        ]
        self.index: dict[str, dict[int, int]] = index
        self.avg = sum(self.chunks_length) / len(chunks)
        self.total = len(chunks)

    @error_handler
    def tf(
        self,
        frequency: int,
        length_chunk: int,
    ) -> float:
        """
        Calculate term frequency for a given query token in a specific chunk.
        """
        normalization = (1 - self.b) + self.b * (length_chunk / self.avg)
        return ((frequency * (self.k1 + 1)) /
                (frequency + self.k1 * normalization))

    @error_handler
    def idf(
        self,
        q: str,
    ) -> float:
        """
        Calculate inverse document frequency for a given query token.
        """
        n = len(self.index.get(q, {}))
        return log(1 + ((self.total - n + 0.5) / (n + 0.5)))

    @error_handler
    def bm25(
        self,
        query_tokens: list[str],
        default_desc: str = "Calculating BM25 scores",
        disable: bool = False,
    ) -> dict[int, float]:
        """
        Calculate BM25 scores for all chunks based
        on the provided query tokens.
        """
        if self.avg == 0:
            return {}
        buffer: dict[int, float] = {}
        for q in tqdm(
            query_tokens,
            desc=default_desc,
            disable=disable,
            colour="green",
            unit="token",
        ):
            if q not in self.index:
                continue
            idf_q = self.idf(q)
            for i, freq in self.index[q].items():
                buffer[i] = (buffer.get(i, 0.0) +
                             self.tf(freq, self.chunks_length[i]) * idf_q)
        return buffer
