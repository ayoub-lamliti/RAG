from rag.model import Chunk, MinimalSource
from rag.utils import error_handler
from rag.bm25 import Bm25


class Retriever:
    def __init__(self, bm25: Bm25 | None = None) -> None:
        self.bm25s: Bm25 | None = bm25

    @error_handler
    def retrieve(
        self,
        query_tokens: list[str],
        chunks: list[Chunk],
        k: int = 10,
        default_desc: str = "Retrieving top-k relevant chunks",
        disable: bool = False,
    ) -> list[MinimalSource]:
        if self.bm25s is None:
            raise ValueError("BM25 model is not initialized")
        buffer = self.bm25s.bm25(
            query_tokens, default_desc=default_desc, disable=disable)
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
