from math import log


class Bm25:
    def __init__(
            self,
            chunk
    ) -> None: ...
    def tf(
        self,
        q: str,
        index: dict[str, dict[int, int]],
        length_chunk: int,
        avg: float,
        index_chunk: int,
    ):
        b = 0.75
        k = 1.6

        frequency: int = index.get(q, {}).get(index_chunk, 0)
        normalization = (1 - b) + b * (length_chunk / avg)
        return (frequency * (k + 1)) / (frequency + k * normalization)

    def idf(
        self,
        q: str,
        index: dict[str, dict[int, int]],
        total: int,
    ):
        n = len(index.get(q, {}))
        return log(1 + ((total - n + 0.5) / (n + 0.5)))

    def bm25(
        q: str,
        index: dict[str, dict[int, int]],
        avg: float,
        total: int,
        chunks: list[Chunk],
        buffer: dict[int, float],
    ):

        for i, c in enumerate(chunks):
            if buffer.get(i) is None:
                buffer[i] = 0
            buffer[i] += tf(q, index, c.text, avg, i) * idf(q, index, total)
