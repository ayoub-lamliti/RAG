"""Build and persist the term-frequency index used for search."""

from pathlib import Path
from tqdm import tqdm
from .constants import BOLD, RESET
from .model import Chunk
from .utils import error_handler, tokenize
import json


class Indexer:
    """Create, load, and save an inverted term-frequency index."""

    def __init__(self, chunks: list[Chunk] = []) -> None:
        """Initialize the indexer with document chunks and an empty index."""
        if chunks is None:
            raise ValueError("Chunks are not loaded")
        self.chunks: list[Chunk] = chunks
        self.index: dict[str, dict[int, int]] = {}

    @error_handler
    def indexing(self) -> None:
        """Tokenize chunks and populate the in-memory inverted index."""
        if self.chunks is None:
            raise ValueError("Chunks are not loaded")
        for i, chunk in enumerate(
            tqdm(
                self.chunks,
                desc=f"{BOLD}Indexing{RESET}",
                colour="green",
                unit="chunk",
            )
        ):
            words = tokenize(chunk.text)
            for word in words:
                if self.index.get(word) is None:
                    self.index[word] = {}
                self.index[word][i] = self.index[word].get(i, 0) + 1

    @staticmethod
    @error_handler
    def load(directory: str) -> dict[str, dict[int, int]]:
        """Load a JSONL term-frequency index from disk."""
        if not Path(directory).is_file():
            raise ValueError(
                f"Index file not found: {directory}"
                f" you need to run the index command first"
            )
        index: dict[str, dict[int, int]] = {}
        with open(directory, encoding="utf-8") as file:
            for line in file:
                for k, v in json.loads(line).items():
                    index[k] = {int(i): int(n) for i, n in v.items()}
        if not index:
            raise ValueError(f"Index is empty in file: {directory}")
        return index

    @error_handler
    def save(self, directory: str) -> None:
        """Write the in-memory term-frequency index to disk atomically."""
        if self.index is None:
            raise ValueError(
                "Index is not built you need to run the index command first"
            )
        path = Path(directory)
        temp = path.with_name(path.name + ".tmp")
        temp.parent.mkdir(parents=True, exist_ok=True)
        with open(temp, "w", encoding="utf-8") as file:
            file.write("\n".join([json.dumps({w: l})
                       for w, l in self.index.items()]))
        path.unlink(missing_ok=True)
        temp.rename(path)
