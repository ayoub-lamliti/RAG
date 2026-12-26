"""Build and persist the term-frequency index used for search."""

from pathlib import Path
from tqdm import tqdm
from .constants import BOLD, RESET, STOP_WORDS
from .model import Chunk
from .utils import error_handler, tokenize
import json


class Indexer:
    """Create, load, and save an inverted term-frequency index."""

    def __init__(self, chunks: list[Chunk] | None = None) -> None:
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
            text = chunk.text + " " + Path(chunk.file_path).name
            words = tokenize(text)
            for word in words:
                if word in STOP_WORDS:
                    continue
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
            for i, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    entry: dict = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(
                        f"Failed to parse index at line {i}: {e}"
                    ) from e
                for k, v in entry.items():
                    index[k] = {int(i): int(n) for i, n in v.items()}
        if not index:
            raise ValueError(f"Index is empty in file: {directory}")
        return index

    @error_handler
    def save(self, file_path: str) -> None:
        """Write the in-memory term-frequency index to disk atomically."""
        if not self.index:
            raise ValueError(
                "Index is not built you need to run the index command first"
            )
        path = Path(file_path)
        temp = path.with_name(path.name + ".tmp")
        temp.parent.mkdir(parents=True, exist_ok=True)
        with open(temp, "w", encoding="utf-8") as file:
            for w, freqs in self.index.items():
                file.write(json.dumps({w: freqs}) + "\n")
        temp.replace(path)
