"""Split source files into chunks that keep exact character offsets."""

from langchain_text_splitters import (
    MarkdownTextSplitter,
    PythonCodeTextSplitter,
    RecursiveCharacterTextSplitter,
)

from .constants import DEFAULT_MAX_CHUNK_SIZE, MAX_CONTEXT_LENGTH
from .model import Chunk, FileKind


class TextChunker:
    """Split file contents into chunks, one strategy per file kind."""

    def __init__(self, chunk_size: int = DEFAULT_MAX_CHUNK_SIZE) -> None:
        """Build one splitter per file kind.

        Args:
            chunk_size: Maximum number of characters per chunk.

        Raises:
            ValueError: If chunk_size is not in 1..MAX_CONTEXT_LENGTH.
        """
        if not 0 < chunk_size <= MAX_CONTEXT_LENGTH:
            raise ValueError(
                f"chunk_size must be in 1..{MAX_CONTEXT_LENGTH}, "
                f"got {chunk_size}"
            )
        self._chunk_size = chunk_size
        overlap = chunk_size // 20
        self._splitters: dict[FileKind, RecursiveCharacterTextSplitter] = {
            FileKind.MARKDOWN: MarkdownTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=overlap,
                add_start_index=True,
            ),
            FileKind.PYTHON: PythonCodeTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=overlap,
                add_start_index=True,
                strip_whitespace=False
            ),
        }

    def chunk(
        self, kind: FileKind, file_path: str, content: str
    ) -> list[Chunk]:
        """Split one file into chunks.

        Args:
            kind: Chunking strategy to use.
            file_path: Path of the file, written as in the corpus.
            content: Raw content of the file.

        Returns:
            Chunks whose offsets satisfy content[start:end] == text.

        Raises:
            ValueError: If the kind is unsupported or an offset or a
                size check fails.
        """
        splitter = self._splitters.get(kind)
        if splitter is None:
            raise ValueError(f"Unsupported file kind: {kind}")
        if not content.strip():
            return []

        chunks: list[Chunk] = []
        for doc in splitter.create_documents([content]):
            text = doc.page_content
            start = doc.metadata["start_index"]
            end = start + len(text)
            if start < 0 or content[start:end] != text:
                raise ValueError(
                    f"Offset mismatch in {file_path} at index {start}"
                )
            if len(text) > self._chunk_size:
                raise ValueError(
                    f"Oversized chunk in {file_path}: {len(text)} chars"
                )
            chunks.append(
                Chunk(
                    file_path=file_path,
                    start=start,
                    end=end,
                    text=text,
                    kind=kind,
                )
            )
        return chunks