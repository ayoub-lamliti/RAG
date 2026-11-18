"""Split source files into chunks that keep exact character offsets."""

from .constants import DEFAULT_MAX_CHUNK_SIZE, MAX_CONTEXT_LENGTH
from .model import Chunk, FileKind
from .utils import _error_handler
from typing import Callable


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
        self._splitters: dict[
            FileKind,
            Callable[[str, str, int], list[Chunk]]
        ] = {
            FileKind.MARKDOWN: self.markdownTextSplitter,
            FileKind.PYTHON: self.pythonCodeTextSplitter,
        }

    @_error_handler
    def chunk(
        self,
        kind: FileKind,
        file_path: str,
        content: str,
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

        result: list[Chunk] = splitter(content, file_path, self._chunk_size)
        for doc in result:
            if doc.start < 0 or content[doc.start: doc.end] != doc.text:
                raise ValueError(
                    f"Offset mismatch in {file_path} at index {doc.start}")
            if len(doc.text) > self._chunk_size:
                raise ValueError(
                    f"Oversized chunk in {file_path}: {len(doc.text)} chars"
                )
        return result

    @_error_handler
    def split_text(
        self,
        content: str,
        seps: list[str],
        chunk_size: int,
    ) -> list[str]:
        if not content:
            return []
        if len(content) <= chunk_size:
            return [content]
        if not seps or seps[0] == "":
            return [content[:chunk_size]] + self.split_text(
                content[chunk_size:], seps, chunk_size
            )

        _pieces: list[str] = []
        pieces = content.split(seps[0])
        if seps[0] in ["\nclass", "\ndef", "\n\tdef"]:
            pieces = [pieces[0]] + [seps[0] + piece for piece in pieces[1:]]
        else:
            pieces = [piece + seps[0] for piece in pieces[:-1]] + [pieces[-1]]

        for piece in pieces:
            if not piece:
                continue
            if len(piece) <= chunk_size:
                _pieces.append(piece)
            else:
                _pieces.extend(self.split_text(piece, seps[1:], chunk_size))
        return _pieces

    @_error_handler
    def chunking(
        self,
        content: str,
        path: str,
        kind: FileKind,
        seps: list[str],
        chunk_size: int,
    ) -> list[Chunk]:
        overlap = chunk_size // 20
        pieces = self.split_text(content, seps, chunk_size)
        chunks: list[Chunk] = []
        window: list[str] = []
        curr_len = 0
        start_index = 0
        for piece in pieces:
            if curr_len + len(piece) <= chunk_size:
                window.append(piece)
                curr_len += len(piece)
            else:
                if window:
                    text = "".join(window)
                    end = start_index + curr_len
                    chunks.append(
                        Chunk(
                            start=start_index,
                            end=end,
                            text=text,
                            file_path=path,
                            kind=kind,
                        )
                    )
                while window and (
                    curr_len > overlap or len(piece) + curr_len > chunk_size
                ):
                    r = window.pop(0)
                    curr_len -= len(r)
                    start_index += len(r)
                window.append(piece)
                curr_len += len(piece)
        if window:
            text = "".join(window)
            end = start_index + curr_len
            chunks.append(
                Chunk(start=start_index, end=end,
                      text=text, file_path=path, kind=kind)
            )
        return chunks

    @_error_handler
    def markdownTextSplitter(
        self, content: str, path: str, chunk_size: int = 2000
    ) -> list[Chunk]:
        sepirators = ["\n\n", "\n", " ", ""]
        return self.chunking(
            content,
            path,
            FileKind.MARKDOWN,
            sepirators,
            chunk_size,
        )

    @_error_handler
    def pythonCodeTextSplitter(
        self, content: str, path: str, chunk_size: int = 2000
    ) -> list[Chunk]:
        sepirators = ["\nclass", "\ndef", "\n\tdef", "\n\n", "\n", " ", ""]
        return self.chunking(
            content,
            path,
            FileKind.PYTHON,
            sepirators,
            chunk_size,
        )
