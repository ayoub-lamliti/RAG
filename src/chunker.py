"""Utilities for splitting source documents into searchable chunks."""

from pathlib import Path
from typing import Callable
from .model import (
    Chunk,
    FileKind,
    ValidatedChunk
)
from .utils import error_handler


class Chunker:
    """
    A class for splitting text content into manageable chunks based
    on specified separators and chunk size.
    """
    def __init__(self) -> None:
        """Initialize chunk sizing, overlap, and file-kind splitters."""
        self.chunk_size: int = 2000
        self.chunks: list[Chunk] = []
        self.overlap: int = self.chunk_size // 5
        self._splatter: dict[FileKind, Callable[[str, str], list[Chunk]]] = {
            FileKind.MARKDOWN: self.markdownTextSplitter,
            FileKind.PYTHON: self.pythonCodeTextSplitter,
        }

    @error_handler
    def chunk(
        self, content: str, path: str, kind: FileKind, chunk_size: int = 2000
    ) -> list[Chunk]:
        """
        Split the given content into chunks of the specified size.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        self.chunk_size = chunk_size
        splatter = self._splatter.get(kind)
        self.chunks = []
        if not splatter:
            raise ValueError(f"Unsupported file kind: {kind}")
        return splatter(content, path)

    @error_handler
    def text_splatter(self, content: str, seps: list[str]) -> list[str]:
        """
        Recursively split the content based on the provided separators until
        the chunks are within the specified size.
        """
        if len(content) < self.chunk_size:
            return [content]
        if not seps or seps[0] == "":
            pieces: list[str] = []
            for i in range(0, len(content), self.chunk_size):
                pieces.append(content[i: i + self.chunk_size])
            return pieces

        pieces = content.split(seps[0])
        if seps[0] in ["\nclass", "\ndef", "\n\ndef"]:
            pieces = [pieces[0]] + [seps[0] + piece for piece in pieces[1:]]
        else:
            pieces = [piece + seps[0] for piece in pieces[:-1]] + [pieces[-1]]
        _pieces: list[str] = []
        for piece in pieces:
            if not piece:
                continue
            if len(piece) <= self.chunk_size:
                _pieces.append(piece)
            else:
                _pieces.extend(self.text_splatter(piece, seps[1:]))
        return _pieces

    @error_handler
    def chunking(
        self,
        content: str,
        path: str,
        seps: list[str],
        kind: FileKind,
    ) -> None:
        """
        Split the content into chunks based on the specified
        separators and store them in self.chunks.
        """
        pieces = self.text_splatter(content, seps)
        window: list[str] = []
        start_index: int = 0
        curr_len: int = 0

        for piece in pieces:
            if not piece:
                continue
            if len(piece) + curr_len <= self.chunk_size:
                window.append(piece)
                curr_len += len(piece)
            else:
                text = "".join(window)
                end = start_index + curr_len
                if content[start_index:end] == text:
                    self.chunks.append(
                        Chunk(
                            text=text,
                            file_path=path,
                            start=start_index,
                            end=end,
                            kind=kind,
                        )
                    )
                else:
                    raise ValueError(
                        (
                            "Chunk text does not match original content:"
                            f"{content[start_index:end]} != {text}"
                        )
                    )
                while window and (
                    curr_len > self.overlap or
                    len(piece) + curr_len > self.chunk_size
                ):
                    r = window.pop(0)
                    curr_len -= len(r)
                    start_index += len(r)
                window.append(piece)
                curr_len += len(piece)
        if window:
            text = "".join(window)
            end = start_index + curr_len
            if content[start_index:end] == text:
                self.chunks.append(
                    Chunk(
                        text=text,
                        file_path=path,
                        start=start_index,
                        end=end,
                        kind=kind,
                    )
                )
            else:
                raise ValueError(
                    "Chunk text does not match original content:"
                    f"{content[start_index:end]} != {text}"
                )

    @error_handler
    def fix_size_chunking(
            self,
            content: str,
            path: str,
            kind: FileKind
    ) -> None:
        """
        Split the content into fixed-size chunks with a specified
        overlap and store them in self.chunks.
        """
        step_size = self.chunk_size - self.overlap
        for i in range(0, len(content), step_size):
            text = content[i: i + self.chunk_size]
            self.chunks.append(
                Chunk(
                    text=text,
                    file_path=path,
                    start=i,
                    end=i + len(text),
                    kind=kind,
                )
            )

    @error_handler
    def markdownTextSplitter(self, content: str, path: str) -> list[Chunk]:
        """
        Split the content into chunks based on markdown separators
        and store them in self.chunks.
        """
        sepirators = ["\nclass", "\ndef", "\n\tdef", "\n\n", "\n", " ", ""]
        self.chunking(
            content,
            path,
            sepirators,
            FileKind.MARKDOWN,
        )
        return self.chunks

    @error_handler
    def pythonCodeTextSplitter(self, content: str, path: str) -> list[Chunk]:
        """
        Split the content into chunks based on Python code separators
        and store them in self.chunks.
        """
        self.fix_size_chunking(
            content,
            path,
            FileKind.PYTHON,
        )
        return self.chunks

    @error_handler
    def save(self, directory: str, chunks: list[Chunk]) -> None:
        """
        Save the list of chunks to a specified directory in JSON format.
        """
        path = Path(directory)
        temp = path.with_name(path.name + ".tmp")
        temp.parent.mkdir(parents=True, exist_ok=True)
        with open(temp, "w", encoding="utf-8") as file:
            file.write("\n".join([chunk.model_dump_json()
                       for chunk in chunks]))
        path.unlink(missing_ok=True)
        temp.rename(path)

    @staticmethod
    @error_handler
    def load(directory: str) -> list[ValidatedChunk]:
        """
        Load chunks from a specified directory, returning
        a list of Chunk objects.
        """
        path = Path(directory)
        if not path.is_file():
            raise ValueError(f"Chunks file not found: {path}")
        chunks: list[ValidatedChunk] = []
        with open(path, encoding="utf-8", newline="") as file:
            for i, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    chunks.append(ValidatedChunk.model_validate_json(line))
                except Exception as e:
                    raise ValueError(f"Failed to parse chunk at line {i}: {e}")
        if not chunks:
            raise ValueError(f"No chunks found in file: {path}")
        return chunks
